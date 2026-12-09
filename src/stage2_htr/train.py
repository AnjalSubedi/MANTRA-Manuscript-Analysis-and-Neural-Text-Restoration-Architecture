"""Train, fine-tune, and resume the MANTRA CRNN–CTC recognizer."""

import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

# Cap oneDNN/MKL-DNN primitive cache before PyTorch loads to prevent host RAM bloat across bucketed widths.
os.environ.setdefault("LRU_CACHE_CAPACITY", "64")

import torch
from torch.utils.data import Subset
import yaml

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict
from stage2_htr.config import DEFAULT_CONFIG, PROJECT_ROOT, dataset_options, load_data_config, make_dataloader
from stage2_htr.ctc import ctc_loss, greedy_decode
from stage2_htr.dataset import HTRLineDataset
from stage2_htr.metrics import character_error_counts, edit_distance
from stage2_htr.model import CRNN, build_model
from stage2_htr.orthography import diplomatic_mark_stats, encode_aux_text, normalize_sensitivity_text
from stage2_htr.ppocr_model import VALID_AUX_MODES

TRAIN_CONFIG = PROJECT_ROOT / "configs/stage2_crnn_ctc.yaml"
CHECKPOINT_VERSION = 1


@dataclass
class Progress:
    epoch: int = 1
    batches_done: int = 0
    step: int = 0
    lines_seen: int = 0
    loss_sum: float = 0.0


def training_settings(path, epochs=None, *, seed=None):
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Training config must contain a YAML mapping")
    if epochs is not None:
        settings["epochs"] = epochs
    if seed is not None:
        settings["seed"] = seed
    arch = settings.get("architecture", "crnn")
    if arch not in ("crnn", "ppocrv6"):
        raise ValueError(f"architecture must be 'crnn' or 'ppocrv6', got {arch!r}")
    int_keys = ["epochs", "width_bucket_batches", "checkpoint_every_steps", "log_every_steps"]
    if arch == "crnn":
        int_keys.append("hidden_size")
    else:
        variant = settings.get("variant", "small")
        if variant not in ("tiny", "small", "medium"):
            raise ValueError(f"variant must be 'tiny', 'small', or 'medium', got {variant!r}")
        aux_mode = settings.get("aux_mode", "none")
        if aux_mode not in VALID_AUX_MODES:
            raise ValueError(f"aux_mode must be one of {VALID_AUX_MODES}, got {aux_mode!r}")
        aux_weight = settings.get("aux_weight", 0.0 if aux_mode == "none" else 0.3)
        if type(aux_weight) not in (int, float) or not math.isfinite(aux_weight) or aux_weight < 0:
            raise ValueError("aux_weight must be finite and nonnegative")
        if type(settings.get("use_gtc", False)) is not bool:
            raise ValueError("use_gtc must be true or false")
    schedule = settings.get("schedule", "constant")
    if schedule not in ("constant", "cosine"):
        raise ValueError("schedule must be 'constant' or 'cosine'")
    warmup_steps = settings.get("warmup_steps", 0)
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")
    min_lr = settings.get("min_lr", 0.0)
    if type(min_lr) not in (int, float) or not math.isfinite(min_lr) or min_lr < 0:
        raise ValueError("min_lr must be finite and nonnegative")
    if type(settings.get("amp", False)) is not bool:
        raise ValueError("amp must be true or false")
    max_batch_width = settings.get("max_batch_width", None)
    if max_batch_width is not None and (type(max_batch_width) is not int or max_batch_width < 1):
        raise ValueError("max_batch_width must be null or a positive integer")
    ema_decay = settings.get("ema_decay", 0.0)
    if type(ema_decay) not in (int, float) or not math.isfinite(ema_decay) or not (0.0 <= float(ema_decay) < 1.0):
        raise ValueError("ema_decay must be finite and in [0.0, 1.0)")
    backbone_lr_scale = settings.get("backbone_lr_scale", 1.0)
    if (
        type(backbone_lr_scale) not in (int, float)
        or not math.isfinite(backbone_lr_scale)
        or not (0.0 < float(backbone_lr_scale) <= 1.0)
    ):
        raise ValueError("backbone_lr_scale must be finite and in (0.0, 1.0]")
    for name in int_keys:
        if type(settings.get(name)) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("learning_rate", "weight_decay", "gradient_clip"):
        value = settings.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name != "weight_decay" and value == 0):
            raise ValueError(f"{name} must be finite and {'nonnegative' if name == 'weight_decay' else 'positive'}")
    if min_lr > settings["learning_rate"]:
        raise ValueError("min_lr cannot exceed learning_rate")
    if type(settings.get("seed")) is not int or not 0 <= settings["seed"] < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    return settings


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resized_width_hint(row, height, pad_horizontal=0):
    try:
        return max(1, round(int(row["width"]) * (height / int(row["height"])))) + 2 * int(pad_horizontal)
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        # Manifest dimensions guide grouping only. The loader measures the actual image.
        return 0


def bucket_batches(widths, batch_size, bucket_size, *, seed=None, max_batch_width=None):
    """Group similar widths while keeping epoch ordering reproducible."""
    indices = list(range(len(widths)))
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), bucket_size):
        bucket = sorted(indices[start:start + bucket_size], key=widths.__getitem__)
        if max_batch_width is None:
            batches.extend(bucket[offset:offset + batch_size] for offset in range(0, len(bucket), batch_size))
        else:
            current = []
            for idx in bucket:
                w = widths[idx]
                if current and (len(current) >= batch_size or (len(current) + 1) * w > max_batch_width):
                    batches.append(current)
                    current = [idx]
                else:
                    current.append(idx)
            if current:
                batches.append(current)
    if seed is not None:
        rng.shuffle(batches)
    return batches


@contextmanager
def run_lock(directory):
    """Hold an OS lock so an interrupted process can release it automatically."""
    with (directory / ".train.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another trainer is writing to {directory}") from error
        yield


def save_torch(path, payload):
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_metrics(path, payload):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _host_rss_mb() -> float | None:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 1)
    return None


def append_progress_jsonl(path, payload):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours:d}:{mins:02d}:{secs:02d}" if hours else f"{mins:02d}:{secs:02d}"


def compute_step_lr(
    step_zero_based: int,
    total_steps: int,
    *,
    base_lr: float,
    schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr: float = 0.0,
) -> float:
    if warmup_steps > 0 and step_zero_based < warmup_steps:
        return base_lr * ((step_zero_based + 1) / warmup_steps)
    if schedule == "cosine":
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step_zero_based - warmup_steps) / decay_steps))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return base_lr


def build_optimizer_params(model, weight_decay: float, backbone_lr_scale: float = 1.0):
    if weight_decay <= 0.0 and backbone_lr_scale == 1.0:
        return model.parameters()
    embedding_param_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
        for param in module.parameters(recurse=False)
    }
    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        is_backbone = name.startswith(("recognizer.backbone.", "cnn."))
        use_decay = weight_decay > 0.0 and param.ndim >= 2 and id(param) not in embedding_param_ids
        buckets[(is_backbone, use_decay)].append(param)
    groups = []
    for (is_backbone, use_decay), params in buckets.items():
        if not params:
            continue
        group = {"params": params, "weight_decay": weight_decay if use_decay else 0.0}
        if backbone_lr_scale != 1.0:
            group["lr_scale"] = float(backbone_lr_scale) if is_backbone else 1.0
        groups.append(group)
    return groups


def _classifier_keys(model_options: dict) -> tuple[str, str]:
    arch = model_options.get("architecture", "crnn")
    if arch == "crnn":
        return ("classifier.weight", "classifier.bias")
    if arch == "ppocrv6":
        if model_options.get("variant", "small") == "tiny":
            return ("recognizer.head.fc2.weight", "recognizer.head.fc2.bias")
        return ("recognizer.head.fc.weight", "recognizer.head.fc.bias")
    raise ValueError(f"Unsupported architecture: {arch!r}")


def initialize_from_kraken_safetensors(model, path, model_options, id_to_char):
    """Initialize a PP-OCRv6 model from a Kraken .safetensors checkpoint, remapping matching CTC rows."""
    if model_options.get("architecture", "crnn") != "ppocrv6":
        raise ValueError("Kraken .safetensors initialization is only supported for PP-OCRv6 models")
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = (f.metadata() or {}).get("kraken_meta")
        if not raw_meta:
            raise ValueError("Missing 'kraken_meta' metadata in Kraken .safetensors file")
        meta = json.loads(raw_meta)
        if not isinstance(meta, dict) or not meta:
            raise ValueError("Invalid 'kraken_meta' metadata in Kraken .safetensors file")
        ident = next(iter(meta))
        entry = meta[ident]
        if entry.get("variant") != model_options.get("variant", "small"):
            raise ValueError(
                f"Kraken variant {entry.get('variant')!r} != target {model_options.get('variant', 'small')!r}"
            )
        if int(entry.get("height", -1)) != int(model_options["image_height"]):
            raise ValueError(
                f"Kraken height {entry.get('height')!r} != target {model_options['image_height']!r}"
            )
        prefix = f"{ident}.nn."
        state = dict(model.state_dict())
        head_w_key = f"{prefix}head.fc.weight"
        head_b_key = f"{prefix}head.fc.bias"
        all_keys = set(f.keys())
        for key in sorted(all_keys):
            if not key.startswith(prefix) or key in (head_w_key, head_b_key):
                continue
            target_key = f"recognizer.{key[len(prefix):]}"
            if target_key not in state:
                raise ValueError(f"Unmapped Kraken tensor key: {key}")
            tensor = f.get_tensor(key)
            if state[target_key].shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {target_key}: {tuple(tensor.shape)} vs {tuple(state[target_key].shape)}"
                )
            state[target_key] = tensor.clone()

        if head_w_key in all_keys and head_b_key in all_keys:
            src_w = f.get_tensor(head_w_key)
            src_b = f.get_tensor(head_b_key)
            tgt_w = state["recognizer.head.fc.weight"].clone()
            tgt_b = state["recognizer.head.fc.bias"].clone()
            if tgt_w.shape[1] != src_w.shape[1]:
                raise ValueError(f"Head feature dim mismatch: {src_w.shape[1]} vs {tgt_w.shape[1]}")
            tgt_w[0].copy_(src_w[0])
            tgt_b[0].copy_(src_b[0])
            if src_b.numel() > 1 and tgt_b.numel() > 1:
                # Keep unmapped target classes calibrated relative to blank bias rather than zero.
                tgt_b[1:].fill_(float(src_b[1:].median().item()))
            char_to_target = {ch: int(cid) for cid, ch in id_to_char.items() if int(cid) > 0}
            for ch, src_ids in entry.get("codec", {}).items():
                if not src_ids or ch not in char_to_target:
                    continue
                src_id = int(src_ids[0])
                tgt_id = char_to_target[ch]
                if 0 <= src_id < src_w.shape[0] and 0 <= tgt_id < tgt_w.shape[0]:
                    tgt_w[tgt_id].copy_(src_w[src_id])
                    tgt_b[tgt_id].copy_(src_b[src_id])
            state["recognizer.head.fc.weight"] = tgt_w
            state["recognizer.head.fc.bias"] = tgt_b

    model.load_state_dict(state, strict=True)
    return file_sha256(path)


def initialize_from_checkpoint(model, path, model_options, id_to_char):
    """Load best weights, retaining initialized rows for newly appended characters
    and permitting auxiliary head changes during PP-OCRv6 fine-tuning."""
    if Path(path).suffix.lower() == ".safetensors":
        return initialize_from_kraken_safetensors(model, path, model_options, id_to_char)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != CHECKPOINT_VERSION or "id_to_char" not in saved:
        raise ValueError("--init-from expects a best.pt checkpoint")
    source_options = saved["model_options"]
    source_count = source_options["num_classes"]
    target_count = model_options["num_classes"]
    comparable_source = {k: v for k, v in source_options.items() if k not in ("num_classes", "aux_mode", "use_gtc")}
    comparable_target = {k: v for k, v in model_options.items() if k not in ("num_classes", "aux_mode", "use_gtc")}
    if comparable_source != comparable_target:
        raise ValueError("Initial checkpoint and target model architectures differ")
    source_chars = saved["id_to_char"]
    if (set(source_chars) != set(range(source_count)) or source_count > target_count
            or any(id_to_char.get(index) != char for index, char in source_chars.items())):
        raise ValueError("The target vocabulary must preserve all initial character IDs")

    state = dict(saved["model_state_dict"])
    target = model.state_dict()
    if source_count != target_count:
        for name in _classifier_keys(model_options):
            existing_rows = target[name][:source_count]
            if existing_rows.shape != state[name].shape:
                raise ValueError("Initial checkpoint classifier dimensions differ from its vocabulary")
            existing_rows.copy_(state[name])
            state[name] = target[name]
        for key in ("nrtr_head.embedding.embedding.weight", "nrtr_head.tgt_word_prj.weight"):
            if key in state and key in target:
                target[key][:source_count].copy_(state[key][:source_count])
                target[key][target_count:target_count + 2].copy_(state[key][source_count:source_count + 2])
                state[key] = target[key]

    # Allow fine-tuning with a different auxiliary head mode (e.g. plain -> orthographic)
    source_aux = source_options.get("aux_mode", "none")
    target_aux = model_options.get("aux_mode", "none")
    if source_aux != target_aux:
        for k in list(state):
            if k.startswith("aux_head."):
                del state[k]
        for k, v in target.items():
            if k.startswith("aux_head."):
                state[k] = v

    # Allow toggling Guided Training of CTC (NRTR head) cleanly across checkpoints
    source_gtc = bool(source_options.get("use_gtc", False))
    target_gtc = bool(model_options.get("use_gtc", False))
    if source_gtc != target_gtc:
        for k in list(state):
            if k.startswith("nrtr_head."):
                del state[k]
        for k, v in target.items():
            if k.startswith("nrtr_head."):
                state[k] = v

    model.load_state_dict(state, strict=True)
    return file_sha256(path)


def _encode_aux_batch(texts: list[str], aux_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [encode_aux_text(t, aux_mode) for t in texts]
    lengths = torch.tensor([len(seq) for seq in encoded], dtype=torch.long)
    flat = [cid for seq in encoded for cid in seq]
    return torch.tensor(flat, dtype=torch.long), lengths


def forward_loss(
    model,
    batch,
    device,
    *,
    aux_mode: str = "none",
    aux_weight: float = 0.0,
    use_amp: bool = False,
    return_breakdown: bool = False,
):
    images = batch["images"].to(device, non_blocking=device.type == "cuda")
    want_aux = aux_mode != "none" and aux_weight > 0.0 and getattr(model, "aux_head", None) is not None
    want_gtc = getattr(model, "nrtr_head", None) is not None and (return_breakdown or model.training)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda")
    if hasattr(model, "forward_train"):
        with amp_ctx:
            log_probs, lengths, aux_log_probs, feat, mask = model.forward_train(
                images, batch["processed_widths"], return_aux=want_aux,
            )
            char_loss = ctc_loss(log_probs, batch["labels"], lengths, batch["label_lengths"])
            total_loss = char_loss
            gtc_loss_val = None
            if want_gtc:
                gtc_loss = model.compute_gtc_loss(feat, mask, batch["labels"], batch["label_lengths"])
                gtc_loss_val = float(gtc_loss.item())
                total_loss = total_loss + gtc_loss
            aux_loss_val = None
            if aux_log_probs is not None:
                aux_labels, aux_lengths = _encode_aux_batch(batch["texts"], aux_mode)
                aux_loss = ctc_loss(aux_log_probs, aux_labels, lengths, aux_lengths)
                aux_loss_val = float(aux_loss.item())
                total_loss = total_loss + aux_weight * aux_loss
    else:
        with amp_ctx:
            log_probs, lengths = model(images, batch["processed_widths"])
            char_loss = ctc_loss(log_probs, batch["labels"], lengths, batch["label_lengths"])
            total_loss = char_loss
            gtc_loss_val = None
            aux_loss_val = None
    if return_breakdown:
        return total_loss, log_probs, lengths, {
            "total": float(total_loss.item()),
            "char_ctc": float(char_loss.item()),
            "gtc": gtc_loss_val,
            "aux_ctc": aux_loss_val,
        }
    return total_loss, log_probs, lengths


@torch.inference_mode()
def validate(model, loader, id_to_char, device, *, use_amp: bool = False):
    model.eval()
    loss_sum = lines = edits = reference_chars = exact_matches = 0
    norm_edits = norm_ref_chars = 0
    doc_edits = defaultdict(int)
    doc_chars = defaultdict(int)
    all_preds: list[str] = []
    all_refs: list[str] = []
    previews: list[dict[str, str]] = []
    for batch in loader:
        loss, log_probs, lengths = forward_loss(model, batch, device, use_amp=use_amp)
        predictions = greedy_decode(log_probs, lengths, id_to_char)
        batch_edits, batch_chars = character_error_counts(predictions, batch["texts"])
        edits += batch_edits
        reference_chars += batch_chars
        count = len(predictions)
        loss_sum += loss.item() * count
        lines += count
        documents = batch.get("documents") or ["" for _ in predictions]
        line_ids = batch.get("line_ids") or ["" for _ in predictions]
        for line_id, doc_id, pred, ref in zip(line_ids, documents, predictions, batch["texts"], strict=True):
            if pred == ref:
                exact_matches += 1
            norm_pred = normalize_sensitivity_text(pred)
            norm_ref = normalize_sensitivity_text(ref)
            norm_edits += edit_distance(norm_pred, norm_ref)
            norm_ref_chars += len(norm_ref)
            doc_id = (doc_id or "").strip()
            if doc_id:
                doc_edits[doc_id] += edit_distance(pred, ref)
                doc_chars[doc_id] += len(ref)
            all_preds.append(pred)
            all_refs.append(ref)
            if len(previews) < 3:
                previews.append({"line_id": line_id, "document": doc_id, "reference": ref, "prediction": pred})
    if not (lines and reference_chars and math.isfinite(loss_sum)):
        raise RuntimeError("Validation requires readable labels and finite loss")
    per_doc_cer = {
        doc: doc_edits[doc] / doc_chars[doc]
        for doc in doc_chars if doc_chars[doc] > 0
    }
    macro_doc_cer = sum(per_doc_cer.values()) / len(per_doc_cer) if per_doc_cer else None
    mark_stats = diplomatic_mark_stats(all_preds, all_refs)
    mark_rates = {
        cat: info["retention_rate"]
        for cat, info in mark_stats.items()
    }
    return {
        "loss": loss_sum / lines,
        "cer": edits / reference_chars,
        "normalized_cer": norm_edits / norm_ref_chars if norm_ref_chars else None,
        "manuscript_macro_cer": macro_doc_cer,
        "exact_matches": exact_matches,
        "exact_line_rate": exact_matches / lines,
        "edits": edits,
        "reference_characters": reference_chars,
        "lines": lines,
        "mark_retention": mark_rates,
        "sample_previews": previews,
    }


def run_training(args, settings, data_config, device):
    paths = data_config["paths"]
    dataset_args = dataset_options(data_config)
    val_dataset_args = {**dataset_args, "augment": False, "aug_profile": "default", "width_stride": None}
    datasets = {
        "train": HTRLineDataset(paths["manifest_train"], paths["charset_json"],
                                project_root=str(args.data_root), **dataset_args),
        "val": HTRLineDataset(paths["manifest_val"], paths["charset_json"],
                              project_root=str(args.data_root), **val_dataset_args),
    }
    train_data = datasets["train"]
    val_data = datasets["val"]
    line_counts = {"train": min(len(train_data), args.train_limit or len(train_data)),
                   "val": min(len(val_data), args.val_limit or len(val_data))}
    if any(count < 1 for count in line_counts.values()):
        raise ValueError("Both training and validation splits must contain at least one line")
    batch_size = args.batch_size or data_config["dataloader"]["batch_size"]
    workers = args.workers if args.workers is not None else data_config["dataloader"]["num_workers"]
    bucket_size = settings["width_bucket_batches"] * batch_size
    pad_horizontal = int(dataset_args.get("pad_horizontal", 0))
    widths = {
        split: [resized_width_hint(row, dataset.image_height, pad_horizontal)
                for row in dataset.rows[:line_counts[split]]]
        for split, dataset in datasets.items()
    }
    hashes = {
        name: file_sha256(paths[name])
        for name in ("manifest_train", "manifest_val", "charset_json")
    }
    arch = settings.get("architecture", "crnn")
    aux_mode = settings.get("aux_mode", "none") if arch == "ppocrv6" else "none"
    aux_weight = float(settings.get("aux_weight", 0.0 if aux_mode == "none" else 0.3)) if arch == "ppocrv6" else 0.0
    use_gtc = bool(settings.get("use_gtc", False)) if arch == "ppocrv6" else False
    if arch == "crnn":
        model_options = {"num_classes": train_data.num_classes, "image_height": train_data.image_height,
                         "hidden_size": settings["hidden_size"]}
    else:
        model_options = {
            "architecture": "ppocrv6",
            "variant": settings.get("variant", "small"),
            "num_classes": train_data.num_classes,
            "image_height": train_data.image_height,
            "aux_mode": aux_mode,
            **({"use_gtc": True} if use_gtc else {}),
        }
    schedule = settings.get("schedule", "constant")
    warmup_steps = settings.get("warmup_steps", 0)
    min_lr = float(settings.get("min_lr", 0.0))
    amp_requested = bool(settings.get("amp", False))
    schedule_extras = {}
    if schedule != "constant" or warmup_steps != 0 or min_lr != 0.0:
        schedule_extras.update(schedule=schedule, warmup_steps=warmup_steps, min_lr=min_lr)
    if amp_requested:
        schedule_extras["amp"] = True
    max_batch_width = settings.get("max_batch_width", None)
    if max_batch_width is not None:
        schedule_extras["max_batch_width"] = max_batch_width
    ema_decay = float(settings.get("ema_decay", 0.0))
    backbone_lr_scale = float(settings.get("backbone_lr_scale", 1.0))
    if ema_decay > 0.0:
        schedule_extras["ema_decay"] = ema_decay
    if backbone_lr_scale != 1.0:
        schedule_extras["backbone_lr_scale"] = backbone_lr_scale
    contract = {
        "data_options": data_config["dataset"], "data_sha256": hashes, "line_counts": line_counts,
        "model_options": model_options, "batch_size": batch_size,
        **{key: settings[key] for key in ("seed", "learning_rate", "weight_decay", "gradient_clip", "width_bucket_batches")},
        **({"aux_weight": aux_weight} if arch == "ppocrv6" and aux_mode != "none" else {}),
        **schedule_extras,
    }
    use_amp = amp_requested and device.type == "cuda"
    torch.manual_seed(settings["seed"])
    model = build_model(model_options).to(device)
    optimizer = torch.optim.AdamW(
        build_optimizer_params(model, settings["weight_decay"], backbone_lr_scale=backbone_lr_scale),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    if backbone_lr_scale != 1.0:
        for pg in optimizer.param_groups:
            pg["lr"] = settings["learning_rate"] * pg.get("lr_scale", 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    progress, history, best = Progress(), [], None
    output = args.output_dir
    progress_log = output / "progress.jsonl"
    initial_checkpoint_sha256 = None
    if args.resume:
        latest = output / "last.pt"
        if latest.exists() and not latest.samefile(args.resume):
            raise ValueError("Resume from this directory's last.pt or choose a new output directory")
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["format_version"] != CHECKPOINT_VERSION or saved["contract"] != contract:
            raise ValueError("Checkpoint training settings or data fingerprints differ from this run")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if use_amp and saved.get("scaler_state_dict") is not None:
            scaler.load_state_dict(saved["scaler_state_dict"])
        progress, history, best = Progress(**saved["progress"]), saved["history"], saved["best"]
        initial_checkpoint_sha256 = saved.get("initial_checkpoint_sha256")
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda" and saved["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng_state"], device)
        print(f"Resumed epoch {progress.epoch}, batch {progress.batches_done}, step {progress.step}", flush=True)
    elif any((output / name).exists() for name in ("last.pt", "best.pt", "metrics.json")):
        raise FileExistsError("Run outputs already exist. Use --resume or a new output directory.")
    elif args.init_from:
        initial_checkpoint_sha256 = initialize_from_checkpoint(model, args.init_from, model_options, train_data.id_to_char)
        print(f"Initialized from {args.init_from} with a fresh optimizer", flush=True)
    ema_model = None
    if ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_model.eval()
        if args.resume and saved.get("ema_state_dict") is not None:
            ema_model.load_state_dict(saved["ema_state_dict"])

    total_params = sum(p.numel() for p in model.parameters())
    infer_params = sum(
        p.numel() for name, p in model.named_parameters()
        if not name.startswith(("aux_head.", "nrtr_head."))
    )
    descriptor = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"Model: {arch} (total={total_params:,} params, inference={infer_params:,} params, "
        f"aux={aux_mode}, gtc={use_gtc}) | Device: {descriptor} (AMP={'FP16' if use_amp else 'FP32'})",
        flush=True,
    )
    print(
        f"Data: train={line_counts['train']:,} (skipped={len(train_data.skipped_rows)}), "
        f"val={line_counts['val']:,}, h={train_data.image_height}, pad_x={pad_horizontal}, "
        f"aug={bool(dataset_args.get('augment', False))} | batch={batch_size}, schedule={schedule}",
        flush=True,
    )
    started = time.monotonic()
    initial_step = progress.step
    val_batches = bucket_batches(widths["val"], batch_size, bucket_size, max_batch_width=max_batch_width)
    batches_per_epoch = len(bucket_batches(widths["train"], batch_size, bucket_size, max_batch_width=max_batch_width))
    total_steps = max(1, settings["epochs"] * batches_per_epoch)

    pad_multiple = 64 if arch == "ppocrv6" else 1

    def loader(dataset, batches, seed):
        # Loader worker seeding must not change the model's dropout RNG on resume.
        # Keep pin_memory disabled so dynamic batch widths do not grow PyTorch's host allocator cache.
        return make_dataloader(dataset, data_config, batch_size=1, batch_sampler=batches,
                               num_workers=workers, pin_memory=False,
                               pad_to_multiple=pad_multiple,
                               generator=torch.Generator().manual_seed(seed))

    val_loader = loader(val_data, val_batches, settings["seed"])

    def time_exhausted():
        return args.time_limit_minutes is not None and time.monotonic() - started >= 60 * args.time_limit_minutes

    def budget_exhausted():
        return (args.max_steps is not None and progress.step >= args.max_steps) or time_exhausted()

    def publish_best():
        if best is not None:
            save_torch(output / "best.pt", {
                "format_version": CHECKPOINT_VERSION, "model_options": model_options,
                "data_options": dataset_args, "id_to_char": train_data.id_to_char,
                "data_sha256": hashes, "initial_checkpoint_sha256": initial_checkpoint_sha256, **best,
            })

    def checkpoint(status, *, new_best=False):
        save_torch(output / "last.pt", {
            "format_version": CHECKPOINT_VERSION, "contract": contract,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "progress": asdict(progress), "history": history, "best": best,
            "initial_checkpoint_sha256": initial_checkpoint_sha256,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        if new_best:
            publish_best()
        write_metrics(output / "metrics.json", {
            "status": status, "training": settings, "contract": contract,
            "data_paths": {name: paths[name] for name in hashes},
            "device": descriptor, "torch_version": str(torch.__version__),
            "code_revision": os.environ.get("MANTRA_CODE_REVISION"),
            "initial_checkpoint_sha256": initial_checkpoint_sha256,
            "num_workers": workers, "progress": asdict(progress), "epochs": history,
            "best": {key: best[key] for key in ("epoch", "validation_cer", "validation_loss")} if best else None,
            "invocation_seconds": round(time.monotonic() - started, 3),
            "invocation_steps": progress.step - initial_step,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        })

    if args.resume:
        publish_best()  # Recover best.pt even when only last.pt was carried to a new runtime.
    checkpoint("running")
    while progress.epoch <= settings["epochs"] and not budget_exhausted():
        epoch = progress.epoch
        seed = settings["seed"] + epoch
        batches = bucket_batches(widths["train"], batch_size, bucket_size, seed=seed, max_batch_width=max_batch_width)
        remaining = batches[progress.batches_done:]
        model.train()
        for batch in loader(train_data, remaining, seed):
            if schedule != "constant" or warmup_steps > 0:
                step_lr = compute_step_lr(
                    progress.step, total_steps,
                    base_lr=settings["learning_rate"],
                    schedule=schedule,
                    warmup_steps=warmup_steps,
                    min_lr=min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = step_lr * pg.get("lr_scale", 1.0)
            else:
                step_lr = settings["learning_rate"]

            optimizer.zero_grad(set_to_none=True)
            loss, _, _, breakdown = forward_loss(
                model, batch, device, aux_mode=aux_mode, aux_weight=aux_weight,
                use_amp=use_amp, return_breakdown=True,
            )
            loss_value = breakdown["total"]
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss before step {progress.step + 1}")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["gradient_clip"], error_if_nonfinite=False,
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                step_applied = scaler.get_scale() >= old_scale
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["gradient_clip"], error_if_nonfinite=True,
                )
                optimizer.step()
                step_applied = True
            if ema_model is not None and step_applied:
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b.detach())
            count = batch["images"].shape[0]
            progress.step += 1
            progress.batches_done += 1
            progress.lines_seen += count
            progress.loss_sum += count * loss_value
            if progress.step == 1 or progress.step % settings["log_every_steps"] == 0:
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = (progress.step - initial_step) / elapsed
                pct = 100.0 * min(1.0, progress.step / total_steps)
                eta = format_duration(max(0, total_steps - progress.step) / max(rate, 1e-9))
                parts = [f"ctc {breakdown['char_ctc']:.3f}"]
                if breakdown["gtc"] is not None:
                    parts.append(f"gtc {breakdown['gtc']:.3f}")
                if breakdown["aux_ctc"] is not None:
                    parts.append(f"aux {breakdown['aux_ctc']:.3f}")
                vram_mb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                    if device.type == "cuda" else None
                )
                ram_mb = _host_rss_mb()
                vram_str = f" | VRAM {vram_mb:.0f}MB" if vram_mb is not None else ""
                ram_str = f" | RAM {ram_mb:.0f}MB" if ram_mb is not None else ""
                print(
                    f"[{pct:5.1f}%] Ep {epoch}/{settings['epochs']} b {progress.batches_done}/{len(batches)} "
                    f"step {progress.step}/{total_steps} | CTC {loss_value:.4f} ({', '.join(parts)}) | "
                    f"lr {step_lr:.2e} | {rate:.2f} steps/s{vram_str}{ram_str} | ETA {eta}",
                    flush=True,
                )
                append_progress_jsonl(progress_log, {
                    "type": "step",
                    "timestamp": round(time.time(), 2),
                    "epoch": epoch,
                    "step": progress.step,
                    "total_steps": total_steps,
                    "pct": round(pct, 2),
                    "lr": step_lr,
                    "loss_total": round(loss_value, 5),
                    "loss_char_ctc": round(breakdown["char_ctc"], 5),
                    "loss_gtc": round(breakdown["gtc"], 5) if breakdown["gtc"] is not None else None,
                    "loss_aux_ctc": round(breakdown["aux_ctc"], 5) if breakdown["aux_ctc"] is not None else None,
                    "steps_per_sec": round(rate, 3),
                    "vram_mb": vram_mb,
                    "ram_mb": ram_mb,
                })
            if progress.step % 200 == 0:
                gc.collect()
            if progress.step % settings["checkpoint_every_steps"] == 0:
                checkpoint("running")
            if budget_exhausted():
                break

        if progress.batches_done < len(batches) or time_exhausted():
            break
        eval_model = ema_model if ema_model is not None else model
        result = validate(eval_model, val_loader, val_data.id_to_char, device, use_amp=use_amp)
        gc.collect()
        training_loss = progress.loss_sum / progress.lines_seen
        history.append({"epoch": epoch, "step": progress.step, "train_loss": training_loss,
                        "train_lines": progress.lines_seen, "validation": result})
        improved = best is None or (result["cer"], result["loss"]) < (best["validation_cer"], best["validation_loss"])
        if improved:
            best = {"epoch": epoch, "validation_cer": result["cer"], "validation_loss": result["loss"],
                    "model_state_dict": {name: tensor.detach().to(device="cpu", copy=True)
                                         for name, tensor in eval_model.state_dict().items()}}
        macro_str = f", macro CER {result['manuscript_macro_cer']:.2%}" if result.get("manuscript_macro_cer") is not None else ""
        norm_str = f", norm CER {result['normalized_cer']:.2%}" if result.get("normalized_cer") is not None else ""
        exact_str = f", exact {result['exact_line_rate']:.2%}" if result.get("exact_line_rate") is not None else ""
        mr = result.get("mark_retention", {})
        mr_parts = [
            f"{label}:{mr[k]:.1%}" if mr.get(k) is not None else f"{label}:n/a"
            for label, k in (("matra", "matra_all"), ("virama", "virama"), ("nasal", "nasal_mod"), ("danda", "danda"), ("digit", "digit"))
        ]
        best_tag = "★ NEW BEST" if improved else f"best ep {best['epoch']} ({best['validation_cer']:.2%})"
        print(
            f"Epoch {epoch}/{settings['epochs']} complete [{best_tag}]: "
            f"train CTC {training_loss:.4f}, validation CTC {result['loss']:.4f}, "
            f"validation CER {result['cer']:.2%}{norm_str}{macro_str}{exact_str}\n"
            f"  Marks retained -> {' | '.join(mr_parts)}",
            flush=True,
        )
        for idx, sample in enumerate(result.get("sample_previews", []), 1):
            print(f"  [val#{idx} {sample.get('document', '')}] GT: {sample['reference']}", flush=True)
            print(f"  [val#{idx} {sample.get('document', '')}] PR: {sample['prediction']}", flush=True)
        append_progress_jsonl(progress_log, {
            "type": "epoch",
            "timestamp": round(time.time(), 2),
            "epoch": epoch,
            "step": progress.step,
            "train_loss": round(training_loss, 5),
            "val_loss": round(result["loss"], 5),
            "val_cer": round(result["cer"], 6),
            "val_norm_cer": round(result["normalized_cer"], 6) if result.get("normalized_cer") is not None else None,
            "val_macro_cer": round(result["manuscript_macro_cer"], 6) if result.get("manuscript_macro_cer") is not None else None,
            "exact_line_rate": round(result["exact_line_rate"], 6),
            "mark_retention": mr,
            "is_best": improved,
        })
        progress = Progress(epoch=epoch + 1, step=progress.step)
        checkpoint("complete" if progress.epoch > settings["epochs"] else "running", new_best=improved)

    status = "complete" if progress.epoch > settings["epochs"] else "paused"
    checkpoint(status)
    print(f"{status.title()}: step {progress.step}; checkpoint {output / 'last.pt'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, help="Override the random seed from --config")
    starting_point = parser.add_mutually_exclusive_group()
    starting_point.add_argument("--resume", type=Path, help="Continue an existing run from its last.pt")
    starting_point.add_argument("--init-from", type=Path, help="Start a new run from a best.pt with a fresh optimizer")
    parser.add_argument("--max-steps", type=int, help="Pause at this total optimizer step")
    parser.add_argument("--time-limit-minutes", type=float, help="Pause training after this invocation budget")
    parser.add_argument("--train-limit", type=int, help="Use only the first N training lines for a smoke run")
    parser.add_argument("--val-limit", type=int, help="Use only the first N validation lines for a smoke run")
    args = parser.parse_args(argv)
    for name in ("threads", "batch_size", "epochs", "max_steps", "train_limit", "val_limit", "time_limit_minutes"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in the active runtime")
    torch.set_num_threads(args.threads)
    args.data_root = args.data_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        settings = training_settings(args.config, args.epochs, seed=args.seed)
        data_config = load_data_config(args.data_config, project_root=args.data_root)
        with run_lock(args.output_dir):
            run_training(args, settings, data_config, device)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
