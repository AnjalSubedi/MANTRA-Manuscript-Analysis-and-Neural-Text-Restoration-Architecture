"""Score a trained MANTRA line recognizer and save its transcriptions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import torch
from torch.utils.data import Subset

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage2_htr.config import DEFAULT_CONFIG, PROJECT_ROOT, dataset_options, load_data_config, make_dataloader
from stage2_htr.ctc import beam_search_decode, greedy_decode
from stage2_htr.dataset import HTRLineDataset
from stage2_htr.lm import InterpolatedCharLM
from stage2_htr.metrics import edit_distance
from stage2_htr.model import build_model
from stage2_htr.orthography import diplomatic_mark_stats, normalize_sensitivity_text
from stage2_htr.train import CHECKPOINT_VERSION, bucket_batches, file_sha256, resized_width_hint, write_metrics


@torch.inference_mode()
def predict(
    model,
    loader,
    id_to_char,
    device,
    stream,
    *,
    decoder: str = "greedy",
    beam_width: int = 16,
    lm=None,
    lm_alpha: float = 0.35,
    lm_beta: float = 0.0,
):
    vocabulary = set(id_to_char.values())
    unsupported = Counter()
    lines = scored = edits = reference_characters = exact_matches = blank_predictions = 0
    norm_edits = norm_ref_chars = 0
    doc_edits: dict[str, int] = defaultdict(int)
    doc_chars: dict[str, int] = defaultdict(int)
    scored_preds: list[str] = []
    scored_refs: list[str] = []
    next_update = 1000
    for batch in loader:
        images = batch["images"].to(device, non_blocking=device.type == "cuda")
        log_probs, lengths = model(images, batch["processed_widths"])
        if decoder == "beam":
            predictions = beam_search_decode(
                log_probs,
                lengths,
                id_to_char,
                beam_width=beam_width,
                lm=lm,
                alpha=lm_alpha,
                beta=lm_beta,
            )
        else:
            predictions = greedy_decode(log_probs, lengths, id_to_char)
        documents = batch.get("documents") or ["" for _ in predictions]
        for line_id, doc_id, path, reference, prediction in zip(
            batch["line_ids"], documents, batch["image_paths"], batch["texts"], predictions, strict=True,
        ):
            doc_id = (doc_id or "").strip()
            record = {"line_id": line_id, "document": doc_id, "image_path": path, "prediction": prediction,
                      "reference": None, "character_edits": None}
            lines += 1
            blank_predictions += not prediction
            if reference.strip():
                distance = edit_distance(prediction, reference)
                record.update(reference=reference, character_edits=distance)
                scored += 1
                edits += distance
                reference_characters += len(reference)
                exact_matches += distance == 0
                unsupported.update(char for char in reference if char not in vocabulary)
                norm_pred = normalize_sensitivity_text(prediction)
                norm_ref = normalize_sensitivity_text(reference)
                norm_edits += edit_distance(norm_pred, norm_ref)
                norm_ref_chars += len(norm_ref)
                if doc_id:
                    doc_edits[doc_id] += distance
                    doc_chars[doc_id] += len(reference)
                scored_preds.append(prediction)
                scored_refs.append(reference)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if lines >= next_update:
            print(f"Evaluated {lines:,}/{len(loader.dataset):,} lines", flush=True)
            next_update += 1000
    per_doc_cer = {
        doc: round(doc_edits[doc] / doc_chars[doc], 6)
        for doc in sorted(doc_chars) if doc_chars[doc] > 0
    }
    macro_doc_cer = sum(per_doc_cer.values()) / len(per_doc_cer) if per_doc_cer else None
    return {
        "lines": lines, "scored_lines": scored, "character_edits": edits,
        "reference_characters": reference_characters,
        "cer": edits / reference_characters if reference_characters else None,
        "normalized_cer": norm_edits / norm_ref_chars if norm_ref_chars else None,
        "manuscript_macro_cer": macro_doc_cer,
        "scored_manuscripts": len(per_doc_cer),
        "per_manuscript_cer": per_doc_cer,
        "exact_matches": exact_matches, "exact_line_rate": exact_matches / scored if scored else None,
        "blank_predictions": blank_predictions, "out_of_vocabulary_reference_characters": dict(unsupported),
        "diplomatic_mark_retention": diplomatic_mark_stats(scored_preds, scored_refs) if scored else {},
    }


def evaluate(args):
    config = load_data_config(args.data_config, project_root=args.data_root)
    paths = config["paths"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION or "id_to_char" not in checkpoint:
        raise ValueError("Expected a best.pt checkpoint from the CRNN–CTC trainer")
    options = dataset_options(config)
    def _eval_compatible(d):
        return {
            k: v for k, v in d.items()
            if k not in ("augment", "aug_profile", "width_stride", "trust_manifest_dimensions", "descreen_halftone")
        }
    if _eval_compatible(options) != _eval_compatible(checkpoint["data_options"]):
        raise ValueError("Input preprocessing differs from the checkpoint")

    synthetic_test = args.manifest is None
    manifest = Path(paths["manifest_test"]) if synthetic_test else args.manifest
    checked_files = ("charset_json", "manifest_train", "manifest_val") if synthetic_test else ("charset_json",)
    for name in checked_files:
        if file_sha256(paths[name]) != checkpoint["data_sha256"].get(name):
            raise ValueError(f"{name} differs from the data recorded in the checkpoint")
    eval_options = {
        **options,
        "augment": False,
        "aug_profile": "default",
        "width_stride": None,
        "trust_manifest_dimensions": False,
        "descreen_halftone": bool(options.get("descreen_halftone", False) or getattr(args, "descreen_halftone", False)),
    }
    dataset = HTRLineDataset(manifest, paths["charset_json"], project_root=args.data_root,
                             encode_labels=False, **eval_options)
    if dataset.id_to_char != checkpoint["id_to_char"] or dataset.num_classes != checkpoint["model_options"]["num_classes"]:
        raise ValueError("Dataset vocabulary differs from the checkpoint")
    manifest_lines = len(dataset)
    if not manifest_lines or dataset.skipped_rows:
        raise ValueError("Evaluation requires a nonempty manifest with all lines within the configured width limit")
    if synthetic_test and any(row.get("split") != "test" or not row["text"].strip() for row in dataset.rows):
        raise ValueError("The held-out test manifest must contain only test rows with transcriptions")

    batch_size = args.batch_size or config["dataloader"]["batch_size"]
    line_count = min(args.limit or manifest_lines, manifest_lines)
    widths = [resized_width_hint(row, dataset.image_height, dataset.pad_horizontal)
              for row in dataset.rows[:line_count]]
    evaluation_set = Subset(dataset, range(line_count)) if line_count < manifest_lines else dataset
    batches = bucket_batches(widths, batch_size, batch_size * 32)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = build_model(checkpoint["model_options"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    decoder = getattr(args, "decoder", "greedy")
    beam_width = int(getattr(args, "beam_width", 16))
    lm_path = getattr(args, "lm_path", None)
    lm_alpha = float(getattr(args, "lm_alpha", 0.35))
    lm_beta = float(getattr(args, "lm_beta", 0.0))
    lm_real_weight = getattr(args, "lm_real_weight", None)
    descreen_halftone = bool(getattr(args, "descreen_halftone", False))

    lm = None
    if decoder == "beam" and lm_path is not None:
        lm = InterpolatedCharLM.load(lm_path)
        if lm_real_weight is not None:
            lm.set_real_weight(lm_real_weight)

    loader_options = {} if args.workers is None else {"num_workers": args.workers}
    loader = make_dataloader(evaluation_set, config, batch_size=1, batch_sampler=batches,
                             pin_memory=device.type == "cuda", **loader_options)
    report = {
        "evaluation": "synthetic_test" if synthetic_test else "external",
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_validation_cer": checkpoint["validation_cer"],
        "manifest": str(manifest.resolve()), "manifest_sha256": file_sha256(manifest),
        "manifest_lines": manifest_lines,
        "decoder": "beam_ctc" if decoder == "beam" else "greedy_ctc",
        "descreen_halftone": descreen_halftone,
        "device": str(device),
        "torch_version": str(torch.__version__), "batch_size": batch_size,
    }
    if decoder == "beam":
        report.update({
            "beam_width": beam_width,
            "lm_path": str(lm_path.resolve()) if lm_path is not None else None,
            "lm_alpha": lm_alpha,
            "lm_beta": lm_beta,
            "lm_real_weight": lm.real_weight if lm is not None else None,
        })
    print(f"Evaluating {line_count:,} lines from {manifest} using epoch {checkpoint['epoch']} on {device}", flush=True)
    started = time.monotonic()
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output_dir.with_name(f".{args.output_dir.name}-{uuid4().hex}.tmp")
    staging.mkdir()
    try:
        with (staging / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            report.update(
                predict(
                    model,
                    loader,
                    checkpoint["id_to_char"],
                    device,
                    stream,
                    decoder=decoder,
                    beam_width=beam_width,
                    lm=lm,
                    lm_alpha=lm_alpha,
                    lm_beta=lm_beta,
                )
            )
        report["seconds"] = round(time.monotonic() - started, 3)
        write_metrics(staging / "metrics.json", report)
        staging.rename(args.output_dir)
    finally:
        if staging.exists():
            for name in ("predictions.jsonl", "metrics.json", "metrics.json.part"):
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
    cer = report["cer"]
    summary = f"CER {cer:.2%} on {report['scored_lines']:,} scored lines" if cer is not None else "no transcribed lines"
    print(f"Evaluated {report['lines']:,} lines, {summary}. Outputs saved to {args.output_dir}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Use a new directory for each evaluation")
    parser.add_argument("--data-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--manifest", type=Path, help="External CSV with image_path and text; defaults to the synthetic test split")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int, help="Use the first N lines for a smoke check")
    parser.add_argument("--descreen-halftone", action="store_true", help="Automatically low-pass filter 1-bit halftone scans")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--lm-path", type=Path, help="Optional pickled InterpolatedCharLM for beam search")
    parser.add_argument("--lm-alpha", type=float, default=0.35)
    parser.add_argument("--lm-beta", type=float, default=0.0)
    parser.add_argument("--lm-real-weight", type=float)
    args = parser.parse_args(argv)
    if any(value is not None and value < 1 for value in (args.threads, args.batch_size, args.limit, args.beam_width)):
        parser.error("threads, batch-size, limit, and beam-width must be positive")
    if args.workers is not None and args.workers < 0:
        parser.error("workers must be nonnegative")
    if args.output_dir.exists():
        parser.error("output-dir already exists")
    torch.set_num_threads(args.threads)
    evaluate(args)


if __name__ == "__main__":
    main()
