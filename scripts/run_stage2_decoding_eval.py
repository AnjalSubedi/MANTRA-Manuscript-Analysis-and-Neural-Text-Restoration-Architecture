"""Evaluate halftone descreening + CTC prefix beam search + train-only Devanagari char LM."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage2_htr.config import dataset_options, load_data_config, make_dataloader
from stage2_htr.ctc import beam_search_decode, greedy_decode
from stage2_htr.dataset import HTRLineDataset
from stage2_htr.evaluate import main as evaluate_main
from stage2_htr.lm import InterpolatedCharLM, build_train_only_char_lm
from stage2_htr.metrics import edit_distance
from stage2_htr.model import build_model
from stage2_htr.orthography import diplomatic_mark_stats, normalize_sensitivity_text
from stage2_htr.train import bucket_batches, resized_width_hint
from stage2_htr.transforms import is_halftone_dithered


SPLITS = ("val", "test_unexposed", "test", "pilot_test_23")
DATA_CONFIG = PROJECT_ROOT / "configs/stage2_data_research_v1_ppocr.yaml"
LM_OUT_PATH = PROJECT_ROOT / "outputs/stage2_htr/lm/devanagari_char5_train_only.pkl"
OUT_DIR = PROJECT_ROOT / "outputs/stage2_htr/decoding_ablation"


def find_halftone_indices(manifest_path: Path) -> list[int]:
    indices: list[int] = []
    with manifest_path.open("r", encoding="utf-8-sig") as stream:
        for idx, row in enumerate(csv.DictReader(stream)):
            with Image.open(PROJECT_ROOT / row["image_path"]) as im:
                if is_halftone_dithered(im):
                    indices.append(idx)
    return indices


@torch.inference_mode()
def collect_log_probs(
    ckpt_path: Path,
    manifest: Path,
    *,
    descreen: bool,
    subset_indices: list[int] | None = None,
    batch_size: int = 16,
):
    config = load_data_config(DATA_CONFIG, project_root=PROJECT_ROOT)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    opts = dict(dataset_options(config))
    opts.update({
        "augment": False,
        "width_stride": None,
        "trust_manifest_dimensions": False,
        "descreen_halftone": descreen,
    })
    ds = HTRLineDataset(
        manifest,
        config["paths"]["charset_json"],
        project_root=PROJECT_ROOT,
        encode_labels=False,
        **opts,
    )
    if subset_indices is not None:
        widths = [resized_width_hint(ds.rows[i], ds.image_height, ds.pad_horizontal) for i in subset_indices]
        eval_ds = Subset(ds, subset_indices)
    else:
        widths = [resized_width_hint(r, ds.image_height, ds.pad_horizontal) for r in ds.rows]
        eval_ds = ds
    batches = bucket_batches(widths, batch_size, batch_size * 32)
    loader = make_dataloader(eval_ds, config, batch_size=1, batch_sampler=batches, pin_memory=False, num_workers=0)

    model = build_model(ckpt["model_options"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    line_items = []
    for batch in loader:
        lp, lengths = model(batch["images"], batch["processed_widths"])
        for i in range(lp.shape[1]):
            L = int(lengths[i].item())
            line_items.append({
                "line_id": batch["line_ids"][i],
                "document": (batch["documents"][i] or "").strip(),
                "reference": batch["texts"][i],
                "log_probs": lp[:L, i : i + 1].contiguous(),  # [T, 1, C]
                "length": L,
            })
    line_items.sort(key=lambda x: x["line_id"])
    return ckpt["id_to_char"], line_items


def decode_and_score(items, id_to_char, *, mode: str, beam_width: int = 16, lm=None, alpha: float = 0.0, beta: float = 0.0):
    edits = ref_chars = norm_edits = norm_ref_chars = exact = 0
    doc_edits: dict[str, int] = {}
    doc_chars: dict[str, int] = {}
    preds, refs = [], []
    for item in items:
        lp = item["log_probs"]
        ln = torch.tensor([item["length"]], dtype=torch.long)
        if mode == "greedy":
            pred = greedy_decode(lp, ln, id_to_char)[0]
        else:
            pred = beam_search_decode(lp, ln, id_to_char, beam_width=beam_width, lm=lm, alpha=alpha, beta=beta)[0]
        ref = item["reference"]
        d = edit_distance(pred, ref)
        edits += d
        ref_chars += len(ref)
        exact += int(d == 0)
        nr, np_ = normalize_sensitivity_text(ref), normalize_sensitivity_text(pred)
        norm_edits += edit_distance(np_, nr)
        norm_ref_chars += len(nr)
        doc = item["document"]
        if doc:
            doc_edits[doc] = doc_edits.get(doc, 0) + d
            doc_chars[doc] = doc_chars.get(doc, 0) + len(ref)
        preds.append(pred)
        refs.append(ref)
    per_doc = {doc: doc_edits[doc] / doc_chars[doc] for doc in sorted(doc_chars) if doc_chars[doc] > 0}
    return {
        "cer": edits / ref_chars,
        "norm_cer": norm_edits / norm_ref_chars,
        "macro_cer": sum(per_doc.values()) / len(per_doc) if per_doc else None,
        "exact_rate": exact / len(items),
        "per_doc": per_doc,
        "marks": diplomatic_mark_stats(preds, refs),
    }


def ensemble_items(seed_item_lists):
    out = []
    for items in zip(*seed_item_lists, strict=True):
        assert len({x["line_id"] for x in items}) == 1
        avg_logits = sum(x["log_probs"] for x in items) / len(items)
        ens_lp = F.log_softmax(avg_logits, dim=-1)
        base = items[0]
        out.append({
            "line_id": base["line_id"],
            "document": base["document"],
            "reference": base["reference"],
            "log_probs": ens_lp,
            "length": base["length"],
        })
    return out


def main() -> int:
    torch.set_num_threads(max(4, os.cpu_count() or 4))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_data_config(DATA_CONFIG, project_root=PROJECT_ROOT)

    if LM_OUT_PATH.is_file():
        lm = InterpolatedCharLM.load(LM_OUT_PATH)
        print(f"Loaded cached train-only LM from {LM_OUT_PATH}", flush=True)
    else:
        print("Building train-only 5-gram Devanagari character LM...", flush=True)
        lm = build_train_only_char_lm(
            Path(config["paths"]["manifest_train"]),
            PROJECT_ROOT / "data/stage2_htr/releases/label_review_v1/manifests/htr_train.csv",
            Path(config["paths"]["charset_json"]),
            order=5,
            real_weight=0.5,
        )
        lm.save(LM_OUT_PATH)
        print(f"Saved train-only LM to {LM_OUT_PATH} (real={lm.metadata['real_lines']}, synth={lm.metadata['synth_lines']})", flush=True)

    val_manifest = Path(config["paths"]["manifest_val"])
    pilot_manifest = Path(config["paths"]["manifest_pilot_test_23"])
    test_manifest = Path(config["paths"]["manifest_test"])
    unexposed_manifest = Path(config["paths"]["manifest_test_unexposed"])

    assert not find_halftone_indices(val_manifest), "Expected 0 halftone scans in val.csv"
    assert not find_halftone_indices(pilot_manifest), "Expected 0 halftone scans in pilot_test_23.csv"
    test_halftone_idx = find_halftone_indices(test_manifest)
    with unexposed_manifest.open("r", encoding="utf-8-sig") as f:
        unexposed_ids = {row["line_id"] for row in csv.DictReader(f)}
    assert len(unexposed_ids) == 294, f"Expected 294 test_unexposed lines, got {len(unexposed_ids)}"
    print(f"Verified halftone scan indices in test.csv: {len(test_halftone_idx)} lines", flush=True)

    cache = {}
    id_to_char = None
    arms = {
        "ppocr_ortho": [PROJECT_ROOT / f"outputs/stage2_htr/pulled_ppocr_real/ppocr_research_v1/ppocr_ortho_seed{s}/best.pt" for s in (42, 43, 44)],
        "ppocr_plain": [PROJECT_ROOT / f"outputs/stage2_htr/pulled_ppocr_real/ppocr_research_v1/ppocr_plain_seed{s}/best.pt" for s in (42, 43, 44)],
    }

    t0 = time.monotonic()
    for arm, ckpts in arms.items():
        for seed_idx, ckpt in enumerate(ckpts, 42):
            id_to_char, val_items = collect_log_probs(ckpt, val_manifest, descreen=False)
            _, pilot_items = collect_log_probs(ckpt, pilot_manifest, descreen=False)
            _, test_raw_items = collect_log_probs(ckpt, test_manifest, descreen=False)
            if test_halftone_idx:
                _, ht_items = collect_log_probs(ckpt, test_manifest, descreen=True, subset_indices=test_halftone_idx)
                ht_map = {x["line_id"]: x for x in ht_items}
                test_descreen_items = [ht_map.get(x["line_id"], x) for x in test_raw_items]
            else:
                test_descreen_items = test_raw_items

            unexposed_raw = [x for x in test_raw_items if x["line_id"] in unexposed_ids]
            unexposed_descreen = [x for x in test_descreen_items if x["line_id"] in unexposed_ids]
            assert len(unexposed_raw) == 294 and len(unexposed_descreen) == 294

            cache[(arm, seed_idx, "val", False)] = val_items
            cache[(arm, seed_idx, "val", True)] = val_items
            cache[(arm, seed_idx, "pilot_test_23", False)] = pilot_items
            cache[(arm, seed_idx, "pilot_test_23", True)] = pilot_items
            cache[(arm, seed_idx, "test", False)] = test_raw_items
            cache[(arm, seed_idx, "test", True)] = test_descreen_items
            cache[(arm, seed_idx, "test_unexposed", False)] = unexposed_raw
            cache[(arm, seed_idx, "test_unexposed", True)] = unexposed_descreen
            print(f"Cached {arm} seed={seed_idx} ({time.monotonic() - t0:.1f}s elapsed)", flush=True)

    # Strictly tune LM hyperparameters on val.csv using ppocr_ortho seed42
    val_items = cache[("ppocr_ortho", 42, "val", True)]
    base_val = decode_and_score(val_items, id_to_char, mode="greedy")
    print(f"Val baseline (ppocr_ortho seed42 greedy): {base_val['cer']:.4%}", flush=True)

    best_cfg = None
    best_val_cer = base_val["cer"]
    grid_records = []
    t_grid = time.monotonic()
    first_beam_timed = False
    for alpha in (0.0, 0.15, 0.25, 0.35, 0.50):
        rw_choices = (0.55,) if alpha == 0.0 else (0.35, 0.55, 0.75)
        for beta in (0.0, 0.10, 0.20):
            for rw in rw_choices:
                lm.set_real_weight(rw)
                t_pass = time.monotonic()
                res = decode_and_score(val_items, id_to_char, mode="beam", beam_width=16, lm=lm, alpha=alpha, beta=beta)
                if not first_beam_timed:
                    print(f"Single val beam_search pass took {time.monotonic() - t_pass:.2f}s", flush=True)
                    first_beam_timed = True
                rec = {"alpha": alpha, "beta": beta, "real_weight": rw, "val_cer": res["cer"], "val_norm_cer": res["norm_cer"]}
                grid_records.append(rec)
                if res["cer"] < best_val_cer:
                    best_val_cer = res["cer"]
                    best_cfg = (alpha, beta, rw)
    if best_cfg is None:
        best_cfg = (0.0, 0.0, 0.55)
    alpha_star, beta_star, rw_star = best_cfg
    lm.set_real_weight(rw_star)
    print(
        f"Val tuning finished in {time.monotonic() - t_grid:.1f}s | best=(alpha={alpha_star}, beta={beta_star}, real_weight={rw_star}) val_cer={best_val_cer:.4%}",
        flush=True,
    )

    summary = {
        "val_tuning": {
            "baseline_greedy_val_cer": base_val["cer"],
            "best_params": {"alpha": alpha_star, "beta": beta_star, "real_weight": rw_star, "beam_width": 16},
            "best_val_cer": best_val_cer,
            "grid": grid_records,
        },
        "arms": {},
    }

    configs = [
        ("greedy_raw", False, "greedy", 0.0, 0.0),
        ("greedy_descreen", True, "greedy", 0.0, 0.0),
        ("beam_lm_raw", False, "beam", alpha_star, beta_star),
        ("beam_lm_descreen", True, "beam", alpha_star, beta_star),
    ]

    for arm in ("ppocr_plain", "ppocr_ortho"):
        arm_out = {}
        for cfg_name, descr, mode, a, b in configs:
            cfg_out = {}
            for split in SPLITS:
                seed_res = [
                    decode_and_score(
                        cache[(arm, s, split, descr)], id_to_char, mode=mode, beam_width=16, lm=lm, alpha=a, beta=b
                    )
                    for s in (42, 43, 44)
                ]
                an102_vals = [r["per_doc"]["AN102_VELVO_1926"] for r in seed_res if "AN102_VELVO_1926" in r["per_doc"]]
                marks_summary = {}
                for k in ("matra_all", "matra_upper", "matra_lower", "virama", "nasal_mod", "danda", "digit"):
                    vals = [r["marks"][k]["retention_rate"] for r in seed_res if k in r["marks"] and r["marks"][k]["retention_rate"] is not None]
                    if vals:
                        marks_summary[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals)}
                cfg_out[split] = {
                    "cer_mean": statistics.mean(r["cer"] for r in seed_res),
                    "cer_std": statistics.stdev(r["cer"] for r in seed_res),
                    "norm_cer_mean": statistics.mean(r["norm_cer"] for r in seed_res),
                    "macro_cer_mean": statistics.mean(r["macro_cer"] for r in seed_res),
                    "macro_cer_std": statistics.stdev(r["macro_cer"] for r in seed_res),
                    "exact_mean": statistics.mean(r["exact_rate"] for r in seed_res),
                    "an102_cer_mean": statistics.mean(an102_vals) if an102_vals else None,
                    "marks": marks_summary,
                }
            arm_out[cfg_name] = cfg_out
        summary["arms"][arm] = arm_out

    ens_out = {}
    for cfg_name, descr, mode, a, b in (
        ("greedy_descreen", True, "greedy", 0.0, 0.0),
        ("beam_lm_descreen", True, "beam", alpha_star, beta_star),
    ):
        cfg_out = {}
        for split in SPLITS:
            ens = ensemble_items([cache[("ppocr_ortho", s, split, descr)] for s in (42, 43, 44)])
            r = decode_and_score(ens, id_to_char, mode=mode, beam_width=16, lm=lm, alpha=a, beta=b)
            cfg_out[split] = {
                "cer": r["cer"],
                "norm_cer": r["norm_cer"],
                "macro_cer": r["macro_cer"],
                "exact_rate": r["exact_rate"],
                "an102_cer": r["per_doc"].get("AN102_VELVO_1926"),
                "marks": {k: v["retention_rate"] for k, v in r["marks"].items()},
            }
        ens_out[cfg_name] = cfg_out
    summary["ppocr_ortho_ensemble"] = ens_out

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # End-to-end production CLI verification on ppocr_ortho_seed42 test_unexposed
    cli_out = OUT_DIR / "cli_verify_ortho_seed42_unexposed"
    if not cli_out.exists():
        evaluate_main([
            "--checkpoint", str(PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_real/ppocr_research_v1/ppocr_ortho_seed42/best.pt"),
            "--output-dir", str(cli_out),
            "--data-config", str(DATA_CONFIG),
            "--data-root", str(PROJECT_ROOT),
            "--manifest", str(PROJECT_ROOT / config["paths"]["manifest_test_unexposed"]),
            "--device", "cpu",
            "--batch-size", "16",
            "--workers", "0",
            "--descreen-halftone",
            "--decoder", "beam",
            "--beam-width", "16",
            "--lm-path", str(LM_OUT_PATH),
            "--lm-alpha", str(alpha_star),
            "--lm-beta", str(beta_star),
            "--lm-real-weight", str(rw_star),
        ])

    lines = [
        "# Stage 2 Decoding + Halftone Descreening Ablation",
        "",
        f"Val-tuned LM parameters (`ppocr_ortho_seed42` on `val.csv`): `beam_width=16`, `alpha={alpha_star}`, `beta={beta_star}`, `real_weight={rw_star}` (`val` CER `{base_val['cer']:.2%}` -> `{best_val_cer:.2%}`).",
        "",
        "## 3-Seed Mean ± Std (`seeds 42, 43, 44`)",
        "",
        "| Arm & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("ppocr_plain", "ppocr_ortho"):
        for cfg_name in ("greedy_raw", "greedy_descreen", "beam_lm_raw", "beam_lm_descreen"):
            d = summary["arms"][arm][cfg_name]
            lines.append(
                f"| `{arm}` + `{cfg_name}` | {d['val']['cer_mean']:.2%} ± {d['val']['cer_std']:.2%} | "
                f"{d['test_unexposed']['cer_mean']:.2%} ± {d['test_unexposed']['cer_std']:.2%} | "
                f"{d['test_unexposed']['macro_cer_mean']:.2%} ± {d['test_unexposed']['macro_cer_std']:.2%} | "
                f"{d['test_unexposed']['an102_cer_mean']:.2%} | "
                f"{d['pilot_test_23']['cer_mean']:.2%} ± {d['pilot_test_23']['cer_std']:.2%} |"
            )
    for cfg_name in ("greedy_descreen", "beam_lm_descreen"):
        d = summary["ppocr_ortho_ensemble"][cfg_name]
        lines.append(
            f"| **`ppocr_ortho` (3-seed ensemble)** + `{cfg_name}` | **{d['val']['cer']:.2%}** | "
            f"**{d['test_unexposed']['cer']:.2%}** | **{d['test_unexposed']['macro_cer']:.2%}** | "
            f"**{d['test_unexposed']['an102_cer']:.2%}** | **{d['pilot_test_23']['cer']:.2%}** |"
        )
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "SUMMARY.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
