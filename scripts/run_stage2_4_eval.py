"""Evaluate Stage 2.4 models (Sanskrit transfer + regularized Ortho v2) and multi-source ensembles with locked 5-gram LM."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_stage2_decoding_eval import (
    DATA_CONFIG,
    LM_OUT_PATH,
    SPLITS,
    collect_log_probs,
    decode_and_score,
    ensemble_items,
)
from stage2_htr.config import load_data_config
from stage2_htr.lm import InterpolatedCharLM

OUT_DIR = PROJECT_ROOT / "outputs/stage2_htr/stage2_4_eval"
SEEDS = (42, 43, 44)
ARMS = ("ppocr_sanskrit_ortho", "ppocr_ortho_v2", "ppocr_ortho")

# Locked val-tuned 5-gram LM parameters from Stage 2 decoding ablation.
LOCKED_ALPHA = 0.5
LOCKED_BETA = 0.2
LOCKED_REAL_WEIGHT = 0.75
LOCKED_BEAM_WIDTH = 16


def _locate_ckpt(arm: str, seed: int) -> Path:
    root = (
        PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_real"
        if arm == "ppocr_ortho"
        else PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_v2"
    )
    run_name = f"{arm}_seed{seed}"
    for candidate in sorted(root.rglob("best.pt")):
        if candidate.parent.name == run_name:
            return candidate
    raise FileNotFoundError(f"Could not find {run_name}/best.pt under {root}")


def weighted_ensemble_items(arm_item_groups: list[list[list[dict]]], weights: tuple[float, ...]) -> list[dict]:
    """Blend multiple arms' per-seed log-prob sequences by normalized arm weights."""
    assert len(arm_item_groups) == len(weights)
    arm_averages = [ensemble_items(seed_lists) for seed_lists in arm_item_groups if seed_lists]
    # Re-weight raw averaged log_probs before single joint log_softmax.
    out = []
    for per_arm_items in zip(*arm_averages, strict=True):
        assert len({x["line_id"] for x in per_arm_items}) == 1
        blended = sum(w * x["log_probs"] for w, x in zip(weights, per_arm_items) if w > 0.0)
        ens_lp = F.log_softmax(blended, dim=-1)
        base = per_arm_items[0]
        out.append({
            "line_id": base["line_id"],
            "document": base["document"],
            "reference": base["reference"],
            "log_probs": ens_lp,
            "length": base["length"],
        })
    return out


def _summarize_single_seeds(seed_res: list[dict]) -> dict:
    an102_vals = [r["per_doc"]["AN102_VELVO_1926"] for r in seed_res if "AN102_VELVO_1926" in r["per_doc"]]
    marks_summary = {}
    for k in ("matra_all", "matra_upper", "matra_lower", "virama", "nasal_mod", "danda", "digit"):
        vals = [r["marks"][k]["retention_rate"] for r in seed_res if k in r["marks"] and r["marks"][k]["retention_rate"] is not None]
        if vals:
            marks_summary[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    return {
        "cer_mean": statistics.mean(r["cer"] for r in seed_res),
        "cer_std": statistics.stdev(r["cer"] for r in seed_res) if len(seed_res) > 1 else 0.0,
        "norm_cer_mean": statistics.mean(r["norm_cer"] for r in seed_res),
        "macro_cer_mean": statistics.mean(r["macro_cer"] for r in seed_res),
        "macro_cer_std": statistics.stdev(r["macro_cer"] for r in seed_res) if len(seed_res) > 1 else 0.0,
        "exact_mean": statistics.mean(r["exact_rate"] for r in seed_res),
        "an102_cer_mean": statistics.mean(an102_vals) if an102_vals else None,
        "marks": marks_summary,
    }


def _summarize_ens(r: dict) -> dict:
    return {
        "cer": r["cer"],
        "norm_cer": r["norm_cer"],
        "macro_cer": r["macro_cer"],
        "exact_rate": r["exact_rate"],
        "an102_cer": r["per_doc"].get("AN102_VELVO_1926"),
        "per_doc": r["per_doc"],
        "marks": {k: v["retention_rate"] for k, v in r["marks"].items()},
    }


def main() -> int:
    torch.set_num_threads(max(4, os.cpu_count() or 4))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_data_config(DATA_CONFIG, project_root=PROJECT_ROOT)

    lm = InterpolatedCharLM.load(LM_OUT_PATH)
    lm.set_real_weight(LOCKED_REAL_WEIGHT)
    print(f"Loaded locked train-only 5-gram LM from {LM_OUT_PATH} (real_weight={LOCKED_REAL_WEIGHT})", flush=True)

    val_manifest = Path(config["paths"]["manifest_val"])
    pilot_manifest = Path(config["paths"]["manifest_pilot_test_23"])
    test_manifest = Path(config["paths"]["manifest_test"])
    unexposed_manifest = Path(config["paths"]["manifest_test_unexposed"])
    with unexposed_manifest.open("r", encoding="utf-8-sig") as f:
        unexposed_ids = {row["line_id"] for row in csv.DictReader(f)}
    assert len(unexposed_ids) == 294, f"Expected 294 test_unexposed lines, got {len(unexposed_ids)}"

    cache: dict[tuple[str, int, str], list[dict]] = {}
    id_to_char = None
    t0 = time.monotonic()
    for arm in ARMS:
        for seed in SEEDS:
            ckpt = _locate_ckpt(arm, seed)
            id_to_char, val_items = collect_log_probs(ckpt, val_manifest, descreen=True)
            _, pilot_items = collect_log_probs(ckpt, pilot_manifest, descreen=True)
            _, test_items = collect_log_probs(ckpt, test_manifest, descreen=True)
            unexposed_items = [x for x in test_items if x["line_id"] in unexposed_ids]
            assert len(unexposed_items) == 294
            cache[(arm, seed, "val")] = val_items
            cache[(arm, seed, "pilot_test_23")] = pilot_items
            cache[(arm, seed, "test")] = test_items
            cache[(arm, seed, "test_unexposed")] = unexposed_items
            print(f"Cached {arm}_seed{seed} from {ckpt.name} ({time.monotonic() - t0:.1f}s elapsed)", flush=True)

    decoders = (
        ("greedy_descreen", "greedy", 0.0, 0.0),
        ("beam_lm_descreen", "beam", LOCKED_ALPHA, LOCKED_BETA),
    )

    summary: dict = {
        "lm_params": {
            "alpha": LOCKED_ALPHA,
            "beta": LOCKED_BETA,
            "real_weight": LOCKED_REAL_WEIGHT,
            "beam_width": LOCKED_BEAM_WIDTH,
        },
        "arms": {},
        "ensembles": {},
    }

    for arm in ARMS:
        arm_out = {}
        for dec_name, mode, a, b in decoders:
            split_out = {}
            for split in SPLITS:
                seed_res = [
                    decode_and_score(
                        cache[(arm, s, split)], id_to_char,
                        mode=mode, beam_width=LOCKED_BEAM_WIDTH, lm=lm, alpha=a, beta=b,
                    )
                    for s in SEEDS
                ]
                split_out[split] = _summarize_single_seeds(seed_res)
            arm_out[dec_name] = split_out
        summary["arms"][arm] = arm_out

    named_ensembles = {
        "ppocr_sanskrit_ortho_3seed": [("ppocr_sanskrit_ortho", s) for s in SEEDS],
        "ppocr_ortho_v2_3seed": [("ppocr_ortho_v2", s) for s in SEEDS],
        "ppocr_ortho_v1_3seed": [("ppocr_ortho", s) for s in SEEDS],
        "stage2_4_6seed": [(arm, s) for arm in ("ppocr_sanskrit_ortho", "ppocr_ortho_v2") for s in SEEDS],
        "multi_source_9seed": [(arm, s) for arm in ARMS for s in SEEDS],
    }

    for ens_name, members in named_ensembles.items():
        ens_out = {}
        for dec_name, mode, a, b in decoders:
            split_out = {}
            for split in SPLITS:
                ens = ensemble_items([cache[(arm, s, split)] for arm, s in members])
                res = decode_and_score(
                    ens, id_to_char, mode=mode, beam_width=LOCKED_BEAM_WIDTH, lm=lm, alpha=a, beta=b,
                )
                split_out[split] = _summarize_ens(res)
            ens_out[dec_name] = split_out
        summary["ensembles"][ens_name] = ens_out

    # Strictly select weighted multi-source arm blend on val.csv only (step 0.25 over ARMS).
    weight_candidates = []
    for i in range(5):
        for j in range(5 - i):
            k = 4 - i - j
            weight_candidates.append((i * 0.25, j * 0.25, k * 0.25))

    val_groups = [[cache[(arm, s, "val")] for s in SEEDS] for arm in ARMS]
    best_weights = None
    best_val_cer = float("inf")
    weight_grid = []
    for weights in weight_candidates:
        blended_val = weighted_ensemble_items(val_groups, weights)
        val_res = decode_and_score(
            blended_val, id_to_char,
            mode="beam", beam_width=LOCKED_BEAM_WIDTH, lm=lm, alpha=LOCKED_ALPHA, beta=LOCKED_BETA,
        )
        rec = {
            "weights": dict(zip(ARMS, weights)),
            "val_cer": val_res["cer"],
            "val_macro_cer": val_res["macro_cer"],
        }
        weight_grid.append(rec)
        if val_res["cer"] < best_val_cer:
            best_val_cer = val_res["cer"]
            best_weights = weights

    weighted_out = {}
    for dec_name, mode, a, b in decoders:
        split_out = {}
        for split in SPLITS:
            groups = [[cache[(arm, s, split)] for s in SEEDS] for arm in ARMS]
            blended = weighted_ensemble_items(groups, best_weights)
            res = decode_and_score(
                blended, id_to_char, mode=mode, beam_width=LOCKED_BEAM_WIDTH, lm=lm, alpha=a, beta=b,
            )
            split_out[split] = _summarize_ens(res)
        weighted_out[dec_name] = split_out

    summary["val_selected_blend"] = {
        "weights": dict(zip(ARMS, best_weights)),
        "grid": weight_grid,
        "results": weighted_out,
    }

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# MANTRA Stage 2.4 Evaluation & Multi-Source Ensemble Summary",
        "",
        f"Locked 5-gram LM (`devanagari_char5_train_only.pkl`): `beam_width={LOCKED_BEAM_WIDTH}`, "
        f"`alpha={LOCKED_ALPHA}`, `beta={LOCKED_BETA}`, `real_weight={LOCKED_REAL_WEIGHT}`, selective `descreen_halftone=True`.",
        "",
        "## Single-Seed Arms (3-Seed Mean ± Std)",
        "",
        "| Arm & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for dec_name in ("greedy_descreen", "beam_lm_descreen"):
            d = summary["arms"][arm][dec_name]
            lines.append(
                f"| `{arm}` + `{dec_name}` | {d['val']['cer_mean']:.2%} ± {d['val']['cer_std']:.2%} | "
                f"{d['test_unexposed']['cer_mean']:.2%} ± {d['test_unexposed']['cer_std']:.2%} | "
                f"{d['test_unexposed']['macro_cer_mean']:.2%} ± {d['test_unexposed']['macro_cer_std']:.2%} | "
                f"{d['test_unexposed']['an102_cer_mean']:.2%} | "
                f"{d['pilot_test_23']['cer_mean']:.2%} ± {d['pilot_test_23']['cer_std']:.2%} |"
            )

    lines.extend([
        "",
        "## Ensembles (`val`, `test_unexposed`, `pilot_test_23`)",
        "",
        "| Ensemble & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ens_name in named_ensembles:
        for dec_name in ("greedy_descreen", "beam_lm_descreen"):
            d = summary["ensembles"][ens_name][dec_name]
            lines.append(
                f"| `{ens_name}` + `{dec_name}` | {d['val']['cer']:.2%} | "
                f"{d['test_unexposed']['cer']:.2%} | {d['test_unexposed']['macro_cer']:.2%} | "
                f"{d['test_unexposed']['an102_cer']:.2%} | {d['pilot_test_23']['cer']:.2%} |"
            )
    w_str = ", ".join(f"{a}={w:.2f}" for a, w in summary["val_selected_blend"]["weights"].items() if w > 0)
    for dec_name in ("greedy_descreen", "beam_lm_descreen"):
        d = weighted_out[dec_name]
        lines.append(
            f"| **`val`-selected blend ({w_str})** + `{dec_name}` | **{d['val']['cer']:.2%}** | "
            f"**{d['test_unexposed']['cer']:.2%}** | **{d['test_unexposed']['macro_cer']:.2%}** | "
            f"**{d['test_unexposed']['an102_cer']:.2%}** | **{d['pilot_test_23']['cer']:.2%}** |"
        )

    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "SUMMARY.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
