"""Run Stage 3.1 PoC strictly on val.csv: akshara uncertainty triage + CTC visual verifier."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import html
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage2_htr.config import dataset_options, load_data_config, make_dataloader
from stage2_htr.ctc import beam_search_decode
from stage2_htr.dataset import HTRLineDataset
from stage2_htr.lm import InterpolatedCharLM
from stage2_htr.metrics import edit_distance
from stage2_htr.model import build_model
from stage2_htr.train import bucket_batches, resized_width_hint
from stage3_verify.akshara import extract_disputed_spans
from stage3_verify.ctc_scorer import beam_search_nbest, score_span_candidate
from stage3_verify.triage import compute_line_uncertainty, error_capture_curve
from stage3_verify.verifier import FEATURE_NAMES, grouped_cross_fit_evaluate


DATA_CONFIG = PROJECT_ROOT / "configs/stage2_data_research_v1_ppocr.yaml"
LM_PATH = PROJECT_ROOT / "outputs/stage2_htr/lm/devanagari_char5_train_only.pkl"
OUT_DIR = PROJECT_ROOT / "outputs/stage3_verify"
CACHE_PATH = OUT_DIR / "val_cache/val_logits.pt"

CONFUSABLE_MAP = {
    "व": "ब",
    "ब": "व",
    "स": "ष",
    "ष": "स",
    "श": "स",
    "न": "त",
    "त": "न",
    "य": "प",
    "प": "य",
    "ा": "",
    "ि": "ी",
    "ी": "ि",
    "ु": "",
    "्": "",
    "ं": "",
}


@torch.inference_mode()
def load_or_compute_val_cache(arm: str = "ppocr_sanskrit_ortho") -> dict:
    cache_path = OUT_DIR / ("val_cache/val_logits.pt" if arm == "ppocr_ortho" else f"val_cache/val_logits_{arm}.pt")
    if cache_path.is_file():
        print(f"Loading cached val logits from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    config = load_data_config(DATA_CONFIG, project_root=PROJECT_ROOT)
    val_manifest = Path(config["paths"]["manifest_val"])
    opts = dict(dataset_options(config))
    opts.update({
        "augment": False,
        "width_stride": None,
        "trust_manifest_dimensions": False,
        "descreen_halftone": True,
    })
    ds = HTRLineDataset(
        val_manifest,
        config["paths"]["charset_json"],
        project_root=PROJECT_ROOT,
        encode_labels=False,
        **opts,
    )
    widths = [resized_width_hint(r, ds.image_height, ds.pad_horizontal) for r in ds.rows]
    batches = bucket_batches(widths, 16, 16 * 32)
    loader = make_dataloader(ds, config, batch_size=1, batch_sampler=batches, pin_memory=False, num_workers=0)

    if arm == "ppocr_sanskrit_ortho":
        seed_ckpts = {
            s: PROJECT_ROOT / f"outputs/stage2_htr/pulled_ppocr_v2/ppocr_transfer_v2/{arm}_seed{s}/best.pt"
            for s in (42, 43, 44)
        }
    else:
        seed_ckpts = {
            s: PROJECT_ROOT / f"outputs/stage2_htr/pulled_ppocr_real/ppocr_research_v1/{arm}_seed{s}/best.pt"
            for s in (42, 43, 44)
        }

    lines_meta = []
    logits_by_seed: dict[int, list[torch.Tensor]] = {}
    id_to_char = None
    char_to_id = None

    for seed, ckpt_path in seed_ckpts.items():
        t0 = time.monotonic()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        id_to_char = {int(k): v for k, v in ckpt["id_to_char"].items()}
        char_to_id = {v: k for k, v in id_to_char.items()}
        model = build_model(ckpt["model_options"])
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        collected = []
        for batch in loader:
            lp, lengths = model(batch["images"], batch["processed_widths"])
            for i in range(lp.shape[1]):
                L = int(lengths[i].item())
                collected.append({
                    "line_id": batch["line_ids"][i],
                    "document": (batch["documents"][i] or "").strip(),
                    "image_path": batch["image_paths"][i],
                    "reference": batch["texts"][i],
                    "length": L,
                    "log_probs": lp[:L, i].to(dtype=torch.float16).contiguous(),
                })
        collected.sort(key=lambda x: x["line_id"])
        if not lines_meta:
            lines_meta = [
                {k: item[k] for k in ("line_id", "document", "image_path", "reference", "length")}
                for item in collected
            ]
        logits_by_seed[seed] = [item["log_probs"] for item in collected]
        print(f"Cached val forward logits for seed={seed} in {time.monotonic() - t0:.1f}s", flush=True)

    payload = {
        "id_to_char": id_to_char,
        "char_to_id": char_to_id,
        "lines_meta": lines_meta,
        "logits_by_seed": logits_by_seed,
    }
    torch.save(payload, cache_path)
    print(f"Saved val cache to {cache_path}", flush=True)
    return payload


def _build_synthetic_distractors(
    raw_line: str,
    ref_line: str,
    document: str,
    line_id: str,
    lp_ens: torch.Tensor,
    length: int,
    char_to_id: dict[str, int],
    lm,
    norm_beam_margin: float,
    max_per_line: int = 1,
) -> list[dict]:
    """Generate plausible LLM-style Devanagari hallucination/modernization distractors on correct positions."""
    if raw_line == ref_line or len(raw_line) < 6:
        return []
    raw_ed = edit_distance(raw_line, ref_line)
    # Find characters matching reference at identical aligned indices (simple high-precision window)
    out = []
    for idx in range(1, min(len(raw_line), len(ref_line)) - 1):
        ch = raw_line[idx]
        if ch in CONFUSABLE_MAP and raw_line[idx - 1 : idx + 2] == ref_line[idx - 1 : idx + 2]:
            rep = CONFUSABLE_MAP[ch]
            cand_line = raw_line[:idx] + rep + raw_line[idx + 1 :]
            cand_ed = edit_distance(cand_line, ref_line)
            if cand_ed <= raw_ed:
                continue
            scored = score_span_candidate(
                lp_ens, length, raw_line, idx, idx + 1, rep, char_to_id, lm=lm, alpha=0.5, beta=0.2
            )
            if not scored["representable"]:
                continue
            out.append({
                "line_id": line_id,
                "document": document,
                "raw_span": ch,
                "cand_span": rep,
                "char_start": idx,
                "char_end": idx + 1,
                "raw_line": raw_line,
                "cand_line": cand_line,
                "reference": ref_line,
                "raw_edits": raw_ed,
                "cand_edits": cand_ed,
                "delta_edits": cand_ed - raw_ed,
                "seed_support_frac": 0.0,
                "beam_support_frac": 0.0,
                "norm_beam_margin": norm_beam_margin,
                **scored,
            })
            if len(out) >= max_per_line:
                break
    return out


def _render_svg_error_capture(curves: dict[str, list[dict]], total_edits: int) -> str:
    w, h = 680, 320
    pl, pr, pt, pb = 62, 24, 24, 48
    pw, ph = w - pl - pr, h - pt - pb

    def x_px(b):
        return pl + (b / 0.5) * pw

    def y_px(rate):
        return pt + (1.0 - rate) * ph

    palette = {
        "seed_disagreement": ("#0f766e", "3-Seed Disagreement", "3"),
        "beam_disagreement": ("#1d4ed8", "Top-5 Beam Disagreement", "2.5"),
        "nonblank_entropy": ("#d97706", "Non-Blank Frame Entropy", "2"),
        "neg_norm_beam_margin": ("#7c3aed", "Norm Beam Margin", "2"),
        "line_length": ("#64748b", "Line Length Baseline", "1.8"),
    }

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:680px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">',
    ]
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        y = y_px(frac)
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w-pr}" y2="{y:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{int(frac*100)}%</text>')
    for b in (0.1, 0.2, 0.3, 0.4, 0.5):
        x = x_px(b)
        parts.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{h-pb}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{x:.1f}" y="{h-pb+18}" text-anchor="middle" font-size="11" fill="#475569">{int(b*100)}%</text>')

    # Random diagonal baseline (budget% review -> budget% errors)
    parts.append(
        f'<line x1="{x_px(0):.1f}" y1="{y_px(0):.1f}" x2="{x_px(0.5):.1f}" y2="{y_px(0.5):.1f}" '
        f'stroke="#cbd5e1" stroke-dasharray="5,4" stroke-width="1.5"/>'
    )
    for key, (color, label, sw) in palette.items():
        pts = curves[key]
        coord_str = " ".join([f"{x_px(0):.1f},{y_px(0):.1f}"] + [f"{x_px(p['budget']):.1f},{y_px(p['error_capture_rate']):.1f}" for p in pts])
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" points="{coord_str}"/>')
        for p in pts:
            parts.append(f'<circle cx="{x_px(p["budget"]):.1f}" cy="{y_px(p["error_capture_rate"]):.1f}" r="3.5" fill="{color}"/>')

    parts.append(f'<text x="{pl + pw/2:.1f}" y="{h-10}" text-anchor="middle" font-size="12" fill="#334155">Fraction of Validation Lines Reviewed (%)</text>')
    parts.append(f'<text x="16" y="{pt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {pt + ph/2:.1f})" font-size="12" fill="#334155">Errors Captured (% of {total_edits:,} Edits)</text>')

    # Legend box
    lx, ly = pl + 14, pt + 10
    parts.append(f'<rect x="{lx}" y="{ly}" width="215" height="{len(palette)*18 + 24}" rx="6" fill="rgba(255,255,255,0.92)" stroke="#e2e8f0"/>')
    for idx, (key, (color, label, _)) in enumerate(palette.items()):
        yy = ly + 18 + idx * 18
        parts.append(f'<line x1="{lx+10}" y1="{yy-4}" x2="{lx+28}" y2="{yy-4}" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx+34}" y="{yy}" font-size="11" fill="#1e293b">{html.escape(label)}</text>')
    ry = ly + 18 + len(palette) * 18
    parts.append(f'<line x1="{lx+10}" y1="{ry-4}" x2="{lx+28}" y2="{ry-4}" stroke="#cbd5e1" stroke-dasharray="4,3" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx+34}" y="{ry}" font-size="11" fill="#64748b">Random Baseline</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _img_data_uri(rel_path: str) -> str:
    p = PROJECT_ROOT / rel_path
    if not p.is_file():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("ppocr_sanskrit_ortho", "ppocr_ortho"), default="ppocr_sanskrit_ortho")
    args = parser.parse_args(argv)
    arm = args.arm

    torch.set_num_threads(max(4, os.cpu_count() or 4))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_or_compute_val_cache(arm)
    id_to_char = cache["id_to_char"]
    char_to_id = cache["char_to_id"]
    lines_meta = cache["lines_meta"]
    logits_by_seed = cache["logits_by_seed"]

    lm = InterpolatedCharLM.load(LM_PATH)
    lm.set_real_weight(0.75)

    n_lines = len(lines_meta)
    print(f"Running Stage 3.1 analysis on {n_lines} locked val.csv lines across {len({m['document'] for m in lines_meta})} manuscripts...", flush=True)

    # Decode per-seed top-1 + ensemble top-5
    seed_top1: dict[int, list[str]] = {42: [], 43: [], 44: []}
    ens_nbest_all = []
    ens_lp_list = []

    for idx, meta in enumerate(lines_meta):
        L = int(meta["length"])
        lp_seeds = [logits_by_seed[s][idx].float() for s in (42, 43, 44)]
        avg_lp = (lp_seeds[0] + lp_seeds[1] + lp_seeds[2]) / 3.0
        ens_lp = F.log_softmax(avg_lp, dim=-1)
        ens_lp_list.append(ens_lp)

        for s, lp_s in zip((42, 43, 44), lp_seeds):
            pred = beam_search_decode(
                lp_s[:, None, :],
                torch.tensor([L], dtype=torch.long),
                id_to_char,
                beam_width=16,
                lm=lm,
                alpha=0.5,
                beta=0.2,
            )[0]
            seed_top1[s].append(pred)

        nbest = beam_search_nbest(
            ens_lp[:, None, :],
            torch.tensor([L], dtype=torch.long),
            id_to_char,
            n_best=5,
            beam_width=16,
            lm=lm,
            alpha=0.5,
            beta=0.2,
        )[0]
        ens_nbest_all.append(nbest)

    # Compute uncertainty triage, oracles, and candidate span examples
    total_ref_chars = sum(len(m["reference"]) for m in lines_meta)
    edits_top1_seed42 = 0
    edits_top1_ens = 0
    edits_whole_top5_oracle = 0
    edits_span_stitched_oracle = 0
    total_disputed_spans = 0

    triage_records = []
    natural_examples = []
    stress_examples = []
    jsonl_records = []

    for idx, meta in enumerate(lines_meta):
        ref = meta["reference"]
        L = int(meta["length"])
        ens_lp = ens_lp_list[idx]
        nbest = ens_nbest_all[idx]
        top1 = nbest[0].text
        s_preds = [seed_top1[42][idx], seed_top1[43][idx], seed_top1[44][idx]]

        ed_s42 = edit_distance(seed_top1[42][idx], ref)
        ed_ens = edit_distance(top1, ref)
        ed_oracle5 = min(edit_distance(b.text, ref) for b in nbest)
        edits_top1_seed42 += ed_s42
        edits_top1_ens += ed_ens
        edits_whole_top5_oracle += ed_oracle5

        unc = compute_line_uncertainty(
            nbest, seed_predictions=s_preds, log_probs_1d=ens_lp, length=L
        )
        triage_records.append({
            "line_id": meta["line_id"],
            "document": meta["document"],
            "edits": ed_ens,
            "ref_chars": len(ref),
            **unc,
        })

        alts = list(dict.fromkeys([b.text for b in nbest[1:]] + s_preds))
        spans = extract_disputed_spans(top1, alts)
        total_disputed_spans += len(spans)

        # Compute stitched akshara-span oracle and score each candidate edit via CTC forward pass
        beam_texts = [b.text for b in nbest]
        chosen_edits = []
        span_payloads = []
        for sp in spans:
            best_cand = sp.raw_text
            best_ed = ed_ens
            cand_details = []
            for cand in sp.candidates:
                if cand == sp.raw_text:
                    continue
                scored = score_span_candidate(
                    ens_lp, L, top1, sp.char_start, sp.char_end, cand, char_to_id,
                    lm=lm, alpha=0.5, beta=0.2,
                )
                if not scored["representable"]:
                    continue
                cand_ed = edit_distance(scored["cand_line"], ref)
                if cand_ed < best_ed:
                    best_ed = cand_ed
                    best_cand = cand
                seed_hits = sum(
                    1 for s_txt in s_preds
                    if s_txt != top1 and sp.raw_text != cand and cand in s_txt
                )
                # Precise span support from extract_disputed_spans support counter scaled over total alts
                beam_hits = sum(1 for b in nbest if b.text != top1 and sp.candidate_support.get(cand, 0) > 0)
                ex = {
                    "line_id": meta["line_id"],
                    "document": meta["document"],
                    "image_path": meta["image_path"],
                    "span_id": sp.span_id,
                    "raw_span": sp.raw_text,
                    "cand_span": cand,
                    "char_start": sp.char_start,
                    "char_end": sp.char_end,
                    "raw_line": top1,
                    "reference": ref,
                    "raw_edits": ed_ens,
                    "cand_edits": cand_ed,
                    "delta_edits": cand_ed - ed_ens,
                    "seed_support_frac": sp.candidate_support.get(cand, 0) / max(1, len(alts)),
                    "beam_support_frac": min(1.0, sp.candidate_support.get(cand, 0) / max(1, len(nbest))),
                    "norm_beam_margin": unc["norm_beam_margin"],
                    **scored,
                }
                natural_examples.append(ex)
                cand_details.append({
                    "cand_span": cand,
                    "delta_ctc_lp": round(float(scored["delta_ctc_lp"]), 3),
                    "delta_lm_lp": round(float(scored["delta_lm_lp"]), 3),
                    "edit_structure": scored["edit_structure"],
                    "delta_edits": int(cand_ed - ed_ens),
                })

            if best_cand != sp.raw_text:
                chosen_edits.append((sp.char_start, sp.char_end, best_cand))
            span_dict = asdict(sp)
            span_dict["scored_alternatives"] = cand_details
            span_payloads.append(span_dict)

        # Apply chosen non-overlapping span edits right-to-left for exact oracle ceiling
        stitched = top1
        for cs, ce, rep in sorted(chosen_edits, reverse=True):
            stitched = stitched[:cs] + rep + stitched[ce:]
        edits_span_stitched_oracle += edit_distance(stitched, ref)

        stress_examples.extend(
            _build_synthetic_distractors(
                top1, ref, meta["document"], meta["line_id"], ens_lp, L, char_to_id, lm, float(unc["norm_beam_margin"])
            )
        )

        jsonl_records.append({
            "line_id": meta["line_id"],
            "document": meta["document"],
            "image_path": meta["image_path"],
            "reference": ref,
            "top1_ens": top1,
            "seed_predictions": s_preds,
            "nbest": [asdict(b) for b in nbest],
            "uncertainty": unc,
            "disputed_spans": span_payloads,
            "edits_top1_ens": ed_ens,
            "edits_oracle5": ed_oracle5,
            "edits_stitched_oracle": edit_distance(stitched, ref),
        })

    # Triage error capture curves
    curves = {
        "seed_disagreement": error_capture_curve(triage_records, "seed_disagreement"),
        "beam_disagreement": error_capture_curve(triage_records, "beam_disagreement"),
        "nonblank_entropy": error_capture_curve(triage_records, "nonblank_entropy"),
        "neg_norm_beam_margin": error_capture_curve(triage_records, "neg_norm_beam_margin"),
        "line_length": error_capture_curve(triage_records, "line_length"),
    }

    # Grouped 5-fold cross-fit verifier across 15 val documents
    ver_eval = grouped_cross_fit_evaluate(natural_examples, stress_distractors=stress_examples, n_folds=5, c_reg=1.0)
    oof_probs = ver_eval["oof_probs"]
    oof_stress = ver_eval["oof_stress_probs"]

    # Gather showcase examples (accept beneficial, retain harmful distractor, refer ambiguous)
    accept_cases = sorted(
        [(p, ex) for p, ex in zip(oof_probs, natural_examples) if ex["delta_edits"] < 0],
        key=lambda x: (-x[0], x[1]["delta_edits"]),
    )[:2]
    retain_cases = sorted(
        [(p, ex) for p, ex in zip(oof_stress, stress_examples) if p <= 0.30],
        key=lambda x: (x[0], -x[1]["delta_edits"]),
    )[:2]
    refer_cases = sorted(
        [(abs(p - 0.5), p, ex) for p, ex in zip(oof_probs, natural_examples) if 0.25 < p < 0.70],
        key=lambda x: x[0],
    )[:2]

    with (OUT_DIR / "val_nbest_and_spans.jsonl").open("w", encoding="utf-8") as stream:
        for rec in jsonl_records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

    results = {
        "arm": arm,
        "val_lines": n_lines,
        "val_documents": len({m["document"] for m in lines_meta}),
        "total_ref_chars": total_ref_chars,
        "oracles": {
            "seed42_top1_edits": edits_top1_seed42,
            "seed42_top1_cer": edits_top1_seed42 / total_ref_chars,
            "ensemble_top1_edits": edits_top1_ens,
            "ensemble_top1_cer": edits_top1_ens / total_ref_chars,
            "ensemble_top5_whole_line_oracle_edits": edits_whole_top5_oracle,
            "ensemble_top5_whole_line_oracle_cer": edits_whole_top5_oracle / total_ref_chars,
            "disputed_akshara_span_oracle_edits": edits_span_stitched_oracle,
            "disputed_akshara_span_oracle_cer": edits_span_stitched_oracle / total_ref_chars,
            "total_disputed_spans": total_disputed_spans,
            "lines_with_disputed_spans": sum(1 for r in jsonl_records if r["disputed_spans"]),
        },
        "triage_curves": curves,
        "verifier": {k: v for k, v in ver_eval.items() if k not in ("oof_probs", "oof_stress_probs")},
    }
    (OUT_DIR / "stage3_1_poc_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    o = results["oracles"]
    op_def = ver_eval["default_operating_point"]
    op_best = ver_eval["best_net_operating_point"]
    def_prec = f"{op_def['accepted_precision']:.1%}" if op_def["accepted_precision"] is not None else "n/a"
    best_prec = f"{op_best['accepted_precision']:.1%}" if op_best["accepted_precision"] is not None else "n/a"
    curve20 = {k: next(p for p in curves[k] if abs(p["budget"] - 0.2) < 1e-6)["error_capture_rate"] for k in curves}
    curve30 = {k: next(p for p in curves[k] if abs(p["budget"] - 0.3) < 1e-6)["error_capture_rate"] for k in curves}

    md = [
        "# MANTRA Stage 3.1 PoC Results (Strictly on `val.csv`)",
        "",
        f"Evaluated on `{n_lines}` validation lines (`{total_ref_chars:,}` chars) across `{results['val_documents']}` manuscripts using frozen `{arm}` (3 seeds `42/43/44` + train-only 5-gram LM, `beam_width=16`, `n_best=5`). **`test_unexposed` remains completely untouched.**",
        "",
        "## 1. Candidate Oracle Ceiling (`val.csv`)",
        "",
        "| Decoding Stage | Total Edits | Val CER | Edits Saved vs. Top-1 |",
        "| --- | ---: | ---: | ---: |",
        f"| Single-Seed Top-1 (`{arm}_seed42`) | {o['seed42_top1_edits']:,} | {o['seed42_top1_cer']:.2%} | — |",
        f"| 3-Seed Ensemble Top-1 (`{arm}_ens`) | {o['ensemble_top1_edits']:,} | {o['ensemble_top1_cer']:.2%} | {o['seed42_top1_edits'] - o['ensemble_top1_edits']:+,} |",
        f"| Top-5 Whole-Line Oracle | {o['ensemble_top5_whole_line_oracle_edits']:,} | {o['ensemble_top5_whole_line_oracle_cer']:.2%} | {o['ensemble_top1_edits'] - o['ensemble_top5_whole_line_oracle_edits']:+,} (vs. ens) |",
        f"| **Disputed *Akṣara*-Span Stitched Oracle** (`{o['total_disputed_spans']}` spans across `{o['lines_with_disputed_spans']}` lines) | **{o['disputed_akshara_span_oracle_edits']:,}** | **{o['disputed_akshara_span_oracle_cer']:.2%}** | **{o['ensemble_top1_edits'] - o['disputed_akshara_span_oracle_edits']:+,}** (vs. ens) |",
        "",
        "## 2. Uncertainty Triage (Error Capture Rate at 20% and 30% Review Budgets)",
        "",
        "| Signal | 20% Budget Capture | 30% Budget Capture |",
        "| --- | ---: | ---: |",
        f"| **3-Seed Disagreement** | **{curve20['seed_disagreement']:.1%}** | **{curve30['seed_disagreement']:.1%}** |",
        f"| Top-5 Beam Disagreement | {curve20['beam_disagreement']:.1%} | {curve30['beam_disagreement']:.1%} |",
        f"| Non-Blank Frame Entropy | {curve20['nonblank_entropy']:.1%} | {curve30['nonblank_entropy']:.1%} |",
        f"| Normalized Beam Margin | {curve20['neg_norm_beam_margin']:.1%} | {curve30['neg_norm_beam_margin']:.1%} |",
        f"| Line Length Baseline | {curve20['line_length']:.1%} | {curve30['line_length']:.1%} |",
        "",
        "## 3. Document-Grouped 5-Fold Cross-Fit CTC Visual Verifier",
        "",
        f"- **Natural disputed-span examples (`val.csv`):** `{ver_eval['n_examples']}` candidates (`{ver_eval['n_beneficial']}` strictly beneficial, `{ver_eval['n_harmful_or_neutral']}` harmful/neutral across `{ver_eval['n_documents']}` grouped manuscripts).",
        f"- **Out-of-Fold Separation:** AUROC = **`{ver_eval['auroc']:.3f}`** | Average Precision = **`{ver_eval['average_precision']:.3f}`**.",
        f"- **Default Operating Point (`tau_accept={op_def['tau_accept']:.2f}, tau_retain={op_def['tau_retain']:.2f}`):** Accepted `{op_def['accepted']}` edits (`precision={def_prec}`, `harmful_edit_rate={op_def['harmful_edit_rate']:.1%}`), referred `{op_def['referred']}` (`{op_def['referral_rate']:.1%}`), net `{op_def['net_edits_saved']:+d}` edits saved.",
        f"- **Best Net Operating Point (`tau_accept={op_best['tau_accept']:.2f}, tau_retain={op_best['tau_retain']:.2f}`):** Accepted `{op_best['accepted']}` (`precision={best_prec}`, `harmful_edit_rate={op_best['harmful_edit_rate']:.1%}`), referred `{op_best['referred']}` (`{op_best['referral_rate']:.1%}`), net `{op_best['net_edits_saved']:+d}` edits saved.",
    ]
    if "stress_total" in op_def:
        md.append(
            f"- **Synthetic Confusable Hallucination Stress Test (`n={op_def['stress_total']}` harmful edits on correct spans):** Visual verifier blocked **`{op_def['stress_harmful_block_rate']:.1%}`** (`{op_def['stress_rejected_retained']}` strictly `RETAIN`ed / `{op_def['stress_referred']}` `REFER`red; `{op_def['stress_accepted_harmful']}` accepted)."
        )
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Standalone midterm HTML showcase
    svg_chart = _render_svg_error_capture(curves, edits_top1_ens)
    img_by_id = {m["line_id"]: m["image_path"] for m in lines_meta}
    case_cards = []
    for decision, badge_bg, items_list in (
        ("ACCEPT (Beneficial Fix Confirmed by Ink)", "#16a34a", accept_cases),
        ("RETAIN (Harmful Hallucination Rejected by Ink)", "#dc2626", retain_cases),
        ("REFER (Borderline Span Sent to Scholar)", "#d97706", [(p, ex) for _, p, ex in refer_cases]),
    ):
        for p, ex in items_list:
            uri = _img_data_uri(ex.get("image_path") or img_by_id.get(ex["line_id"], ""))
            img_tag = f'<img src="{uri}" style="max-width:100%;max-height:76px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;padding:2px;"/>' if uri else ""
            case_cards.append(f"""
            <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;margin-bottom:12px;background:#fff;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span style="font-weight:600;color:#0f172a;font-size:13px;">{html.escape(ex['line_id'])} · [{html.escape(ex['edit_structure'])}]</span>
                <span style="background:{badge_bg};color:#fff;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:600;">{decision} · P={p:.2f}</span>
              </div>
              {img_tag}
              <div style="font-family:'Nirmala UI','Noto Sans Devanagari',sans-serif;font-size:14px;line-height:1.6;margin-top:8px;">
                <div><strong>GT:</strong> {html.escape(ex['reference'])}</div>
                <div><strong>Raw HTR:</strong> {html.escape(ex['raw_line'])} <span style="color:#64748b;font-size:12px;">(span: <code>{html.escape(ex['raw_span'] or '∅')}</code>, edits={ex['raw_edits']})</span></div>
                <div><strong>Proposed:</strong> {html.escape(ex['cand_line'])} <span style="color:#64748b;font-size:12px;">(→ <code>{html.escape(ex['cand_span'] or '∅')}</code>, edits={ex['cand_edits']}, Δedits={ex['delta_edits']:+d})</span></div>
                <div style="color:#334155;font-size:12px;margin-top:4px;"><strong>CTC Ink Score Δlog P_CTC:</strong> <code>{ex['delta_ctc_lp']:+.3f}</code> &nbsp;|&nbsp; <strong>LM Score Δlog P_LM:</strong> <code>{ex['delta_lm_lp']:+.3f}</code></div>
              </div>
            </div>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MANTRA Stage 3.1 PoC — Evidence-Guided Span Verification (Val)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin:16px 0 24px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; }}
  .kpi {{ font-size:26px; font-weight:700; color:#0f766e; }}
  .lbl {{ font-size:12px; color:#64748b; margin-top:2px; }}
  h1, h2 {{ margin: 0 0 10px; }}
  h2 {{ margin-top: 26px; font-size: 18px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>MANTRA Stage 3.1 PoC — Uncertainty Triage &amp; CTC Visual Span Verifier</h1>
  <p style="color:#475569;margin-top:4px;">Strictly evaluated on locked <code>val.csv</code> (<strong>{n_lines}</strong> lines across <strong>{results['val_documents']}</strong> manuscripts) using frozen <code>{html.escape(arm)}</code> + train-only 5-gram LM. Held-out <code>test_unexposed</code> remains untouched.</p>

  <div class="grid">
    <div class="card"><div class="kpi">{o['ensemble_top1_cer']:.2%} → {o['disputed_akshara_span_oracle_cer']:.2%}</div><div class="lbl">Top-1 Ens → Stitched Akṣara-Span Oracle CER ({o['ensemble_top1_edits'] - o['disputed_akshara_span_oracle_edits']} edits recoverable)</div></div>
    <div class="card"><div class="kpi">{curve30['seed_disagreement']:.1%}</div><div class="lbl">Errors Captured at 30% Line Review (3-Seed Disagreement)</div></div>
    <div class="card"><div class="kpi">{ver_eval['auroc']:.3f}</div><div class="lbl">Document-Grouped 5-Fold Out-of-Fold AUROC ({ver_eval['n_examples']} natural span edits)</div></div>
    <div class="card"><div class="kpi">{op_def.get('stress_harmful_block_rate', 0.0):.1%}</div><div class="lbl">Harmful Confusable Hallucinations Blocked (Synthetic LLM Stress Test)</div></div>
  </div>

  <h2>1. Uncertainty Triage Curve (Error Capture vs. Review Workload)</h2>
  {svg_chart}

  <h2>2. Real Manuscript Line Cases (ACCEPT / RETAIN / REFER with Exact Δlog P_CTC)</h2>
  {''.join(case_cards)}
</div>
</body>
</html>
"""
    (OUT_DIR / "midterm_stage3_poc.html").write_text(html_doc, encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
