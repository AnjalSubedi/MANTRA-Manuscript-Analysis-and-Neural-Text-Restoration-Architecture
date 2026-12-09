"""Render an interactive offline HTML dashboard and Markdown summary for Stage 2 HTR runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
import math
from pathlib import Path
import statistics
from typing import Any

PALETTE = {
    "ppocr_ortho": "#22c55e",          # emerald (MANTRA main model)
    "ppocr_ortho_v2": "#10b981",       # teal-emerald (Stage 2.4 regularized)
    "ppocr_sanskrit_ortho": "#06b6d4", # cyan (Stage 2.4 MIDF Sanskrit transfer)
    "ppocr_plain": "#38bdf8",          # sky blue
    "ppocr_generic_aux": "#f59e0b",    # amber
    "crnn_finetune": "#f43f5e",        # rose
    "ppocr_synth": "#a78bfa",          # violet
}
FALLBACK_COLORS = ("#38bdf8", "#22c55e", "#f59e0b", "#f43f5e", "#a78bfa", "#14b8a6")
MARK_ORDER = ("matra_all", "matra_upper", "matra_lower", "matra_side", "virama", "nasal_mod", "danda", "digit")
MARK_LABELS = {
    "matra_all": "Mātrā (All)",
    "matra_upper": "Mātrā Upper",
    "matra_lower": "Mātrā Lower",
    "matra_side": "Mātrā Side",
    "virama": "Virāma",
    "nasal_mod": "Nasal Mod",
    "danda": "Daṇḍa",
    "digit": "Digits",
}
SLICE_ORDER = ("test_unexposed", "val", "test", "pilot_test_23", "synth_test")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    except (OSError, ValueError):
        return rows
    return rows


def _parse_arm_and_seed(run_name: str) -> tuple[str, int | None]:
    if "_seed" in run_name:
        arm, seed_str = run_name.rsplit("_seed", 1)
        try:
            return arm, int(seed_str)
        except ValueError:
            pass
    return run_name, None


def collect_runs(roots: list[Path]) -> list[dict[str, Any]]:
    """Discover Stage 2 run directories beneath one or more output roots."""
    seen: set[Path] = set()
    run_dirs: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] + [p.parent for p in root.rglob("metrics.json") if p.parent.name and not p.parent.name.startswith("eval_")]
        candidates += [p.parent for p in root.rglob("progress.jsonl")]
        for cand in sorted(set(candidates)):
            resolved = cand.resolve()
            if resolved in seen:
                continue
            if (cand / "metrics.json").is_file() or (cand / "progress.jsonl").is_file():
                seen.add(resolved)
                run_dirs.append(cand)

    runs: list[dict[str, Any]] = []
    for run_dir in sorted(run_dirs, key=lambda p: p.name):
        metrics = _load_json(run_dir / "metrics.json") or {}
        progress_rows = _load_jsonl(run_dir / "progress.jsonl")
        step_events = [r for r in progress_rows if r.get("type") == "step"]
        epoch_events = [r for r in progress_rows if r.get("type") == "epoch"]

        epochs = metrics.get("epochs") or []
        if not epochs and epoch_events:
            epochs = [
                {
                    "epoch": ev["epoch"],
                    "step": ev.get("step"),
                    "train_loss": ev.get("train_loss"),
                    "validation": {
                        "loss": ev.get("val_loss"),
                        "cer": ev.get("val_cer"),
                        "normalized_cer": ev.get("val_norm_cer"),
                        "manuscript_macro_cer": ev.get("val_macro_cer"),
                        "exact_line_rate": ev.get("exact_line_rate"),
                        "mark_retention": ev.get("mark_retention", {}),
                    },
                }
                for ev in epoch_events
            ]

        evals: dict[str, dict[str, Any]] = {}
        previews: list[dict[str, Any]] = []
        for eval_dir in sorted(run_dir.glob("eval_*")):
            if not eval_dir.is_dir():
                continue
            sl = eval_dir.name.removeprefix("eval_")
            em = _load_json(eval_dir / "metrics.json")
            if em:
                evals[sl] = em
                if not previews and sl in ("test_unexposed", "val", "test", "pilot_test_23"):
                    preds = _load_jsonl(eval_dir / "predictions.jsonl", limit=12)
                    for row in preds:
                        if row.get("reference") is not None:
                            previews.append({"slice": sl, **row})
        if not previews and epochs:
            for sample in (epochs[-1].get("validation", {}).get("sample_previews") or []):
                previews.append({"slice": "val_last", **sample})

        arm, parsed_seed = _parse_arm_and_seed(run_dir.name)
        training_cfg = metrics.get("training", {})
        seed = training_cfg.get("seed", parsed_seed)
        prog = metrics.get("progress", {})
        latest_step = step_events[-1] if step_events else {}
        best = metrics.get("best") or {}
        runs.append({
            "name": run_dir.name,
            "arm": arm,
            "seed": seed,
            "run_dir": str(run_dir),
            "status": metrics.get("status", "running" if step_events else "unknown"),
            "device": metrics.get("device", "-"),
            "epochs_target": training_cfg.get("epochs"),
            "epoch_current": prog.get("epoch", latest_step.get("epoch")),
            "step": prog.get("step", latest_step.get("step", 0)),
            "total_steps": latest_step.get("total_steps"),
            "pct": latest_step.get("pct"),
            "latest_lr": latest_step.get("lr"),
            "latest_loss": latest_step.get("loss_total"),
            "steps_per_sec": latest_step.get("steps_per_sec"),
            "vram_mb": latest_step.get("vram_mb"),
            "best": best,
            "epochs": epochs,
            "step_events": step_events,
            "evaluations": evals,
            "previews": previews[:8],
        })
    return runs


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val * 100:.{digits}f}%"


def _fmt_mean_std(values: list[float], digits: int = 2) -> str:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0] * 100:.{digits}f}%"
    mean = statistics.mean(vals) * 100
    std = statistics.stdev(vals) * 100
    return f"{mean:.{digits}f}% ± {std:.{digits}f}%"


def _aggregate_arms(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[run["arm"]].append(run)

    summary: dict[str, dict[str, Any]] = {}
    for arm, arm_runs in grouped.items():
        slices: dict[str, dict[str, Any]] = {}
        all_slices = sorted(
            {sl for r in arm_runs for sl in r["evaluations"]},
            key=lambda s: (SLICE_ORDER.index(s) if s in SLICE_ORDER else 99, s),
        )
        for sl in all_slices:
            cers, norm_cers, macro_cers, exacts = [], [], [], []
            marks: dict[str, list[float]] = defaultdict(list)
            doc_cers: dict[str, list[float]] = defaultdict(list)
            for r in arm_runs:
                ev = r["evaluations"].get(sl)
                if not ev:
                    continue
                if ev.get("cer") is not None:
                    cers.append(ev["cer"])
                if ev.get("normalized_cer") is not None:
                    norm_cers.append(ev["normalized_cer"])
                if ev.get("manuscript_macro_cer") is not None:
                    macro_cers.append(ev["manuscript_macro_cer"])
                if ev.get("exact_line_rate") is not None:
                    exacts.append(ev["exact_line_rate"])
                for cat, info in (ev.get("diplomatic_mark_retention") or {}).items():
                    if info and info.get("retention_rate") is not None:
                        marks[cat].append(info["retention_rate"])
                for doc, dcer in (ev.get("per_manuscript_cer") or {}).items():
                    doc_cers[doc].append(dcer)
            slices[sl] = {
                "n_seeds": len(cers),
                "cer": cers,
                "normalized_cer": norm_cers,
                "manuscript_macro_cer": macro_cers,
                "exact_line_rate": exacts,
                "marks": {cat: statistics.mean(vals) for cat, vals in marks.items() if vals},
                "per_manuscript_mean": {doc: statistics.mean(vals) for doc, vals in doc_cers.items() if vals},
            }
        summary[arm] = {
            "runs": arm_runs,
            "val_best_cer": [r["best"]["validation_cer"] for r in arm_runs if r.get("best") and r["best"].get("validation_cer") is not None],
            "slices": slices,
        }
    return summary


def _svg_line_chart(
    series: list[tuple[str, str, list[tuple[float, float]]]],
    *,
    title: str,
    y_label: str,
    x_label: str,
    y_pct: bool = False,
) -> str:
    width, height = 620, 260
    pad_l, pad_r, pad_t, pad_b = 58, 18, 28, 38
    pts_all = [pt for _, _, pts in series for pt in pts if math.isfinite(pt[0]) and math.isfinite(pt[1])]
    if not pts_all:
        return f'<div class="chart-card"><h3>{html.escape(title)}</h3><p class="muted">Waiting for metric points...</p></div>'

    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 0.1
    y_pad = 0.08 * (y_max - y_min)
    y_lo = max(0.0, y_min - y_pad)
    y_hi = y_max + y_pad
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_lo) / (y_hi - y_lo)) * plot_h

    grid_lines = []
    for k in range(5):
        frac = k / 4.0
        yv = y_lo + frac * (y_hi - y_lo)
        yp = sy(yv)
        label = f"{yv * 100:.1f}%" if y_pct else f"{yv:.2f}"
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#263244" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{label}</text>'
        )

    polylines = []
    legends = []
    for name, color, pts in series:
        clean = [(x, y) for x, y in pts if math.isfinite(x) and math.isfinite(y)]
        if not clean:
            continue
        coord_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in clean)
        polylines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{coord_str}"/>')
        lx, ly = clean[-1]
        polylines.append(f'<circle cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="3.5" fill="{color}"/>')
        legends.append(f'<span><i style="background:{color}"></i>{html.escape(name)}</span>')

    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg">'
        + "".join(grid_lines)
        + "".join(polylines)
        + f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">{html.escape(x_label)} ({x_min:.0f}–{x_max:.0f})</text>'
        + f'<text x="14" y="{pad_t + plot_h / 2:.1f}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
        + "</svg>"
    )
    return f'<div class="chart-card"><h3>{html.escape(title)}</h3>{svg}<div class="legend">{"".join(legends)}</div></div>'


def _svg_mark_bars(arms_summary: dict[str, dict[str, Any]], target_slice: str = "test_unexposed") -> str:
    eligible = []
    for arm, info in arms_summary.items():
        sl_info = info["slices"].get(target_slice) or info["slices"].get("val")
        if sl_info and sl_info["marks"]:
            eligible.append((arm, PALETTE.get(arm, "#38bdf8"), sl_info["marks"]))
    if not eligible:
        return '<div class="chart-card"><h3>Diplomatic Mark Retention</h3><p class="muted">Waiting for evaluated mark-retention metrics...</p></div>'

    width, height = 1260, 260
    pad_l, pad_r, pad_t, pad_b = 52, 20, 24, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n_groups = len(MARK_ORDER)
    group_w = plot_w / n_groups
    bar_w = min(22.0, (group_w * 0.72) / max(1, len(eligible)))

    parts = []
    for k in range(5):
        frac = k / 4.0
        yp = pad_t + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#263244" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{frac * 100:.0f}%</text>'
        )

    for gi, cat in enumerate(MARK_ORDER):
        gx = pad_l + gi * group_w + (group_w - bar_w * len(eligible)) / 2.0
        for ai, (arm, color, marks) in enumerate(eligible):
            rate = marks.get(cat, 0.0) or 0.0
            bh = max(0.0, min(1.0, rate)) * plot_h
            bx = gx + ai * bar_w
            by = pad_t + plot_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(1.0, bar_w - 2):.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        cx = pad_l + (gi + 0.5) * group_w
        parts.append(f'<text x="{cx:.1f}" y="{height - 14}" fill="#cbd5e1" font-size="11" text-anchor="middle">{html.escape(MARK_LABELS[cat])}</text>')

    legends = "".join(f'<span><i style="background:{color}"></i>{html.escape(arm)}</span>' for arm, color, _ in eligible)
    svg = f'<svg viewBox="0 0 {width} {height}" class="chart-svg">{"".join(parts)}</svg>'
    return f'<div class="chart-card full"><h3>Diplomatic Mark Retention ({html.escape(target_slice)})</h3>{svg}<div class="legend">{legends}</div></div>'


def render_markdown(runs: list[dict[str, Any]], arms_summary: dict[str, dict[str, Any]]) -> str:
    lines = ["# MANTRA Stage 2 HTR Progress & Benchmark Summary", ""]
    if not runs:
        lines.append("No training runs found yet.")
        return "\n".join(lines) + "\n"

    lines.extend([
        "## Live Run Status",
        "",
        "| Run | Arm | Seed | Status | Epoch | Step | Latest Loss | Best Val CER | Device |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for r in runs:
        best_cer = _fmt_pct((r.get("best") or {}).get("validation_cer"))
        ep_str = f"{r['epoch_current']}/{r['epochs_target']}" if r.get("epoch_current") and r.get("epochs_target") else str(r.get("epoch_current") or "-")
        step_str = f"{r['step']}/{r['total_steps']}" if r.get("total_steps") else str(r.get("step", "-"))
        loss_str = f"{r['latest_loss']:.4f}" if r.get("latest_loss") is not None else "-"
        lines.append(
            f"| `{r['name']}` | `{r['arm']}` | {r['seed'] if r['seed'] is not None else '-'} | "
            f"{r['status']} | {ep_str} | {step_str} | {loss_str} | {best_cer} | {r['device']} |"
        )

    lines.extend(["", "## Aggregate Comparison (Mean ± Std Across Seeds)", ""])
    lines.append("| Arm | Best Val CER | `test_unexposed` CER | `test_unexposed` Macro CER | Exact Line Rate | `pilot_test_23` CER | `synth_test` CER |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm, info in arms_summary.items():
        tu = info["slices"].get("test_unexposed", {})
        p23 = info["slices"].get("pilot_test_23", {})
        sy = info["slices"].get("synth_test", {})
        lines.append(
            f"| `{arm}` | {_fmt_mean_std(info['val_best_cer'])} | "
            f"{_fmt_mean_std(tu.get('cer', []))} | "
            f"{_fmt_mean_std(tu.get('manuscript_macro_cer', []))} | "
            f"{_fmt_mean_std(tu.get('exact_line_rate', []))} | "
            f"{_fmt_mean_std(p23.get('cer', []))} | "
            f"{_fmt_mean_std(sy.get('cer', []))} |"
        )
    return "\n".join(lines) + "\n"


def render_html(runs: list[dict[str, Any]], arms_summary: dict[str, dict[str, Any]]) -> str:
    val_series = []
    loss_series = []
    for idx, r in enumerate(runs):
        color = PALETTE.get(r["arm"], FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])
        val_pts = [
            (float(ep["epoch"]), float(ep["validation"]["cer"]))
            for ep in r.get("epochs", [])
            if ep.get("validation") and ep["validation"].get("cer") is not None
        ]
        if val_pts:
            val_series.append((r["name"], color, val_pts))
        step_pts = [
            (float(ev["step"]), float(ev["loss_total"]))
            for ev in r.get("step_events", [])
            if ev.get("step") is not None and ev.get("loss_total") is not None
        ]
        if step_pts:
            loss_series.append((r["name"], color, step_pts))

    run_cards = []
    for r in runs:
        pct = r.get("pct")
        if pct is None and r.get("epoch_current") and r.get("epochs_target"):
            pct = min(100.0, 100.0 * ((int(r["epoch_current"]) - (0 if r["status"] == "complete" else 1)) / max(1, int(r["epochs_target"]))))
        pct_val = max(0.0, min(100.0, float(pct or 0.0)))
        if r["status"] == "complete":
            pct_val = 100.0
        best_cer = _fmt_pct((r.get("best") or {}).get("validation_cer"))
        best_ep = (r.get("best") or {}).get("epoch", "-")
        tu_cer = _fmt_pct((r["evaluations"].get("test_unexposed") or {}).get("cer"))
        lr_str = f"{r['latest_lr']:.2e}" if r.get("latest_lr") is not None else "-"
        rate_str = f"{r['steps_per_sec']:.2f} it/s" if r.get("steps_per_sec") is not None else "-"
        color = PALETTE.get(r["arm"], "#38bdf8")
        run_cards.append(
            f'<div class="run-card">'
            f'<div class="run-head"><strong>{html.escape(r["name"])}</strong><span class="badge {html.escape(r["status"])}">{html.escape(r["status"])}</span></div>'
            f'<div class="bar"><div class="fill" style="width:{pct_val:.1f}%;background:{color}"></div></div>'
            f'<div class="meta">Best Val: <b>{best_cer}</b> (ep {best_ep}) · Unexposed: <b>{tu_cer}</b> · LR {lr_str} · {rate_str} · {html.escape(str(r["device"]))}</div>'
            f'</div>'
        )

    agg_rows = []
    for arm, info in arms_summary.items():
        tu = info["slices"].get("test_unexposed", {})
        val_sl = info["slices"].get("val", {})
        p23 = info["slices"].get("pilot_test_23", {})
        agg_rows.append(
            "<tr>"
            f"<td><span class='dot' style='background:{PALETTE.get(arm, '#38bdf8')}'></span><code>{html.escape(arm)}</code></td>"
            f"<td>{len(info['runs'])}</td>"
            f"<td>{_fmt_mean_std(info['val_best_cer'])}</td>"
            f"<td>{_fmt_mean_std(val_sl.get('cer', []))}</td>"
            f"<td><b>{_fmt_mean_std(tu.get('cer', []))}</b></td>"
            f"<td>{_fmt_mean_std(tu.get('normalized_cer', []))}</td>"
            f"<td>{_fmt_mean_std(tu.get('manuscript_macro_cer', []))}</td>"
            f"<td>{_fmt_mean_std(tu.get('exact_line_rate', []))}</td>"
            f"<td>{_fmt_mean_std(p23.get('cer', []))}</td>"
            "</tr>"
        )

    preview_rows = []
    for r in runs:
        for p in r.get("previews", [])[:3]:
            preview_rows.append(
                "<tr>"
                f"<td><code>{html.escape(r['name'])}</code></td>"
                f"<td>{html.escape(str(p.get('document', '')))}</td>"
                f"<td class='deva'>{html.escape(str(p.get('reference', '')))}</td>"
                f"<td class='deva'>{html.escape(str(p.get('prediction', '')))}</td>"
                "</tr>"
            )

    target_mark_slice = "test_unexposed" if any("test_unexposed" in r["evaluations"] for r in runs) else "val"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MANTRA Stage 2 HTR Dashboard</title>
<style>
  :root {{ color-scheme: dark; --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; }}
  body {{ margin:0; padding:24px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  h2 {{ margin:24px 0 10px; font-size:16px; color:#cbd5e1; }}
  h3 {{ margin:0 0 10px; font-size:14px; color:#cbd5e1; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .runs-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(310px, 1fr)); gap:12px; }}
  .run-card, .chart-card, .table-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .run-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:13px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; text-transform:uppercase; font-weight:600; }}
  .badge.complete {{ background:#064e3b; color:#6ee7b7; }}
  .badge.running {{ background:#1e3a8a; color:#93c5fd; }}
  .badge.paused {{ background:#78350f; color:#fcd34d; }}
  .bar {{ height:7px; background:#1e293b; border-radius:999px; overflow:hidden; margin-bottom:8px; }}
  .fill {{ height:100%; border-radius:999px; transition:width .3s; }}
  .meta {{ font-size:12px; color:var(--muted); }}
  .charts-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(480px, 1fr)); gap:14px; margin-top:14px; }}
  .chart-card.full {{ grid-column:1 / -1; }}
  .chart-svg {{ width:100%; height:auto; display:block; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; font-size:12px; color:#cbd5e1; }}
  .legend span {{ display:inline-flex; align-items:center; gap:6px; }}
  .legend i, .dot {{ display:inline-block; width:10px; height:10px; border-radius:3px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; }}
  .deva {{ font-family: "Noto Sans Devanagari", "Nirmala UI", "Kohinoor Devanagari", sans-serif; font-size:15px; line-height:1.5; }}
  .muted {{ color:var(--muted); font-size:13px; }}
</style>
</head>
<body>
  <h1>MANTRA Stage 2 HTR — Training & Evaluation Dashboard</h1>
  <div class="sub">PP-OCRv6 Small (Devanagari Orthographic Aux + NRTR GTC) vs Ablations &amp; CRNN–CTC Baseline on locked <code>research_v1</code></div>

  <h2>Run Progress ({len(runs)} runs)</h2>
  <div class="runs-grid">{"".join(run_cards) or '<p class="muted">No runs found.</p>'}</div>

  <div class="charts-grid">
    {_svg_line_chart(val_series, title="Validation CER Over Epochs (Lower Is Better)", y_label="Validation CER", x_label="Epoch", y_pct=True)}
    {_svg_line_chart(loss_series, title="Training Loss Over Optimizer Steps", y_label="Total Loss", x_label="Step", y_pct=False)}
    {_svg_mark_bars(arms_summary, target_slice=target_mark_slice)}
  </div>

  <h2>Multi-Seed Comparison</h2>
  <div class="table-card">
    <table>
      <thead><tr><th>Model Arm</th><th>Seeds</th><th>Best Val CER</th><th>Eval Val CER</th><th>test_unexposed CER</th><th>Norm CER</th><th>Macro CER</th><th>Exact Line</th><th>pilot_test_23 CER</th></tr></thead>
      <tbody>{"".join(agg_rows) or '<tr><td colspan="9" class="muted">No evaluation metrics yet.</td></tr>'}</tbody>
    </table>
  </div>

  <h2>Sample Old Nepali Transcriptions (GT vs Prediction)</h2>
  <div class="table-card">
    <table>
      <thead><tr><th>Run</th><th>Document</th><th>Ground Truth (Diplomatic)</th><th>Model Prediction</th></tr></thead>
      <tbody>{"".join(preview_rows) or '<tr><td colspan="4" class="muted">Waiting for validation/evaluation previews...</td></tr>'}</tbody>
    </table>
  </div>
</body>
</html>
"""


def render_dashboard(roots: list[Path], output_dir: Path) -> tuple[Path, Path]:
    """Scan roots and write `dashboard.html` and `SUMMARY.md` into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(roots)
    arms_summary = _aggregate_arms(runs)
    html_path = output_dir / "dashboard.html"
    md_path = output_dir / "SUMMARY.md"
    html_path.write_text(render_html(runs, arms_summary), encoding="utf-8")
    md_path.write_text(render_markdown(runs, arms_summary), encoding="utf-8")
    return html_path, md_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    html_path, md_path = render_dashboard(args.roots, args.output_dir)
    print(f"Rendered dashboard: {html_path} and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
