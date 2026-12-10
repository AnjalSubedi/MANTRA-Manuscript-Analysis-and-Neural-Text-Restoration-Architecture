"""Monitor Kaggle Stage 2 GPU kernels, pull completed outputs, advance Stage B, and refresh local dashboard."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from render_stage2_dashboard import render_dashboard
from stage2_htr.evaluate import main as evaluate_main

KERNELS = (
    {
        "key": "synth",
        "label": "PP-OCRv6 Synth100k Pretrain (Stage A)",
        "slug": "anjal12/mantra-stage-2-ppocrv6-synth100k-v3",
        "job_dir": PROJECT_ROOT / "outputs/stage2_htr/kaggle_jobs/ppocr_synth_v3",
        "out_dir": PROJECT_ROOT / "outputs/stage2_htr/pulled_synth",
    },
    {
        "key": "crnn",
        "label": "CRNN-CTC Baseline on research_v1 (3 seeds)",
        "slug": "anjal12/mantra-stage-2-crnn-research-v1-baseline",
        "job_dir": PROJECT_ROOT / "outputs/stage2_htr/kaggle_jobs/crnn_research_v1",
        "out_dir": PROJECT_ROOT / "outputs/stage2_htr/pulled_crnn",
    },
    {
        "key": "ppocr_real",
        "label": "PP-OCRv6 Main Model + Ablations on research_v1 (3 seeds)",
        "slug": "anjal12/mantra-stage-2-pp-ocrv6-research-v1-main",
        "job_dir": PROJECT_ROOT / "outputs/stage2_htr/kaggle_jobs/ppocr_research_v1",
        "out_dir": PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_real",
    },
    {
        "key": "ppocr_v2",
        "label": "PP-OCRv6 Stage 2.4 Transfer + Regularized Fine-Tune (6 runs)",
        "slug": "anjal12/mantra-stage-2-ppocrv6-transfer-v3",
        "job_dir": PROJECT_ROOT / "outputs/stage2_htr/kaggle_jobs/ppocr_transfer_v3",
        "out_dir": PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_v2",
    },
    {
        "key": "ppocr_v2_hero",
        "label": "PP-OCRv6 Stage 2.4 Transfer + Regularized Fine-Tune [hero123499] (6 runs)",
        "slug": "hero123499/mantra-stage-2-ppocrv6-transfer-v3",
        "job_dir": PROJECT_ROOT / "outputs/stage2_htr/kaggle_jobs/ppocr_transfer_hero",
        "out_dir": PROJECT_ROOT / "outputs/stage2_htr/pulled_ppocr_v2",
        "kaggle_config_dir": Path.home() / ".kaggle/accounts/hero123499",
    },
)


def _kaggle_env(kaggle_config_dir: Path | None) -> dict[str, str]:
    if kaggle_config_dir is None:
        return os.environ.copy()
    return {**os.environ, "KAGGLE_CONFIG_DIR": str(kaggle_config_dir)}


def _query_status(slug: str, *, kaggle_config_dir: Path | None = None) -> str:
    if kaggle_config_dir is not None and not (kaggle_config_dir / "kaggle.json").is_file():
        return "NOT_CONFIGURED"
    proc = subprocess.run(
        ["kaggle", "kernels", "status", slug],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_kaggle_env(kaggle_config_dir),
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    m = re.search(r'status\s+"?([A-Z_]+)"?', out, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    if proc.returncode != 0:
        return f"NOT_LAUNCHED"
    return out.splitlines()[-1] if out else "UNKNOWN"


def _pull_outputs(slug: str, dest: Path, *, kaggle_config_dir: Path | None = None) -> bool:
    if kaggle_config_dir is not None and not (kaggle_config_dir / "kaggle.json").is_file():
        return False
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(dest), "-o"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_kaggle_env(kaggle_config_dir),
    )
    print(f"Pulled {slug} -> {dest} (exit={proc.returncode})", flush=True)
    if proc.stdout.strip():
        print(" ", proc.stdout.strip().splitlines()[-1], flush=True)
    return proc.returncode == 0


def _maybe_eval_local_synth_test(synth_out_dir: Path) -> None:
    best_pt = next(synth_out_dir.rglob("best.pt"), None)
    test_manifest = PROJECT_ROOT / "data/stage2_htr/releases/label_review_v1/manifests/htr_test.csv"
    if best_pt is None or not test_manifest.is_file():
        return
    eval_dir = best_pt.parent / "eval_synth_test"
    if (eval_dir / "metrics.json").is_file():
        return
    print(f"Evaluating {best_pt} on local Synth100k test split ({test_manifest})...", flush=True)
    evaluate_main([
        "--checkpoint", str(best_pt),
        "--output-dir", str(eval_dir),
        "--data-config", str(PROJECT_ROOT / "configs/stage2_data_synth100k_ppocr.yaml"),
        "--data-root", str(PROJECT_ROOT),
        "--manifest", str(test_manifest),
        "--device", "cpu",
        "--batch-size", "32",
        "--threads", "4",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", action="store_true", help="Download outputs for completed/errored kernels")
    parser.add_argument("--force-pull", action="store_true", help="Re-download even if suite_summary.json is already present locally")
    parser.add_argument("--pull-all", action="store_true", help="Attempt to pull logs/outputs from every launched kernel")
    parser.add_argument("--advance", action="store_true", help="Launch ppocr_research_v1 once synth completes")
    parser.add_argument("--eval-local-synth-test", action="store_true", help="Evaluate pulled synth best.pt on local Synth100k htr_test.csv")
    args = parser.parse_args(argv)

    statuses = {}
    print("=== MANTRA Stage 2 Kaggle GPU Monitor ===", flush=True)
    for k in KERNELS:
        cfg_dir = k.get("kaggle_config_dir")
        st = _query_status(k["slug"], kaggle_config_dir=cfg_dir)
        statuses[k["key"]] = st
        url = f"https://www.kaggle.com/code/{k['slug']}"
        print(f"  [{st:14s}] {k['label']}\n                   Live Logs: {url}", flush=True)

        already_complete = any(k["out_dir"].rglob("suite_summary.json")) if k["out_dir"].exists() else False
        should_pull = (
            (args.pull and ("ERROR" in st or ("COMPLETE" in st and (args.force_pull or not already_complete))))
            or (args.pull_all and st not in ("NOT_LAUNCHED", "NOT_CONFIGURED"))
        )
        if should_pull:
            _pull_outputs(k["slug"], k["out_dir"], kaggle_config_dir=cfg_dir)

    if args.advance and "COMPLETE" in statuses["synth"] and statuses["ppocr_real"] == "NOT_LAUNCHED":
        ppocr_job = next(k for k in KERNELS if k["key"] == "ppocr_real")
        if (ppocr_job["job_dir"] / "kernel-metadata.json").is_file():
            print(f"\nAdvancing Stage B: pushing {ppocr_job['slug']}...", flush=True)
            subprocess.run(["kaggle", "kernels", "push", "-p", str(ppocr_job["job_dir"])], check=True)
            statuses["ppocr_real"] = _query_status(ppocr_job["slug"])

    if args.eval_local_synth_test and "COMPLETE" in statuses["synth"]:
        synth_job = next(k for k in KERNELS if k["key"] == "synth")
        _maybe_eval_local_synth_test(synth_job["out_dir"])

    roots = [k["out_dir"] for k in KERNELS if k["out_dir"].exists()]
    if roots:
        dash_dir = PROJECT_ROOT / "outputs/stage2_htr"
        html_path, md_path = render_dashboard(roots, dash_dir)
        print(f"\nDashboard refreshed: {html_path} ({md_path})", flush=True)
        print("\n" + md_path.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
