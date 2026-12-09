"""Orchestrate Stage 2 matched recognizer training and evaluation on research_v1.

Designed to run identically on a local workstation (with --train-limit/--epochs for CPU smoke checks)
or on a Kaggle GPU runtime for full synthetic pretraining, multi-seed fine-tuning, and ablations.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("LRU_CACHE_CAPACITY", "64")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage2_htr.evaluate import main as evaluate_main
from stage2_htr.train import main as train_main
from render_stage2_dashboard import render_dashboard


EXPERIMENTS = {
    "ppocr_synth": {
        "train_config": "configs/stage2_ppocrv6_small_synth.yaml",
        "data_config": "configs/stage2_data_synth100k_ppocr.yaml",
        "eval_slices": (),
    },
    "ppocr_plain": {
        "train_config": "configs/stage2_ppocrv6_small_finetune.yaml",
        "data_config": "configs/stage2_data_research_v1_ppocr.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
    "ppocr_ortho": {
        "train_config": "configs/stage2_ppocrv6_small_ortho.yaml",
        "data_config": "configs/stage2_data_research_v1_ppocr.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
    "ppocr_generic_aux": {
        "train_config": "configs/stage2_ppocrv6_small_generic_aux.yaml",
        "data_config": "configs/stage2_data_research_v1_ppocr.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
    "ppocr_sanskrit_ortho": {
        "train_config": "configs/stage2_ppocrv6_small_ortho_v2.yaml",
        "data_config": "configs/stage2_data_research_v1_ppocr_v2.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
    "ppocr_ortho_v2": {
        "train_config": "configs/stage2_ppocrv6_small_ortho_v2.yaml",
        "data_config": "configs/stage2_data_research_v1_ppocr_v2.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
    "crnn_finetune": {
        "train_config": "configs/stage2_crnn_ctc_research_v1.yaml",
        "data_config": "configs/stage2_data_research_v1_crnn.yaml",
        "eval_slices": ("val", "test_unexposed", "test", "pilot_test_23"),
    },
}

SLICE_MANIFESTS = {
    "val": "data/verified_manuscript_lines/splits/research_v1/val.csv",
    "test": "data/verified_manuscript_lines/splits/research_v1/test.csv",
    "test_unexposed": "data/verified_manuscript_lines/splits/research_v1/test_unexposed.csv",
    "pilot_test_23": "data/verified_manuscript_lines/splits/research_v1/pilot_test_23.csv",
    "synth_test": "data/stage2_htr/releases/label_review_v1/manifests/htr_test.csv",
}


def run_one(
    exp_name: str,
    *,
    seed: int,
    output_root: Path,
    data_root: Path,
    init_from: Path | None,
    device: str,
    batch_size: int | None,
    epochs: int | None,
    workers: int | None,
    threads: int,
    train_limit: int | None,
    val_limit: int | None,
    eval_limit: int | None,
    max_steps: int | None,
    time_limit_minutes: float | None,
    zero_shot_research_v1: bool = False,
) -> dict:
    spec = EXPERIMENTS[exp_name]
    run_dir = output_root / f"{exp_name}_seed{seed}"
    train_args = [
        "--config", str(PROJECT_ROOT / spec["train_config"]),
        "--data-config", str(PROJECT_ROOT / spec["data_config"]),
        "--data-root", str(data_root),
        "--output-dir", str(run_dir),
        "--device", device,
        "--threads", str(threads),
        "--seed", str(seed),
    ]
    if batch_size is not None:
        train_args += ["--batch-size", str(batch_size)]
    if epochs is not None:
        train_args += ["--epochs", str(epochs)]
    if workers is not None:
        train_args += ["--workers", str(workers)]
    if train_limit is not None:
        train_args += ["--train-limit", str(train_limit)]
    if val_limit is not None:
        train_args += ["--val-limit", str(val_limit)]
    if max_steps is not None:
        train_args += ["--max-steps", str(max_steps)]
    if time_limit_minutes is not None:
        train_args += ["--time-limit-minutes", str(time_limit_minutes)]

    last_pt = run_dir / "last.pt"
    if last_pt.exists():
        train_args += ["--resume", str(last_pt)]
    elif init_from is not None:
        train_args += ["--init-from", str(init_from)]

    rc = train_main(train_args)
    if rc != 0:
        raise RuntimeError(f"Training failed for {exp_name} seed={seed} (exit={rc})")

    best_pt = run_dir / "best.pt"
    eval_slices = list(spec["eval_slices"])
    if exp_name == "ppocr_synth" and zero_shot_research_v1:
        for sl in ("synth_test", "val", "test_unexposed", "pilot_test_23"):
            if sl not in eval_slices and (data_root / SLICE_MANIFESTS[sl]).is_file():
                eval_slices.append(sl)
    results = {"experiment": exp_name, "seed": seed, "run_dir": str(run_dir), "evaluations": {}}
    if best_pt.exists():
        for sl in eval_slices:
            manifest_path = data_root / SLICE_MANIFESTS[sl]
            if not manifest_path.is_file():
                continue
            eval_dir = run_dir / f"eval_{sl}"
            if not eval_dir.exists():
                eval_args = [
                    "--checkpoint", str(best_pt),
                    "--output-dir", str(eval_dir),
                    "--data-config", str(PROJECT_ROOT / spec["data_config"]),
                    "--data-root", str(data_root),
                    "--manifest", str(manifest_path),
                    "--device", device,
                    "--threads", str(threads),
                ]
                if workers is not None:
                    eval_args += ["--workers", str(workers)]
                if eval_limit is not None:
                    eval_args += ["--limit", str(eval_limit)]
                evaluate_main(eval_args)
            metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
            results["evaluations"][sl] = {
                "cer": metrics.get("cer"),
                "normalized_cer": metrics.get("normalized_cer"),
                "manuscript_macro_cer": metrics.get("manuscript_macro_cer"),
                "exact_line_rate": metrics.get("exact_line_rate"),
                "scored_lines": metrics.get("scored_lines"),
            }
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        default=["ppocr_ortho", "ppocr_plain", "ppocr_generic_aux"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--init-from", type=Path, help="Pretrained best.pt checkpoint for fine-tuning")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--time-limit-minutes", type=float)
    parser.add_argument("--zero-shot-research-v1", action="store_true",
                        help="Evaluate ppocr_synth zero-shot on available test/research_v1 slices")
    args = parser.parse_args(argv)

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for exp in args.experiments:
        for seed in args.seeds:
            print(f"\n=== Running {exp} (seed={seed}) ===", flush=True)
            res = run_one(
                exp,
                seed=seed,
                output_root=args.output_root,
                data_root=args.data_root.resolve(),
                init_from=args.init_from,
                device=args.device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                workers=args.workers,
                threads=args.threads,
                train_limit=args.train_limit,
                val_limit=args.val_limit,
                eval_limit=args.eval_limit,
                max_steps=args.max_steps,
                time_limit_minutes=args.time_limit_minutes,
                zero_shot_research_v1=args.zero_shot_research_v1,
            )
            summary.append(res)
            render_dashboard([args.output_root], args.output_root)
    out_summary = args.output_root / "suite_summary.json"
    merged_by_key = {}
    if out_summary.is_file():
        existing = json.loads(out_summary.read_text(encoding="utf-8"))
        if isinstance(existing, list):
            for entry in existing:
                if isinstance(entry, dict) and "experiment" in entry and "seed" in entry:
                    merged_by_key[(entry["experiment"], int(entry["seed"]))] = entry
    for entry in summary:
        merged_by_key[(entry["experiment"], int(entry["seed"]))] = entry
    out_summary.write_text(
        json.dumps(list(merged_by_key.values()), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    html_path, md_path = render_dashboard([args.output_root], args.output_root)
    print(f"\nSaved suite summary to {out_summary} and dashboard to {html_path} ({md_path})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
