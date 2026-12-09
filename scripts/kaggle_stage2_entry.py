"""Kaggle GPU entry point for MANTRA Stage 2 training suites.

Resolves Kaggle `/kaggle/input` datasets (both unpacked trees and `.zip` archives),
assembles a zero-copy `/kaggle/temp/mantra_data_root`, resolves `--init-from`
checkpoints across attached datasets/kernels, executes `scripts/run_stage2_suite.py`,
and promotes `dashboard.html` and `SUMMARY.md` to `/kaggle/working/`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTH_MARKER = Path("data/stage2_htr/releases/label_review_v1/manifests/htr_train.csv")
REAL_MARKER = Path("data/verified_manuscript_lines/splits/research_v1/train.csv")


def _locate_data_dir(input_root: Path, marker: Path, zip_names: tuple[str, ...], extract_dir: Path) -> Path | None:
    anchor = marker.name
    for match in sorted(input_root.rglob(anchor)):
        if match.parts[-len(marker.parts):] == marker.parts:
            return match.parents[len(marker.parts) - 1]
    for zip_name in zip_names:
        archive = next(input_root.rglob(zip_name), None)
        if archive is not None:
            if (extract_dir / marker).is_file():
                return extract_dir
            extract_dir.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {archive} -> {extract_dir}", flush=True)
            with ZipFile(archive) as zf:
                zf.extractall(extract_dir)
            if (extract_dir / marker).is_file():
                return extract_dir
    return None


def _symlink_tree(src_data: Path, dst_data: Path) -> None:
    dst_data.mkdir(parents=True, exist_ok=True)
    for child in src_data.iterdir():
        target = dst_data / child.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(child.resolve(), target_is_directory=child.is_dir())


def assemble_data_root(input_root: Path, temp_root: Path, *, need_synth: bool, need_real: bool) -> Path:
    data_root = temp_root / "mantra_data_root"
    dst_data = data_root / "data"
    dst_data.mkdir(parents=True, exist_ok=True)

    synth_root = _locate_data_dir(
        input_root,
        SYNTH_MARKER,
        ("MANTRA_Synth100k_label_review_v1.zip", "mantra-synth100k-train-val.zip"),
        temp_root / "extracted_synth",
    )
    if synth_root is not None:
        print(f"Resolved Synth100k root: {synth_root}", flush=True)
        _symlink_tree(synth_root / "data", dst_data)
    elif need_synth:
        raise FileNotFoundError("Could not locate MANTRA Synth100k dataset under /kaggle/input")

    real_root = _locate_data_dir(
        input_root,
        REAL_MARKER,
        ("MANTRA_Research_v1_RealLines.zip",),
        temp_root / "extracted_real",
    )
    if real_root is not None:
        print(f"Resolved research_v1 root: {real_root}", flush=True)
        _symlink_tree(real_root / "data", dst_data)
    elif need_real:
        raise FileNotFoundError("Could not locate MANTRA research_v1 real-lines dataset under /kaggle/input")

    return data_root


def locate_checkpoint(input_root: Path, mode: str) -> Path:
    if mode == "crnn":
        for name in ("phase5_crnn_best.pt", "best.pt"):
            match = next(input_root.rglob(name), None)
            if match is not None and match.is_file():
                return match
        raise FileNotFoundError("Could not locate CRNN Phase 5 best.pt under /kaggle/input")
    if mode == "ppocr_real":
        for candidate in sorted(input_root.rglob("best.pt")):
            if "ppocr_synth" in candidate.as_posix():
                return candidate
        fallback = next(input_root.rglob("best.pt"), None)
        if fallback is not None and "crnn" not in fallback.as_posix():
            return fallback
        raise FileNotFoundError("Could not locate ppocr_synth best.pt under /kaggle/input")
    if mode == "ppocr_v2_synth":
        for name in ("ppocr_synth_best.pt", "best.pt"):
            for candidate in sorted(input_root.rglob(name)):
                if "crnn" not in candidate.as_posix().lower():
                    return candidate
        raise FileNotFoundError("Could not locate ppocr_synth_best.pt under /kaggle/input")
    if mode == "midf_sanskrit":
        for name in ("midf_sanskrit_ppocrv6.safetensors", "*.safetensors"):
            match = next(sorted(input_root.rglob(name)).__iter__(), None)
            if match is not None and match.is_file():
                return match
        raise FileNotFoundError("Could not locate MIDF Sanskrit .safetensors under /kaggle/input")
    raise ValueError(f"Unsupported checkpoint lookup mode: {mode!r}")


def seed_synth_resume_checkpoints(input_root: Path, output_root: Path, seeds: list[int]) -> None:
    """Copy a saved ppocr_synth resume checkpoint folder from /kaggle/input if last.pt is absent locally."""
    for seed in seeds:
        run_dir = output_root / f"ppocr_synth_seed{seed}"
        if (run_dir / "last.pt").is_file():
            continue
        target_folder_name = f"ppocr_synth_seed{seed}"
        src_dir = next(
            (
                p for p in sorted(input_root.rglob(target_folder_name))
                if p.is_dir() and (p / "last.pt").is_file()
            ),
            None,
        )
        if src_dir is None and len(seeds) == 1:
            resume_ckpt = next(
                (
                    p for p in sorted(input_root.rglob("last.pt"))
                    if "ppocr" in p.as_posix().lower() and "resume" in p.as_posix().lower()
                ),
                None,
            )
            if resume_ckpt is not None:
                src_dir = resume_ckpt.parent
        if src_dir is None:
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for fname in ("best.pt", "last.pt", "metrics.json", "progress.jsonl"):
            src = src_dir / fname
            if src.is_file():
                shutil.copy2(src, run_dir / fname)
                copied.append(fname)
        if copied:
            print(f"Seeded resume state for {target_folder_name} from {src_dir}: {', '.join(copied)}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synth", "crnn", "ppocr_real", "ppocr_v2"), required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--temp-root", type=Path, default=Path("/kaggle/temp"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--time-limit-minutes", type=float, default=600.0)
    args = parser.parse_args(argv)

    data_root = assemble_data_root(
        input_root=args.input_root,
        temp_root=args.temp_root,
        need_synth=(args.mode == "synth"),
        need_real=(args.mode in ("crnn", "ppocr_real", "ppocr_v2")),
    )

    cmds: list[list[str]] = []
    if args.mode == "synth":
        seeds = args.seeds or [42]
        output_root = args.work_root / "ppocr_synth"
        seed_synth_resume_checkpoints(args.input_root, output_root, seeds)
        cmds.append([
            sys.executable, "-B", str(PROJECT_ROOT / "scripts/run_stage2_suite.py"),
            "--experiments", "ppocr_synth",
            "--seeds", *(str(s) for s in seeds),
            "--data-root", str(data_root),
            "--output-root", str(output_root),
            "--device", "cuda",
            "--batch-size", str(args.batch_size or 32),
            "--workers", str(args.workers),
            "--time-limit-minutes", str(args.time_limit_minutes),
            "--zero-shot-research-v1",
        ])
    elif args.mode == "crnn":
        init_from = locate_checkpoint(args.input_root, "crnn")
        print(f"Using CRNN init checkpoint: {init_from}", flush=True)
        output_root = args.work_root / "crnn_research_v1"
        cmds.append([
            sys.executable, "-B", str(PROJECT_ROOT / "scripts/run_stage2_suite.py"),
            "--experiments", "crnn_finetune",
            "--seeds", *(str(s) for s in (args.seeds or [42, 43, 44])),
            "--init-from", str(init_from),
            "--data-root", str(data_root),
            "--output-root", str(output_root),
            "--device", "cuda",
            "--batch-size", str(args.batch_size or 16),
            "--workers", str(args.workers),
            "--time-limit-minutes", str(args.time_limit_minutes),
        ])
    elif args.mode == "ppocr_v2":
        init_midf = locate_checkpoint(args.input_root, "midf_sanskrit")
        init_synth = locate_checkpoint(args.input_root, "ppocr_v2_synth")
        print(f"Using MIDF Sanskrit init checkpoint: {init_midf}", flush=True)
        print(f"Using PP-OCRv6 Synth init checkpoint: {init_synth}", flush=True)
        output_root = args.work_root / "ppocr_transfer_v2"
        seeds = [str(s) for s in (args.seeds or [42, 43, 44])]
        for exp_name, init_ckpt in (
            ("ppocr_sanskrit_ortho", init_midf),
            ("ppocr_ortho_v2", init_synth),
        ):
            cmds.append([
                sys.executable, "-B", str(PROJECT_ROOT / "scripts/run_stage2_suite.py"),
                "--experiments", exp_name,
                "--seeds", *seeds,
                "--init-from", str(init_ckpt),
                "--data-root", str(data_root),
                "--output-root", str(output_root),
                "--device", "cuda",
                "--batch-size", str(args.batch_size or 16),
                "--workers", str(args.workers),
            ])
    else:
        init_from = locate_checkpoint(args.input_root, "ppocr_real")
        print(f"Using PP-OCRv6 Synth init checkpoint: {init_from}", flush=True)
        output_root = args.work_root / "ppocr_research_v1"
        cmds.append([
            sys.executable, "-B", str(PROJECT_ROOT / "scripts/run_stage2_suite.py"),
            "--experiments", "ppocr_ortho", "ppocr_plain", "ppocr_generic_aux",
            "--seeds", *(str(s) for s in (args.seeds or [42, 43, 44])),
            "--init-from", str(init_from),
            "--data-root", str(data_root),
            "--output-root", str(output_root),
            "--device", "cuda",
            "--batch-size", str(args.batch_size or 16),
            "--workers", str(args.workers),
            "--time-limit-minutes", str(args.time_limit_minutes),
        ])

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "LRU_CACHE_CAPACITY": "64",
    }
    started = time.monotonic()
    for cmd in cmds:
        full_cmd = list(cmd)
        if "--time-limit-minutes" not in full_cmd:
            remaining_min = max(5.0, args.time_limit_minutes - (time.monotonic() - started) / 60.0)
            full_cmd.extend(["--time-limit-minutes", f"{remaining_min:.1f}"])
        print("Executing:", " ".join(full_cmd), flush=True)
        subprocess.run(full_cmd, cwd=PROJECT_ROOT, env=env, check=True)

    for fname in ("dashboard.html", "SUMMARY.md"):
        src = output_root / fname
        if src.is_file():
            shutil.copy2(src, args.work_root / fname)
    summary_md = args.work_root / "SUMMARY.md"
    if summary_md.is_file():
        print("\n" + summary_md.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
