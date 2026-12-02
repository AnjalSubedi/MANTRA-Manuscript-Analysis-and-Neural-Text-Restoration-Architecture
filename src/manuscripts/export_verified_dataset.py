"""Export approved manuscript line pairs into a clean, self-contained dataset directory.

Reads an approval manifest (such as ``approval_v2/approved_pairs.csv``),
verifies every crop's SHA-256 digest, copies the pixel-exact PNGs into
``<output_dir>/images/<document>/<line_id>.png``, and writes a unified
``manifest.csv`` and ``summary.json`` suitable for browsing or model training.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil


DEFAULT_MANIFEST = Path(
    "data/stage2_htr/manuscript_lines/approval_v2/approved_pairs.csv"
)
DEFAULT_OUTPUT = Path("data/verified_manuscript_lines")

EXPORT_COLUMNS = (
    "line_id",
    "document",
    "page_id",
    "image_path",
    "text",
    "width",
    "height",
    "crop_sha256",
    "previous_pilot_split",
    "verification_method",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def export_verified_dataset(
    approved_csv: Path,
    output_dir: Path,
    root: Path | None = None,
) -> dict:
    """Build a self-contained per-document verified dataset from ``approved_csv``."""
    project_root = (root or Path.cwd()).resolve()
    approved_path = (
        approved_csv if approved_csv.is_absolute() else project_root / approved_csv
    )
    out_root = output_dir if output_dir.is_absolute() else project_root / output_dir

    if not approved_path.is_file():
        raise FileNotFoundError(f"Approved manifest not found: {approved_path}")

    with approved_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Approved manifest is empty: {approved_path}")

    images_root = out_root / "images"
    if images_root.exists():
        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    exported_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    by_document: Counter[str] = Counter()

    for row in rows:
        line_id = row["line_id"].strip()
        if line_id in seen_ids:
            raise ValueError(f"Duplicate line_id in manifest: {line_id}")
        seen_ids.add(line_id)

        document = row["document"].strip()
        src_rel = Path(row["image_path"])
        src_img = src_rel if src_rel.is_absolute() else project_root / src_rel
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing crop image for {line_id}: {src_img}")

        expected_sha = row.get("crop_sha256", "").strip()
        actual_sha = sha256_file(src_img)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {line_id}: expected {expected_sha}, got {actual_sha}"
            )

        doc_dir = images_root / _safe_filename(document)
        doc_dir.mkdir(parents=True, exist_ok=True)
        dst_img = doc_dir / f"{_safe_filename(line_id)}.png"
        shutil.copy2(src_img, dst_img)

        exported_rows.append(
            {
                "line_id": line_id,
                "document": document,
                "page_id": row.get("page_id", "").strip(),
                "image_path": _display_path(dst_img, project_root),
                "text": row["text"],
                "width": str(row.get("width", "")),
                "height": str(row.get("height", "")),
                "crop_sha256": actual_sha,
                "previous_pilot_split": row.get("previous_pilot_split", "").strip(),
                "verification_method": row.get("verification_method", "").strip(),
            }
        )
        by_document[document] += 1

    manifest_out = out_root / "manifest.csv"
    with manifest_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(exported_rows)

    summary = {
        "source_manifest": _display_path(approved_path, project_root),
        "source_manifest_sha256": sha256_file(approved_path),
        "export_manifest": _display_path(manifest_out, project_root),
        "export_manifest_sha256": sha256_file(manifest_out),
        "verified_pairs": len(exported_rows),
        "documents": len(by_document),
        "pairs_by_document": dict(sorted(by_document.items())),
    }
    summary_out = out_root / "summary.json"
    summary_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export verified manuscript lines into a clean per-document dataset folder."
    )
    parser.add_argument(
        "--approved-csv",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to approval_v2/approved_pairs.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination directory for manifest.csv and images/<document>/",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root used to resolve relative paths",
    )
    args = parser.parse_args()
    summary = export_verified_dataset(
        approved_csv=args.approved_csv,
        output_dir=args.output_dir,
        root=args.root,
    )
    print(
        f"Exported {summary['verified_pairs']} verified pairs across "
        f"{summary['documents']} manuscripts to {args.output_dir.as_posix()}."
    )


if __name__ == "__main__":
    main()
