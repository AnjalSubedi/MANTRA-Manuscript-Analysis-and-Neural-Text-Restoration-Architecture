from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
import pytest

from src.manuscripts.export_verified_dataset import (
    export_verified_dataset,
    sha256_file,
)


def _write_png(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 12), color).save(path, format="PNG")
    return sha256_file(path)


def test_export_verified_dataset_organizes_by_document(tmp_path: Path) -> None:
    src_a = tmp_path / "scattered/wave1/a.png"
    src_b = tmp_path / "scattered/wave2/b.png"
    sha_a = _write_png(src_a, (10, 20, 30))
    sha_b = _write_png(src_b, (40, 50, 60))

    approved = tmp_path / "approval_v2/approved_pairs.csv"
    approved.parent.mkdir(parents=True, exist_ok=True)
    with approved.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "line_id",
                "document",
                "page_id",
                "image_path",
                "width",
                "height",
                "crop_sha256",
                "text",
                "previous_pilot_split",
                "verification_method",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "line_id": "DOC1_L01",
                "document": "DOC_01",
                "page_id": "DOC_01_p1",
                "image_path": "scattered/wave1/a.png",
                "width": "24",
                "height": "12",
                "crop_sha256": sha_a,
                "text": "श्री",
                "previous_pilot_split": "",
                "verification_method": "visual_edition_match",
            }
        )
        writer.writerow(
            {
                "line_id": "DOC2_L01",
                "document": "DOC_02",
                "page_id": "DOC_02_p1",
                "image_path": "scattered/wave2/b.png",
                "width": "24",
                "height": "12",
                "crop_sha256": sha_b,
                "text": "संवत",
                "previous_pilot_split": "test",
                "verification_method": "verified_prior_crop",
            }
        )

    out_dir = tmp_path / "data/verified_manuscript_lines"
    summary = export_verified_dataset(approved, out_dir, root=tmp_path)

    assert summary["verified_pairs"] == 2
    assert summary["documents"] == 2
    assert summary["pairs_by_document"] == {"DOC_01": 1, "DOC_02": 1}

    img1 = out_dir / "images/DOC_01/DOC1_L01.png"
    img2 = out_dir / "images/DOC_02/DOC2_L01.png"
    assert img1.is_file() and sha256_file(img1) == sha_a
    assert img2.is_file() and sha256_file(img2) == sha_b

    with (out_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["image_path"] == "data/verified_manuscript_lines/images/DOC_01/DOC1_L01.png"
    assert rows[1]["previous_pilot_split"] == "test"

    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["verified_pairs"] == 2


def test_export_verified_dataset_rejects_hash_mismatch(tmp_path: Path) -> None:
    src = tmp_path / "img.png"
    _write_png(src, (1, 2, 3))
    approved = tmp_path / "approved_pairs.csv"
    with approved.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["line_id", "document", "image_path", "crop_sha256", "text"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "line_id": "BAD_L01",
                "document": "DOC_01",
                "image_path": "img.png",
                "crop_sha256": "0" * 64,
                "text": "क",
            }
        )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_verified_dataset(approved, tmp_path / "out", root=tmp_path)
