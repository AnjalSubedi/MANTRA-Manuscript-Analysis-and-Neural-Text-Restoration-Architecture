"""Unit tests for manuscript-grouped research split generation and leakage audits."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.manuscripts.build_research_splits import (
    build_research_splits,
    ctc_geometry,
    normalize_for_overlap,
    resolve_group_assignments,
    sha256_file,
)


def _make_fixture(tmp_path: Path):
    """Create a minimal synthetic manifest, PNG files, synth vocab, and split config."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    def write_img(name: str, payload: bytes) -> tuple[str, str]:
        p = img_dir / f"{name}.png"
        p.write_bytes(payload)
        return p.relative_to(tmp_path).as_posix(), sha256_file(p)

    rows = []
    specs = [
        ("DOC_A__l1", "DOC_A", "p1", "नमस्ते•नेपाल", 800, 80, "train"),
        ("DOC_A__l2", "DOC_A", "p1", "श्री\\दुर्गा", 800, 80, "train"),
        ("DOC_B__l1", "DOC_B", "p1", "इति सम्वत् १९८५।", 900, 80, ""),
        ("DOC_C__l1", "DOC_C", "p1", "अदालत•पत्र", 850, 80, "val"),
        ("DOC_D__l1", "DOC_D", "p1", "शाके १६५५।", 820, 80, "test"),
        ("DOC_E__l1", "DOC_E", "p1", "श्री\\नेपाल", 820, 80, ""),
    ]
    for idx, (lid, doc, pg, text, w, h, pilot) in enumerate(specs):
        rel, sha = write_img(f"crop_{idx}", f"img-{idx}".encode())
        rows.append({
            "line_id": lid,
            "document": doc,
            "page_id": pg,
            "image_path": rel,
            "text": text,
            "width": str(w),
            "height": str(h),
            "crop_sha256": sha,
            "previous_pilot_split": pilot,
            "verification_method": "visual_edition_match",
        })

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    synth_dir = tmp_path / "synth"
    (synth_dir / "vocab").mkdir(parents=True)
    (synth_dir / "manifests").mkdir(parents=True)
    synth_chars = sorted({ch for r in rows for ch in r["text"] if ch not in {"•", "\\"}})
    (synth_dir / "vocab" / "charset_synth100k.json").write_text(
        json.dumps({"characters": synth_chars}, ensure_ascii=False), encoding="utf-8"
    )
    with (synth_dir / "manifests" / "htr_train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "text"])
        w.writeheader()
        w.writerow({"image_path": "s1.png", "text": "अन्य पाठ"})

    config = {
        "split_version": "test_v1",
        "external_exposure": {"DOC_D": {"tag": "exposed_demo", "note": "demo"}},
        "multi_document_groups": {
            "grp_ab": {"rationale": "shared scribe", "documents": ["DOC_A", "DOC_B"]},
        },
        "split_assignments": {
            "val": ["doc:DOC_C"],
            "test": ["doc:DOC_D", "doc:DOC_E"],
        },
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config), encoding="utf-8")
    return manifest, cfg_path, synth_dir, rows


def test_build_research_splits_invariants_and_determinism(tmp_path: Path):
    manifest, cfg_path, synth_dir, _ = _make_fixture(tmp_path)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    r1 = build_research_splits(manifest, cfg_path, out1, synth_dir=synth_dir, root=tmp_path)
    r2 = build_research_splits(manifest, cfg_path, out2, synth_dir=synth_dir, root=tmp_path)

    assert r1["total_lines"] == 6
    assert r1["total_documents"] == 5
    assert r1["total_groups"] == 4
    assert r1["split_summary"]["train"]["lines"] == 3
    assert r1["split_summary"]["val"]["lines"] == 1
    assert r1["split_summary"]["test"]["lines"] == 2
    assert r1["split_summary"]["test_unexposed"]["lines"] == 1
    assert r1["split_summary"]["pilot_test_23"]["lines"] == 1
    assert all(r1["invariants"].values())
    assert r1["charset_audit"]["val_chars_unseen_in_train_or_synth"] == []
    assert r1["charset_audit"]["test_chars_unseen_in_train_or_synth"] == []
    assert r1["output_fingerprints"] == r2["output_fingerprints"]

    unified = json.loads((out1 / "charset_stage2_unified.json").read_text(encoding="utf-8"))
    assert "•" in unified["characters"]
    assert "\\" in unified["characters"]
    assert unified["num_classes"] == unified["num_characters"] + 1


def test_pilot_test_leakage_rejected(tmp_path: Path):
    manifest, cfg_path, synth_dir, _ = _make_fixture(tmp_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["split_assignments"]["test"] = ["doc:DOC_E"]  # drops pilot-test DOC_D into train
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="Pilot-test line"):
        build_research_splits(manifest, cfg_path, tmp_path / "out", synth_dir=synth_dir, root=tmp_path)


def test_cross_split_duplicate_sha_rejected(tmp_path: Path):
    manifest, cfg_path, synth_dir, rows = _make_fixture(tmp_path)
    # Give DOC_E (test) the exact same image bytes & SHA as DOC_A (train)
    rows[-1]["image_path"] = rows[0]["image_path"]
    rows[-1]["crop_sha256"] = rows[0]["crop_sha256"]
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(ValueError, match="Duplicate crop SHA-256 across splits"):
        build_research_splits(manifest, cfg_path, tmp_path / "out", synth_dir=synth_dir, root=tmp_path)


def test_group_overlap_rejected():
    cfg = {
        "multi_document_groups": {"g1": {"documents": ["A"]}, "g2": {"documents": ["B"]}},
        "split_assignments": {"val": ["g1"], "test": ["g1"]},
    }
    with pytest.raises(ValueError, match="assigned to both val and test"):
        resolve_group_assignments({"A", "B"}, cfg)


def test_ctc_geometry_and_normalization():
    w96, min_steps, ok, w_ok = ctc_geometry(800, 80, "कक्क")
    assert w96 == 992
    assert min_steps == 5  # 4 chars + 1 adjacent repeat 'क'
    assert ok is True
    assert w_ok is True
    assert normalize_for_overlap("श्री \u200c\u200d नेपाल") == "श्रीनेपाल"
