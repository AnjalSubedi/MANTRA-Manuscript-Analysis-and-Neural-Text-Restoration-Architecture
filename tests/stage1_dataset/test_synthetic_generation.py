import csv
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import pytest

from stage1_dataset import generate_synthetic_images as generator
from stage1_dataset import render_text_line


@pytest.fixture
def generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = {f"{name}_dir": str(tmp_path / name) for name in
             ("font", "image", "metadata", "report", "label")}
    font = Path(paths["font_dir"]) / "fixture.ttf"
    font.parent.mkdir()
    font.write_bytes(b"fixture font")
    config = {
        "dataset": {},
        "paths": paths,
        "rendering": {"font_size_min": 20, "font_size_max": 20,
                      "padding_min": 4, "padding_max": 4, "max_rotation": 0},
        "degradation_distribution": {"D0_clean_print": 1},
        "degradation_mode": {"composed_profile_prob": 0},
    }
    monkeypatch.setattr(generator, "load_yaml_config", lambda path: config)
    monkeypatch.setattr(generator, "ensure_fonts", lambda *args: None)
    monkeypatch.setattr(generator, "partition_fonts", lambda *args: {"train": [str(font)]})
    monkeypatch.setattr(generator, "FONTS_TO_DOWNLOAD", [
        {"file_name": font.name, "font_slug": "fixture", "font_group": "test"}
    ])
    monkeypatch.setattr(render_text_line, "check_font_supports_text", lambda *args: True)
    calls = []

    def render(**options):
        calls.append(options["text"])
        image = Image.new("L", (100, 50), "white")
        right = 70 if options["text"] == "क" else 55
        ImageDraw.Draw(image).rectangle((15, 10, right, 34), fill="black")
        return image, "chromium", "success", ""

    monkeypatch.setattr(generator, "render_text_line", render)
    monkeypatch.setattr(generator, "apply_degradation", lambda image, *args, **kwargs:
                        (image, {"difficulty_bucket": "easy", "attempt": kwargs["attempt"]}))

    def run(text, *options):
        labels = tmp_path / "input.csv"
        row = {
            "line_id": "line1", "text": text, "source_id": "fixture", "source_file": "fixture.txt",
            "split": "train", "has_danda": "false", "has_double_danda": "false",
            "has_digit": "false", "has_conjunct": "false",
        }
        with labels.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        monkeypatch.setattr(sys, "argv", ["generate_synthetic_images", "--labels", str(labels), *options])
        generator.main()

    return run, calls


def test_smoke_test_keeps_existing_images_metadata_and_reports(generation, tmp_path, monkeypatch):
    run, _ = generation
    images = tmp_path / "image"
    existing = [images / split / "existing.png" for split in ("train", "val", "test")]
    existing.extend([tmp_path / "metadata" / "synthetic_image_metadata.csv",
                     tmp_path / "report" / "synthetic_generation_report.json"])
    for path in existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous dataset")

    run("क", "--smoke-test", "--overwrite", "--split", "train")
    smoke_run, = (images / "smoke_tests").glob("smoke-*")
    assert len(list((smoke_run / "train").glob("*.png"))) == 1
    assert (smoke_run / "synthetic_image_metadata.csv").is_file()
    assert (smoke_run / "synthetic_generation_report.json").is_file()

    def fail_fonts(*args):
        raise RuntimeError("font setup failed")

    monkeypatch.setattr(generator, "ensure_fonts", fail_fonts)
    with pytest.raises(RuntimeError, match="font setup failed"):
        run("क", "--smoke-test", "--split", "train")
    assert all(path.read_bytes() == b"previous dataset" for path in existing)


def test_generation_reuses_matching_pngs_and_renders_changed_labels(generation, tmp_path):
    run, calls = generation
    legacy = tmp_path / "image/train/train_line1_fixture_D0.png"
    legacy.parent.mkdir(parents=True)
    Image.new("L", (100, 50), "black").save(legacy)
    legacy_bytes = legacy.read_bytes()
    metadata = tmp_path / "metadata/synthetic_image_metadata.csv"

    def row():
        with metadata.open(encoding="utf-8", newline="") as stream:
            return next(csv.DictReader(stream))

    run("क")
    first = row()
    first_path = Path(first["image_path"])
    first_bytes = first_path.read_bytes()
    assert calls == ["क"]
    assert json.loads(first["degradation_parameters_json"])["attempt"] == 0

    run("क")
    assert calls == ["क"]
    assert row() == first

    run("ख")
    second = row()
    assert calls == ["क", "ख"]
    assert second["text"] == "ख"
    assert second["image_path"] != first["image_path"]
    assert Path(second["image_path"]).read_bytes() != first_bytes

    run("ख", "--overwrite", "--split", "train")
    assert calls == ["क", "ख", "ख"]
    assert row() == second
    assert first_path.read_bytes() == first_bytes
    assert legacy.read_bytes() == legacy_bytes
