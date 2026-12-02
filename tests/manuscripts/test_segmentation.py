"""Regression checks for source geometry and preservation of close line marks."""

from argparse import Namespace
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from manuscripts.archive_layout import _rough_region, archival_layout
from manuscripts.segment_lines import (
    crop_polygon, detect_layout, detection_gray, discover_pages, export_page, folio_detection_gray,
    gap_path, get_override_for_path, has_handwriting_evidence, largest_band,
    line_headlines, line_ink_support, normalize_scan, paper_text_region,
    protect_boundary_ink, run, select_pages, source_point,
)


def test_nontext_filter_rejects_a_fold_and_keeps_short_handwriting():
    fold = np.full((40, 200), 255, dtype=np.uint8)
    fold[26:29] = 222
    fold[18:29, 20:40] = 240
    fold[17:29, 26:34] = 234
    writing = np.full_like(fold, 255)
    for x in (18, 27, 36):
        writing[10:25, x:x + 3] = 234
    upper, lower = np.zeros(200, dtype=int), np.full(200, 40)
    assert not has_handwriting_evidence(fold, upper, lower, 36, 0)
    assert has_handwriting_evidence(writing, upper, lower, 36, 0)


@pytest.mark.parametrize("bands", [True, [[0, 0.45], [0.55, 1]]])
def test_stacked_text_blocks_stop_at_the_fold(bands):
    pixels = np.full((320, 440, 3), 220, dtype=np.uint8)
    for y in (25, 48, 71, 94, 117, 192, 215, 238, 261, 284):
        for x in range(36, 400, 24):
            pixels[y:y + 8, x:x + 14] = 60
    layout = detect_layout(Image.fromarray(pixels), {
        "roi_fraction": [0.04, 0.02, 0.96, 0.99], "split_text_bands": bands,
    })
    upper, lower = layout["blocks"]
    assert len(upper["headlines"]) == len(lower["headlines"]) == 5
    assert 125 < upper["roi"][3] <= lower["roi"][1] < 192


def test_explicit_regions_keep_reading_order_and_exclude_chart(tmp_path):
    source = tmp_path / "scan.png"
    image = Image.new("RGB", (200, 180), (220, 220, 220))
    image.paste((0, 0, 0), (0, 130, 200, 180))
    image.save(source)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(source, output, {"regions": [
        {"roi_fraction": [0.55, 0.10, 0.95, 0.50], "single_line": True},
        {"roi_fraction": [0.05, 0.10, 0.45, 0.50], "headlines_fraction": [0.30]},
    ]}, {})
    assert [line["bbox_xyxy"] for line in record["lines"]] == [
        [110, 18, 190, 90], [10, 18, 90, 90],
    ]


def test_unresolved_explicit_region_is_reported_when_another_region_exports(tmp_path):
    source = tmp_path / "scan.png"
    Image.new("RGB", (200, 180), "white").save(source)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(source, output, {"regions": [
        {"roi_fraction": [0.05, 0.05, 0.95, 0.45]},
        {"roi_fraction": [0.05, 0.55, 0.95, 0.95], "single_line": True},
    ]}, {})
    assert record["layout"]["unresolved_regions"] == [1]
    assert "No lines detected in text region 1; inspect this region" in record["flags"]
    assert len(record["lines"]) == 1


def test_ink_protection_extends_only_where_a_stroke_straddles_the_seam():
    ink = np.zeros((12, 4), dtype=bool)
    ink[3:8, 1] = True
    ink[5:6, 2] = True
    upper, lower = protect_boundary_ink(ink, np.full(4, 26), 3, image_top=20)
    assert upper.tolist() == [26, 23, 26, 26]
    assert lower.tolist() == [26, 28, 26, 26]


def test_outer_band_support_distinguishes_a_rule_from_handwriting():
    ink = np.zeros((40, 30), dtype=bool)
    ink[2:4] = True
    ink[6:8] = True
    ink[10:12] = True
    ink[22:31, 4:26:2] = True
    top, middle, bottom = (np.full(30, row) for row in (0, 15, 40))
    assert line_ink_support(ink, top, middle, 30, 0) == 0
    assert line_ink_support(ink, middle, bottom, 30, 0) > 0.3


def test_rotation_maps_crop_back_to_original_raster(tmp_path):
    path = tmp_path / "scan.png"
    Image.new("RGB", (100, 160), "white").save(path)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(path, output, {
        "rotation_degrees": 90, "roi_fraction": [0.1, 0.1, 0.9, 0.9],
        "headlines_fraction": [0.3],
    }, {})
    assert record["normalized_size"] == [160, 100]
    assert source_point(0, 0, record) == (0, 160)
    line = record["lines"][0]
    x0, y0, x1, y1 = line["bbox_xyxy"]
    assert line["source_bbox_xyxy"] == [y0, 160 - x1, y1, 160 - x0]


def test_unexpected_line_count_goes_to_review(tmp_path):
    path = tmp_path / "scan.png"
    Image.new("RGB", (160, 100), "white").save(path)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(path, output, {
        "roi_fraction": [0.1, 0.1, 0.9, 0.9], "headlines_fraction": [0.3],
        "expected_line_count": [7, 15],
    }, {})
    assert record["status"] == "review_only"
    assert not record["lines"]
    assert "Detected 1 lines" in record["flags"][0]


def test_dark_scan_bed_is_excluded_and_rules_are_masked_for_detection():
    gray = np.full((200, 180), 35, dtype=np.uint8)
    gray[20:180, 30:150] = 200
    gray[50, 46:134] = 60
    gray[61:65, 65:77] = 60
    region = paper_text_region(gray)
    assert region == (41, 34, 139, 164)
    detection = folio_detection_gray(gray, region)
    assert detection[0, 0] == 255
    assert detection[50, 70] == 255
    assert detection[62, 70] < 243
    assert gray[50, 70] == 60


def test_page_overrides_inherit_collection_defaults():
    overrides = {"defaults": {"dark_scan_bed": True}, "scan_002": {"action": "review_only"}}
    assert get_override_for_path(Path("scan_001.jpg"), overrides) == {"dark_scan_bed": True}
    assert get_override_for_path(Path("scan_002.jpg"), overrides) == {
        "dark_scan_bed": True, "action": "review_only",
    }


def test_gap_follows_space_between_descender_and_next_line_matra():
    pixels = np.full((80, 100), 230, dtype=np.uint8)
    pixels[20:30, :] = 60
    pixels[30:43, 10:15] = 60
    pixels[50:60, :] = 60
    pixels[36:50, 55:60] = 60
    boundary, crossing = gap_path(pixels, 0, 100, 20, 50, 145)
    assert crossing == 0
    assert np.all(boundary[10:15] >= 43)
    assert np.all(boundary[55:60] < 36)
    rgb = Image.fromarray(np.repeat(pixels[:, :, None], 3, axis=2))
    first, _, _ = crop_polygon(rgb, 0, 100, np.full(100, 10), boundary)
    second, _, _ = crop_polygon(rgb, 0, 100, boundary, np.full(100, 70))
    assert sum(np.count_nonzero(np.asarray(crop)[:, :, 0] == 60) for crop in [first, second]) == np.count_nonzero(pixels == 60)


def test_polygon_coordinates_roundtrip_source_without_resampling():
    pixels = np.arange(30 * 40 * 3, dtype=np.uint16).reshape(30, 40, 3).astype(np.uint8)
    top = np.array([5, 6, 7, 8, 8, 7, 6, 5])
    bottom = top + 9
    crop, box, polygon = crop_polygon(Image.fromarray(pixels), 10, 18, top, bottom)
    assert box == [10, 5, 18, 17]
    assert polygon[0] == [10, 5]
    actual = np.asarray(crop)
    for column in range(8):
        np.testing.assert_array_equal(actual[top[column]-5:bottom[column]-5, column], pixels[top[column]:bottom[column], column+10])
        assert np.all(actual[:top[column]-5, column] == 255)


def test_crossing_boundaries_are_rejected():
    image = Image.new("RGB", (20, 20))
    with pytest.raises(ValueError, match="Crossing"):
        crop_polygon(image, 0, 20, np.full(20, 12), np.full(20, 10))


def test_one_short_text_band_is_one_line():
    profile = np.zeros(30)
    profile[8:11] = 0.7
    profile[19:21] = 0.5
    positions, pitch = line_headlines(profile, 1250)
    assert len(positions) == 1
    assert pitch is None


def test_absent_requested_pages_are_not_silently_skipped():
    paths = [Path("scan_0001.png"), Path("scan_0002.png")]
    with pytest.raises(ValueError, match="absent"):
        select_pages(paths, "1-3")


def test_red_rules_are_ignored_but_red_letters_remain_detectable():
    pixels = np.full((100, 200, 3), 220, dtype=np.uint8)
    pixels[:, 5:8] = (190, 50, 40)
    pixels[30:45, 60:75] = (190, 50, 40)
    pixels[40:55, 100:115] = (60, 60, 60)
    gray = detection_gray(Image.fromarray(pixels))
    assert np.all(gray[:, 5:8] == 255)
    assert np.all(gray[30:45, 60:75] < 150)
    assert np.all(gray[40:55, 100:115] < 150)


def test_folio_number_is_not_joined_to_main_text_across_a_margin_gap():
    columns = np.zeros(100, dtype=bool)
    columns[2:8] = True
    columns[23:90] = True
    assert largest_band(columns, 7, horizontal=True) == (23, 90)


@pytest.mark.parametrize("extension,format", [
    (".JPG", "JPEG"), (".jpeg", "JPEG"), (".TIFF", "TIFF"),
    (".bmp", "BMP"), (".webp", "WEBP"), (".jp2", "JPEG2000"),
])
def test_scan_formats_convert_to_png_at_original_dimensions(tmp_path, extension, format):
    source = tmp_path / "inputs"
    source.mkdir()
    path = source / ("scan" + extension)
    Image.new("RGB", (73, 41), (190, 180, 170)).save(path, format=format)
    destination = tmp_path / "page"
    destination.mkdir()
    scan = discover_pages(source)[0]
    image, metadata = normalize_scan(scan, destination)
    normalized = Image.open(destination / metadata["normalized_png"])
    assert normalized.format == "PNG"
    assert image.size == normalized.size == (73, 41)
    assert path.exists()
    assert metadata["source_frame_index"] == 0
    assert metadata["source_frame_count"] == 1


def test_png_inputs_keep_ids_and_need_no_duplicate_conversion(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGB", (30, 20)).save(source / "scan_0001.PNG")
    destination = tmp_path / "page"
    destination.mkdir()
    scan = discover_pages(source)[0]
    assert scan.stem == "scan_0001"
    _, metadata = normalize_scan(scan, destination)
    assert Path(metadata["normalized_png"]) == scan.source.resolve()
    assert not (destination / "normalized.png").exists()


def test_multipage_tiff_preserves_frame_order_and_pixels(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    first = Image.new("RGB", (80, 40), (20, 30, 40))
    second = Image.new("RGB", (61, 39), (90, 100, 110))
    first.save(source / "book.tif", save_all=True, append_images=[second])
    scans = discover_pages(source)
    assert [scan.stem for scan in scans] == ["book_page0001", "book_page0002"]
    assert [scan.frame_index for scan in scans] == [0, 1]
    for scan, expected in zip(scans, [first, second]):
        destination = tmp_path / scan.stem
        destination.mkdir()
        image, metadata = normalize_scan(scan, destination)
        np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
        assert metadata["source_frame_count"] == 2


def test_mixed_formats_and_colliding_stems_get_distinct_stable_ids(tmp_path):
    for name in ["scan_1.png", "scan_1.jpg", "scan_2.bmp", "scan_10.tif"]:
        Image.new("RGB", (30, 20)).save(tmp_path / name)
    scans = discover_pages(tmp_path)
    assert len({scan.stem.casefold() for scan in scans}) == 4
    assert [scan.source.name for scan in scans][-2:] == ["scan_2.bmp", "scan_10.tif"]
    assert [scan.stem for scan in scans] == [scan.stem for scan in discover_pages(tmp_path)]
    assert select_pages(scans, "2-3") == scans[1:3]


def test_exif_orientation_is_applied_before_segmentation(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 40)).save(source / "rotated.jpg", exif=exif)
    destination = tmp_path / "page"
    destination.mkdir()
    image, metadata = normalize_scan(discover_pages(source)[0], destination)
    assert metadata["source_size"] == [80, 40]
    assert image.size == (40, 80)
    assert metadata["normalized_size"] == [40, 80]


def test_transparent_and_16bit_scans_have_explicit_rgb_normalization(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGBA", (20, 15), (0, 0, 0, 0)).save(source / "alpha.png")
    values = np.array([[0, 32768, 65535]], dtype=np.uint16)
    Image.fromarray(values).save(source / "gray.tif")
    scans = discover_pages(source)
    for scan in scans:
        destination = tmp_path / scan.stem
        destination.mkdir()
        image, metadata = normalize_scan(scan, destination)
        assert metadata["normalization"]
        if scan.source.name == "alpha.png":
            assert np.all(np.asarray(image) == 255)
        else:
            np.testing.assert_array_equal(np.asarray(image)[0, :, 0], [0, 128, 255])


def test_cli_run_converts_tiff_and_jpeg_and_can_resume(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    first = Image.new("RGB", (140, 80), "white")
    second = Image.new("RGB", (150, 90), "ivory")
    first.save(source / "book.tiff", save_all=True, append_images=[second])
    first.save(source / "scan.jpg")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({
        name: {"roi_fraction": [0.1, 0.1, 0.9, 0.9], "headlines_fraction": [0.4]}
        for name in ["book_page0001", "book_page0002", "scan"]
    }), encoding="utf-8")
    output = tmp_path / "output"
    args = Namespace(input_dir=source, output_dir=output, pages=None, overrides=overrides)
    assert run(args) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["selected_scans"] == summary["processed_scans"] == summary["draft_lines"] == 3
    with (output / "line_index.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["source_frame"] for row in rows] == ["1", "2", "1"]
    for row in rows:
        assert (output / row["normalized_png"]).exists()
        assert (output / row["image_path"]).exists()
    stamps = {path: path.stat().st_mtime_ns for path in output.rglob("*.png")}
    assert run(args) == 0
    assert {path: path.stat().st_mtime_ns for path in stamps} == stamps
    normalized = output / rows[0]["normalized_png"]
    Image.new("RGB", (140, 80), "black").save(normalized)
    assert run(args) == 1
    assert "changed" in json.loads((output / "summary.json").read_text(encoding="utf-8"))["errors"][0]["error"]


def test_bad_scan_is_reported_while_valid_inputs_finish(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    (source / "bad.tif").write_bytes(b"broken scan")
    Image.new("RGB", (120, 60), "white").save(source / "good.bmp")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"good": {"action": "review_only"}}), encoding="utf-8")
    output = tmp_path / "output"
    assert run(Namespace(input_dir=source, output_dir=output, pages=None, overrides=overrides)) == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["selected_scans"] == 2
    assert summary["processed_scans"] == 1
    assert len(summary["errors"]) == 1
    assert (output / "pages/good/normalized.png").exists()


def test_bare_numeric_names_keep_suffix_page_selection():
    paths = [Path("0003.jpg"), Path("0007.tif")]
    assert select_pages(paths, "7") == [paths[1]]


def test_flexible_collection_overrides_apply_after_conversion(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGB", (120, 60), "white").save(source / "EAP272_1_2_11_0001.JPG")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"EAP272-1-2-11_0001": {"action": "review_only"}}), encoding="utf-8")
    output = tmp_path / "output"
    assert run(Namespace(input_dir=source, output_dir=output, pages=None, overrides=overrides)) == 0
    page = json.loads((output / "pages/EAP272_1_2_11_0001/page.json").read_text(encoding="utf-8"))
    assert page["status"] == "review_only"
    assert page["normalized_png"] == "normalized.png"


def test_converted_page_publication_retries_a_transient_windows_lock(tmp_path, monkeypatch):
    source = tmp_path / "inputs"
    source.mkdir()
    Image.new("RGB", (120, 60), "white").save(source / "scan.jpg")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"scan": {"action": "review_only"}}), encoding="utf-8")
    original_rename = Path.rename
    attempts = []

    def retry_once(path, target):
        if path.name.startswith(".scan_"):
            attempts.append(path)
            if len(attempts) == 1:
                raise PermissionError("temporary Windows file lock")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", retry_once)
    output = tmp_path / "output"
    assert run(Namespace(input_dir=source, output_dir=output, pages=None, overrides=overrides)) == 0
    assert len(attempts) == 2
    assert (output / "pages/scan/normalized.png").exists()


def test_archival_regions_keep_slanted_ink_and_number_in_reading_order(tmp_path):
    from manuscripts.segment_collection import verify_crop

    width, height = 320, 226
    ink = np.full((height, width), 242, dtype=np.uint8)
    for y in (30, 60, 139, 170):
        for column in range(30, 280, 12):
            shear = round((column - width / 2) * 0.08)
            ink[y + shear:y + shear + 5, column:column + 9] = 30
            ink[y + shear - 5:y + shear, column + 3:column + 6] = 30
    source = tmp_path / "archival.png"
    Image.fromarray(ink).save(source)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(source, output, {
        "archival_scan": True, "skew_degrees": 4.57,
        "regions": [
            {"roi_fraction": [0.06, 0.05, 0.94, 0.40], "headlines_fraction": [32 / height, 62 / height]},
            {"roi_fraction": [0.06, 0.53, 0.94, 0.91], "headlines_fraction": [141 / height, 172 / height]},
        ],
    }, {})
    assert record["status"] == "draft_segmented"
    assert [line["region"] for line in record["lines"]] == [1, 1, 2, 2]
    assert [line["line_id"] for line in record["lines"]] == [f"archival_line{i:02d}" for i in range(1, 5)]
    rgb = Image.fromarray(ink).convert("RGB")
    total_ink = 0
    for line in record["lines"]:
        crop = output / line["file"]
        verify_crop(rgb, crop, line)
        with Image.open(crop) as image:
            total_ink += np.count_nonzero(np.asarray(image)[:, :, 0] == 30)
    assert total_ink == np.count_nonzero(ink == 30)


def test_saved_guide_does_not_apply_to_a_different_scan(tmp_path):
    scan = tmp_path / "scan.png"
    Image.new("RGB", (120, 60), "white").save(scan)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(scan, output, {"archival_scan": True, "guide_source_sha256": "stale"}, {})
    assert record["status"] == "review_only"
    assert not record["lines"]
    assert "different source" in record["flags"][0]


def test_line_headlines_handles_negative_correlation_peaks_without_stop_iteration():
    # Profile with low periodic contrast where correlation peaks are <= 0
    profile = np.array([10, 10, 11, 10, 10, 11, 10, 10, 11, 10, 10, 10] * 5, dtype=float)
    positions, pitch = line_headlines(profile, 1000)
    assert positions
    assert pitch is not None


def test_uncertain_layout_page_falls_back_to_review_only(tmp_path):
    path = tmp_path / "blank_cover.png"
    # Uniform dark wooden cover
    Image.new("RGB", (120, 80), (30, 30, 30)).save(path)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(path, output, {}, {})
    assert record["status"] == "review_only"
    assert "Layout detection uncertain" in record["flags"][0]


@pytest.mark.parametrize("protect_ink", [False, True])
def test_two_leaf_manuscript_segments_both_leaves(tmp_path, protect_ink):
    path = tmp_path / "two_leaves.png"
    pixels = np.full((400, 600, 3), 25, dtype=np.uint8)
    # Top leaf (paper at 200, ink lines at 60)
    pixels[30:170, 80:520] = 200
    for y in [55, 77, 99, 121, 143]:
        for x in range(100, 500, 25):
            pixels[y:y+4, x:x+18] = 60
    # Bottom leaf
    pixels[230:370, 80:520] = 200
    for y in [255, 277, 299, 321, 343]:
        for x in range(100, 500, 25):
            pixels[y:y+4, x:x+18] = 60
    Image.fromarray(pixels).save(path)
    output = tmp_path / "page"
    output.mkdir()
    record = export_page(path, output, {"protect_line_ink": protect_ink}, {})
    assert record["status"] == "draft_segmented"
    assert len(record["lines"]) == 10
    assert [line["line_id"] for line in record["lines"]] == [
        f"two_leaves_line{i:02d}" for i in range(1, 11)
    ]


def test_touching_color_chart_and_ruler_are_excluded_on_dark_bed():
    pixels = np.full((320, 280, 3), 28, dtype=np.uint8)
    # Warm lokta folio on dark studio bed
    pixels[40:280, 70:245] = (215, 200, 170)
    # Touching Kodak high-chroma calibration chart on the left edge (x=0..72)
    pixels[15:230, 0:72] = (220, 220, 220)
    pixels[25:85, 5:65] = (210, 35, 35)
    pixels[95:155, 5:65] = (30, 180, 50)
    pixels[165:220, 5:65] = (30, 75, 210)
    # Touching half-length white metric ruler on the right edge (x=243..265)
    pixels[90:240, 243:265] = (235, 235, 235)
    # Six body handwriting lines inside the folio
    for y in (70, 102, 134, 166, 198, 230):
        pixels[y:y + 4, 92:225] = (55, 45, 38)
        for x in range(96, 222, 16):
            pixels[y + 4:y + 11, x:x + 8] = (55, 45, 38)
    image = Image.fromarray(pixels)
    x0, y0, x1, y1 = _rough_region(image)
    assert 60 <= x0 <= 90 and x1 <= 245
    assert 35 <= y0 <= 60 and y1 <= 280
    layout, _, _, headlines, _ = archival_layout(image, {})
    assert len(headlines) == 6
    assert layout["roi"][0] >= 70 and layout["roi"][2] <= 245


def test_warm_oil_stain_and_uneven_lighting_preserve_faint_ink_lines():
    height, width = 260, 320
    yy, xx = np.mgrid[0:height, 0:width]
    vignette = 1.0 - 0.42 * (((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2) * 0.5
    base = np.stack([
        np.full((height, width), 220.0),
        np.full((height, width), 205.0),
        np.full((height, width), 175.0),
    ], axis=2) * vignette[:, :, None]
    # Strong warm yellow-amber oil stain across lines 2-4
    stain = ((xx - 155) ** 2 / 45 ** 2 + (yy - 125) ** 2 / 38 ** 2) < 1.0
    base[stain] = base[stain] * np.array([0.96, 0.88, 0.48])
    pixels = np.clip(base, 0, 255).astype(np.uint8)
    # Faint sepia ink lines extending into vignetted left/right margins
    for y in (45, 78, 111, 144, 177, 210):
        pixels[y:y + 4, 30:290] = np.clip(pixels[y:y + 4, 30:290].astype(np.int16) - 42, 0, 255).astype(np.uint8)
        for x in range(34, 286, 15):
            pixels[y + 4:y + 10, x:x + 7] = np.clip(
                pixels[y + 4:y + 10, x:x + 7].astype(np.int16) - 40, 0, 255
            ).astype(np.uint8)
    layout, _, _, headlines, _ = archival_layout(Image.fromarray(pixels), {})
    assert len(headlines) == 6


def test_marginal_vertical_signature_is_excluded_from_horizontal_text_band():
    pixels = np.full((260, 400, 3), 225, dtype=np.uint8)
    # Narrow vertical signature ("sahi") in outer left margin separated by a wide blank gutter
    pixels[75:155, 22:34] = 45
    # Six horizontal body lines on the right main block
    for y in (42, 72, 102, 132, 162, 192):
        pixels[y:y + 4, 105:365] = 45
        for x in range(110, 360, 16):
            pixels[y + 4:y + 11, x:x + 8] = 45
    layout, _, _, headlines, _ = archival_layout(Image.fromarray(pixels), {})
    assert len(headlines) == 6
    assert layout["roi"][0] > 60


def test_archival_skewed_gap_path_avoids_splitting_straddling_strokes():
    height, width = 90, 120
    gray = np.full((height, width), 235, dtype=np.uint8)
    offsets = np.rint((np.arange(width) - (width - 1) / 2) * 0.08).astype(np.int32)
    for col in range(width):
        off = offsets[col]
        gray[22 + off:29 + off, col] = 40
        gray[54 + off:61 + off, col] = 40
    # Tall descender hanging from upper line and ascender rising from lower line
    for col in range(20, 25):
        off = offsets[col]
        gray[29 + off:41 + off, col] = 40
    for col in range(75, 80):
        off = offsets[col]
        gray[39 + off:54 + off, col] = 40
    boundary, crossing = gap_path(gray, 0, width, 24, 56, 150, offsets=offsets)
    assert crossing == 0
    assert np.all(boundary[20:25] >= 41 + offsets[20:25])
    assert np.all(boundary[75:80] <= 39 + offsets[75:80])


