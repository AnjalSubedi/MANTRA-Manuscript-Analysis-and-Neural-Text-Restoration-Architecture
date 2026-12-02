# Manuscript line segmentation

MANTRA's archival segmentation pipeline extracts pixel-exact line crops from historical Devanagari manuscript scans while excluding dark scan beds, calibration targets, rulers, stains, and marginal signatures.

## Archival preprocessing and extraction

The core modules in [`src/manuscripts/`](../src/manuscripts/) provide:

- **`archive_layout.py`:** Warm-stain-resistant paper luminance and Gaussian flat-field normalization (handling yellow/amber oil stains, vignetting, and faint sepia ink on fibrous *lokta*), 4-border dark-bed detection with high-chroma calibration-chart suppression, 2-pass appendage trimming for touching rulers/colour bars, outer marginal vertical signature filtering, and single-line folio support.
- **`segment_lines.py`:** Scan normalization (PNG, JPEG, TIFF, BMP, WebP, JPEG 2000, multipage frame expansion, EXIF orientation, 16-bit grayscale scaling), skew-aware dynamic-programming `gap_path` routing with vertical-stroke straddle penalties, and non-resampled polygon cropping with white exterior fill.
- **`segment_collection.py`:** Collection-level orchestration using `Manuscript/Collection/inventory.json` and per-page layout overrides (`configs/manuscripts/collection.json`), verifying source/crop hashes and exporting numbered page reviews and contact sheets.
- **`export_verified_dataset.py`:** Builds a clean, self-contained `data/verified_manuscript_lines/` directory (`manifest.csv` + `images/<document>/<line_id>.png`) from `approval_v2/approved_pairs.csv` with per-file SHA-256 verification.

## Segment a manuscript collection

Run collection segmentation from the repository root using the shared collection overrides:

```bash
python -m src.manuscripts.segment_collection \
  --overrides configs/manuscripts/collection.json \
  --output-dir outputs/segmentation_run
```

To target specific catalogue IDs (for example, a new intake batch), pass `--documents`:

```bash
python -m src.manuscripts.segment_collection \
  --overrides configs/manuscripts/collection.json \
  --documents EAP760_1_2_3 EAP760_1_2_8 \
  --output-dir outputs/segmentation_subset
```

For a standalone directory of scans, call `src/manuscripts/segment_lines.py` directly:

```bash
python src/manuscripts/segment_lines.py \
  --input-dir path/to/scans \
  --output-dir outputs/segmentation_standalone
```

Repeating a run verifies source and output hashes before reusing completed pages. Use a fresh `--output-dir` whenever changing inputs, overrides, or segmentation code.

## Review and export verified pairs

Proposed crops are visually audited against scholarly diplomatic editions before entering the canonical dataset (`data/stage2_htr/manuscript_lines/approval_v2/approved_pairs.csv`). Once published, export the browsable training layout:

```bash
python -B data/stage2_htr/manuscript_lines/approval_v2/review_tools/verify_release.py
python -m src.manuscripts.export_verified_dataset
```

See also: [Dataset Finder](../data/README.md) · [Stage 2 HTR Data Guide](../data/stage2_htr/README.md) · [Manuscript Sources](research/manuscript_dataset_sources.md)
