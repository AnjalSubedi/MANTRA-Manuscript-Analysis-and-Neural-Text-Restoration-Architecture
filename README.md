# MANTRA

**Manuscript Analysis and Neural Text Restoration Architecture**

[![Tests](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml/badge.svg)](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-HTR-EE4C2C?logo=pytorch&logoColor=white)
![Verified Manuscript Lines](https://img.shields.io/badge/verified%20manuscript%20lines-1%2C888%20%2F%20104%20docs-2EA043)

MANTRA is a research framework for **diplomatic handwritten text recognition (HTR)** and **evidence-guided neural restoration** of historical Old Nepali manuscripts written in Devanagari. Unlike modern OCR pipelines that normalize away historical orthography, MANTRA preserves original spelling, vowel marks (*mātrās*), *reph*, *virāma*, conjuncts, numerals, and punctuation (*daṇḍa*), while studying whether checking language-model suggestions against surviving ink reduces harmful edits and reviewer effort.

---

## Research Pipeline

1. **Archival Image Processing & Pixel-Exact Line Segmentation ([`src/manuscripts/`](src/manuscripts/))**
   - Handles dark scan beds, touching colour charts and rulers, warm oil stains, studio vignetting, faint sepia ink on fibrous *lokta* paper, marginal signatures, and skewed lines.
   - Exports non-resampled, SHA-256-verified line crops with cryptographic release audits (`approval_v2`).
2. **Synthetic Pretraining & Curated Historical Data ([`data/README.md`](data/README.md))**
   - **MANTRA-Synth100k (`label_review_v1`):** 100,000 shaped Devanagari line images (79,243 train / 12,649 val / 8,108 test) with strict disjoint font holdouts across splits and full pixel/loader QA.
   - **Verified Old Nepali Manuscript Corpus (`approval_v2`):** **1,888 distinct physical line–transcription pairs across 104 manuscripts** (progressing toward a 2,000-pair working target).
3. **Line Recognition & Image-Checked LLM Span Verification ([`src/stage2_htr/`](src/stage2_htr/), [`experiments/`](experiments/))**
   - **In-house baseline:** Variable-width CRNN–CTC trained on `MANTRA-Synth100k` and fine-tuned on historical manuscripts.
   - **12-model historical recognizer benchmark:** Controlled evaluation of TrOCR, PP-OCRv6, CRNN–CTC, HTR-VT, Tesseract, and VLMs on identical Old Nepali and Sanskrit line crops with documented source-overlap auditing.
   - **Next recognizer & restoration study:** End-to-end **PP-OCRv6 Small** (with Devanagari orthographic auxiliary supervision) paired with an ink-conditioned LLM span verifier.

---

## Key Results

### In-House CRNN–CTC Baseline

| Checkpoint | Evaluation Set | Lines | CER | Exact Lines |
| --- | --- | ---: | ---: | ---: |
| Synthetic baseline (epoch 10) | Held-out `MANTRA-Synth100k` test | 8,108 | **0.79%** | 5,773 |
| Synthetic baseline (epoch 10) | Held-out Old Nepali manuscript pilot | 23 | 76.51% | 0 |
| Manuscript fine-tuned (78 real lines) | Same Old Nepali manuscript pilot | 23 | **68.73%** | 0 |

Details: [CRNN–CTC results](docs/stage2_htr/crnn_ctc_results.md) · [Machine-readable metrics](results/crnn_ctc/metrics.json) · [Pilot reproduction](experiments/manuscript_pilot/README.md)

### 12-Model Historical Devanagari Benchmark (Selected Highlights)

Evaluated on identical shared crops (16 Old Nepali dev, 23 Old Nepali pilot test, 19 Sanskrit transfer lines):

| Recognizer | Dev CER | Pilot Test CER | Test excl. Royal Grant | Sanskrit CER |
| --- | ---: | ---: | ---: | ---: |
| Old Nepali TrOCR Large (Heidelberg comparator)* | **13.53%** | **14.38%** | **29.87%** | 36.36% |
| Old Nepali TrOCR Base | 18.27% | 22.91% | 49.60% | 43.09% |
| Sanskrit PP-OCRv6 Small (output layer adapted on 78 lines) | 35.11% | 37.29% | 68.53% | 41.97% |
| FLAME Sanskrit CRNN–CTC | 34.96% | 44.82% | 73.87% | **29.39%** |
| MANTRA CRNN–CTC (fine-tuned baseline) | 62.73% | 68.73% | 83.20% | 89.29% |
| Devanagari PP-OCRv5 Mobile | 68.92% | 67.47% | 96.00% | 63.89% |

*\*Source-overlap audit documents exposure of the Royal Land Grant in Sarawgi et al.'s research materials; see the non-Grant column and full 12-model analysis in [`docs/research/recognizer_evaluation.md`](docs/research/recognizer_evaluation.md).*

![Character error rate comparison across 12 recognizers on historical Old Nepali and Sanskrit manuscripts](docs/research/recognizer_cer.svg)

---

## Where to Find Datasets (Local Workspace)

Large scans, line images, and model weights are Git-ignored. See [`data/README.md`](data/README.md) for the complete local dataset index.

| Dataset | Local Path | Contents |
| --- | --- | --- |
| **Verified Old Nepali Lines (browsable export)** | `data/verified_manuscript_lines/` | 1,888 SHA-256-verified PNGs organized as `images/<document>/` + `manifest.csv` |
| **Canonical Real-Line Audit & Ledger** | `data/stage2_htr/manuscript_lines/approval_v2/` | `approved_pairs.csv`, `approval_ledger.csv`, review sheets, and verification scripts |
| **MANTRA-Synth100k (HTR manifests & charset)** | `data/stage2_htr/releases/label_review_v1/` | Active 100,000-line split manifests (`htr_{train,val,test}.csv`) and 97-char vocabulary |
| **MANTRA-Synth100k (source PNGs & release)** | `data/stage1_synthetic/` | Active PNGs, fonts, source corpora, and `releases/label_review_v1/` |
| **Raw Manuscript Archive** | `Manuscript/Collection/` | 114 organized documents (`inventory.json`, scans, diplomatic transcriptions, PDF editions) |
| **Trained Checkpoints & Export ZIPs** | `outputs/crnn_ctc/` · `outputs/dataset_exports/` | Saved CRNN checkpoints (`best.pt`), Kaggle-ready synthetic ZIP, and curated reports |

---

## Quick Start

### 1. Install & Verify Environment

Use Python 3.10+ (tested on Python 3.13):

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m playwright install chromium
python -m pytest -q
```

### 2. Segment Archival Manuscripts & Export Verified Lines

```bash
# Segment archival collection scans using per-page layout overrides
python -m src.manuscripts.segment_collection \
  --overrides configs/manuscripts/collection.json \
  --output-dir outputs/segmentation_run

# Export approval_v2 verified pairs into one clean per-document folder
python -m src.manuscripts.export_verified_dataset
```

### 3. Inspect, Train, and Evaluate Stage 2 HTR

Uses the active `label_review_v1` release configured in [`configs/stage2_data_synth100k.yaml`](configs/stage2_data_synth100k.yaml):

```bash
python src/stage2_htr/inspect_dataset.py --num-samples 32
python src/stage2_htr/train.py --device auto --output-dir outputs/crnn_ctc/baseline
python src/stage2_htr/evaluate.py --checkpoint outputs/crnn_ctc/baseline/best.pt --output-dir outputs/crnn_ctc/test
```

See the [training guide](docs/stage2_htr/crnn_ctc_training.md) for checkpoint resumption, Kaggle GPU packaging, and manuscript fine-tuning.

---

## Repository Structure

```text
MANTRA/
├── configs/                        # Synthetic data, archival segmentation overrides, and training YAML/JSON
├── data/                           # Dataset index (data/README.md) & local Stage 1/Stage 2 data (Git-ignored)
├── docs/                           # Complete documentation index (docs/README.md) & project handoff
├── experiments/
│   ├── manuscript_pilot/           # Fixed 117-line pilot split, crop geometry, and reproduction recipe
│   └── recognizer_selection/       # 12-model benchmark, source-overlap audit, and correction diagnostics
├── results/crnn_ctc/               # Published CRNN–CTC aggregate metrics and epoch histories
├── src/
│   ├── manuscripts/                # Archival layout analysis, line segmentation, approval, and export tools
│   ├── stage1_dataset/             # Synthetic Devanagari corpus cleaning, rendering, and QA pipeline
│   └── stage2_htr/                 # CRNN–CTC architecture, CTC decoding, data loader, training, and evaluation
└── tests/                          # Automated CPU test suite (120 tests across segmentation, Stage 1, Stage 2)
```

---

## Documentation & Reproducibility

- **[Documentation Index](docs/README.md)** — full map of methodology, dataset specs, training guides, and audits.
- **[Project Handoff & Roadmap](docs/MANTRA_HANDOFF.md)** — current verified counts, experimental status, checksums, and next steps.
- **Archival Rights:** Raw manuscript scans and scholarly diplomatic editions (including *Documenta Nepalica* and British Library Endangered Archives Programme items) remain local and respect each archive's reuse terms; published manifests record exact SHA-256 hashes for full reproducibility without redistributing restricted imagery.
