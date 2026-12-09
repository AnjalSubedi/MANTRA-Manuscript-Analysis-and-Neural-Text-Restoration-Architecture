# MANTRA

**Manuscript Analysis and Neural Text Restoration Architecture**

[![Tests](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml/badge.svg)](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-HTR-EE4C2C?logo=pytorch&logoColor=white)
![Verified Manuscript Lines](https://img.shields.io/badge/verified%20manuscript%20lines-2%2C005%20%2F%20108%20docs-2EA043)

MANTRA is a research framework for **diplomatic handwritten text recognition (HTR)** and **evidence-guided neural restoration** of historical Old Nepali manuscripts written in Devanagari. Unlike modern OCR pipelines that normalize away historical orthography, MANTRA preserves original spelling, vowel marks (*mātrās*), *reph*, *virāma*, conjuncts, numerals, and punctuation (*daṇḍa*), while studying whether checking language-model suggestions against surviving ink reduces harmful edits and reviewer effort.

---

## Research Pipeline

1. **Archival Image Processing & Pixel-Exact Line Segmentation ([`src/manuscripts/`](src/manuscripts/))**
   - Handles dark scan beds, touching colour charts and rulers, warm oil stains, studio vignetting, faint sepia ink on fibrous *lokta* paper, marginal signatures, and skewed lines.
   - Exports non-resampled, SHA-256-verified line crops with cryptographic release audits (`approval_v2`).
2. **Synthetic Pretraining & Curated Historical Data ([`data/README.md`](data/README.md))**
   - **MANTRA-Synth100k (`label_review_v1`):** 100,000 shaped Devanagari line images (79,243 train / 12,649 val / 8,108 test) with strict disjoint font holdouts across splits and full pixel/loader QA.
   - **Verified Old Nepali Manuscript Corpus (`approval_v2`):** **2,005 distinct physical line–transcription pairs across 108 manuscripts** (surpassing the 2,000-pair working milestone).
3. **Stage 2 Recognizer & Decoding Pipeline ([`src/stage2_htr/`](src/stage2_htr/), [`scripts/`](scripts/))**
   - **Matched baseline:** 3-seed variable-width **CRNN–CTC** (`1.18M` params) pretrained on `MANTRA-Synth100k` and fine-tuned on `research_v1`.
   - **Main Stage 2 recognizer:** Pure-PyTorch **PP-OCRv6 Small + Devanagari Orthographic Auxiliary Head + NRTR Guided-CTC** (`3.03M` inference params), pretrained on `MANTRA-Synth100k` (`1.26%` Val CER) and fine-tuned across 3 seeds (`42, 43, 44`) on `research_v1` with matched ablations (`ppocr_plain`, `ppocr_generic_aux`).
   - **Post-recognition decoding & scan recovery:** Automatic 1-bit halftone descreening (`AN102_VELVO_1926`: `83.36% -> 31.92%` CER) paired with CTC prefix beam search and a strictly train-only interpolated 5-gram Devanagari character LM.
   - **Next milestone (Stage 3):** Ink-conditioned LLM span proposer + visual verifier ([`docs/research/methodology_revision.md`](docs/research/methodology_revision.md)).

---

## Key Results

### Stage 2 HTR Benchmark (`research_v1`, 3-Seed Mean ± Std Across `42, 43, 44`)

Evaluated on locked manuscript-grouped `research_v1` splits (`1,447` train / `249` val / `309` test, `294` unexposed held-out lines across `19` unseen manuscripts, and `23`-line pilot slice):

| Arm & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `crnn_finetune` (Greedy Raw Baseline) | `34.95% ± 0.27%` | `44.88% ± 0.06%` | `48.58% ± 0.09%` | — | `32.75% ± 0.49%` |
| `ppocr_plain` (Greedy Raw) | `23.59% ± 0.01%` | `32.40% ± 0.16%` | `35.14% ± 0.19%` | `82.91%` | `20.79% ± 0.54%` |
| `ppocr_generic_aux` (Greedy Raw) | `23.32% ± 0.04%` | `32.53% ± 0.18%` | `35.27% ± 0.29%` | — | `21.29% ± 1.13%` |
| `ppocr_ortho` (Main Model, Greedy Raw) | `23.26% ± 0.06%` | `32.76% ± 0.37%` | `35.46% ± 0.39%` | `83.36%` | `20.65% ± 0.44%` |
| `ppocr_plain` + `beam_lm_descreen` | `21.25% ± 0.14%` | `25.50% ± 0.21%` | `29.61% ± 0.39%` | `31.77%` | `19.84% ± 0.57%` |
| `ppocr_ortho` + `beam_lm_descreen` | `20.85% ± 0.17%` | `25.46% ± 0.21%` | `29.48% ± 0.33%` | `31.92%` | `18.67% ± 0.27%` |
| **`ppocr_ortho` (3-seed ensemble) + `beam_lm_descreen`** | **`20.46%`** | **`25.17%`** | **`29.14%`** | **`31.80%`** | **`18.65%`** |

Stage A synthetic pretraining (`ppocr_synth_seed42`, 12 epochs) reached **`1.26%` Val CER** (`55.62%` exact lines on `12,649` Synth100k validation lines) vs. CRNN–CTC's `2.02%`. Details, diplomatic mark retention, and checkpoint hashes: [Project Handoff](docs/MANTRA_HANDOFF.md) · [Kaggle Stage 2 Guide](docs/stage2_htr/kaggle_stage2_guide.md) · [Early CRNN pilot metrics](results/crnn_ctc/metrics.json) · [Pilot reproduction](experiments/manuscript_pilot/README.md)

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
| **Verified Old Nepali Lines (browsable export)** | `data/verified_manuscript_lines/` | 2,005 SHA-256-verified PNGs organized as `images/<document>/` + `manifest.csv` |
| **Canonical Real-Line Audit & Ledger** | `data/stage2_htr/manuscript_lines/approval_v2/` | `approved_pairs.csv`, `approval_ledger.csv`, review sheets, and verification scripts |
| **MANTRA-Synth100k (HTR manifests & charset)** | `data/stage2_htr/releases/label_review_v1/` | Active 100,000-line split manifests (`htr_{train,val,test}.csv`) and 97-char vocabulary |
| **MANTRA-Synth100k (source PNGs & release)** | `data/stage1_synthetic/` | Active PNGs, fonts, source corpora, and `releases/label_review_v1/` |
| **Raw Manuscript Archive** | `Manuscript/Collection/` | 119 organized documents (`inventory.json`, scans, diplomatic transcriptions, PDF editions) |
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

### 3. Train and Evaluate Stage 2 HTR

Uses the locked `research_v1` and `label_review_v1` configs in [`configs/`](configs/):

```bash
python -B scripts/run_stage2_suite.py --experiments crnn_finetune --seeds 42 43 44
python -B scripts/run_stage2_suite.py --experiments ppocr_ortho ppocr_plain ppocr_generic_aux --seeds 42 43 44 --init-from outputs/stage2_htr/pulled_synth/ppocr_synth/ppocr_synth_seed42/best.pt
python -B src/stage2_htr/evaluate.py --checkpoint outputs/stage2_htr/pulled_ppocr_real/ppocr_research_v1/ppocr_ortho_seed42/best.pt --output-dir outputs/stage2_htr/eval_out --descreen-halftone --decoder beam --beam-width 16 --lm-path outputs/stage2_htr/lm/devanagari_char5_train_only.pkl --lm-alpha 0.5 --lm-beta 0.2 --lm-real-weight 0.75
```

See [Kaggle Stage 2 Guide](docs/stage2_htr/kaggle_stage2_guide.md) and [Project Handoff](docs/MANTRA_HANDOFF.md) for Kaggle packaging, offline dashboards, and checkpoint checksums.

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
├── scripts/                        # Stage 2 suite runner, Kaggle entry/monitor, dashboard & LM decoding eval
└── tests/                          # Automated CPU test suite (140 tests across segmentation, Stage 1, Stage 2)
```

---

## Documentation & Reproducibility

- **[Documentation Index](docs/README.md)** — full map of methodology, dataset specs, training guides, and audits.
- **[Project Handoff & Roadmap](docs/MANTRA_HANDOFF.md)** — current verified counts, experimental status, checksums, and next steps.
- **Archival Rights:** Raw manuscript scans and scholarly diplomatic editions (including *Documenta Nepalica* and British Library Endangered Archives Programme items) remain local and respect each archive's reuse terms; published manifests record exact SHA-256 hashes for full reproducibility without redistributing restricted imagery.
