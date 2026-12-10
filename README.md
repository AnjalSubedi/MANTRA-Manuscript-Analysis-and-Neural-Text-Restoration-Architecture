# MANTRA

**Manuscript Analysis and Neural Text Restoration Architecture**

[![Tests](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml/badge.svg)](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-HTR-EE4C2C?logo=pytorch&logoColor=white)
![Verified Lines](https://img.shields.io/badge/verified%20lines-2%2C005%20%2F%20108%20docs-2EA043)
![Best Unseen CER](https://img.shields.io/badge/unexposed%20CER-19.42%25-0E7490)

MANTRA is a research framework for **diplomatic handwritten text recognition (HTR)** and **evidence-guided neural text restoration** on historical Old Nepali manuscripts written in Devanagari. Rather than normalizing historical orthography into modern spelling, the pipeline preserves original vowel signs (*mātrās*), *reph*, *virāma*, conjuncts, numerals, and *daṇḍa* punctuation, and checks candidate text edits against surviving line-image ink before accepting or referring them to a scholar.

---

## Architecture & Pipeline

1. **Archival Preprocessing & Pixel-Exact Line Segmentation ([`src/manuscripts/`](src/manuscripts/))**
   - Handles dark scan beds, touching colour bars and rulers, warm stains, vignetting, faint sepia ink on *lokta* paper, marginal signatures, and skewed lines.
   - Exports non-resampled, SHA-256-verified line crops (`approval_v2`).
2. **Synthetic & Curated Historical Datasets ([`data/README.md`](data/README.md))**
   - **MANTRA-Synth100k (`label_review_v1`):** `100,000` shaped Devanagari line images (`79,243` train / `12,649` val / `8,108` test) with strict disjoint font holdouts and full pixel/label QA.
   - **Verified Old Nepali Corpus (`research_v1`):** **`2,005` verified line–transcription pairs across `108` manuscripts**, partitioned into manuscript-grouped splits (`1,447` train / `249` val / `309` test, including `294` unexposed held-out test lines across `19` unseen manuscripts and a `23`-line pilot slice).
3. **Diplomatic HTR Training & Decoding ([`src/stage2_htr/`](src/stage2_htr/), [`scripts/`](scripts/))**
   - Pure-PyTorch **PP-OCRv6 Small + NRTR Guided-CTC + Devanagari Orthographic Auxiliary Head** (`3.03M` inference params; auxiliary branches are dropped at test time).
   - Evaluates three training paradigms across seeds `42, 43, 44`: variable-width **CRNN–CTC** baseline (`1.18M` params), **Synth100k** pretraining (`1.26%` Synth100k Val CER), and **cross-language real handwritten transfer** from open Sanskrit PP-OCRv6 weights (`18,990` eGangotri lines) with Weight EMA, differential backbone LR, `scribe_v2` historical augmentations, selective 1-bit halftone descreening, and a strictly train-only 5-gram Devanagari character LM.
4. **Uncertainty Triage & Visual Span Verification ([`src/stage3_verify/`](src/stage3_verify/), [`docs/research/methodology_revision.md`](docs/research/methodology_revision.md))**
   - Clusters disputed beam-search hypotheses into Devanagari *akṣara* units, prioritizes uncertain lines for human inspection, and scores candidate edits with forced-alignment CTC ink log-likelihood (`ACCEPT`, `RETAIN`, or `REFER`).

---

## Key Results

### Historical HTR Benchmark (`research_v1`, Mean ± Std Across Seeds `42, 43, 44`)

All LM hyperparameters (`beam_width=16`, `alpha=0.5`, `beta=0.2`, `real_weight=0.75`) and model selection were tuned strictly on `val.csv`, leaving `test_unexposed` untouched until final evaluation.

| Model & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `crnn_finetune` (Greedy Baseline) | `34.95% ± 0.27%` | `44.88% ± 0.06%` | `48.58% ± 0.09%` | — | `32.75% ± 0.49%` |
| `ppocr_plain` (Synth100k, Greedy) | `23.59% ± 0.01%` | `32.45% ± 0.10%` | `35.23% ± 0.11%` | `82.91%` | `20.79% ± 0.54%` |
| `ppocr_generic_aux` (Synth100k, Greedy) | `23.32% ± 0.04%` | `32.53% ± 0.18%` | `35.27% ± 0.29%` | — | `21.29% ± 1.13%` |
| `ppocr_ortho` (Synth100k, Greedy) | `23.26% ± 0.06%` | `32.72% ± 0.35%` | `35.41% ± 0.39%` | `83.36%` | `20.65% ± 0.44%` |
| `ppocr_ortho` + `beam_lm_descreen` | `20.85% ± 0.17%` | `25.46% ± 0.23%` | `29.48% ± 0.34%` | `31.83%` | `18.67% ± 0.27%` |
| `ppocr_ortho` (3-seed ens) + `beam_lm_descreen` | `20.46%` | `25.15%` | `29.13%` | **`31.62%`** | `18.65%` |
| `ppocr_ortho_v2` (EMA + `scribe_v2`) + `beam_lm_descreen` | `21.73% ± 0.08%` | `25.89% ± 0.09%` | `30.12% ± 0.20%` | `32.34%` | `20.60% ± 0.39%` |
| `ppocr_sanskrit_ortho` (Main, Greedy + Descreen) | `16.12% ± 0.12%` | `21.69% ± 0.17%` | `25.17% ± 0.18%` | `33.24%` | `15.11% ± 0.13%` |
| `ppocr_sanskrit_ortho` (3-seed ens, Greedy + Descreen) | `15.90%` | `21.28%` | `24.63%` | `32.97%` | **`14.80%`** |
| **`ppocr_sanskrit_ortho` (Main) + `beam_lm_descreen`** | **`14.70% ± 0.14%`** | **`19.42% ± 0.06%`** *(17.13% norm)* | **`22.66% ± 0.14%`** | `32.16%` | `14.91% ± 0.27%` |
| **`ppocr_sanskrit_ortho` (3-seed ens) + `beam_lm_descreen`** | `14.78%` | `19.49%` *(17.20% norm)* | `22.74%` | `32.25%` | `14.88%` |

- **Diplomatic Mark Retention (`ppocr_sanskrit_ortho` + LM on `test_unexposed` vs. `CRNN–CTC`):** All mātrās `65.1% → 86.6%`, upper mātrās `46.8% → 76.1%`, lower mātrās `41.7% → 72.7%`, virāma `44.6% → 75.3%`, nasal modifiers `11.9% → 48.4%` (`4.1×`), and digits `43.0% → 81.2%`.
- **Standout Unseen Manuscripts (`test_unexposed` + LM):** `EAP760_1_3_35` (`7.69%`), `EAP760_1_3_16` (`8.57%`), `DNA_0014_0046` (`8.85%`), `DNA_0002_0066` (`12.57%`), and `K_0625_0039` (`13.53%`).
- **Published Metrics & Detailed Breakdown:** [HTR Transfer & LM Summary](results/htr/transfer_and_lm_summary.md) · [Raw JSON](results/htr/transfer_and_lm_results.json) · [Early CRNN Pilot](results/crnn_ctc/metrics.json) · [Project Handoff](docs/MANTRA_HANDOFF.md)

### Uncertainty Triage & Visual Span Verification (`val.csv` Proof-of-Concept)

Evaluated strictly on `val.csv` (`249` lines across `15` manuscripts) on top of frozen `ppocr_sanskrit_ortho` + 5-gram LM (`test_unexposed` kept untouched):

- **Recoverable Span Ceiling:** `14.54%` top-1 (`ppocr_sanskrit_ortho_seed42`) → **`13.19%`** Top-5 whole-line oracle (`+197` edits) → **`11.81%`** Disputed *Akṣara*-Span Stitched Oracle (`+367` edits recoverable across `862` spans).
- **Review Workload Triage:** `3-Seed Disagreement` captures **`45.1%`** of all errors by reviewing the top `30%` most uncertain lines (`1.7×` over the length baseline).
- **Document-Grouped 5-Fold Cross-Fit CTC Verifier:** Achieves `AUROC = 0.605` across `1,209` natural candidate spans (`+48` net edits saved at best net threshold) and **blocks `100.0%` (`180` retained, `1` referred, `0` accepted)** of `181` synthetic confusable hallucinations injected onto originally correct spans. See [Verification PoC Summary](results/verification/val_poc_summary.md) and [JSON](results/verification/val_poc_results.json).

### External Recognizer Comparison (`12`-Model Historical Devanagari Benchmark)

Evaluated on shared crops (`16` dev, `23` pilot test, `19` Sanskrit lines) before domain fine-tuning:

| Recognizer | Dev CER | Pilot Test CER | Test excl. Royal Grant | Sanskrit CER |
| --- | ---: | ---: | ---: | ---: |
| Old Nepali TrOCR Large (Heidelberg comparator)* | **13.53%** | **14.38%** | **29.87%** | 36.36% |
| Old Nepali TrOCR Base | 18.27% | 22.91% | 49.60% | 43.09% |
| Sanskrit PP-OCRv6 Small (output layer adapted on 78 lines) | 35.11% | 37.29% | 68.53% | 41.97% |
| FLAME Sanskrit CRNN–CTC | 34.96% | 44.82% | 73.87% | **29.39%** |
| MANTRA CRNN–CTC (early 78-line fine-tune) | 62.73% | 68.73% | 83.20% | 89.29% |
| Devanagari PP-OCRv5 Mobile | 68.92% | 67.47% | 96.00% | 63.89% |

*\*Source-overlap audit documents exposure of the Royal Land Grant in Sarawgi et al.'s research materials; see [`docs/research/recognizer_evaluation.md`](docs/research/recognizer_evaluation.md).*

![Character error rate comparison across 12 recognizers on historical Old Nepali and Sanskrit manuscripts](docs/research/recognizer_cer.svg)

---

## Local Dataset Layout

Large scans, line images, and model weights are Git-ignored. See [`data/README.md`](data/README.md) for the local workspace index:

| Dataset | Local Path | Contents |
| --- | --- | --- |
| **Verified Old Nepali Lines** | `data/verified_manuscript_lines/` | `2,005` SHA-256-verified PNGs (`images/<document>/`) + `manifest.csv` + `research_v1` splits |
| **Canonical Real-Line Ledger** | `data/stage2_htr/manuscript_lines/approval_v2/` | `approved_pairs.csv`, `approval_ledger.csv`, review sheets, and audit scripts |
| **MANTRA-Synth100k (Manifests)** | `data/stage2_htr/releases/label_review_v1/` | Active `100,000`-line manifests (`htr_{train,val,test}.csv`) and charset |
| **MANTRA-Synth100k (Images)** | `data/stage1_synthetic/` | Rendered PNGs, fonts, source corpora, and `releases/label_review_v1/` |
| **Raw Manuscript Archive** | `Manuscript/Collection/` | `119` organized documents (`inventory.json`, scans, diplomatic editions) |
| **Checkpoints & Run Artifacts** | `outputs/stage2_htr/` · `outputs/stage3_verify/` | Trained weights (`best.pt`), cached 5-gram LM, and offline HTML dashboards |

---

## Quick Start

### 1. Environment & Test Suite

Python 3.10+ (verified on Python 3.13):

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m playwright install chromium
python -m pytest -q
```

### 2. Archival Segmentation & Dataset Export

```bash
python -m src.manuscripts.segment_collection \
  --overrides configs/manuscripts/collection.json \
  --output-dir outputs/segmentation_run

python -m src.manuscripts.export_verified_dataset
```

### 3. Training, Decoding, and Verification

```bash
# Train CRNN baseline or PP-OCRv6 models using configs/
python -B scripts/run_stage2_suite.py --experiments ppocr_sanskrit_ortho --seeds 42 43 44 --init-from path/to/model.safetensors

# Evaluate main checkpoint with selective halftone descreening + train-only 5-gram LM
python -B src/stage2_htr/evaluate.py \
  --checkpoint outputs/stage2_htr/pulled_ppocr_v2/ppocr_transfer_v2/ppocr_sanskrit_ortho_seed42/best.pt \
  --output-dir outputs/stage2_htr/eval_out \
  --descreen-halftone --decoder beam --beam-width 16 \
  --lm-path outputs/stage2_htr/lm/devanagari_char5_train_only.pkl \
  --lm-alpha 0.5 --lm-beta 0.2 --lm-real-weight 0.75

# Reproduce multi-source ensemble evaluation and validation span-verification PoC
python -B scripts/run_stage2_4_eval.py
python -B scripts/run_stage3_1_poc.py --arm ppocr_sanskrit_ortho
```

---

## Repository Structure

```text
MANTRA/
├── configs/                  # Synthetic generation, segmentation overrides, and training configs
├── data/                     # Local dataset guide (data/README.md); binaries are Git-ignored
├── docs/                     # Documentation index (docs/README.md) & technical handoff
├── experiments/
│   ├── manuscript_pilot/     # Fixed pilot split, crop geometry, and replay scripts
│   └── recognizer_selection/ # 12-model external benchmark & overlap audit
├── results/
│   ├── crnn_ctc/             # Early CRNN–CTC baseline histories
│   ├── htr/                  # PP-OCRv6 transfer, ablation, and 5-gram LM summaries
│   └── verification/         # Validation-split triage & CTC verifier PoC metrics
├── scripts/                  # Training suite runner, Kaggle orchestration, LM eval, and PoC demo
├── src/
│   ├── manuscripts/          # Layout analysis, skew-aware segmentation, and verified exporter
│   ├── stage1_dataset/       # Synthetic Devanagari corpus cleaning, rendering, and QA
│   ├── stage2_htr/           # CRNN, PP-OCRv6 Small + Ortho/GTC, Weight EMA, LM, and beam decoder
│   └── stage3_verify/        # Akshara unit alignment, CTC forced scorer, triage, and verifier
└── tests/                    # Automated CPU test suite (148 passing tests)
```

---

## Documentation & Rights

- **[Documentation Index](docs/README.md)** — methodology, segmentation guide, split specs, and training guides.
- **[Project Handoff & Checksums](docs/MANTRA_HANDOFF.md)** — complete run inventory, SHA-256 checkpoint hashes, and experimental protocol.
- **Archival Rights:** Raw scans and diplomatic editions (including *Documenta Nepalica* and British Library Endangered Archives Programme collections) remain local under each archive's reuse terms; published manifests track SHA-256 hashes without redistributing restricted imagery.
