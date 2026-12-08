# MANTRA Datasets

Quick index to every local dataset in the workspace. Large images, raw scans, and model checkpoints are Git-ignored and stay local.

| Dataset | Local path | Size / Count | Purpose |
| --- | --- | --- | --- |
| **Verified Old Nepali Manuscript Lines (ready to browse / train)** | `data/verified_manuscript_lines/` | **2,005 line PNGs** across **108 manuscripts** (`manifest.csv` + `images/<document>/`) | Clean per-manuscript export built from `approval_v2/approved_pairs.csv` |
| **Locked Stage 2 Research Splits (`research_v1`)** | `data/verified_manuscript_lines/splits/research_v1/` | **1,447 train / 249 val / 309 test** (`294` unexposed test, `64` archival groups, `103`-char unified vocab) | Manuscript- and hand-grouped splits + leakage/CTC audit (`python -m src.manuscripts.build_research_splits`) |
| **Real-Line Approval & Audit Source of Truth** | `data/stage2_htr/manuscript_lines/approval_v2/` | `approved_pairs.csv` (2,005 verified) · `approval_ledger.csv` (3,224 reconciled) | Full provenance, review sheets, recrop/recovery geometry, and cryptographic verifier |
| **MANTRA-Synth100k — Stage 2 HTR Manifests & Charset** | `data/stage2_htr/releases/label_review_v1/` | **100,000 lines** (79,243 train / 12,649 val / 8,108 test) · 97 chars + blank | Active synthetic training release configured in `configs/stage2_data_synth100k.yaml` |
| **MANTRA-Synth100k — Stage 1 Images & Source Release** | `data/stage1_synthetic/` | 100,000 active PNGs + 382 quarantine audit PNGs, fonts, source text, `releases/label_review_v1/` | Source images and generation inputs for `MANTRA-Synth100k` |
| **MANTRA-Synth100k — Packaged Kaggle ZIP** | `outputs/dataset_exports/` | `MANTRA_Synth100k_label_review_v1.zip` (2.8 GB) · `MANTRA_Research_v1_RealLines.zip` (228 MB) · `MANTRA_Synthetic_Review_Pack.zip` | Ready-to-upload archives for Kaggle GPU Stage 2 pretraining & `research_v1` fine-tuning ([guide](../docs/stage2_htr/kaggle_stage2_guide.md)) |
| **Raw Historical Manuscripts & Editions** | `Manuscript/Collection/` | **119 documents** (`inventory.json`, scans, diplomatic transcriptions, PDF editions) | Original source scans and scholarly editions; raw intakes live in `Manuscript/Source ZIPs/` and `Manuscript/Discoveries/` |
| **Printed Devanagari Pilot Sample** | `data/printed_pilot/heidata_egokei/` | 1 page + ALTO XML (21 lines) | Exploratory printed Devanagari transfer check |
| **Pilot Fine-Tuning Split & Saved Checkpoints** | `outputs/crnn_ctc/` | 78 train / 16 val / 23 test lines + `phase5_kaggle_results/phase5/best.pt` + `phase7_manuscript_finetune/run/best.pt` | Reproduced CRNN–CTC baseline and manuscript fine-tuning pilot |

## Regenerate the clean verified dataset view

Whenever `approval_v2/approved_pairs.csv` is updated, refresh `data/verified_manuscript_lines/` with SHA-256 verification:

```bash
python -m src.manuscripts.export_verified_dataset
```

## Verify canonical release integrity

```bash
python -B data/stage2_htr/manuscript_lines/approval_v2/review_tools/verify_release.py
python src/stage2_htr/inspect_dataset.py --num-samples 32
```

See also: [Stage 1 synthetic README](stage1_synthetic/README.md) · [Stage 2 HTR README](stage2_htr/README.md) · [Project handoff](../docs/MANTRA_HANDOFF.md)
