# MANTRA Documentation

Central index for architecture notes, dataset specifications, training guides, and published evaluation summaries.

## Start Here
- [Project Handoff & Roadmap](MANTRA_HANDOFF.md) — current verified line counts, model benchmarks, checkpoint SHA-256 hashes, and active roadmap.
- [Dataset Finder](../data/README.md) — local paths for synthetic line images, verified manuscript crops, raw scans, and exports.

## Benchmark Results
- [HTR Transfer & LM Evaluation Summary](../results/htr/transfer_and_lm_summary.md) ([JSON](../results/htr/transfer_and_lm_results.json)) — PP-OCRv6 Synth100k vs. Sanskrit transfer, Weight EMA, halftone descreening, and 5-gram LM results across `research_v1`.
- [Validation Span Verification PoC Summary](../results/verification/val_poc_summary.md) ([JSON](../results/verification/val_poc_results.json)) — *akṣara* oracle ceilings, uncertainty triage curves, and document-grouped 5-fold CTC visual verifier evaluation on `val.csv`.

## Research & Methodology
- [Primary Recognizer Evaluation](research/recognizer_evaluation.md) — 12-model Old Nepali and Sanskrit benchmark, overlap audit, and architecture selection.
- [Methodology Revision](research/methodology_revision.md) — evidence-guided LLM span restoration design, ablations, and evaluation metrics.
- [Manuscript Dataset Sources](research/manuscript_dataset_sources.md) — archival shortlist, Documenta Nepalica, British Library EAP, and access terms.
- [Nepali Dataset Sources](research/nepali_dataset_sources.md) — Nepali handwriting, word-crop, and printed transfer resources.

## Manuscript Segmentation & Datasets
- [Manuscript Line Segmentation](manuscript_segmentation.md) — archival image preprocessing, polygon extraction, collection overrides, and dataset export.
- [HTR Data & Approval Guide](../data/stage2_htr/README.md) — `approval_v2` verification workflow and real-line manifest schema.
- [Research Split v1](stage2_htr/research_split_v1.md) — locked manuscript-grouped train/val/test partitions across all 2,005 verified lines.
- [Synthetic Data Workflows](stage1_synthetic/data_workflows.md) · [Dataset Design](stage1_synthetic/stage1_dataset_design.md) · [Dataset Schema](stage1_synthetic/dataset_schema.md)

## Training & Deployment
- [Kaggle Training Guide](stage2_htr/kaggle_stage2_guide.md) — Kaggle dataset packaging, synthetic pretraining, and 3-seed real-line fine-tuning workflows.
