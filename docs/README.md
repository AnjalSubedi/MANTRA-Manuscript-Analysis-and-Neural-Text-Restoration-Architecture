# MANTRA Documentation

Central index for architecture notes, dataset specifications, training guides, and research evaluations.

## Start Here
- [Project Handoff & Roadmap](MANTRA_HANDOFF.md) — current verified line counts, Stage 2 benchmarks, checkpoints, fingerprints, and Stage 3 roadmap.
- [Dataset Finder](../data/README.md) — exact local paths for `MANTRA-Synth100k`, verified manuscript lines, raw archival scans, and exports.

## Research & Methodology
- [Primary Recognizer Evaluation](research/recognizer_evaluation.md) — 12-model Old Nepali and Sanskrit benchmark, overlap audit, and architecture selection.
- [Methodology Revision](research/methodology_revision.md) — evidence-guided LLM span restoration design, ablations, and evaluation metrics.
- [Manuscript Dataset Sources](research/manuscript_dataset_sources.md) — archival shortlist, Documenta Nepalica, British Library EAP, and access terms.
- [Nepali Dataset Sources](research/nepali_dataset_sources.md) — Nepali handwriting, word-crop, and printed transfer resources.

## Manuscript Segmentation & Real Data
- [Manuscript Line Segmentation](manuscript_segmentation.md) — archival image preprocessing, polygon extraction, collection overrides, and dataset export.
- [Stage 2 HTR Data & Approval Guide](../data/stage2_htr/README.md) — `approval_v2` verification workflow and real-line manifest schema.
- [Research Split v1](stage2_htr/research_split_v1.md) — locked manuscript-grouped train/val/test partitions across all 2,005 verified lines.

## Stage 1 Synthetic Data (`MANTRA-Synth100k`)
- [Data Workflows](stage1_synthetic/data_workflows.md) — end-to-end synthetic generation, font holdouts, and manifest publication.
- [Dataset Design](stage1_synthetic/stage1_dataset_design.md) · [Dataset Schema](stage1_synthetic/dataset_schema.md)

## Stage 2 HTR Training & Deployment
- [Kaggle Stage 2 Guide](stage2_htr/kaggle_stage2_guide.md) — Kaggle dataset packaging, Stage A synthetic pretraining, and 3-seed Stage B fine-tuning/ablation suite.
