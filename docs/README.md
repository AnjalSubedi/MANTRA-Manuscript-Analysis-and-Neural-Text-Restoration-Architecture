# MANTRA Documentation

Central index for architecture notes, dataset specifications, training guides, and research evaluations.

## Start Here
- [Project Handoff & Roadmap](MANTRA_HANDOFF.md) — current verified line counts, checkpoints, fingerprints, and remaining milestones.
- [Dataset Finder](../data/README.md) — exact local paths for `MANTRA-Synth100k`, verified manuscript lines, raw archival scans, and exports.

## Research & Methodology
- [Primary Recognizer Evaluation](research/recognizer_evaluation.md) — 12-model Old Nepali and Sanskrit benchmark, overlap audit, and PP-OCRv6 Small recommendation.
- [Methodology Revision](research/methodology_revision.md) — evidence-guided LLM span restoration design, ablations, and evaluation metrics.
- [Manuscript Dataset Sources](research/manuscript_dataset_sources.md) — archival shortlist, Documenta Nepalica, British Library EAP, and access terms.
- [Nepali Dataset Sources](research/nepali_dataset_sources.md) — Nepali handwriting, word-crop, and printed transfer resources.

## Manuscript Segmentation & Real Data
- [Manuscript Line Segmentation](manuscript_segmentation.md) — archival image preprocessing, polygon extraction, collection overrides, and dataset export.
- [Stage 2 HTR Data & Approval Guide](../data/stage2_htr/README.md) — `approval_v2` verification workflow and real-line manifest schema.

## Stage 1 Synthetic Data (`MANTRA-Synth100k`)
- [Data Workflows](stage1_synthetic/data_workflows.md) — end-to-end synthetic generation, font holdouts, and manifest publication.
- [Dataset Design](stage1_synthetic/stage1_dataset_design.md) · [Dataset Schema](stage1_synthetic/dataset_schema.md)
- [Phase 3 Text Cleaning](stage1_synthetic/phase3_text_cleaning.md) · [Phase 3 Cleaning Summary](stage1_synthetic/phase3_cleaning_summary.md) · [Final Label Merge Report](stage1_synthetic/stage1_all_merge_report.md)
- [Phase 4 Synthetic Image Generation](stage1_synthetic/phase4_synthetic_image_generation.md) · [Render Quality Summary](stage1_synthetic/render_quality_summary_stage1_all_final.md)

## Stage 2 HTR Pipeline & Baselines
- [CRNN–CTC Results](stage2_htr/crnn_ctc_results.md) — synthetic test and manuscript fine-tuning pilot results.
- [CRNN–CTC Training Guide](stage2_htr/crnn_ctc_training.md) — training, checkpoint resumption, Kaggle packaging, and fine-tuning.
- [Phase 2.1 Manifests](stage2_htr/stage2_phase2_1_htr_manifest.md) · [Phase 2.2 Charset](stage2_htr/stage2_phase2_2_charset.md) · [Phase 2.3 Dataset Loader](stage2_htr/stage2_phase2_3_dataset_loader.md)

## Quality Audits & Maintenance
- [Label-Review Release (`label_review_v1`)](development/label_review_release.md)
- [Devanagari Rendering Quality Audit](development/rendering_quality_audit.md)
- [Review Fixes & Maintenance Log](development/review_fixes.md)
