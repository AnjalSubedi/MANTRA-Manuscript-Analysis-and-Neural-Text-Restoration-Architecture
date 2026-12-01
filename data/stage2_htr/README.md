# Stage 2 HTR data

The reviewed release is `releases/label_review_v1/`, containing matching
`manifests/`, `vocab/` and `reports/` folders.

Status: active release `label_review_v1`; all final release QA passed.

Use the paths in `configs/stage2_data_synth100k.yaml`. The flat `manifests/`,
`vocab/` and `reports/` folders contain earlier snapshots. Never mix a release's
manifests with a different character mapping.

The release contains 100,000 images (79,243 training, 12,649 validation and
8,108 test), 97 label characters plus CTC blank, and disjoint font holdouts.
Images are resized to height 64; width is unlimited and inversion is disabled
in the current configuration.

From the project root, default validation commands follow the configured paths:

```powershell
python src/stage2_htr/build_htr_manifest.py
python src/stage2_htr/build_charset.py
python src/stage2_htr/inspect_dataset.py --num-samples 32
python src/stage2_htr/inspect_dataset.py --check-all
```

The full release check also has four partition reports under
`outputs/label_verification_2026-10-27/loader_shards/`. Its aggregate binds the
100,000 checked records to the exact manifest and metadata hashes.

See [label verification and its limits](../../docs/development/label_review_release.md).

## Real manuscript lines

The local `manuscript_lines/segmentation_v4/` folder contains draft segmentation.
Open `pages.csv` for the review status and overview of each source scan, or
`lines.csv` for the crop index. Under `manuscripts/<catalogue_id>/pages/<page_id>/`,
`page.json` records the source, crop coordinates and flags. `page_review.jpg`
shows the cuts on the scan, and `line_contact_sheet.jpg` shows the crops in order.
An isolated set of pages is marked for manual layout where the scan does not
support a confident continuous body segmentation.

Build the real-line dataset under `data/stage2_htr/manuscript_lines/`. Save the
reviewed crops in `crops/<catalogue_id>/` and the experiment's `train.csv`,
`val.csv`, and `test.csv` in `manifests/`. Use the columns from the manuscript
pilot to keep the training and evaluation data compatible.

```csv
line_id,image_path,text,width,height,document,split
```

Use a unique `line_id`, a project-relative `image_path`, and the catalogue ID in
`document`. Record the original crop dimensions in pixels. The `text` is the
reviewed line transcription, preserving the spelling, vowel marks, conjuncts,
punctuation, and spacing specified by the transcription policy. Keep the source
scan, folio, crop location, and any uncertain readings in the alignment records
so each label can be checked against the original.

Assign splits by manuscript before fitting a model. Keep all pages, alternate
captures, and related documents from a known shared hand in the same split. Use
`Manuscript/Collection/Inventory.txt` to check the catalogue IDs and source files.

## Crop approval

The active real-line release lives in the local `manuscript_lines/approval_v2/`
folder (`approved_pairs.csv`, `approval_ledger.csv`, `summary.json`, review
sheets, pixel-verified replacement crops, and audit tools). It carries forward
the 312 earlier approvals from `manuscript_lines/approval_v1/` and expands
verified coverage to 1,151 distinct line–transcription pairs across 67
manuscripts. The manifest records the exact published or previously reviewed
text for each approved crop, along with earlier pilot assignments in
`previous_pilot_split`; newly approved rows remain unassigned until the
manuscript-level research split is locked.

Rebuild and verify the v2 manifest from its saved evidence:

```bash
python -B data/stage2_htr/manuscript_lines/approval_v2/review_tools/publish.py
python -B data/stage2_htr/manuscript_lines/approval_v2/review_tools/verify_release.py
```

The earlier v1 ledger can be reproduced with:

```bash
python src/manuscripts/evaluate_approval.py
```
