# MANTRA project handoff

**Snapshot on 10 December 2026** · Project folder `D:/MANTRA`

MANTRA stands for Manuscript Analysis and Neural Text Restoration Architecture. The research target is diplomatic transcription of historical Old Nepali manuscripts written in Devanagari. MANTRA turns scans into line images, recognizes the writing, and aims to help an editor resolve uncertain passages while preserving historical spelling, punctuation, numerals, matras, virama, and conjuncts. Sanskrit is an auxiliary transfer task. The proposed language-model study addresses how to suggest and verify a reading when the recognizer is uncertain.

| Workstream | Current position |
| --- | --- |
| Synthetic training data | The reviewed MANTRA-Synth100k release passed full image and loader QA. The active release is `label_review_v1`. |
| Real manuscript data | **2,005 verified line and transcription pairs across 108 manuscripts** locked into manuscript-grouped `research_v1` (`1,447` train / `249` val / `309` test, `294` unexposed). |
| Stage 2 Baseline (`CRNN–CTC`) | **Complete** (`3` seeds `42/43/44` on Kaggle T4): `34.95% ± 0.27%` Val CER, `44.88% ± 0.06%` `test_unexposed` CER (`48.58%` macro). |
| Stage 2 Main Model (`PP-OCRv6 Small`, Sanskrit Transfer) | **Complete**: Stage A Synth100k reached **`1.26%`** Val CER (`55.62%` exact lines); 3-seed Synth100k fine-tune (`ppocr_ortho`) + halftone descreening + 5-gram LM reached **`25.46% ± 0.23%`** (`25.15%` ens) `test_unexposed` CER; 3-seed real Sanskrit MIDF transfer (`ppocr_sanskrit_ortho`) + Weight EMA + `scribe_v2` + descreening + train-only 5-gram char LM dropped `test_unexposed` CER to **`19.42% ± 0.06%`** (`17.13%` norm CER, `22.66%` macro CER, `14.70%` `val`, `14.91%` `pilot_test_23`), boosting mātrā retention to **`86.3%`** (`86.6%` ens) and virāma retention to **`75.5%`**. |
| Verification PoC (`val.csv`) | **Complete** (`249` `val` lines, `test_unexposed` untouched): Top-1 `14.54%` → Stitched *akṣara*-span oracle **`11.81%`** (`+367` recoverable edits); 3-seed disagreement captures **`45.1%`** of errors at `30%` review budget; document-grouped 5-fold CTC visual verifier achieves `AUROC = 0.605` (`+48` net edits saved) and blocks **`100.0%`** (`180` retained / `1` referred / `0` accepted) of `181` synthetic confusable hallucinations. |
| Strongest measured external comparator | Sarawgi’s Old Nepali TrOCR Large checkpoint used by the Heidelberg demo. It scored **14.38%** on the 23-line pilot and **29.87%** when the source-exposed Royal Land Grant was omitted. |
| Main paper question (Stage 3 — Active Next) | Can checking LLM suggestions against the manuscript image reduce harmful edits at a fixed review workload? Whole-line CTC reranking and review allocation have been tested in a pilot. The Stage 3 ink-conditioned span proposer/verifier, calibration, damaged-text study, and expert review remain the next active research phase. |

## Resume in a new workspace

Open the existing `D:/MANTRA` folder on the same machine and start with this file. On another machine, make a private copy of the working tree, including its local Git history, staged edits, and untracked project files. Preserve the relative layout of `Manuscript/`, `data/`, and `outputs/`. Some prior run configurations and scan indexes store absolute paths. Verify and update those paths if the project root changes.

A fresh GitHub clone supplies published code and aggregate results. The active datasets, latest crop approvals, and model checkpoints are Git-ignored local files. Copy these paths to reproduce the current state.

| Local material | What to keep |
| --- | --- |
| Manuscript sources | [Manuscript/Collection](../Manuscript/Collection/) (119 documents with inventory, scans, catalogue cards, and diplomatic transcriptions), plus raw intakes under `Manuscript/Source ZIPs/`, `Manuscript/Discoveries/`, and `Manuscript/Untranscribed_Downloads/`. |
| Verified real-line export | `data/verified_manuscript_lines/` contains a clean per-manuscript copy of all **2,005 verified PNGs** (`images/<document>/`) plus `manifest.csv` and `summary.json`, reproducible via `python -m src.manuscripts.export_verified_dataset`. See [Dataset Finder](../data/README.md). |
| Crop review & audit trail | [The manuscript line workspace](../data/stage2_htr/manuscript_lines/) includes `segmentation_v4`, `segmentation_intake_2026-12-01_roi`, `segmentation_gayalal_2026-12-02`, `segmentation_discoveries_2026-12-02`, `segmentation_wave9_2026-12-03`, both approval ledgers, review sheets, replacement and recovered images, and the v2 audit scripts. |
| Active synthetic release | [Stage 1 release](../data/stage1_synthetic/releases/label_review_v1/) with the referenced PNGs under [Stage 1 images](../data/stage1_synthetic/images/) (100,000 active + 382 quarantine PNGs; orphan pre-repair PNGs removed), plus [Stage 2 manifests and vocabulary](../data/stage2_htr/releases/label_review_v1/). Keep the Stage 1 fonts and text inputs if reproducing generation. |
| Synthetic transfer copy | [Dataset exports](../outputs/dataset_exports/) contains the verified Synth100k ZIP (~2.82 GB) and synthetic review pack. |
| CRNN checkpoints and run inputs | [Kaggle baseline output](../outputs/crnn_ctc/phase5_kaggle_results/phase5/) contains `best.pt`, `last.pt`, and `metrics.json`. [Manuscript fine-tuning](../outputs/crnn_ctc/phase7_manuscript_finetune/) contains its manifests, vocabulary, configs, scores, and `run/best.pt`. The manifests also reference the crops in `phase6_nepali_manuscripts` and `phase6_royal_land_grant`. |
| Model comparisons and reports | [Recognizer outputs](../outputs/recognizer_selection/) contains model-specific predictions, pinned checkpoints, transfer probes, and publication overlap evidence. [Curated reports](../outputs/reports/) consolidates the archive shortlists, Excel request lists, and verification summaries. |

Connect GitHub and Kaggle under the desired account if needed. The completed Phase 5 job is recoverable from its local outputs. The original Kaggle job ID and private dataset ID are in the metadata files. The single-process trainer uses one CUDA device. Keep account credentials outside the handoff and project files. [Kernel metadata](../outputs/crnn_ctc/phase5_kaggle_job/kernel-metadata.json) · [Dataset metadata](../outputs/crnn_ctc/phase5_kaggle_dataset/dataset-metadata.json)

Paste this into the first message in the new workspace.

```text
Read docs/MANTRA_HANDOFF.md for the state of MANTRA. Check the local working
tree and the approval_v2 manifest before changing code or data. Continue from
the manuscript review and grouped split planning. Reuse the saved synthetic
release, CRNN baselines, and recognizer benchmark. Keep the new MANTRA
recognizer and the evidence-guided LLM experiment as distinct research tests,
and preserve the pilot results and source overlap records.
```

## GitHub and the local working tree

| Milestone / Ref | Snapshot | Contents |
| --- | --- | --- |
| Phase 5 Kaggle CRNN run | `a281921` | Exact code revision used for the completed Kaggle synthetic training run. |
| Published CRNN pilot | `8468885` | CRNN trainer and evaluator, published synthetic and manuscript pilot results, reproducible pilot crop geometry and configuration. [Published CRNN results](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/blob/8468885f9c4f36b7bc5b08f3672081d736bfcc8b/docs/stage2_htr/crnn_ctc_results.md) |
| 12-model benchmark | `3bbab8f` | 12-model historical recognizer benchmark scripts, aggregate JSON, figure, and report. [Benchmark snapshot](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/tree/3bbab8f) |
| `main` (active) | Current tip | Unified `main` branch with upgraded archival segmentation (`archive_layout.py`, `segment_lines.py`), Gayālāl EAP760 overrides, unified verified dataset exporter (`export_verified_dataset.py`), documentation index, and 120 passing CPU tests. |

The repository has been consolidated onto a single clean `main` branch; temporary scrape caches, obsolete pre-release flat manifest copies, and 55,803 orphan pre-repair synthetic PNGs have been cleared while preserving all active datasets, checkpoints, `Manuscript/`, and `approval_v2` records. [Repository layout](../README.md) · [Dataset Finder](../data/README.md) · [Local ignore rules](../.gitignore)

## Synthetic data and code maintenance

### MANTRA-Synth100k

- Stage 1 cleans source text, merges corpus-derived and authored coverage labels, and renders shaped Devanagari line images using Chromium canvas. It includes Nepali and Sanskrit material and targeted coverage of historical forms, danda, names, dates, numerals, and difficult character combinations. Image degradation simulates scan conditions such as faded ink, background variation, blur, and paper texture. The dataset design and generator settings are separate from the counts in the actual release. [Dataset design](stage1_synthetic/stage1_dataset_design.md) · [Data workflows](stage1_synthetic/data_workflows.md)
- The active release contains **79,243 train**, **12,649 validation**, and **8,108 test** images. There are **97 text characters plus CTC blank** (expanded dynamically to **104 classes** when fine-tuning on `research_v1`). Validation fonts are Biryani and Jaldi. Test fonts are Mukta and Noto Serif Devanagari. Training uses eight other fonts. Fallback stays within the assigned split. [Active Stage 2 synthetic config](../configs/stage2_data_synth100k_ppocr.yaml) · [Dataset Schema](stage1_synthetic/dataset_schema.md)
- An earlier repair and content audit quarantined **191 labels (382 variants)**, added 382 independently authored replacements in the same split counts, and re-rendered **11,580 affected images** while preserving split membership. The full export checked 100,000 PNGs, 100,000 label roundtrips, and hashes. [Export verification](../outputs/reports/archive_metadata/synth100k_export_summary.json) · [Synthetic review pack](../outputs/dataset_exports/MANTRA_Synthetic_Review_Pack.zip)

### Stage 2 manifests and loader

The manifest and dataset pipeline (`src/stage2_htr/build_htr_manifest.py`, `build_charset.py`, `dataset.py`, `transforms.py`, `collate.py`) validates required fields, split isolation, font holdouts, character coverage, PNG decoding, automatic 1-bit halftone descreening (`is_halftone_dithered` / `descreen_halftone_image`), and width-bucketed collation with optional `pad_to_multiple=64` to bound dynamic shape caches on GPU.

## CRNN–CTC implementation and results

CTC stands for Connectionist Temporal Classification. It lets the model learn to map an image's column features to text when the dataset supplies a line transcription. The loss sums over allowed alignments. Adjacent repeated targets need an additional blank time step. Greedy decoding collapses repeated frame predictions and removes CTC blanks. The trainer computes each line's valid length from its resized width before padding. The model uses four convolution and pooling blocks, a packed two-layer bidirectional LSTM, and a character classifier. Its width stride is four. [Model](../src/stage2_htr/model.py) · [CTC implementation](../src/stage2_htr/ctc.py)

| Phase | Work completed |
| --- | --- |
| 1. Verify inputs | Reused the Stage 2 loader. Checked mixed image widths, Unicode roundtrips, recorded split counts, and the available CTC steps. [Input check](../outputs/crnn_ctc/phase1_2026-11-27/input_checks.json) |
| 2. Build the CRNN | Wired the CNN, bidirectional LSTM, and character classifier to return log probabilities and the valid time steps for each original resized width. [Model](../src/stage2_htr/model.py) |
| 3. Add CTC and evaluation | Implemented target feasibility checks, greedy decoding, and CER. Tests cover repeated characters and padded frames. Mixed-width forward and backward checks run on CPU. [CTC tests](../tests/stage2_htr/test_ctc.py) |
| 4. Overfit a tiny batch | A fixed four-line CPU run dropped CTC loss from 12.2270 to 0.0087 and reached zero CER at step 375. The check saved and reloaded a checkpoint for prediction comparison. [Smoke report](../outputs/crnn_ctc/phase4_2026-11-27/report.json) |
| 5. Train on synthetic data | Completed ten epochs on Kaggle with a Tesla T4. The run performed 4,953 optimizer batches per epoch at batch size 16, or 49,530 updates in total. Epoch 10 produced the best validation CER of **2.02%**. [Kaggle run metrics](../outputs/crnn_ctc/phase5_kaggle_results/phase5/metrics.json) · [Kaggle Stage 2 guide](stage2_htr/kaggle_stage2_guide.md) |
| 6. Evaluate the synthetic checkpoint | Scored the synthetic test set, the Royal Land Grant, seven additional Nepali documents, and one separate Sanskrit page. The EAP review inspected predictions on unlabeled crops. |
| 7. Fine-tune on real manuscripts | Initialized from the synthetic best checkpoint, used a fresh AdamW optimizer, and trained on 78 lines from four manuscripts. The training labels added three vocabulary characters while preserving existing class IDs. The 16-line Kirtipur petition selected epoch 24. [Fine-tuning setup](../outputs/crnn_ctc/phase7_manuscript_finetune/) |

### Phase 6 diagnostic with the synthetic checkpoint

| Evaluation | Lines scored | CER | Interpretation |
| --- | ---: | ---: | --- |
| Held-out Synth100k | 8,108 | **0.79%** | 3,669 edits across 462,726 reference code points. 5,773 exact lines. |
| Royal Land Grant, full diagnostic | 17 | 75.70% | Heading, 15 recto body lines, and a reverse endorsement. |
| Seven other Nepali documents | 103 of 116 | 96.15% | 13 candidate lines lacked reliable scoring references or had seal or watermark issues. |
| Same seven documents, straightened | 103 of 116 | 96.36% | Straightening offered no pooled improvement on these lines. |
| FLAME Sanskrit transfer page | 19 | 96.01% | Separate Sanskrit diagnostic. |
| EAP review crops | 0 of 12 | — | 12 unlabeled images received predictions for visual inspection. |

Synthetic accuracy and historical handwriting accuracy measure different domains. The Grant was easier for these runs than several other pilot documents. Differences in handwriting, scan quality, line selection, and source exposure can affect its score. The evaluations did not isolate a single cause. [Phase 6 verification](../outputs/crnn_ctc/phase6_verification_2026-11-27.json) · [Royal Land Grant diagnostics](../outputs/crnn_ctc/phase6_royal_land_grant/) · [Seven-document scores and straightening comparison](../outputs/crnn_ctc/phase6_nepali_manuscripts/summary.json)

### Phase 7 matched fine-tuning pilot

| Manuscript | Role | Lines | Synthetic checkpoint CER | Fine-tuned CER |
| --- | --- | ---: | ---: | ---: |
| Kirtipur petition | Validation | 16 | 95.54% | 62.73% |
| Royal Land Grant | Test | 14 | 70.89% | 62.12% |
| Summons to salt traders | Test | 7 | 91.50% | 86.23% |
| Ghee receipt | Test | 2 | 83.59% | 77.34% |
| Pooled test | Test | 23 | **76.51%** | **68.73%** |

The matched test went from **915 to 822 edits across 1,196 reference code points**, a reduction of **7.78 percentage points**. Eighteen lines improved, four worsened, and one tied. Both checkpoints produced zero exact test lines. This Grant subset contains the first 14 body lines, so the 17-line diagnostic has a different denominator. The 78 training lines come from `E_1448_0015`, `L_0922_0002`, `Tsum_0001_0019`, and `Tsum_0001_0023`. Reserve new grouped manuscripts for confirmatory tests. [Published results and replay recipe](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/blob/8468885f9c4f36b7bc5b08f3672081d736bfcc8b/docs/stage2_htr/crnn_ctc_results.md) · [Pilot split and source audit](../experiments/recognizer_selection/data_audit.json)

## Manuscript collection and line approval

### Archive intake and organization

The consolidated inventory has **119 manuscript documents**, expanding from the initial 74-document corpus (`55` earlier + `19` National Archives intake documents) with **6 additional Nepali manuscripts** (`2026-12-01` intake), **12 Gayālāl Family Papers (`EAP760_*`, `2026-12-02` intake)**, **14 Cisāpānī Gaḍhī documents**, **6 Mustang (`Kingdom of Lo`: `MHR 154`, `MHR 230`, `MHR 45`, `MHR 229`, `MHR 272`, `MHR 165`) documents**, the **Joshi Family Decree (`JOSHI_1862_ADARSA22`)**, and **2 *Ancient Nepal* No. 102 documents (`AN102_VELVO_1926`, `AN102_CNAS_444`)**, plus four printed editions in a separate review group. [Collection inventory](../Manuscript/Collection/inventory.json) · [Intake verification](../outputs/reports/archive_metadata/manuscript_intake_2026-11-30_verification.json)

Archive research covered National Archives records and request lists, Documenta Nepalica editions and facsimiles, British Library EAP catalogue candidates, and Nepali manuscript images from Penn and Commons. The pilot also checked separate transfer resources, including FLAME Sanskrit and AnciDev, and investigated modern Nepali word crops and detection data. The local printed Devanagari pilot retrieved one heiDATA page and its ALTO XML with 21 nonempty lines (`data/printed_pilot/heidata_egokei/`). Some boxes clip upper marks, so the printed sample requires review before training. Sarawgi's restricted manuscript dataset request was declined on copyright grounds. Published papers, public evaluation references, and released checkpoints supply the comparisons available to MANTRA. Track scan and edition rights independently for new acquisitions and exports. [Manuscript source research](research/manuscript_dataset_sources.md) · [Nepali source research](research/nepali_dataset_sources.md) · [Printed sample inspection](../data/printed_pilot/heidata_egokei/inspection_report.json) · [Archive and catalogue reports](../outputs/reports/)

The existing shortlist and request lists are consolidated in `outputs/reports/` as starting points for new intake. Check their catalogue IDs against the consolidated inventory before requesting scans. [30-document shortlist](../outputs/reports/MANTRA_30_Document_Shortlist.pdf) · [British Library catalogue report](../outputs/reports/british_library_nepali_sanskrit_manuscripts.pdf) · [National Archives Nepali request list](../outputs/reports/MANTRA_National_Archives_Nepali_Request_List.xlsx) · [National Archives missing items](../outputs/reports/MANTRA_National_Archives_Missing_From_Folder.xlsx)

### Segmentation pipeline

`src/manuscripts/segment_lines.py` and `src/manuscripts/archive_layout.py` normalize scan formats and frames, neutralize warm stains and vignetting via flat-field normalization, exclude dark scan beds, touching colour charts, rulers, and outer marginal signatures, and propose skew-aware line polygons with vertical-stroke straddle penalties. `segment_collection.py` applies collection overrides and builds indexes, and `export_verified_dataset.py` packages approved pairs into `data/verified_manuscript_lines/`. A pixel inside an exported polygon preserves its normalized source value. The mask outside the polygon is white. [Segmentation program](../src/manuscripts/segment_lines.py) · [Collection program](../src/manuscripts/segment_collection.py) · [Collection overrides](../configs/manuscripts/collection.json) · [Segmentation guide](manuscript_segmentation.md)

### Approval v2 is the active real-line set

Approval v1 recorded 312 pairs, including 117 pixel-matched pilot crops. The v2 review checked the draft pixels, registered overlapping captures, compared inline and table entries against the editions, applied Wave 1–9 edge/recrop repairs, and ingested the `2026-12-01` (6 manuscripts), `2026-12-02` Gayālāl EAP760 (12 manuscripts, `+320` pairs), `2026-12-02` Discoveries (`14` Cisāpānī `+123`, `3` Mustang `+36`, Joshi Family Decree `+8`, plus `+36` Wave 8 pairs), and `2026-12-03` Wave 9 (`+117` pairs: `+55` across `MUSTANG_MHR_229`/`272` and `AN102_VELVO_1926`/`CNAS_444`, `+29` Cisāpānī trims & headers, `+15` upright `K` witness-column lines, `+16` `DNA_0010_0117`/`K_0281_0045` repairs & preamble, `+2` `EAP760` trims) batches. Accepted labels come from the scholarly diplomatic edition or verified earlier pilot annotations.

| V2 outcome (current verified release) | Count |
| --- | ---: |
| Draft crops checked against source pixels | 2,333 |
| New candidate crops checked (waves & new intakes) | 891 |
| Total ledger decisions reconciled | 3,224 |
| Prior approvals carried forward | 312 |
| Newly verified pairs | 1,693 |
| **Total approved** | **2,005 across 108 manuscripts** |
| Approved pairs using pixel-verified replacement crops | 462 |
| Approved recovered / new-intake lines | 771 |
| Extra captures of the same physical writing excluded | 296 |
| Reverse-side show-through crops excluded | 14 |
| Held for image or edition issues (`visual_hold`) | 742 |
| Outstanding candidate queue (transcription/alignment/edition/recrop/boundary) | 167 |

The **2,005 approved pairs** across **108 manuscripts** **reach and surpass the 2,000-line working milestone (`gap_to_target = 0`)**. Earlier pilot assignments (`78 train / 16 val / 23 test`) are preserved as provenance, and newly approved rows await the manuscript-grouped research split. [Approved manifest](../data/stage2_htr/manuscript_lines/approval_v2/approved_pairs.csv) · [Per-crop ledger](../data/stage2_htr/manuscript_lines/approval_v2/approval_ledger.csv) · [V2 review report](../data/stage2_htr/manuscript_lines/approval_v2/README.md) · [Release verification](../data/stage2_htr/manuscript_lines/approval_v2/evidence/release_verification.json)

## Recognizer comparison

The November 28 benchmark ran **12 configurations on the same images**. Each produced 16 development predictions, 23 Old Nepali pilot test predictions, and 19 Sanskrit transfer predictions, for **696 predictions** overall. The main CER pools substitutions, deletions, and insertions and divides by the total reference Unicode code points. Exact line accuracy measures full-string matches. The manuscript mean gives each of the three test documents equal weight. The benchmark also records a sensitivity score after NFC normalization and removal of whitespace and Unicode format characters. Insertions can produce CER above 100%. [Benchmark protocol and checkpoint versions](research/recognizer_evaluation.md) · [Aggregate scores and edit counts](../experiments/recognizer_selection/results.json)

| Recognizer | Dev CER | Test CER | Test manuscript mean | Test without grant | Sanskrit CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old Nepali TrOCR Large, Heidelberg checkpoint | **13.53%** | **14.38%** | **21.06%** | **29.87%** | 36.36% |
| Old Nepali TrOCR Large, research release | 17.27% | 16.89% | 26.58% | 36.00% | 38.61% |
| Old Nepali TrOCR Base | 18.27% | 22.91% | 35.32% | 49.60% | 43.09% |
| FLAME Sanskrit CRNN–CTC | 34.96% | 44.82% | 58.56% | 73.87% | **29.39%** |
| Sanskrit PP-OCRv6, adapted output layer | 35.11% | 37.29% | 52.77% | 68.53% | 41.97% |
| sanoOCR Nepali line reader | 40.29% | 50.75% | 63.08% | 76.00% | 51.81% |
| Sanskrit PP-OCRv6, released checkpoint | 45.61% | 43.23% | 64.10% | 83.20% | 34.74% |
| MANTRA CRNN–CTC, fine-tuned | 62.73% | 68.73% | 75.23% | 83.20% | 89.29% |
| Devanagari PP-OCRv5 mobile | 68.92% | 67.47% | 82.41% | 96.00% | 63.89% |
| HTR-VT, frozen Italian encoder with trained Devanagari head | 79.28% | 84.11% | 85.00% | 87.20% | 86.05% |
| Tesseract Nepali LSTM | 86.47% | 64.55% | 80.80% | 94.40% | 75.84% |
| PaddleOCR-VL-1.5 | 208.78% | 490.30% | 691.18% | 1,037.33% | 68.62% |

- **Heidelberg** refers to Sarawgi's pinned `AnjaliSarawgi/model-fullset-57k` weights, run locally. The demo has additional calibration and display behavior. The checkpoint scored 7.31% on the Grant, 34.01% on the summons, and 21.88% on the receipt. The Grant contributes 821 of 1,196 reference code points. Figure 1 in Sarawgi's paper shows this document, and the comparison against 310 public evaluation references found one near-identical Grant line at 98.4% similarity and no exact matches. This establishes exposure in the research materials. Training and development membership for the exact checkpoint is unresolved. The two Large releases also have incomplete weight license metadata. [Benchmark source audit](../experiments/recognizer_selection/data_audit.json) · [Sarawgi paper](https://arxiv.org/html/2512.17111v2) · [Heidelberg checkpoint revision](https://huggingface.co/AnjaliSarawgi/model-fullset-57k/tree/189fe618f92e2929c40ae730bd547d111c83fdb8)
- **Sarawgi's published CER** uses her own data and evaluation policy. The model-selection experiment with a TrOCR Base handwritten encoder, BERT decoder, and byte-level BPE reported 0.5% after synthetic training, 1.7% at the printed Nagari stage, and 8.2% on Old Nepali after the three-stage sequence. Later experiments with normalization and eightfold augmentation reported 5.6% for Base and 4.9% for Large. The publication also reports length-weighted CER and removes three zero-width characters before scoring. MANTRA's pooled raw CER keeps the reference symbols and has a separate normalization sensitivity analysis. Compare checkpoints directly on identical held-out crops before drawing model conclusions. [Sarawgi et al., metrics, Tables 3 and 4, and Appendix C](https://arxiv.org/html/2512.17111v2) · [MANTRA scoring code](../experiments/recognizer_selection/score.py)
- **PP-OCRv6 and HTR-VT** results reflect specific transfer settings. Updating just the 10,769-parameter output layer on the Sanskrit PP-OCRv6 checkpoint improved Old Nepali CER from 43.23% to 37.29%, while its Sanskrit score went from 34.74% to 41.97%. HTR-VT used a frozen Italian LAM encoder and a new Devanagari head. Its fully trained Old Nepali accuracy is unknown. PaddleOCR-VL generated repeated insertions and reached its token cap on nine historical test lines. [Model provenance and adaptation scripts](research/recognizer_evaluation.md)
- **Related work and unmeasured options** include Transkribus, UniLipi, PyLaia, AnciDev, VedOCR, SVTR, PARSeq, DTrOCR, ExpertHTR, page recognizers such as DAN and OrigamiNet, and other Indic or vision-language readers. Tom Derrick worked with Oxford and OCHS on a Transkribus model adapted to over 500 handwritten Sanskrit pages. The relevant model ID and access are pending, and a matched Old Nepali line score was never produced here. Public Devanagari mixed M1A targets print, and the public Pracalit model uses a different script and Latin transcription. [Desk comparison and Transkribus details](research/recognizer_evaluation.md#other-recognizer-families-considered) · [Oxford project announcement](https://www.theology.ox.ac.uk/node/4943706)

### Stage 2 PP-OCRv6 Small Benchmark & Matched Ablations (`research_v1`)

Implemented pure-PyTorch **PP-OCRv6 Small** ([`src/stage2_htr/ppocr/`](../src/stage2_htr/ppocr/), [`ppocr_model.py`](../src/stage2_htr/ppocr_model.py)) with **NRTR Guided-CTC** and **Devanagari Orthographic Auxiliary Supervision** ([`orthography.py`](../src/stage2_htr/orthography.py), `3,032,744` inference params) and ran all stages on Kaggle Tesla T4 GPUs:

- **Stage A (`ppocr_synth_seed42`, 12 epochs on Synth100k):** Best Validation CER **`1.26%`** (`0.99%` normalized CER, `55.62%` exact-line rate on `12,649` val lines; vs. CRNN–CTC's `2.02%`). Zero-shot on `research_v1` prior to fine-tuning: `74.33%` `val` / `80.63%` `test_unexposed` CER.
- **Stage B (3-seed mean ± std across seeds `42, 43, 44`, 60 epochs on `1,447` `research_v1` train lines) & Stage 2 Decoding:**

| Arm & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `crnn_finetune` (Greedy Raw Baseline) | `34.95% ± 0.27%` | `44.88% ± 0.06%` | `48.58% ± 0.09%` | — | `32.75% ± 0.49%` |
| `ppocr_plain` (Greedy Raw) | `23.59% ± 0.01%` | `32.40% ± 0.16%` | `35.14% ± 0.19%` | `82.91%` | `20.79% ± 0.54%` |
| `ppocr_generic_aux` (Greedy Raw) | `23.32% ± 0.04%` | `32.53% ± 0.18%` | `35.27% ± 0.29%` | — | `21.29% ± 1.13%` |
| `ppocr_ortho` (Main Model, Greedy Raw) | `23.26% ± 0.06%` | `32.76% ± 0.37%` | `35.46% ± 0.39%` | `83.36%` | `20.65% ± 0.44%` |
| `ppocr_plain` + `beam_lm_descreen` | `21.25% ± 0.14%` | `25.50% ± 0.21%` | `29.61% ± 0.39%` | `31.77%` | `19.84% ± 0.57%` |
| `ppocr_ortho` + `beam_lm_descreen` | `20.85% ± 0.17%` | `25.46% ± 0.21%` | `29.48% ± 0.33%` | `31.92%` | `18.67% ± 0.27%` |
| **`ppocr_ortho` (3-seed ensemble) + `beam_lm_descreen`** | **`20.46%`** | **`25.15%`** | **`29.13%`** | **`31.62%`** | **`18.65%`** |
| `ppocr_ortho_v2` (Synth100k + EMA + `scribe_v2`) + `beam_lm_descreen` | `21.73% ± 0.08%` | `25.89% ± 0.09%` | `30.12% ± 0.20%` | `32.34%` | `20.60% ± 0.39%` |
| `ppocr_sanskrit_ortho` (Sanskrit Transfer, Greedy + Descreen) | `16.12% ± 0.12%` | `21.69% ± 0.17%` | `25.17% ± 0.18%` | `33.24%` | `15.11% ± 0.13%` |
| **`ppocr_sanskrit_ortho` (Main) + `beam_lm_descreen`** | **`14.70% ± 0.14%`** | **`19.42% ± 0.06%`** | **`22.66% ± 0.14%`** | `32.16%` | **`14.91% ± 0.27%`** |
| **`ppocr_sanskrit_ortho` (3-seed ens) + `beam_lm_descreen`** | `14.78%` | `19.49%` | `22.74%` | `32.25%` | `14.88%` |

- **Halftone Investigation (`AN102_VELVO_1926`) & Train-Only 5-Gram LM:** All 22 test lines of `AN102_VELVO_1926` were 1-bit binary halftone-dithered scans (`2` unique pixel intensities, jump density `0.253`); automatic inverse-halftoning (`--descreen-halftone`) plus CTC prefix beam search (`beam_width=16`, `alpha=0.5`, `beta=0.2`, `real_weight=0.75` tuned strictly on `val.csv`) with a strictly train-only 5-gram Devanagari character LM (`lm.py`, `ctc.py`) cut `AN102_VELVO_1926` CER from `83.36% → 31.62%`. See [HTR Transfer & LM Summary](../results/htr/transfer_and_lm_summary.md) and [Verification PoC Summary](../results/verification/val_poc_summary.md).

The initial PP-OCRv6 CPU check used a 3.03-million-parameter model and returned 144 and 205 valid CTC steps for two different widths, with finite loss and gradients. At 96 pixels high and with 16 pixels of side padding on each side, a manifest estimate flagged 17 synthetic training lines above a 2,560-pixel width limit and one with a potential stride-eight CTC shortfall. Verify the exact model output lengths for the full manifest and document any exclusions before training. [Architecture recommendation and preflight](research/recognizer_evaluation.md#architecture-for-mantra-to-train)

The recognizer research hypothesis is that an auxiliary objective for **matras, reph, virama, and conjunct structure** improves preservation of those marks on unfamiliar manuscripts. Derive orthographic tags from training references, keep character CTC for emitted text, and compare the plain and augmented architecture on identical grouped splits. A generic auxiliary-task control tests whether any gain comes from script-specific targets. Additional measurements include mark error counts, conjunct accuracy, performance by document, and learning curves over the available real labels. Treat a printed transfer stage as a later matched ablation. The existing reviewed synthetic release is adequate to begin the baseline. The immediate data bottleneck is dependable historical labels.

## LLM research and exploratory findings

### What was evaluated

The correction probe kept up to five whole-line candidates from a frozen TrOCR. The adapted Sanskrit CTC reader ranked representable candidates using their image-conditioned sequence scores. The probe also tested whether the recognizers' disagreement could prioritize the lines a human sees. The planned span experiments add the language model.

| Heidelberg pilot measure | Result |
| --- | --- |
| Whole-line CTC selection on 23 test lines | **172 → 167 edits**. It changed 13 lines, improved eight, worsened three, and tied two. |
| Same selection outside the Royal Grant | **112 → 111 edits**. All three worsened lines were outside the Grant. |
| Oracle choice from the five candidates | **153 edits overall**, and **106 outside the Grant**. The calculation uses the reference to measure the candidate set's ceiling. |
| Review allocation to six of the 23 test lines | Cross-model disagreement located **77 of 172** original errors, internal beam disagreement located **61**, and choosing the longest lines located **43**. |
| Script-mark diagnostic | The Heidelberg first reading retained **336 of 358** reference vowel signs and **80 of 95** viramas under the alignment metric. |

On the Sanskrit page, length ranked ahead of cross-model disagreement. The TrOCR Base repeat of the probe also found that ranking performance varied by subset. The whole-line probe shows the risk of accepting a more likely reading and the limited coverage of whole-line beams. It motivates testing focused span proposals and measuring which changes damage correct text. [Correction diagnostics](../experiments/recognizer_selection/correction_diagnostics.json) · [Mark-error diagnostics](../experiments/recognizer_selection/mark_errors.json)

### Method to build for the paper

1. Freeze a recognizer and retain its raw reading, confidence information, and alternatives. Flag low-confidence or disputed **orthographic spans**, including insertion or deletion gaps. Work with full Devanagari units where possible so an edit preserves the base character, vowel signs, or conjunct around its boundary.
2. Give a frozen language model the flagged span, its alternative readings, and nearby lines. Let it rank candidate readings, suggest a small number of plausible readings where appropriate, or abstain. Preserve the raw transcription and exact proposed text. Use a fixed prompt, model revision, context rule, and response schema.
3. Score a proposed change against surviving ink. Start with the likelihood difference for the exact candidate in its line context, the recognizer margin or disagreement, and the type of proposed edit. Test a second visual recognizer where its vocabulary supports the candidate. The resulting decision can **retain, accept, or refer** the span. Outside the flagged span, preserve the raw reading.
4. Evaluate two cases. For known text on held-out manuscripts, mask defined spans and measure exact recovery, new errors, and abstentions. Also measure performance on naturally occurring HTR errors where ink survives. For genuinely damaged or missing text, record plausible readings as conjectures with provenance and ask manuscript experts for blinded judgments. Preserve unresolved cases.
5. Compare raw HTR, length or confidence triage, an n-gram or simple reranker, unrestricted LLM correction, context-only candidate ranking, and ranking with the visual check. Test orthographic features and the second reader by removing them one at a time. Fit rules and thresholds on development manuscripts, then evaluate frozen settings.
6. Report before and after CER, per-manuscript and per-mark results, candidate oracle coverage, exact span recovery, accepted-edit precision, edits that damage originally correct text, review referral and abstention rates, and measured human review time. Use group-level uncertainty when the number of independent documents supports it. Keep the held-out manuscripts out of prompts, retrieval, training, and calibration.

The strongest publication question concerns **whether the visual check protects a faithful transcription while reducing reviewer work**. Confidence highlighting, offering alternatives, OCR correction, and script-aware modeling already appear in related work. The intended contribution is a controlled test of how the combined method behaves on new manuscript groups, including failures and cases where surviving ink cannot resolve a reading. The proposal predates the trained CRNN and the current manuscript inventory. Use the implementation and results above for current status. [Detailed methodology and ablations](research/methodology_revision.md) · [Publication experiment design](research/recognizer_evaluation.md#publication-experiment)

## What remains and the order to resume

1. **Stage 1 complete — Manuscript-grouped splits locked (`research_v1`).** The 2,005 verified lines across 108 manuscripts are partitioned into 64 archival/hand groups (`1,447 train / 249 val / 309 test`, including `294` unexposed held-out test lines and the `23`-line pilot compatibility slice) with zero Synth100k/cross-split leakage, 100% real-charset coverage in `train`, and 0 stride-8 CTC failures. See [Research split v1](stage2_htr/research_split_v1.md) and [`configs/manuscripts/research_split_v1.json`](../configs/manuscripts/research_split_v1.json).
2. **Recognition & Cross-Language Transfer Complete (`ppocr_sanskrit_ortho`).** Completed 19 Kaggle T4 GPU runs (`crnn_finetune`, `ppocr_synth`, `ppocr_plain`, `ppocr_generic_aux`, `ppocr_ortho`, `ppocr_ortho_v2`, `ppocr_sanskrit_ortho`), achieving **`19.42% ± 0.06%`** CER on `test_unexposed` (`294` unseen lines) with selective halftone descreening and train-only 5-gram LM beam decoding. See [`results/htr/transfer_and_lm_summary.md`](../results/htr/transfer_and_lm_summary.md).
3. **Validation Span-Verification PoC Complete; Full LLM Proposer Next.** Built and verified `src/stage3_verify/` (`akshara.py`, `ctc_scorer.py`, `triage.py`, `verifier.py`) on `val.csv` (`14.54% → 11.81%` stitched oracle, `45.1%` error capture at `30%` budget, `100.0%` blocking on `181` synthetic hallucinations; [`results/verification/val_poc_summary.md`](../results/verification/val_poc_summary.md)). Next: plug in frozen LLM candidate generation on `val`, calibrate final operating thresholds, evaluate once on `test_unexposed`, and prepare expert review for damaged spans.
4. **Stage 4 — Prepare reporting and reproducibility.** Keep manuscript-level results, every data and checkpoint revision, edit counts, error examples, exposure and rights notes, and the exact held-out protocol.

For the planned discussion with Dr Rajan and Sarawgi, explain that MANTRA plans to train PP-OCRv6 Small, compare it with its CRNN baseline and released TrOCR, and make image-checked LLM span suggestions the central research study. Bring the verified data count, split and overlap issues, examples of marks a crop needs to preserve, and examples of an accepted reading versus an unresolved reading. Seek feedback on diplomatic conventions, a private catalogue-ID overlap check if feasible, and expert assessment of ambiguous readings. An Oxford/OCHS model ID and permission to run test scans would enable a matched Transkribus comparator.

## Run references and integrity checks

Use Python 3.10 or newer. The recorded Windows environment used Python 3.13. The main installation and validation workflow is below. Existing runs can be read and verified before starting new experiments. [Requirements](../requirements.txt) · [Setup](../README.md#setup)

```powershell
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m playwright install chromium
python -m pytest -q
```

From the project root, check the saved release and the current Git status with the following read-only Git and hash commands. The release script additionally verifies the approved image, source, label reference, and duplicate records and writes a verification JSON beside the ledger.

```powershell
git status --short --branch
Get-FileHash data/stage2_htr/manuscript_lines/approval_v2/approved_pairs.csv
Get-FileHash outputs/crnn_ctc/phase5_kaggle_results/phase5/best.pt
python -B data/stage2_htr/manuscript_lines/approval_v2/review_tools/verify_release.py
```

| File | Snapshot fingerprint |
| --- | --- |
| Approved pairs CSV | `c9d96749596bc934539fbebe804244e0520a8be5cfc4771c0b01f32f2c40d986` |
| Synthetic CRNN epoch 10 `best.pt` | `8feca8159fa0185d692b2dc4cb6286b82b68f0dc332cac8d0197231369d526c5` |
| Manuscript CRNN pilot epoch 24 `best.pt` | `86b594d7316a2af430071aea4ae8bdca8e7a91ad2de734de0bde007c47725013` |
| Stage A `ppocr_synth_seed42/best.pt` | `ae6d3a0eb7a3804f258f08ff3ede72cd2158f586569a7f63926ea23052964263` |
| Stage B `ppocr_ortho_seed42/best.pt` | `5fd9fb94654c8e2c2a9c92f500ccf9681c55a064bb22c305f155e85d0491afaa` |
| Stage B `ppocr_ortho_seed43/best.pt` | `100f7d051d7bcfd587df2b0ef064bb17d9778873c001daddb72992a5dd5df0b7` |
| Stage B `ppocr_ortho_seed44/best.pt` | `af951e4379f40c2796abfaaa70a99748f04f6ca9c8453cfaa50f3e1316b4e591` |
| Train-only 5-gram LM (`devanagari_char5_train_only.pkl`) | `4951ba7bf4d40f4b2c97247b7b1d572e258339f0b868d97e39586f573342bdcb` |
| `ppocr_sanskrit_ortho_seed42/best.pt` (Main single checkpoint) | `89a825783334a7c620440c95838d9ecb2824da26caf7afd15001503f91526e7d` |
| `ppocr_sanskrit_ortho_seed43/best.pt` | `009a2510fe64593f0bbc334df380af5562414ca03384761c3c2e23ceff96ef45` |
| `ppocr_sanskrit_ortho_seed44/best.pt` | `b4770e58639bfb9b99e76ec6f106b56ee0799ef73dafc80ff0267d4555a5a3ef` |

For a new segmentation experiment, use `python -m src.manuscripts.segment_collection` with `--overrides configs/manuscripts/collection.json`, `--documents` when targeting individual catalogue IDs, and a new `--output-dir`. The saved v2 release can be rebuilt from its current evidence with `approval_v2/review_tools/publish.py` and checked with `verify_release.py`. The V1 evaluator at `src/manuscripts/evaluate_approval.py` reproduces the earlier approval run.

For Stage 2 Kaggle packaging, synthetic pretraining, and 3-seed ablations, see [Kaggle Stage 2 Guide](stage2_htr/kaggle_stage2_guide.md). Replay and benchmark references: [Pilot reproduction](https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture/blob/8468885f9c4f36b7bc5b08f3672081d736bfcc8b/experiments/manuscript_pilot/README.md) · [Benchmark reproduction](research/recognizer_evaluation.md#checkpoints-and-reproduction)
