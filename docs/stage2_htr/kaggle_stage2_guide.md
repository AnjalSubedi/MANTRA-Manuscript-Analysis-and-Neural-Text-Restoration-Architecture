# Stage 2 Kaggle GPU Training Guide (`research_v1`)

This guide runs the matched Stage 2 recognizer suite on Kaggle GPU using the locked **`research_v1`** splits (`1,447 train / 249 val / 309 test`, `294` unexposed held-out lines) and `MANTRA-Synth100k`.

## 1. Datasets to Attach in Kaggle

1. **Synthetic pretraining archive (existing):** `outputs/dataset_exports/MANTRA_Synth100k_label_review_v1.zip` (~2.82 GB).
2. **Real-manuscript `research_v1` archive:** `outputs/dataset_exports/MANTRA_Research_v1_RealLines.zip` (all 2,005 SHA-256-verified PNGs + `train.csv`, `val.csv`, `test.csv`, `test_unexposed.csv`, `pilot_test_23.csv`, `charset_stage2_unified.json`).
   - Regenerate anytime locally with:
     ```bash
     python -B -m src.stage2_htr.package_training_data \
       outputs/dataset_exports/MANTRA_Research_v1_RealLines.zip \
       --data-config configs/stage2_data_research_v1_ppocr.yaml \
       --include-test
     ```
3. **Optional CRNN starting checkpoint:** `outputs/crnn_ctc/phase5_kaggle_results/phase5/best.pt` (for the matched CRNN–CTC baseline on `research_v1`).

## 2. Extract Data & Clone Repo in a Kaggle GPU Notebook

```bash
git clone https://github.com/AnjalSubedi/MANTRA-Manuscript-Analysis-and-Neural-Text-Restoration-Architecture.git /kaggle/working/MANTRA
cd /kaggle/working/MANTRA
pip install -q -e . --no-deps

mkdir -p /kaggle/working/data_root
unzip -q /kaggle/input/mantra-synth100k/MANTRA_Synth100k_label_review_v1.zip -d /kaggle/working/data_root
unzip -q /kaggle/input/mantra-research-v1/MANTRA_Research_v1_RealLines.zip -d /kaggle/working/data_root
```

## 3. Run the Matched Stage 2 Paper Suite

All PP-OCRv6 Small runs use Kraken 7.1.1's `pad_horizontal: 16`, `width_stride: 8` CTC feasibility pre-filter, `use_gtc: true` (4-layer NRTR Guided-CTC training head, discarded at inference), decoupled AdamW weight decay, linear warmup + cosine LR decay, and CUDA FP16 AMP. Historical `research_v1` runs enable shape-preserving Devanagari line augmentation strictly on the `train` split (`augment: true` in data config; `val`/eval remain clean).

### Run A — Synthetic Pretraining: PP-OCRv6 Small + GTC on `MANTRA-Synth100k`
```bash
python -B scripts/run_stage2_suite.py \
  --experiments ppocr_synth \
  --seeds 42 \
  --data-root /kaggle/working/data_root \
  --output-root /kaggle/working/runs/stage2_synth \
  --device cuda --batch-size 32 --workers 2 \
  --time-limit-minutes 540 --zero-shot-research-v1
```
*(Re-running the exact same command automatically resumes from `last.pt` if a Kaggle session hits its time limit.)*

### Run B — Real-Line Fine-Tuning + Orthographic Auxiliary Head + Generic Control (3 Seeds)
Once `ppocr_synth_seed42/best.pt` finishes, run all three PP-OCRv6 arms across 3 seeds (`98 -> 104` vocabulary expansion, NRTR `BOS/EOS` remapping, and `aux_head` initialization happen automatically via `--init-from`):
```bash
python -B scripts/run_stage2_suite.py \
  --experiments ppocr_ortho ppocr_plain ppocr_generic_aux \
  --seeds 42 43 44 \
  --init-from /kaggle/working/runs/stage2_synth/ppocr_synth_seed42/best.pt \
  --data-root /kaggle/working/data_root \
  --output-root /kaggle/working/runs/stage2_research_v1 \
  --device cuda --batch-size 16 --workers 2
```

### Run C — Matched CRNN–CTC Baseline on `research_v1` (3 Seeds)
```bash
python -B scripts/run_stage2_suite.py \
  --experiments crnn_finetune \
  --seeds 42 43 44 \
  --init-from /kaggle/input/mantra-research-v1/phase5_crnn_best.pt \
  --data-root /kaggle/working/data_root \
  --output-root /kaggle/working/runs/stage2_research_v1 \
  --device cuda --batch-size 16 --workers 2
```

Every finished run automatically evaluates `best.pt` on:
- `val` (249 lines, 15 manuscripts)
- `test_unexposed` (294 lines, 19 unseen manuscripts — primary leak-free benchmark)
- `test` (309 lines, 20 manuscripts)
- `pilot_test_23` (23 lines — direct continuity with the earlier 12-model pilot)

and writes step/epoch telemetry (`progress.jsonl`, `metrics.json`), diplomatic mark retention (`eval_<slice>/metrics.json`), `suite_summary.json`, `SUMMARY.md`, and an interactive offline HTML dashboard (`dashboard.html`).

## 4. Live Progress Monitoring & Output Sync From Local CLI

- **Live Kaggle Logs:** Open `https://www.kaggle.com/code/anjal12/<kernel-slug>` and click **Active Events -> Logs** to view live step %, loss breakdown (`ctc`, `gtc`, `aux`), LR, VRAM, ETA, and per-epoch Devanagari validation previews.
- **Local CLI Monitor & Dashboard Sync:**
  ```powershell
  python scripts/kaggle_stage2_status.py --pull --advance
  ```
  Downloads completed kernel outputs into `outputs/stage2_htr/` and renders [outputs/stage2_htr/dashboard.html](../../outputs/stage2_htr/dashboard.html) and [outputs/stage2_htr/SUMMARY.md](../../outputs/stage2_htr/SUMMARY.md).
