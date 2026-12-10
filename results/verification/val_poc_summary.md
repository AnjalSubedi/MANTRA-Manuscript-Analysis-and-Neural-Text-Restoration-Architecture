# MANTRA Stage 3.1 PoC Results (Strictly on `val.csv`)

Evaluated on `249` validation lines (`12,324` chars) across `15` manuscripts using frozen `ppocr_sanskrit_ortho` (3 seeds `42/43/44` + train-only 5-gram LM, `beam_width=16`, `n_best=5`). **`test_unexposed` remains completely untouched.**

## 1. Candidate Oracle Ceiling (`val.csv`)

| Decoding Stage | Total Edits | Val CER | Edits Saved vs. Top-1 |
| --- | ---: | ---: | ---: |
| Single-Seed Top-1 (`ppocr_sanskrit_ortho_seed42`) | 1,792 | 14.54% | — |
| 3-Seed Ensemble Top-1 (`ppocr_sanskrit_ortho_ens`) | 1,822 | 14.78% | -30 |
| Top-5 Whole-Line Oracle | 1,625 | 13.19% | +197 (vs. ens) |
| **Disputed *Akṣara*-Span Stitched Oracle** (`862` spans across `249` lines) | **1,455** | **11.81%** | **+367** (vs. ens) |

## 2. Uncertainty Triage (Error Capture Rate at 20% and 30% Review Budgets)

| Signal | 20% Budget Capture | 30% Budget Capture |
| --- | ---: | ---: |
| **3-Seed Disagreement** | **32.3%** | **45.1%** |
| Top-5 Beam Disagreement | 27.1% | 39.2% |
| Non-Blank Frame Entropy | 32.4% | 44.2% |
| Normalized Beam Margin | 22.9% | 35.2% |
| Line Length Baseline | 18.9% | 26.7% |

## 3. Document-Grouped 5-Fold Cross-Fit CTC Visual Verifier

- **Natural disputed-span examples (`val.csv`):** `1209` candidates (`366` strictly beneficial, `843` harmful/neutral across `15` grouped manuscripts).
- **Out-of-Fold Separation:** AUROC = **`0.605`** | Average Precision = **`0.417`**.
- **Default Operating Point (`tau_accept=0.70, tau_retain=0.30`):** Accepted `4` edits (`precision=75.0%`, `harmful_edit_rate=0.0%`), referred `625` (`51.7%`), net `+3` edits saved.
- **Best Net Operating Point (`tau_accept=0.40, tau_retain=0.20`):** Accepted `202` (`precision=47.5%`, `harmful_edit_rate=29.2%`), referred `801` (`66.3%`), net `+48` edits saved.
- **Synthetic Confusable Hallucination Stress Test (`n=181` harmful edits on correct spans):** Visual verifier blocked **`100.0%`** (`180` strictly `RETAIN`ed / `1` `REFER`red; `0` accepted).
