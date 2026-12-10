# MANTRA Stage 2.4 Evaluation & Multi-Source Ensemble Summary

Locked 5-gram LM (`devanagari_char5_train_only.pkl`): `beam_width=16`, `alpha=0.5`, `beta=0.2`, `real_weight=0.75`, selective `descreen_halftone=True`.

## Single-Seed Arms (3-Seed Mean ± Std)

| Arm & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ppocr_sanskrit_ortho` + `greedy_descreen` | 16.12% ± 0.12% | 21.69% ± 0.17% | 25.17% ± 0.18% | 33.24% | 15.11% ± 0.13% |
| `ppocr_sanskrit_ortho` + `beam_lm_descreen` | 14.70% ± 0.14% | 19.42% ± 0.06% | 22.66% ± 0.14% | 32.16% | 14.91% ± 0.27% |
| `ppocr_ortho_v2` + `greedy_descreen` | 24.33% ± 0.20% | 29.09% ± 0.19% | 33.09% ± 0.30% | 34.44% | 21.63% ± 0.38% |
| `ppocr_ortho_v2` + `beam_lm_descreen` | 21.73% ± 0.08% | 25.89% ± 0.09% | 30.12% ± 0.20% | 32.34% | 20.60% ± 0.39% |
| `ppocr_ortho` + `greedy_descreen` | 23.26% ± 0.06% | 28.63% ± 0.36% | 32.82% ± 0.38% | 33.18% | 20.65% ± 0.44% |
| `ppocr_ortho` + `beam_lm_descreen` | 20.85% ± 0.17% | 25.46% ± 0.23% | 29.48% ± 0.34% | 31.83% | 18.67% ± 0.27% |

## Ensembles (`val`, `test_unexposed`, `pilot_test_23`)

| Ensemble & Decoding | `val` CER | `test_unexposed` CER | `test_unexposed` Macro CER | `AN102_VELVO_1926` CER | `pilot_test_23` CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ppocr_sanskrit_ortho_3seed` + `greedy_descreen` | 15.90% | 21.28% | 24.63% | 32.97% | 14.80% |
| `ppocr_sanskrit_ortho_3seed` + `beam_lm_descreen` | 14.78% | 19.49% | 22.74% | 32.25% | 14.88% |
| `ppocr_ortho_v2_3seed` + `greedy_descreen` | 24.16% | 28.86% | 32.88% | 33.96% | 21.49% |
| `ppocr_ortho_v2_3seed` + `beam_lm_descreen` | 21.62% | 25.96% | 30.12% | 32.34% | 20.57% |
| `ppocr_ortho_v1_3seed` + `greedy_descreen` | 22.61% | 28.02% | 32.07% | 33.06% | 19.82% |
| `ppocr_ortho_v1_3seed` + `beam_lm_descreen` | 20.46% | 25.15% | 29.13% | 31.62% | 18.65% |
| `stage2_4_6seed` + `greedy_descreen` | 17.09% | 21.91% | 25.25% | 32.25% | 15.38% |
| `stage2_4_6seed` + `beam_lm_descreen` | 16.80% | 21.22% | 25.04% | 31.98% | 16.64% |
| `multi_source_9seed` + `greedy_descreen` | 18.26% | 23.33% | 26.72% | 31.35% | 16.64% |
| `multi_source_9seed` + `beam_lm_descreen` | 17.75% | 22.38% | 26.39% | 31.62% | 16.64% |
| **`val`-selected blend (ppocr_sanskrit_ortho=1.00)** + `greedy_descreen` | **15.90%** | **21.28%** | **24.63%** | **32.97%** | **14.80%** |
| **`val`-selected blend (ppocr_sanskrit_ortho=1.00)** + `beam_lm_descreen` | **14.78%** | **19.49%** | **22.74%** | **32.25%** | **14.88%** |
