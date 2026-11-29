# Sentiment140 Multi-Track Benchmark Results

All tracks are evaluated on the canonical leak-free Sentiment140 splits (`artifacts/splits/sentiment140_seed42.pkl`: `1,138,224` train / `126,470` val / `320,000` full test / `314,972` zero-leak clean test) with post-hoc validation temperature scaling (`T`).

## Primary Benchmark Summary (Calibrated, F-Score Leading)

| Track | Run | Model | Val Macro-F1 | Test Macro-F1 | Weighted-F1 | Neg F1 | Pos F1 | Clean Macro-F1 | Test ROC-AUC | Test PR-AUC | Val Acc | Test Acc | Clean Acc | Test Log-Loss | Test Brier | Test ECE | Negation F1 | Temp (T) | Size (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | `tfidf_linear` | 0.8324 | 0.8310 | 0.8310 | 0.8296 | 0.8324 | 0.8304 | 0.9098 | 0.9110 | 83.24% | 83.10% | 83.04% | 0.3828 | 0.1204 | 0.0060 | 0.7636 | 0.959 | 4.91 |
| Track 2a | `track2a_textcnn` | `text_cnn` | 0.8378 | 0.8375 | 0.8375 | 0.8383 | 0.8367 | 0.8368 | 0.9170 | 0.9178 | 83.78% | 83.75% | 83.68% | 0.3661 | 0.1154 | **0.0031** | 0.7767 | 1.122 | 24.78 |
| Track 2b | `track2b_attnbilstm` | `attn_bilstm` | 0.8513 | 0.8509 | 0.8509 | 0.8503 | 0.8514 | 0.8504 | 0.9281 | 0.9284 | 85.13% | 85.09% | 85.04% | 0.3444 | 0.1071 | 0.0166 | 0.8061 | 1.145 | 33.50 |
| Track 3a | `track3a_twitter_roberta` | `hf_transformer` | 0.8863 | 0.8852 | 0.8852 | 0.8861 | 0.8844 | 0.8853 | 0.9548 | 0.9558 | 88.63% | 88.52% | 88.53% | 0.2775 | 0.0838 | 0.0186 | **0.8555** | 0.968 | 478.91 |
| Track 4 | `track4_ensemble` | `ensemble` | **0.8870** | **0.8862** | **0.8862** | **0.8869** | **0.8854** | **0.8862** | **0.9555** | **0.9565** | **88.70%** | **88.62%** | **88.62%** | **0.2737** | **0.0829** | 0.0163 | **0.8555** | 0.927 | 542.10 |

> **Note:** On the exactly balanced Sentiment140 test set (`160,000` Negative / `160,000` Positive), Macro-F1 and Weighted-F1 are identical. Per-class F1 (`Neg F1`, `Pos F1`) and imbalanced diagnostic slice F1s (e.g., `Negation F1`) expose precision/recall trade-offs hidden by overall accuracy.

## Per-Class Precision, Recall, F1 & Confusion Matrix (Full Test, n = 320,000)

| Track | Run | Neg Prec | Neg Rec | Neg F1 | Pos Prec | Pos Rec | Pos F1 | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.8366 | 0.8227 | 0.8296 | 0.8256 | 0.8393 | 0.8324 | 131,625 | 28,375 | 25,714 | 134,286 |
| Track 2a | `track2a_textcnn` | 0.8342 | 0.8423 | 0.8383 | 0.8408 | 0.8326 | 0.8367 | 134,772 | 25,228 | 26,782 | 133,218 |
| Track 2b | `track2b_attnbilstm` | 0.8533 | 0.8474 | 0.8503 | 0.8485 | 0.8543 | 0.8514 | 135,584 | 24,416 | 23,306 | 136,694 |
| Track 3a | `track3a_twitter_roberta` | 0.8795 | **0.8928** | 0.8861 | 0.8912 | 0.8776 | 0.8844 | **142,855** | **17,145** | 19,579 | 140,421 |
| Track 4 | `track4_ensemble` | **0.8811** | **0.8928** | **0.8869** | **0.8914** | **0.8795** | **0.8854** | 142,847 | 17,153 | **19,273** | **140,727** |

## Calibration Impact: Calibrated vs. Uncalibrated (`T = 1.0`)

Post-hoc scalar temperature `T` is fit strictly on validation logits by minimizing validation NLL (`scipy.optimize.minimize_scalar`, bounds `(0.05, 10.0)`):

| Track | Run | Temp (T) | Val NLL (Uncal -> Cal) | Test NLL (Uncal -> Cal) | Test Brier (Uncal -> Cal) | Test ECE (Uncal -> Cal) | Test ECE Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.959 | 0.3797 -> 0.3795 | 0.3828 -> 0.3828 | 0.1204 -> 0.1204 | 0.0092 -> 0.0060 | -0.0032 |
| Track 2a | `track2a_textcnn` | 1.122 | 0.3660 -> 0.3641 | 0.3684 -> 0.3661 | 0.1158 -> 0.1154 | 0.0184 -> 0.0031 | **-0.0153** |
| Track 2b | `track2b_attnbilstm` | 1.145 | 0.3459 -> 0.3429 | 0.3478 -> 0.3444 | 0.1081 -> 0.1071 | 0.0273 -> 0.0166 | -0.0107 |
| Track 3a | `track3a_twitter_roberta` | 0.968 | 0.2751 -> 0.2750 | 0.2776 -> 0.2775 | 0.0837 -> 0.0838 | 0.0189 -> 0.0186 | -0.0003 |
| Track 4 | `track4_ensemble` | 0.927 | 0.2718 -> **0.2709** | 0.2743 -> **0.2737** | 0.0827 -> **0.0829** | 0.0161 -> 0.0163 | +0.0002 |

## Diagnostic Slice Performance (Calibrated Test, Macro-F1 / Accuracy)

Evaluated across 5 challenging tweet slices on the full 320,000-row test set:

| Track | Run | Negation (n=70,924) | Short <=5w (n=46,585) | Exclamation `!` (n=96,471) | Question `?` (n=33,492) | Mention `@` (n=149,474) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.7636 / 80.35% | 0.8711 / 87.26% | 0.8303 / 83.69% | 0.8027 / 80.31% | 0.8050 / 81.28% |
| Track 2a | `track2a_textcnn` | 0.7767 / 81.57% | 0.8736 / 87.45% | 0.8358 / 84.13% | 0.8088 / 80.91% | 0.8140 / 82.09% |
| Track 2b | `track2b_attnbilstm` | 0.8061 / 83.53% | 0.8804 / 88.13% | 0.8528 / 85.76% | 0.8232 / 82.35% | 0.8283 / 83.47% |
| Track 3a | `track3a_twitter_roberta` | **0.8555** / 87.80% | 0.8967 / 89.74% | 0.8864 / 88.97% | 0.8616 / 86.16% | 0.8630 / 86.74% |
| Track 4 | `track4_ensemble` | **0.8555** / **87.85%** | **0.8978** / **89.86%** | **0.8872** / **89.06%** | **0.8623** / **86.24%** | **0.8631** / **86.76%** |
