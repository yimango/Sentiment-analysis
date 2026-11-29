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

> **Note:** On the balanced Sentiment140 test set (`160,000` Negative / `160,000` Positive), Macro-F1 and Weighted-F1 are identical. Per-class F1 (`Neg F1`, `Pos F1`) and imbalanced diagnostic slice F1s (e.g., `Negation F1`) expose precision/recall trade-offs hidden by overall accuracy.

### Key Progression Takeaways
- **Clean-Test Generalization:** Zero-leak Clean Test Macro-F1 (`314,972` rows) matches Full Test Macro-F1 within `0.0007` across all tracks (`0.8853` vs `0.8852` for Track 3a; `0.8862` vs `0.8862` for Track 4).
- **From-Scratch Sequence Gains:** Upgrading from sparse `350k`-feature word+char TF-IDF (`0.8310` Macro-F1, `4.91 MB`) to a 32k BPE Multi-Scale TextCNN (`6.49M` params, `0.8375` Macro-F1) and Packed 2-Layer Attention BiLSTM (`8.78M` params, `0.8509` Macro-F1) yields `+0.0199` Macro-F1 and `-0.0384` Log-Loss without external pretraining.
- **Domain Pretraining Leap:** Fine-tuning `cardiffnlp/twitter-roberta-base-2022-154m` (2 epochs, `22.98 min` at `1,757.9 samples/s`, `6.29 GB` peak VRAM on RTX 4080) delivers `+0.0343` Macro-F1 (`0.8509 -> 0.8852`), `+0.0267` ROC-AUC, and `-0.0669` Log-Loss over the strongest from-scratch RNN.

## Per-Class Precision, Recall, F1 & Confusion Matrix (Full Test, n = 320,000)

| Track | Run | Neg Prec | Neg Rec | Neg F1 | Pos Prec | Pos Rec | Pos F1 | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.8366 | 0.8227 | 0.8296 | 0.8256 | 0.8393 | 0.8324 | 131,625 | 28,375 | 25,714 | 134,286 |
| Track 2a | `track2a_textcnn` | 0.8342 | 0.8423 | 0.8383 | 0.8408 | 0.8326 | 0.8367 | 134,772 | 25,228 | 26,782 | 133,218 |
| Track 2b | `track2b_attnbilstm` | 0.8533 | 0.8474 | 0.8503 | 0.8485 | 0.8543 | 0.8514 | 135,584 | 24,416 | 23,306 | 136,694 |
| Track 3a | `track3a_twitter_roberta` | 0.8795 | **0.8928** | 0.8861 | 0.8912 | 0.8776 | 0.8844 | **142,855** | **17,145** | 19,579 | 140,421 |
| Track 4 | `track4_ensemble` | **0.8811** | **0.8928** | **0.8869** | **0.8914** | **0.8795** | **0.8854** | 142,847 | 17,153 | **19,273** | **140,727** |

- **Track 4 vs. Track 3a:** Ensembling eliminates **298 net test errors** (`FN` drops `19,579 -> 19,273`, raising Positive Recall `0.8776 -> 0.8795` and Negative Precision `0.8795 -> 0.8811`) while preserving peak Negative Recall (`0.8928`).
- **Track 4 vs. Track 1:** Total misclassifications drop by **32.7%** (`54,089` -> `36,426` errors across `320,000` tweets).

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

Evaluated across 5 challenging tweet slices on the full `320,000`-row test set:

| Track | Run | Negation (n=70,924) | Short <=5w (n=46,585) | Exclamation `!` (n=96,471) | Question `?` (n=33,492) | Mention `@` (n=149,474) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.7636 / 80.35% | 0.8711 / 87.26% | 0.8303 / 83.69% | 0.8027 / 80.31% | 0.8050 / 81.28% |
| Track 2a | `track2a_textcnn` | 0.7767 / 81.57% | 0.8736 / 87.45% | 0.8358 / 84.13% | 0.8088 / 80.91% | 0.8140 / 82.09% |
| Track 2b | `track2b_attnbilstm` | 0.8061 / 83.53% | 0.8804 / 88.13% | 0.8528 / 85.76% | 0.8232 / 82.35% | 0.8283 / 83.47% |
| Track 3a | `track3a_twitter_roberta` | **0.8555** / 87.80% | 0.8967 / 89.74% | 0.8864 / 88.97% | 0.8616 / 86.16% | 0.8630 / 86.74% |
| Track 4 | `track4_ensemble` | **0.8555** / **87.85%** | **0.8978** / **89.86%** | **0.8872** / **89.06%** | **0.8623** / **86.24%** | **0.8631** / **86.76%** |

> **Why Macro-F1 matters on Negation:** Negated tweets (`not`, `never`, `can't`, `n't`, etc.) skew Negative, so raw accuracy (`87.85%`) overstates minority-class positive-negation handling (e.g., *"Not bad at all"*). Macro-F1 (`0.8555`) reveals the true gap: contextual modeling (`Track 3a/4`) beats sparse n-grams (`Track 1`) by **`+0.0919` Macro-F1** on negation (`0.7636 -> 0.8555`) and **`+0.0596` Macro-F1** on questions (`0.8027 -> 0.8623`).

## Track 4 Ensemble Weights & Calibration

Track 4 fits non-negative simplex weights (`sum(w) = 1`) over temperature-scaled component logits by minimizing validation NLL via SLSQP, followed by a final ensemble temperature (`T_ens = 0.927`):

| Component Track | Model Family | Simplex Weight | Component Temp (`T_i`) |
| --- | --- | ---: | ---: |
| `track3a_twitter_roberta` | Domain-Pretrained Twitter-RoBERTa | **0.7920** | 0.968 |
| `track2b_attnbilstm` | 32k BPE Packed 2-Layer Attention BiLSTM | **0.0830** | 1.145 |
| `track1_tfidf` | Sparse Word(1–3) + Char(3–5) TF-IDF LogReg | **0.0742** | 0.959 |
| `track2a_textcnn` | 32k BPE Multi-Scale TextCNN | **0.0508** | 1.122 |

All four distinct inductive biases receive non-zero optimal weight, lowering validation NLL from `0.2750` (best single model) to **`0.2709`** and test NLL from `0.2775` to **`0.2737`**. For the confident-learning label-noise audit on all `126,470` validation tweets (`2,878` / `2.28%` high-confidence disagreements; `86.6%` unanimous across all 4 tracks), see [`noise_audit.md`](noise_audit.md).

## Sample Inference Stress-Test Prompts

Verified in `tests/test_regression.py` (`7/7` exact match for both Track 4 and Track 3a):

| Input Prompt | Expected | Track 4 Ensemble Pred | Track 4 Conf (`p_pos`) | Track 3a RoBERTa Conf (`p_pos`) |
| --- | --- | --- | ---: | ---: |
| `I love this movie!` | Positive | **Positive** | `98.35%` (`0.9835`) | `97.69%` (`0.9769`) |
| `This is awful.` | Negative | **Negative** | `98.28%` (`0.0172`) | `97.66%` (`0.0234`) |
| `Not bad at all` | Positive | **Positive** | `96.84%` (`0.9684`) | `97.48%` (`0.9748`) |
| `I wanted to love it, but it was a complete waste of time` | Negative | **Negative** | `96.89%` (`0.0311`) | `96.88%` (`0.0312`) |
| `Couldn't be happier!` | Positive | **Positive** | `98.14%` (`0.9814`) | `97.74%` (`0.9774`) |
| `@alice omg this update is sooo sick!! :D` | Positive | **Positive** | `80.14%` (`0.8014`) | `89.77%` (`0.8977`) |
| `@bob smdh broke again... &amp; no fix??` | Negative | **Negative** | `98.09%` (`0.0191`) | `97.66%` (`0.0234`) |

## Dataset & Split Hygiene

Built deterministically once and cached at `artifacts/splits/sentiment140_seed42.pkl` (`seed=42`):

- **Label Schema:** Binary sentiment (`{0: Negative, 2: Positive}` remapped strictly to `{0: Negative, 1: Positive}`).
- **Train/Val Cleaning (`train.jsonl`, `1,280,000` raw rows):** Dropped `1,505` conflicting-label unique texts (`4,848` contradictory rows) and deduplicated `10,458` exact duplicates prior to stratified 90/10 splitting -> **`1,138,224` train** / **`126,470` val** (`50.10%` positive, `0` exact text overlap).
- **Test Integrity (`test.jsonl`, `320,000` rows):** All `320,000` rows preserved (`50.00%` positive); `test_clean_mask` flags `5,028` rows (`1.57%`) overlapping raw `train.jsonl` to report zero-leak clean metrics (`n = 314,972`).
