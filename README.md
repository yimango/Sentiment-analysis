# Sentiment Analysis — Multi-Track Sentiment140 Benchmark

A reproducible, leak-free, calibrated binary sentiment classification benchmark on **Sentiment140** (`1.28M` raw training tweets, `320k` test tweets), progressing across four architectural tracks — from a sparse word+char TF-IDF linear baseline, through from-scratch neural sequence models (`32k` Byte-Level BPE **TextCNN** & **Attention BiLSTM**) and a domain-pretrained Transformer (**`cardiffnlp/twitter-roberta-base-2022-154m`**), to an SLSQP-calibrated multi-track logit ensemble with confident-learning label-noise auditing and a unified inference CLI.

**Headline Result (Track 4 Calibrated Ensemble, `n = 320,000` test tweets):**
- **Test Macro-F1:** **`0.8862`** (`Neg F1: 0.8869` | `Pos F1: 0.8854` | `Weighted-F1: 0.8862`)
- **Zero-Leak Clean Test Macro-F1 (`n = 314,972`):** **`0.8862`** (`Clean Acc: 88.62%`)
- **Ranking & Discrimination:** **ROC-AUC `0.9555`** | **PR-AUC `0.9565`** | **Accuracy `88.62%`**
- **Probabilistic Calibration:** **Log-Loss (NLL) `0.2737`** | **Brier Score `0.0829`** | **ECE `0.0163`** (`T = 0.927`)
- **Negation Slice (`n = 70,924`):** **Macro-F1 `0.8555`** (`+0.0919` over TF-IDF) | **Accuracy `87.85%`**

---

## Project Purpose & Architecture

This project is a reproducible, leak-free, calibrated binary sentiment classification benchmark and unified inference suite for social media text, evaluated end-to-end on **Sentiment140** (`1.28M` raw training tweets, `320k` test tweets). It provides a controlled, apples-to-apples comparison spanning classical sparse linear models, compact from-scratch neural sequence models, domain-pretrained Transformers, and calibrated multi-family ensembling — backed by a single CLI and Python API (`predict.py`) and automated regression verification.

### Core Design Principles

- **Calibrated Binary Probabilities:** Strict binary label schema (`{0: Negative, 1: Positive}`) paired with post-hoc validation temperature scaling (`T`) to align predicted confidences with empirical accuracy and minimize Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE).
- **Split Hygiene & Leakage Auditing:** Conflicting-label texts are dropped and exact duplicates are removed before stratified 90/10 train/validation splitting (`0` train/val text overlap), while `test_clean_mask` tracks exact train/test text overlap to report both full (`320,000`) and zero-leak clean (`314,972`) test metrics.
- **Profile-Matched Preprocessing & Compact Tokenization:** Dedicated tweet preprocessing profiles (`neural_tweet` for sparse and from-scratch neural tracks; `transformer_tweet` preserving casing, punctuation, contractions, and emoticons for pretrained Transformers) paired with a shared `32k` Byte-Level BPE tokenizer (`artifacts/tokenizer_bpe_32k.json`) that handles slang and character elongations cleanly.
- **F-Score-First & Slice-Level Diagnostics:** Every track is judged on Macro-F1, per-class Negative/Positive Precision, Recall, and F1, and zero-leak Clean Macro-F1 alongside ROC-AUC, PR-AUC, Accuracy, Log-Loss, Brier Score, ECE, and five diagnostic linguistic slices (`negation`, `short`, `exclamation`, `question`, `mention`).
- **Standardized Artifacts & Unified Inference:** All tracks emit identical artifact contracts (`meta.json`, `metrics.json`, `val_logits.npy`, `test_logits.npy`), enabling seamless model swapping through `predict.py` and `SentimentPredictor` as well as deterministic ensembling and label-noise auditing.

### Four-Track Architecture Overview

| Track | Run | Architecture & Key Components | Preprocessing / Tokenization | Role in Benchmark |
| --- | --- | --- | --- | --- |
| **Track 1** | `track1_tfidf` | Sparse Word `(1–3)` + Char_wb `(3–5)` TF-IDF (`350k` features) + Logistic Regression (`4.91 MB`, CPU) | `neural_tweet` + custom tweet token regex | Fast, lightweight lexical & subword baseline |
| **Track 2a** | `track2a_textcnn` | Multi-Scale 1D TextCNN (`kernel_sizes=(2,3,4,5)`, `SpatialDropout1D`, masked global max + mean pooling; `6.49M` params, `24.78 MB`) | `neural_tweet` + `32k` Byte-Level BPE | Compact from-scratch local n-gram sequence model |
| **Track 2b** | `track2b_attnbilstm` | Packed 2-Layer Bidirectional LSTM with masked additive self-attention + mean + max 3-way pooling (`8.78M` params, `33.50 MB`) | `neural_tweet` + `32k` Byte-Level BPE | Compact from-scratch sequential & negation-aware model |
| **Track 3a / 3b** | `track3a_twitter_roberta` | Domain-pretrained `cardiffnlp/twitter-roberta-base-2022-154m` (also supports `microsoft/deberta-v3-base` / `distilroberta-base`), `bf16` AMP, differential backbone/head LRs (`478.91 MB`) | `transformer_tweet` + HF fast tokenizer (`max_len=96`) | High-accuracy contextual Transformer fine-tuning |
| **Track 4** | `track4_ensemble` | SLSQP simplex-weighted logit blend across all calibrated tracks + final ensemble temperature `T_ens` + validation label-noise audit | Per-component profile dispatch via `SentimentPredictor` | Best overall F1, ROC-AUC, PR-AUC, and Log-Loss |

---

## Multi-Track Benchmark Results

All five runs are evaluated on the exact same canonical splits (`artifacts/splits/sentiment140_seed42.pkl`) with post-hoc validation temperature scaling (`T`). Metrics lead with **F-scores** (`Macro-F1`, per-class `Neg F1` / `Pos F1`, and zero-leak `Clean Macro-F1`) alongside discrimination and calibration scores:

| Track | Run | Model | Val Macro-F1 | Test Macro-F1 | Neg F1 | Pos F1 | Clean Macro-F1 | Test ROC-AUC | Test PR-AUC | Test Acc | Test Log-Loss | Test Brier | Test ECE | Temp (T) | Size (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | `tfidf_linear` | 0.8324 | 0.8310 | 0.8296 | 0.8324 | 0.8304 | 0.9098 | 0.9110 | 83.10% | 0.3828 | 0.1204 | 0.0060 | 0.959 | 4.91 |
| Track 2a | `track2a_textcnn` | `text_cnn` | 0.8378 | 0.8375 | 0.8383 | 0.8367 | 0.8368 | 0.9170 | 0.9178 | 83.75% | 0.3661 | 0.1154 | **0.0031** | 1.122 | 24.78 |
| Track 2b | `track2b_attnbilstm` | `attn_bilstm` | 0.8513 | 0.8509 | 0.8503 | 0.8514 | 0.8504 | 0.9281 | 0.9284 | 85.09% | 0.3444 | 0.1071 | 0.0166 | 1.145 | 33.50 |
| Track 3a | `track3a_twitter_roberta` | `hf_transformer` | 0.8863 | 0.8852 | 0.8861 | 0.8844 | 0.8853 | 0.9548 | 0.9558 | 88.52% | 0.2775 | 0.0838 | 0.0186 | 0.968 | 478.91 |
| Track 4 | `track4_ensemble` | `ensemble` | **0.8870** | **0.8862** | **0.8869** | **0.8854** | **0.8862** | **0.9555** | **0.9565** | **88.62%** | **0.2737** | **0.0829** | 0.0163 | 0.927 | 542.10 |

Full benchmark breakdown (including Val/Clean Accuracy and calibration deltas): [`results/benchmarks.md`](results/benchmarks.md)

### Key Progression Takeaways
- **Clean-Test Generalization:** Zero-leak Clean Test Macro-F1 (`314,972` rows) matches Full Test Macro-F1 within `0.0007` across all tracks — and is virtually identical for Track 3a (`0.8853` vs `0.8852`) and Track 4 (`0.8862` vs `0.8862`) — confirming zero memorization inflation.
- **From-Scratch Sequence Gains:** Upgrading from sparse `350k`-feature word+char TF-IDF (`0.8310` Macro-F1, `4.91 MB`) to a 32k BPE Multi-Scale TextCNN (`6.49M` params, `0.8375` Macro-F1) and Packed 2-Layer Attention BiLSTM (`8.78M` params, `0.8509` Macro-F1) yields `+0.0199` Macro-F1 and `-0.0384` Log-Loss without any external pretraining.
- **Domain Pretraining Leap:** Fine-tuning `cardiffnlp/twitter-roberta-base-2022-154m` (2 epochs, `22.98 min` at `1,757.9 samples/s`, `6.29 GB` peak VRAM on RTX 4080) delivers `+0.0343` Macro-F1 (`0.8509 -> 0.8852`), `+0.0267` ROC-AUC, and `-0.0669` Log-Loss over the strongest from-scratch RNN.
- **Calibration Impact (`T = 1.0 -> T*`):** Post-hoc validation temperature scaling dramatically improves probabilistic reliability on from-scratch neural tracks — cutting Track 2a TextCNN Test ECE by **83%** (`0.0184 -> 0.0031`, NLL `0.3684 -> 0.3661`) and Track 2b Attention BiLSTM Test ECE by **39%** (`0.0273 -> 0.0166`, NLL `0.3478 -> 0.3444`, Brier `0.1081 -> 0.1071`) — while sharpening label-smoothed Track 3a (`T=0.968`) and blended Track 4 (`T=0.927`, Test NLL `0.2743 -> 0.2737`).

---

## Per-Class Precision, Recall, F1 & Confusion Matrix

Evaluated on the full Sentiment140 test set (`n = 320,000`: `160,000` Negative / `160,000` Positive; `Weighted-F1 == Macro-F1`):

| Track | Run | Neg Prec | Neg Rec | Neg F1 | Pos Prec | Pos Rec | Pos F1 | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.8366 | 0.8227 | 0.8296 | 0.8256 | 0.8393 | 0.8324 | 131,625 | 28,375 | 25,714 | 134,286 |
| Track 2a | `track2a_textcnn` | 0.8342 | 0.8423 | 0.8383 | 0.8408 | 0.8326 | 0.8367 | 134,772 | 25,228 | 26,782 | 133,218 |
| Track 2b | `track2b_attnbilstm` | 0.8533 | 0.8474 | 0.8503 | 0.8485 | 0.8543 | 0.8514 | 135,584 | 24,416 | 23,306 | 136,694 |
| Track 3a | `track3a_twitter_roberta` | 0.8795 | **0.8928** | 0.8861 | 0.8912 | 0.8776 | 0.8844 | **142,855** | **17,145** | 19,579 | 140,421 |
| Track 4 | `track4_ensemble` | **0.8811** | **0.8928** | **0.8869** | **0.8914** | **0.8795** | **0.8854** | 142,847 | 17,153 | **19,273** | **140,727** |

- **Track 4 vs. Track 3a:** Ensembling all four model families eliminates **298 net test errors** relative to `track3a_twitter_roberta` (`FN` drops from `19,579 -> 19,273`, boosting Positive Recall `0.8776 -> 0.8795` and Negative Precision `0.8795 -> 0.8811`) while preserving peak Negative Recall (`0.8928`).
- **Track 4 vs. Track 1:** Total misclassifications drop by **32.7%** (`54,089` errors -> `36,426` errors across 320,000 tweets).

---

## Diagnostic Slice Performance (Macro-F1 / Accuracy)

Overall metrics mask failure modes on hard linguistic phenomena. Below are calibrated **Macro-F1 / Accuracy** scores across all five diagnostic slices on the full 320,000-row test set:

| Track | Run | Negation (`n=70,924`) | Short `<=5w` (`n=46,585`) | Exclamation `!` (`n=96,471`) | Question `?` (`n=33,492`) | Mention `@` (`n=149,474`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Track 1 | `track1_tfidf` | 0.7636 / 80.35% | 0.8711 / 87.26% | 0.8303 / 83.69% | 0.8027 / 80.31% | 0.8050 / 81.28% |
| Track 2a | `track2a_textcnn` | 0.7767 / 81.57% | 0.8736 / 87.45% | 0.8358 / 84.13% | 0.8088 / 80.91% | 0.8140 / 82.09% |
| Track 2b | `track2b_attnbilstm` | 0.8061 / 83.53% | 0.8804 / 88.13% | 0.8528 / 85.76% | 0.8232 / 82.35% | 0.8283 / 83.47% |
| Track 3a | `track3a_twitter_roberta` | **0.8555** / 87.80% | 0.8967 / 89.74% | 0.8864 / 88.97% | 0.8616 / 86.16% | 0.8630 / 86.74% |
| Track 4 | `track4_ensemble` | **0.8555** / **87.85%** | **0.8978** / **89.86%** | **0.8872** / **89.06%** | **0.8623** / **86.24%** | **0.8631** / **86.76%** |

> **Why Macro-F1 matters on Negation:** Negated tweets (`not`, `never`, `can't`, `n't`, etc.) are strongly skewed toward Negative sentiment, so raw accuracy (`87.85%`) overstates minority-class positive-negation handling (e.g., *"Not bad at all"*, *"Couldn't be happier!"*). Macro-F1 (`0.8555`) exposes the true gap: contextual sequence modeling (`Track 3a/4`) beats sparse n-grams (`Track 1`) by **`+0.0919` Macro-F1** on negation (`0.7636 -> 0.8555`) and **`+0.0596` Macro-F1** on questions (`0.8027 -> 0.8623`).

---

## Track 4 Calibrated Ensemble & Label-Noise Audit

### Optimal Simplex Blending Weights
Track 4 fits non-negative simplex weights (`sum(w) = 1`) over temperature-scaled component logits by minimizing validation NLL via SLSQP, followed by a final ensemble temperature (`T_ens = 0.927`):

| Component Track | Model Family | Simplex Weight | Component Temp (`T_i`) |
| --- | --- | ---: | ---: |
| `track3a_twitter_roberta` | Domain-Pretrained RoBERTa | **0.7920** | 0.968 |
| `track2b_attnbilstm` | 32k BPE Packed 2-Layer Attention BiLSTM | **0.0830** | 1.145 |
| `track1_tfidf` | Sparse Word(1–3) + Char(3–5) TF-IDF LogReg | **0.0742** | 0.959 |
| `track2a_textcnn` | 32k BPE Multi-Scale TextCNN | **0.0508** | 1.122 |

All four distinct inductive biases receive non-zero optimal weight, lowering validation NLL from `0.2750` (best single model) to **`0.2709`** and test NLL from `0.2775` to **`0.2737`**.

### Confident-Learning Label-Noise Audit
Sentiment140 labels are generated via **distant supervision** (presence of positive/negative emoticons), introducing systematic label noise (~2–5%) that establishes a hard ceiling near ~89–90% test F1. Auditing all `126,470` validation tweets with the calibrated Track 4 ensemble ([`results/noise_audit.md`](results/noise_audit.md)) finds:

- **`2,878` tweets (`2.28%`)** with high-confidence disagreement `abs(p_ens - y) > 0.90` (`1,370` labeled Negative but predicted Strongly Positive; `1,508` labeled Positive but predicted Strongly Negative)
- **`2,491` of `2,878` (`86.6%`)** show **unanimous disagreement across all 4 model tracks** against the recorded Sentiment140 label
- Broader thresholds: **`5,818` (`4.60%`)** at `> 0.80` and **`1,170` (`0.93%`)** at `> 0.95`

Representative examples from [`results/noise_audit.md`](results/noise_audit.md):

| Rank | Recorded Label | Ensemble Pred (`p_pos`) | Component `p(Pos)` (`TF-IDF / CNN / BiLSTM / RoBERTa`) | Tweet Text |
| ---: | --- | --- | --- | --- |
| 1 | Negative (`0`) | Positive (`0.9873`) | `0.998 / 0.995 / 0.975 / 0.978` | `@abbiiix hehe thaaaanks abbii! ;) ooh! btw your hair is sooooo cool! i love it!` |
| 3 | Positive (`1`) | Negative (`0.0134`) | `0.001 / 0.011 / 0.030 / 0.023` | `now i'm sick` |
| 7 | Positive (`1`) | Negative (`0.0151`) | `0.005 / 0.038 / 0.013 / 0.023` | `@BeverlySchmitt My poor mom is in the ER this morning, my bro graduates today &amp; still packing his dorm &amp; I'm ill` |

---

## Sample Inference Stress-Test Outputs

Verified on all 7 regression stress prompts (`tests/test_regression.py`) covering direct polarity, double negation, contrastive clauses, slang, emoticons, mentions, and HTML entities (`7/7` exact match for both Track 4 and Track 3a):

| Input Prompt | Expected | Track 4 Ensemble Pred | Track 4 Conf (`p_pos`) | Track 3a RoBERTa Conf (`p_pos`) |
| --- | --- | --- | ---: | ---: |
| `I love this movie!` | Positive | **Positive** | `98.35%` (`0.9835`) | `97.69%` (`0.9769`) |
| `This is awful.` | Negative | **Negative** | `98.28%` (`0.0172`) | `97.66%` (`0.0234`) |
| `Not bad at all` | Positive | **Positive** | `96.84%` (`0.9684`) | `97.48%` (`0.9748`) |
| `I wanted to love it, but it was a complete waste of time` | Negative | **Negative** | `96.89%` (`0.0311`) | `96.88%` (`0.0312`) |
| `Couldn't be happier!` | Positive | **Positive** | `98.14%` (`0.9814`) | `97.74%` (`0.9774`) |
| `@alice omg this update is sooo sick!! :D` | Positive | **Positive** | `80.14%` (`0.8014`) | `89.77%` (`0.8977`) |
| `@bob smdh broke again... &amp; no fix??` | Negative | **Negative** | `98.09%` (`0.0191`) | `97.66%` (`0.0234`) |

---

## Dataset & Split Hygiene

Built deterministically once and cached at `artifacts/splits/sentiment140_seed42.pkl` (`seed=42`):

- **Task:** Binary sentiment (`{0: Negative, 2: Positive}` strictly remapped to `{0: Negative, 1: Positive}`).
- **Train/Val Cleaning (`train.jsonl`, `1,280,000` raw rows / `1,266,199` unique stripped texts):**
  - Dropped **`1,505`** conflicting-label unique texts (`4,848` contradictory rows removed).
  - Deduplicated **`10,458`** exact duplicate rows prior to stratified 90/10 splitting.
  - Final leak-free split: **`1,138,224` train** (`50.10%` positive) and **`126,470` val** (`50.10%` positive) with **`0` exact text overlap**.
- **Test Set Integrity (`test.jsonl`, `320,000` rows):**
  - All `320,000` test rows preserved in original order (`160,000` Negative / `160,000` Positive, exact `50.00%` balance).
  - `test_clean_mask` flags `5,028` rows (`1.57%`) with exact stripped overlap against raw `train.jsonl`, reporting both full (`320,000`) and zero-leak clean (`314,972`) test metrics.

---

## Setup

Requires Python 3.11+ (tested on Windows with Python 3.13.3 and NVIDIA GeForce RTX 4080 16 GB VRAM):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify CUDA availability:

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Training & Evaluation CLI

### Track 1 — Sparse Word + Char TF-IDF + Linear Baseline (CPU)

```powershell
.venv\Scripts\python.exe -m src.sentiment.tracks.tfidf_baseline `
  --run-dir artifacts/track1_tfidf `
  --seed 42
```

### Track 2a & 2b — From-Scratch Neural Models (32k BPE + TextCNN / Attention BiLSTM, GPU)

```powershell
# Track 2a: Multi-Scale TextCNN (6.49M params, 24.78 MB checkpoint)
.venv\Scripts\python.exe -m src.sentiment.train_neural `
  --model text_cnn `
  --run-dir artifacts/track2a_textcnn `
  --epochs 10 --batch-size 256 --lr 1.5e-3 --weight-decay 1e-2 `
  --label-smoothing 0.03 --max-len 96 --seed 42

# Track 2b: Packed 2-Layer Attention BiLSTM (8.78M params, 33.50 MB checkpoint)
.venv\Scripts\python.exe -m src.sentiment.train_neural `
  --model attn_bilstm `
  --run-dir artifacts/track2b_attnbilstm `
  --epochs 10 --batch-size 256 --lr 1.5e-3 --weight-decay 1e-2 `
  --label-smoothing 0.03 --max-len 96 --seed 42
```

### Track 3a — Pretrained Twitter-RoBERTa Fine-Tuning (bf16, GPU)

```powershell
.venv\Scripts\python.exe -m src.sentiment.train_transformer `
  --model-name cardiffnlp/twitter-roberta-base-2022-154m `
  --run-dir artifacts/track3a_twitter_roberta `
  --epochs 2 --batch-size 128 --grad-accum 1 --max-len 96 `
  --lr 2e-5 --head-lr 1e-4 --weight-decay 0.01 --warmup-ratio 0.06 `
  --label-smoothing 0.05 --eval-every-fraction 0.5 --seed 42
```

### Optional Track 3b — DeBERTa-v3-base Fine-Tuning (bf16, GPU)

The same explicit PyTorch Transformer trainer supports `microsoft/deberta-v3-base` (as well as `distilroberta-base`) via `--model-name`:

```powershell
.venv\Scripts\python.exe -m src.sentiment.train_transformer `
  --model-name microsoft/deberta-v3-base `
  --run-dir artifacts/track3b_deberta_v3_base `
  --epochs 2 --batch-size 64 --grad-accum 2 --max-len 96 `
  --lr 1.5e-5 --head-lr 1e-4 --weight-decay 0.01 --warmup-ratio 0.06 `
  --label-smoothing 0.05 --eval-every-fraction 0.5 --seed 42
```

### Track 4 — Calibrated Multi-Track Ensemble & Label-Noise Audit (CPU)

```powershell
.venv\Scripts\python.exe -m src.sentiment.tracks.ensemble `
  --runs artifacts/track1_tfidf artifacts/track2a_textcnn artifacts/track2b_attnbilstm artifacts/track3a_twitter_roberta `
  --run-dir artifacts/track4_ensemble
```

### Evaluation & Reporting CLI

```powershell
# Inspect metrics for any completed run
.venv\Scripts\python.exe -m src.sentiment.evaluate --run-dir artifacts/track4_ensemble

# Regenerate the base summary table from artifacts/*/metrics.json
.venv\Scripts\python.exe -m src.sentiment.evaluate --summarize-all
```

---

## Unified Inference (`predict.py`)

`predict.py` automatically loads any track artifact directory (`tfidf_linear`, `text_cnn`, `attn_bilstm`, `hf_transformer`, or `ensemble`) along with its exact preprocessing profile and calibrated validation temperature `T`:

```powershell
# Single or multiple text inputs
.venv\Scripts\python.exe predict.py `
  --run-dir artifacts/track4_ensemble `
  --text "Not bad at all" `
  --text "I wanted to love it, but it was a complete waste of time" `
  --text "@alice omg this update is sooo sick!! :D"

# Batch inference from a UTF-8 text file (one tweet per line) with JSON output
.venv\Scripts\python.exe predict.py `
  --run-dir artifacts/track3a_twitter_roberta `
  --file prompts.txt --json

# Interactive REPL
.venv\Scripts\python.exe predict.py --run-dir artifacts/track4_ensemble
```

### Python API

```python
from predict import SentimentPredictor

predictor = SentimentPredictor.from_run_dir("artifacts/track4_ensemble")
results = predictor.predict(["I love this movie!", "Not bad at all"])
probs = predictor.predict_proba(["I love this movie!", "Not bad at all"])
logits = predictor.predict_logits(["I love this movie!"])
```

---

## Testing & Verification

Run the complete 12-test unit, contract, neural bundle round-trip, and end-to-end regression suite:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_pipeline.py tests/test_regression.py -v
```

---

## Repository Layout

```text
├── predict.py                          # Unified inference CLI & SentimentPredictor Python API
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & full benchmark analysis
├── src/sentiment/
│   ├── config.py                       # Binary label maps & deterministic seeding
│   ├── preprocess.py                   # neural_tweet & transformer_tweet profiles
│   ├── data.py                         # Leak-free split builder & cache (sentiment140_seed42.pkl)
│   ├── metrics.py                      # Macro-F1, ROC-AUC, ECE, slices & temperature scaling
│   ├── artifacts.py                    # Standardized run artifact saver
│   ├── evaluate.py                     # Evaluation & summary CLI
│   ├── tokenizer.py                    # 32k Byte-Level BPE tweet tokenizer
│   ├── train_neural.py                 # Track 2a & 2b PyTorch training loop
│   ├── train_transformer.py            # Track 3 explicit PyTorch Transformer trainer (RoBERTa / DeBERTa-v3)
│   ├── models/
│   │   ├── text_cnn.py                 # Track 2a: Multi-Scale TextCNN (SpatialDropout + Masked Max/Mean Pool)
│   │   └── attn_rnn.py                 # Track 2b: Packed 2-Layer Attention BiLSTM (Attention + Mean + Max Pool)
│   └── tracks/
│       ├── tfidf_baseline.py           # Track 1: Sparse Word(1–3) + Char(3–5) TF-IDF + LogisticRegression
│       └── ensemble.py                 # Track 4: SLSQP calibrated simplex ensemble + label-noise audit
├── tests/
│   ├── test_pipeline.py                # Unit, contract & neural bundle round-trip tests
│   └── test_regression.py              # End-to-end track regression gates & 7 stress prompts
└── results/
    ├── benchmarks.md                   # Comprehensive multi-track F-score, calibration & slice benchmarks
    └── noise_audit.md                  # Confident-learning validation label-noise audit (top 20 examples)
```
