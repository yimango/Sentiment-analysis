# Sentiment Analysis

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![Sentiment140 Macro-F1](https://img.shields.io/badge/Sentiment140%20Macro--F1-0.886-brightgreen)](results/benchmarks.md)

A calibrated binary sentiment classification toolkit and multi-architecture benchmark for social media text, evaluated end-to-end on Sentiment140.

Short-form social posts are noisy, informal, and full of negation, sarcasm, and slang. This toolkit predicts binary sentiment (`Negative` / `Positive`) with temperature-calibrated confidence scores and lets you choose the exact speed-vs-accuracy trade-off you need — from a **4.9 MB CPU linear model** to a **0.886 Macro-F1 Transformer ensemble** — behind one unified CLI and Python API. Every model shares leak-free Sentiment140 splits (`1.14M` train / `126k` val / `320k` test), profile-matched tweet preprocessing, and standardized run artifacts.

## Quick Start

### Install

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Python API

```python
from predict import SentimentPredictor

predictor = SentimentPredictor.from_run_dir("artifacts/track4_ensemble")
for r in predictor.predict(["Not bad at all", "I wanted to love it, but it was a complete waste of time"]):
    print(f"{r['label']} ({r['confidence']:.3f}) — {r['text']}")
# Positive (0.968) — Not bad at all
# Negative (0.969) — I wanted to love it, but it was a complete waste of time
```

### CLI

```powershell
.venv\Scripts\python.exe predict.py --run-dir artifacts/track4_ensemble --text "Not bad at all" --text "I wanted to love it, but it was a complete waste of time"
# [Positive | conf=0.9684 | p_pos=0.9684] Not bad at all
# [Negative | conf=0.9689 | p_pos=0.0311] I wanted to love it, but it was a complete waste of time
```

Swap `--run-dir` to any track (`track1_tfidf`, `track2a_textcnn`, `track2b_attnbilstm`, `track3a_twitter_roberta`, or `track4_ensemble`), pass `--file prompts.txt --json` for batch scoring, or omit `--text` for an interactive REPL.

## Models & Benchmarks

Evaluated on the full `320,000`-tweet Sentiment140 test set with validation-fitted temperature scaling (`T`):

| Track / Model | Test Macro-F1 | Neg / Pos F1 | ROC-AUC | ECE | Negation F1 | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Track 1** — TF-IDF + LogReg (`track1_tfidf`) | 0.8310 | 0.8296 / 0.8324 | 0.9098 | 0.0060 | 0.7636 | 4.91 |
| **Track 2a** — 32k BPE TextCNN (`track2a_textcnn`) | 0.8375 | 0.8383 / 0.8367 | 0.9170 | **0.0031** | 0.7767 | 24.78 |
| **Track 2b** — 32k BPE Attention BiLSTM (`track2b_attnbilstm`) | 0.8509 | 0.8503 / 0.8514 | 0.9281 | 0.0166 | 0.8061 | 33.50 |
| **Track 3a** — Twitter-RoBERTa (`track3a_twitter_roberta`) | 0.8852 | 0.8861 / 0.8844 | 0.9548 | 0.0186 | **0.8555** | 478.91 |
| **Track 4** — Calibrated Ensemble (`track4_ensemble`) | **0.8862** | **0.8869 / 0.8854** | **0.9555** | 0.0163 | **0.8555** | 542.10 |

- **Zero-leak generalization:** Deduplicated train/val splits (`0` overlap) yield a zero-leak clean test Macro-F1 (`n = 314,972`) within `0.0007` of full test across all tracks (`0.8862` vs. `0.8862` for Track 4).
- **Calibration & hard slices:** Temperature scaling cuts TextCNN ECE by 83% (`0.0184 -> 0.0031`) and BiLSTM ECE by 39%, while contextual modeling gains `+0.0919` Macro-F1 over TF-IDF on negated tweets (`n = 70,924`).

See [`results/benchmarks.md`](results/benchmarks.md) for per-class precision/recall, confusion matrices, calibration deltas, ensemble weights, and all 5 diagnostic slices, and [`results/noise_audit.md`](results/noise_audit.md) for the confident-learning label-noise audit (`2.28%` high-confidence distant-supervision disagreements).

## Training & Testing

All training CLIs use the benchmark hyperparameters by default (seed `42`, `max_len=96`, canonical cached splits):

```powershell
# Track 1: Sparse Word(1-3) + Char(3-5) TF-IDF + Logistic Regression (CPU)
.venv\Scripts\python.exe -m src.sentiment.tracks.tfidf_baseline

# Track 2a & 2b: From-scratch 32k BPE TextCNN and Attention BiLSTM (GPU)
.venv\Scripts\python.exe -m src.sentiment.train_neural --model text_cnn --run-dir artifacts/track2a_textcnn
.venv\Scripts\python.exe -m src.sentiment.train_neural --model attn_bilstm --run-dir artifacts/track2b_attnbilstm

# Track 3a: Twitter-RoBERTa fine-tuning in bf16 (also supports --model-name microsoft/deberta-v3-base)
.venv\Scripts\python.exe -m src.sentiment.train_transformer

# Track 4: Calibrated simplex ensemble + validation label-noise audit (CPU)
.venv\Scripts\python.exe -m src.sentiment.tracks.ensemble --runs artifacts/track1_tfidf artifacts/track2a_textcnn artifacts/track2b_attnbilstm artifacts/track3a_twitter_roberta

# Evaluate any run & verify unit + regression tests
.venv\Scripts\python.exe -m src.sentiment.evaluate --run-dir artifacts/track4_ensemble
.venv\Scripts\python.exe -m pytest tests/ -v
```

## Project Layout

```text
├── predict.py                      # Unified inference CLI & SentimentPredictor Python API
├── requirements.txt                # Python dependencies
├── src/sentiment/
│   ├── config.py, data.py          # Label schema, seeding, leak-free split builder & cache
│   ├── preprocess.py, tokenizer.py # Tweet preprocessing profiles & 32k Byte-Level BPE tokenizer
│   ├── metrics.py, evaluate.py     # F-scores, ROC-AUC, ECE, slices, calibration & evaluation CLI
│   ├── train_neural.py             # Track 2a/2b PyTorch trainer (models/text_cnn.py, attn_rnn.py)
│   ├── train_transformer.py        # Track 3 PyTorch Transformer trainer (RoBERTa / DeBERTa-v3)
│   └── tracks/                     # Track 1 (tfidf_baseline.py) & Track 4 (ensemble.py)
├── tests/                          # Unit, contract & end-to-end regression suite (12 tests)
└── results/
    ├── benchmarks.md               # Full F-score, per-class, calibration, slice & ensemble tables
    └── noise_audit.md              # Confident-learning validation label-noise report
```
