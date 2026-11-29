"""Unit and contract tests for Track 0 (foundation) and Track 2 (neural models & bundle roundtrip)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_preprocess_neural_and_transformer() -> None:
    from src.sentiment.preprocess import preprocess_batch, preprocess_text

    sample = (
        "@Alice Check https://example.com/a?x=1 &amp; &quot;quoted&quot; "
        "#SooooGood! Can't believe it, don't stop?? :D :("
    )

    neural = preprocess_text(sample, profile="neural_tweet")
    assert "&amp;" not in neural and "&quot;" not in neural
    assert "&" in neural
    assert "<USER>" in neural
    assert "<URL>" in neural
    assert "@alice" not in neural.lower()
    assert "https://" not in neural and "example.com" not in neural
    assert "#soooogood" not in neural.lower()
    assert "soogood" in neural  # hashtag stripped + repeated chars capped to <= 2
    assert "can't" in neural
    assert "don't" in neural
    assert "!" in neural
    assert "?" in neural
    assert ":D" in neural or ":d" in neural
    assert ":(" in neural

    # Empty / whitespace fallback for neural_tweet
    assert preprocess_text("", profile="neural_tweet") == "<EMPTY>"
    assert preprocess_text("   \t\n  ", profile="neural_tweet") == "<EMPTY>"

    # Transformer tweet profile
    trans = preprocess_text(sample, profile="transformer_tweet")
    assert "&amp;" not in trans and "&quot;" not in trans
    assert "&" in trans and '"' in trans
    assert "@user" in trans
    assert "@Alice" not in trans
    assert "http" in trans
    assert "example.com" not in trans
    # Casing, punctuation, contractions, emoticons preserved
    assert "Check" in trans
    assert "Can't" in trans
    assert "don't" in trans
    assert "!" in trans and "?" in trans and ":D" in trans

    # Empty / whitespace fallback for transformer_tweet
    assert preprocess_text("", profile="transformer_tweet") == "."
    assert preprocess_text("   ", profile="transformer_tweet") == "."

    # Batch equivalence
    batch_inputs = [sample, "", "Plain tweet!"]
    assert preprocess_batch(batch_inputs, profile="neural_tweet") == [
        preprocess_text(t, profile="neural_tweet") for t in batch_inputs
    ]
    assert preprocess_batch(batch_inputs, profile="transformer_tweet") == [
        preprocess_text(t, profile="transformer_tweet") for t in batch_inputs
    ]


def test_data_splits_no_leakage(tmp_path: Path) -> None:
    from src.sentiment.data import SplitBundle, load_sentiment140_splits

    train_path = tmp_path / "train.jsonl"
    test_path = tmp_path / "test.jsonl"
    cache_dir = tmp_path / "splits_cache"

    train_rows: list[dict] = []
    idx = 0
    # 50 unique negative (label=0) and 50 unique positive (label=2)
    for i in range(50):
        idx += 1
        train_rows.append(
            {"id": str(idx), "text": f"neg unique tweet {i}", "label": 0, "label_text": "negative"}
        )
        idx += 1
        train_rows.append(
            {"id": str(idx), "text": f"pos unique tweet {i}", "label": 2, "label_text": "positive"}
        )

    # Exact duplicates (same label) - must be deduplicated before split so train & val never overlap
    for i in range(10):
        idx += 1
        train_rows.append(
            {"id": str(idx), "text": f"neg unique tweet {i}", "label": 0, "label_text": "negative"}
        )
        idx += 1
        train_rows.append(
            {"id": str(idx), "text": f"  pos unique tweet {i}  ", "label": 2, "label_text": "positive"}
        )

    # Conflicting labels for same stripped text - must be dropped from train and val
    conflict_texts = ["conflicting tweet alpha", "conflicting tweet beta"]
    for ct in conflict_texts:
        idx += 1
        train_rows.append({"id": str(idx), "text": ct, "label": 0, "label_text": "negative"})
        idx += 1
        train_rows.append({"id": str(idx), "text": f" {ct} ", "label": 2, "label_text": "positive"})

    # Synthetic test set: includes clean rows, duplicate test rows, and train-overlapping rows
    test_rows = [
        {"id": "t1", "text": "brand new clean test neg", "label": 0, "label_text": "negative"},
        {"id": "t2", "text": "brand new clean test pos", "label": 2, "label_text": "positive"},
        {"id": "t3", "text": "brand new clean test pos", "label": 2, "label_text": "positive"},  # dup test row
        {"id": "t4", "text": "neg unique tweet 0", "label": 0, "label_text": "negative"},  # overlaps train
        {"id": "t5", "text": "  pos unique tweet 1  ", "label": 2, "label_text": "positive"},  # stripped overlap
        {"id": "t6", "text": "conflicting tweet alpha", "label": 0, "label_text": "negative"},  # in raw train
    ]

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row) + "\n")

    bundle = load_sentiment140_splits(
        train_path=str(train_path),
        test_path=str(test_path),
        cache_dir=str(cache_dir),
        val_ratio=0.10,
        seed=42,
    )
    assert isinstance(bundle, SplitBundle)

    # Label remap {0, 2} -> {0, 1} with int64 dtype
    for arr in (bundle.train_labels, bundle.val_labels, bundle.test_labels):
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.int64
        assert set(np.unique(arr).tolist()).issubset({0, 1})

    # Expected test labels in exact original order
    assert bundle.test_labels.tolist() == [0, 1, 1, 0, 1, 0]
    assert len(bundle.test_texts) == len(test_rows)
    assert bundle.test_texts == [r["text"] for r in test_rows]

    # Conflicting train texts dropped completely
    train_norm = {t.strip() for t in bundle.train_texts}
    val_norm = {t.strip() for t in bundle.val_texts}
    for ct in conflict_texts:
        assert ct not in train_norm
        assert ct not in val_norm

    # Zero train/val exact-text overlap
    assert len(train_norm & val_norm) == 0
    assert len(bundle.train_texts) + len(bundle.val_texts) == 100
    assert len(bundle.val_texts) == 10

    # test_clean_mask accurately flags exact stripped overlap with raw train.jsonl
    assert bundle.test_clean_mask.dtype == np.bool_
    assert bundle.test_clean_mask.tolist() == [True, True, True, False, False, False]

    # Reload from cache yields identical split
    bundle_cached = load_sentiment140_splits(
        train_path=str(train_path),
        test_path=str(test_path),
        cache_dir=str(cache_dir),
        val_ratio=0.10,
        seed=42,
    )
    assert bundle_cached.train_texts == bundle.train_texts
    assert bundle_cached.val_texts == bundle.val_texts
    assert np.array_equal(bundle_cached.test_clean_mask, bundle.test_clean_mask)


def test_text_cnn_and_attn_bilstm_forward_and_dropout() -> None:
    from src.sentiment.models.attn_rnn import AttentionBiLSTM
    from src.sentiment.models.text_cnn import TextCNN

    torch.manual_seed(42)

    cnn = TextCNN(
        vocab_size=128,
        embed_dim=32,
        num_filters=16,
        kernel_sizes=(2, 3, 4, 5),
        dropout=0.5,
        embed_dropout=0.5,
        num_classes=2,
        pad_idx=0,
    )
    lstm = AttentionBiLSTM(
        vocab_size=128,
        embed_dim=32,
        hidden_dim=24,
        num_layers=2,
        dropout=0.5,
        embed_dropout=0.5,
        num_classes=2,
        pad_idx=0,
    )

    for model in (cnn, lstm):
        model.eval()

        # Standard batch forward
        x = torch.tensor(
            [
                [5, 12, 7, 9, 11, 0, 0, 0],
                [3, 8, 0, 0, 0, 0, 0, 0],
                [2, 4, 6, 8, 10, 12, 14, 16],
                [9, 1, 2, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        out = model(x)
        assert out.shape == (4, 2)
        assert torch.isfinite(out).all()

        # 1-token short input handling (no Conv1d or pack_padded_sequence crash)
        x_short = torch.tensor([[7], [15]], dtype=torch.long)
        out_short = model(x_short)
        assert out_short.shape == (2, 2)
        assert torch.isfinite(out_short).all()

        # All-pad defensive input
        x_all_pad = torch.zeros((2, 3), dtype=torch.long)
        out_pad = model(x_all_pad)
        assert out_pad.shape == (2, 2)
        assert torch.isfinite(out_pad).all()

        # Padding mask invariance in eval(): appending extra trailing pad tokens does not alter logits
        x_pad_a = torch.tensor([[5, 12, 7, 9, 11, 0, 0, 0, 0, 0]], dtype=torch.long)
        x_pad_b = torch.tensor(
            [[5, 12, 7, 9, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.long,
        )
        with torch.no_grad():
            logits_a = model(x_pad_a)
            logits_b = model(x_pad_b)
        assert torch.allclose(logits_a, logits_b, atol=1e-4), (
            f"{model.__class__.__name__} failed padding invariance: {logits_a} vs {logits_b}"
        )

        # Deterministic in eval()
        with torch.no_grad():
            e1 = model(x)
            e2 = model(x)
        assert torch.equal(e1, e2)

        # Dropout active in train() + non-zero gradients
        model.train()
        x_train = torch.randint(1, 120, (8, 16), dtype=torch.long)
        t1 = model(x_train)
        t2 = model(x_train)
        assert not torch.allclose(t1, t2), f"{model.__class__.__name__} dropout appears inactive in train()"

        model.zero_grad(set_to_none=True)
        loss = t1.pow(2).mean()
        loss.backward()
        grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and sum(grad_norms) > 0.0


def test_metrics_and_temperature_scaling() -> None:
    from src.sentiment.metrics import (
        compute_ece,
        compute_slice_metrics,
        evaluate_predictions,
        fit_temperature,
        softmax_np,
    )

    # Stable softmax
    probs = softmax_np(np.array([[1000.0, 1000.0], [-500.0, 500.0]], dtype=np.float32))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[0], [0.5, 0.5])
    assert np.isfinite(probs).all()

    # ECE sanity
    labels_ece = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    perfect_probs = np.array([0.01, 0.01, 0.01, 0.01, 0.99, 0.99, 0.99, 0.99])
    wrong_overconf = np.array([0.99, 0.99, 0.99, 0.99, 0.01, 0.01, 0.01, 0.01])
    assert compute_ece(perfect_probs, labels_ece) < 0.05
    assert compute_ece(wrong_overconf, labels_ece) > 0.80

    # Synthetic overconfident logits -> temperature scaling reduces NLL
    rng = np.random.default_rng(42)
    n = 1000
    true_scores = rng.normal(0.0, 1.2, size=n)
    true_probs = 1.0 / (1.0 + np.exp(-true_scores))
    labels = (rng.uniform(size=n) < true_probs).astype(np.int64)
    # Multiply logits by 5x to make them severely overconfident
    overconf_logits = np.stack([-2.5 * true_scores, 2.5 * true_scores], axis=1).astype(np.float32)

    uncal = evaluate_predictions(overconf_logits, labels, temperature=1.0)
    temp = fit_temperature(overconf_logits, labels)
    cal = evaluate_predictions(overconf_logits, labels, temperature=temp)

    assert temp > 1.5
    assert cal["log_loss"] < uncal["log_loss"]
    assert cal["ece"] < uncal["ece"]
    assert 0.5 < cal["roc_auc"] <= 1.0
    assert 0.0 <= cal["macro_f1"] <= 1.0

    # Slice extraction including negation, short, exclamation, question, mention
    texts = [
        "Not bad at all!",
        "I don't like this",
        "@alice why is it broken?",
        "Love it!",
        "This is a much longer neutralish positive movie review without special chars",
        "Never going back again",
    ]
    slice_logits = np.array(
        [
            [-1.0, 2.0],
            [2.0, -1.0],
            [1.5, -1.5],
            [-2.0, 2.0],
            [-1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.float32,
    )
    slice_labels = np.array([1, 0, 0, 1, 1, 0], dtype=np.int64)
    clean_mask = np.array([True, True, False, True, True, False], dtype=np.bool_)

    probs_pos = softmax_np(slice_logits)[:, 1]
    slices = compute_slice_metrics(texts, probs_pos, slice_labels)
    assert "negation" in slices
    neg_slice = slices["negation"]
    assert isinstance(neg_slice, dict)
    # 3 negation sentences: "Not bad at all!", "I don't like this", "Never going back again"
    count_key = next((k for k in ("count", "n", "support", "num_samples") if k in neg_slice), None)
    if count_key is not None:
        assert neg_slice[count_key] >= 3
    assert neg_slice["accuracy"] == pytest.approx(1.0)

    ev = evaluate_predictions(
        slice_logits,
        slice_labels,
        texts=texts,
        clean_mask=clean_mask,
        temperature=1.0,
    )
    assert ev["accuracy"] == pytest.approx(1.0)
    assert ev["clean_accuracy"] == pytest.approx(1.0)
    assert "slices" in ev and "negation" in ev["slices"]


def test_bundle_roundtrip(tmp_path: Path) -> None:
    import predict
    from src.sentiment.config import LABEL_MAP
    from src.sentiment.models.attn_rnn import AttentionBiLSTM
    from src.sentiment.models.text_cnn import TextCNN
    from src.sentiment.preprocess import preprocess_batch
    from src.sentiment.tokenizer import TweetBPETokenizer

    torch.manual_seed(123)

    corpus = [
        "i love this movie! it is so good :D",
        "this is awful and terrible :(",
        "not bad at all, can't complain!",
        "<USER> check <URL> this update is sick!!",
        "don't waste your time on this mess??",
        "couldn't be happier today!",
    ] * 20

    tok = TweetBPETokenizer(vocab_size=256, min_frequency=1)
    tok.train(corpus)
    tok_path = tmp_path / "tokenizer_bpe_test.json"
    tok.save(str(tok_path))

    # Reload tokenizer to get exact vocab size
    tok_loaded = TweetBPETokenizer.load(str(tok_path))
    vocab_size = getattr(tok_loaded, "vocab_size", None)
    if vocab_size is None:
        vocab_size = tok_loaded.tokenizer.get_vocab_size()

    sample_texts = [
        "I love this movie!",
        "This is awful.",
        "@alice omg this update is sooo sick!! :D",
        "",
    ]

    model_specs = [
        (
            "text_cnn",
            TextCNN,
            {
                "vocab_size": vocab_size,
                "embed_dim": 32,
                "num_filters": 16,
                "kernel_sizes": (2, 3, 4, 5),
                "dropout": 0.3,
                "embed_dropout": 0.2,
                "num_classes": 2,
                "pad_idx": 0,
            },
        ),
        (
            "attn_bilstm",
            AttentionBiLSTM,
            {
                "vocab_size": vocab_size,
                "embed_dim": 32,
                "hidden_dim": 24,
                "num_layers": 2,
                "dropout": 0.3,
                "embed_dropout": 0.2,
                "num_classes": 2,
                "pad_idx": 0,
            },
        ),
    ]

    for model_type, model_cls, model_cfg in model_specs:
        run_dir = tmp_path / f"run_{model_type}"
        run_dir.mkdir(parents=True, exist_ok=True)

        model = model_cls(**model_cfg)
        model.eval()

        # Compute expected logits directly on CPU
        prepped = preprocess_batch(sample_texts, profile="neural_tweet")
        encoded = tok_loaded.encode_batch(prepped, max_length=96)
        max_len = max(max(len(ids) for ids in encoded), 5 if model_type == "text_cnn" else 1)
        padded = [ids + [0] * (max_len - len(ids)) for ids in encoded]
        input_tensor = torch.tensor(padded, dtype=torch.long)
        with torch.no_grad():
            expected_logits = model(input_tensor).cpu().numpy().astype(np.float32)

        bundle = {
            "state_dict": model.state_dict(),
            "model_type": model_type,
            "model_config": model_cfg,
            "preprocess_profile": "neural_tweet",
            "label_map": LABEL_MAP,
            "temperature": 1.0,
            "tokenizer_path": str(tok_path),
            "max_len": 96,
        }
        torch.save(bundle, run_dir / "bundle.pt")
        meta = {
            "run_name": f"test_{model_type}",
            "model_type": model_type,
            "preprocess_profile": "neural_tweet",
            "label_map": {str(k): v for k, v in LABEL_MAP.items()},
            "temperature": 1.0,
            "tokenizer_path": str(tok_path),
            "max_len": 96,
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        predictor = predict.SentimentPredictor.from_run_dir(str(run_dir), device="cpu")
        got_logits = np.asarray(predictor.predict_logits(sample_texts), dtype=np.float32)

        assert got_logits.shape == expected_logits.shape
        assert np.array_equal(got_logits, expected_logits), (
            f"Bundle roundtrip logits not bit-identical for {model_type}:\n"
            f"max diff = {np.max(np.abs(got_logits - expected_logits))}"
        )

        preds = predictor.predict(sample_texts)
        assert len(preds) == len(sample_texts)
