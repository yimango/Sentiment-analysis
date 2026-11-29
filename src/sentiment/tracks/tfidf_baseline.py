"""Track 1: Fast Sparse TF-IDF (Word + Char_wb) + Linear Baseline for Sentiment140."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.sentiment.artifacts import save_run_outputs
from src.sentiment.config import DEFAULT_SEED, LABEL_MAP, seed_everything
from src.sentiment.data import load_sentiment140_splits
from src.sentiment.metrics import (
    evaluate_predictions,
    fit_temperature,
    update_benchmark_table,
)
from src.sentiment.preprocess import preprocess_batch

WORD_TOKEN_PATTERN = (
    r"(?u)<[A-Z]+>|[a-z0-9]+'[a-z]+|[a-z0-9]+|[!?]|[:;=8][\-o\*]?[\)\(\]\[dDpP/\\]"
)


def decision_scores_to_logits(scores: np.ndarray) -> np.ndarray:
    """Convert 1D binary decision scores s to 2-class float32 logits [-0.5*s, 0.5*s].

    Ensures softmax(logits)[:, 1] == sigmoid(s).
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    return np.stack([-0.5 * s, 0.5 * s], axis=1).astype(np.float32)


def build_feature_union(
    num_train_docs: int | None = None,
    word_lowercase: bool = False,
) -> FeatureUnion:
    """Build sparse CSR FeatureUnion combining word (1-3) and char_wb (3-5) TF-IDF."""
    word_min_df = 3
    char_min_df = 5
    if num_train_docs is not None and num_train_docs < 100:
        word_min_df = 1
        char_min_df = 1

    word_vec = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=word_min_df,
        max_features=200_000,
        sublinear_tf=True,
        token_pattern=WORD_TOKEN_PATTERN,
        lowercase=word_lowercase,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=char_min_df,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return FeatureUnion(
        transformer_list=[
            ("word", word_vec),
            ("char", char_vec),
        ]
    )


def extract_top_features(
    feature_union: FeatureUnion,
    clf: Any,
    top_k: int = 15,
) -> dict[str, list[dict[str, float | str]]]:
    """Extract top-k positive and negative weighted n-gram features."""
    feature_names = feature_union.get_feature_names_out()
    coefs = np.asarray(clf.coef_, dtype=np.float64).ravel()

    k = min(top_k, len(coefs))
    top_pos_idx = np.argsort(coefs)[-k:][::-1]
    top_neg_idx = np.argsort(coefs)[:k]

    top_pos = [
        {"feature": str(feature_names[i]), "weight": float(coefs[i])}
        for i in top_pos_idx
    ]
    top_neg = [
        {"feature": str(feature_names[i]), "weight": float(coefs[i])}
        for i in top_neg_idx
    ]
    return {"positive": top_pos, "negative": top_neg}


def train_and_evaluate(
    run_dir: str = "artifacts/track1_tfidf",
    max_train_samples: int | None = None,
    seed: int = DEFAULT_SEED,
    train_path: str = "train.jsonl",
    test_path: str = "test.jsonl",
    cache_dir: str = "artifacts/splits",
) -> dict[str, Any]:
    """Run full Track 1 TF-IDF + linear model training, selection, calibration, and eval."""
    t_start = time.perf_counter()
    seed_everything(seed)

    print(f"[Track 1] Loading Sentiment140 splits (seed={seed})...")
    splits = load_sentiment140_splits(
        train_path=train_path,
        test_path=test_path,
        cache_dir=cache_dir,
        seed=seed,
    )

    train_texts = splits.train_texts
    train_labels = np.asarray(splits.train_labels, dtype=np.int64)
    val_texts = splits.val_texts
    val_labels = np.asarray(splits.val_labels, dtype=np.int64)
    test_texts = splits.test_texts
    test_labels = np.asarray(splits.test_labels, dtype=np.int64)
    test_clean_mask = np.asarray(splits.test_clean_mask, dtype=bool)

    if max_train_samples is not None and max_train_samples < len(train_texts):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_texts), size=max_train_samples, replace=False)
        idx.sort()
        train_texts = [train_texts[i] for i in idx]
        train_labels = train_labels[idx]
        print(f"[Track 1] Subsampled training set to {len(train_texts):,} examples.")

    print(
        f"[Track 1] Split sizes -> train: {len(train_texts):,}, "
        f"val: {len(val_texts):,}, test: {len(test_texts):,} "
        f"(clean test: {int(test_clean_mask.sum()):,})"
    )

    t0 = time.perf_counter()
    print("[Track 1] Preprocessing train/val/test with profile='neural_tweet'...")
    train_proc = preprocess_batch(train_texts, profile="neural_tweet")
    val_proc = preprocess_batch(val_texts, profile="neural_tweet")
    test_proc = preprocess_batch(test_texts, profile="neural_tweet")
    print(f"[Track 1] Preprocessing done in {time.perf_counter() - t0:.1f}s.")

    # neural_tweet lowercases all text while keeping <USER>, <URL>, <EMPTY> uppercase,
    # so lowercase=False preserves <[A-Z]+> matching in WORD_TOKEN_PATTERN.
    word_lowercase = False

    t0 = time.perf_counter()
    print(
        f"[Track 1] Fitting sparse CSR FeatureUnion (word_lowercase={word_lowercase})..."
    )
    feature_union = build_feature_union(
        num_train_docs=len(train_proc),
        word_lowercase=word_lowercase,
    )
    X_train = feature_union.fit_transform(train_proc)
    X_val = feature_union.transform(val_proc)
    X_test = feature_union.transform(test_proc)
    print(
        f"[Track 1] Sparse matrices -> X_train: {X_train.shape} (nnz={X_train.nnz:,}, dtype={X_train.dtype}), "
        f"X_val: {X_val.shape}, X_test: {X_test.shape} in {time.perf_counter() - t0:.1f}s."
    )

    candidates: list[tuple[str, Any]] = [
        (
            "logreg_c2.0",
            LogisticRegression(
                C=2.0,
                solver="lbfgs",
                max_iter=200,
                random_state=seed,
            ),
        ),
        (
            "logreg_c1.0",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=200,
                random_state=seed,
            ),
        ),
        (
            "linear_svc_c0.5",
            LinearSVC(
                C=0.5,
                max_iter=1000,
                random_state=seed,
            ),
        ),
    ]

    candidate_results: dict[str, dict[str, Any]] = {}
    best_name: str | None = None
    best_clf: Any = None
    best_val_logits: np.ndarray | None = None
    best_temp: float = 1.0
    best_score_tuple: tuple[float, float] = (-1.0, -float("inf"))

    for cand_name, clf in candidates:
        t_cand = time.perf_counter()
        print(f"[Track 1] Training candidate '{cand_name}'...")
        clf.fit(X_train, train_labels)
        val_scores = clf.decision_function(X_val)
        val_logits = decision_scores_to_logits(val_scores)

        val_uncal = evaluate_predictions(
            val_logits,
            val_labels,
            texts=None,
            clean_mask=None,
            temperature=1.0,
        )
        temp_cand = float(fit_temperature(val_logits, val_labels))
        val_cal = evaluate_predictions(
            val_logits,
            val_labels,
            texts=None,
            clean_mask=None,
            temperature=temp_cand,
        )
        elapsed = time.perf_counter() - t_cand

        candidate_results[cand_name] = {
            "val_uncalibrated_accuracy": float(val_uncal["accuracy"]),
            "val_uncalibrated_log_loss": float(val_uncal["log_loss"]),
            "val_uncalibrated_ece": float(val_uncal["ece"]),
            "temperature": temp_cand,
            "val_calibrated_accuracy": float(val_cal["accuracy"]),
            "val_calibrated_macro_f1": float(val_cal["macro_f1"]),
            "val_calibrated_roc_auc": float(val_cal["roc_auc"]),
            "val_calibrated_log_loss": float(val_cal["log_loss"]),
            "val_calibrated_ece": float(val_cal["ece"]),
            "train_seconds": round(elapsed, 2),
        }
        print(
            f"  -> {cand_name}: val_acc={val_cal['accuracy']:.5f}, "
            f"val_nll={val_cal['log_loss']:.5f} (uncal={val_uncal['log_loss']:.5f}), "
            f"val_ece={val_cal['ece']:.5f}, T={temp_cand:.4f} ({elapsed:.1f}s)"
        )

        # Select model with highest val accuracy (rounded to 1e-4 to prefer lower log-loss on near-ties)
        score_tuple = (
            round(float(val_cal["accuracy"]), 4),
            -float(val_cal["log_loss"]),
        )
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_name = cand_name
            best_clf = clf
            best_val_logits = val_logits
            best_temp = temp_cand

    assert best_name is not None and best_clf is not None and best_val_logits is not None
    print(f"[Track 1] Selected best model: {best_name} (T={best_temp:.4f})")

    test_scores = best_clf.decision_function(X_test)
    test_logits = decision_scores_to_logits(test_scores)

    print("[Track 1] Evaluating calibrated and uncalibrated predictions on val & test...")
    val_metrics_uncal = evaluate_predictions(
        best_val_logits,
        val_labels,
        texts=val_texts,
        clean_mask=None,
        temperature=1.0,
    )
    val_metrics_cal = evaluate_predictions(
        best_val_logits,
        val_labels,
        texts=val_texts,
        clean_mask=None,
        temperature=best_temp,
    )
    test_metrics_uncal = evaluate_predictions(
        test_logits,
        test_labels,
        texts=test_texts,
        clean_mask=test_clean_mask,
        temperature=1.0,
    )
    test_metrics_cal = evaluate_predictions(
        test_logits,
        test_labels,
        texts=test_texts,
        clean_mask=test_clean_mask,
        temperature=best_temp,
    )

    top_features = extract_top_features(feature_union, best_clf, top_k=15)
    print("\n[Track 1] Top 15 Positive N-gram Features:")
    for item in top_features["positive"]:
        print(f"  +{item['weight']:.4f}  {item['feature']}")
    print("\n[Track 1] Top 15 Negative N-gram Features:")
    for item in top_features["negative"]:
        print(f"  {item['weight']:.4f}  {item['feature']}")
    print()

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    model_file = "model.joblib"
    model_path = run_path / model_file

    pipeline = Pipeline(
        steps=[
            ("features", feature_union),
            ("clf", best_clf),
        ]
    )
    joblib.dump(pipeline, model_path, compress=3)
    checkpoint_size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 3)

    total_runtime_sec = round(time.perf_counter() - t_start, 2)

    meta: dict[str, Any] = {
        "run_name": "track1_tfidf",
        "track": "Track 1",
        "model_type": "tfidf_linear",
        "selected_classifier": best_name,
        "preprocess_profile": "neural_tweet",
        "label_map": LABEL_MAP,
        "temperature": best_temp,
        "model_file": model_file,
        "checkpoint_size_mb": checkpoint_size_mb,
        "num_features": int(X_train.shape[1]),
        "train_samples": int(len(train_texts)),
        "val_samples": int(len(val_texts)),
        "test_samples": int(len(test_texts)),
        "seed": int(seed),
        "runtime_seconds": total_runtime_sec,
        "word_lowercase": word_lowercase,
    }

    metrics: dict[str, Any] = {
        "run_name": "track1_tfidf",
        "track": "Track 1",
        "model_type": "tfidf_linear",
        "selected_classifier": best_name,
        "temperature": best_temp,
        "checkpoint_size_mb": checkpoint_size_mb,
        "runtime_seconds": total_runtime_sec,
        "val_uncalibrated": val_metrics_uncal,
        "val": val_metrics_cal,
        "test_uncalibrated": test_metrics_uncal,
        "test": test_metrics_cal,
        "candidates": candidate_results,
        "top_features": top_features,
    }

    save_run_outputs(
        run_dir=str(run_path),
        meta=meta,
        val_logits=best_val_logits,
        test_logits=test_logits,
        metrics=metrics,
    )
    update_benchmark_table()

    print(
        f"[Track 1] Done in {total_runtime_sec:.1f}s | Model: {best_name} | "
        f"Size: {checkpoint_size_mb:.2f} MB | T={best_temp:.4f}"
    )
    print(
        f"  Val  (cal): acc={val_metrics_cal['accuracy']:.5f}, "
        f"f1={val_metrics_cal['macro_f1']:.5f}, auc={val_metrics_cal['roc_auc']:.5f}, "
        f"nll={val_metrics_cal['log_loss']:.5f}, ece={val_metrics_cal['ece']:.5f}"
    )
    print(
        f"  Test (cal): acc={test_metrics_cal['accuracy']:.5f}, "
        f"clean_acc={test_metrics_cal.get('clean_accuracy', float('nan')):.5f}, "
        f"f1={test_metrics_cal['macro_f1']:.5f}, auc={test_metrics_cal['roc_auc']:.5f}, "
        f"nll={test_metrics_cal['log_loss']:.5f}, ece={test_metrics_cal['ece']:.5f}"
    )
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track 1: Sparse Word+Char TF-IDF + Linear Baseline for Sentiment140"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="artifacts/track1_tfidf",
        help="Directory to write model.joblib, meta.json, logits, and metrics.json",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on training examples for fast smoke tests",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--train-path",
        type=str,
        default="train.jsonl",
        help="Path to raw train.jsonl",
    )
    parser.add_argument(
        "--test-path",
        type=str,
        default="test.jsonl",
        help="Path to raw test.jsonl",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="artifacts/splits",
        help="Directory for cached splits",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_and_evaluate(
        run_dir=args.run_dir,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
        train_path=args.train_path,
        test_path=args.test_path,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
