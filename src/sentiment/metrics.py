"""Evaluation metrics, calibration, error slicing, and benchmark reporting."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

_NEGATION_RE = re.compile(
    r"(?:\b(?:not|no|never|none|nothing|nowhere|neither|nor|hardly|scarcely|barely|without|cannot)\b"
    r"|\b\w+n['\u2019]t\b)",
    re.IGNORECASE,
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable NumPy softmax along the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _nll_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    correct_logits = shifted[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - correct_logits))


def _binary_log_loss_from_probs(probs_pos: np.ndarray, labels: np.ndarray, eps: float = 1e-15) -> float:
    if len(labels) == 0:
        return 0.0
    p = np.clip(np.asarray(probs_pos, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_ece(probs_pos: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE) over n_bins equal bins."""
    p = np.asarray(probs_pos, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 0.0

    preds = (p >= 0.5).astype(np.int64)
    confidences = np.where(preds == 1, p, 1.0 - p)
    accuracies = (preds == y).astype(np.float64)

    bin_ids = np.clip((confidences * n_bins).astype(np.int64), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def compute_slice_metrics(
    texts: Sequence[str],
    probs_pos: np.ndarray,
    labels: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute accuracy, Macro-F1, ROC-AUC, and log-loss on key diagnostic slices."""
    p = np.asarray(probs_pos, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = (p >= 0.5).astype(np.int64)
    n = len(y)

    if len(texts) != n:
        raise ValueError(f"texts length ({len(texts)}) != labels length ({n})")

    negation_mask = np.fromiter((bool(_NEGATION_RE.search(t)) for t in texts), dtype=bool, count=n)
    short_mask = np.fromiter((len(t.split()) <= 5 for t in texts), dtype=bool, count=n)
    excl_mask = np.fromiter(("!" in t for t in texts), dtype=bool, count=n)
    quest_mask = np.fromiter(("?" in t for t in texts), dtype=bool, count=n)
    mention_mask = np.fromiter((("@" in t or "<USER>" in t) for t in texts), dtype=bool, count=n)

    masks = {
        "negation": negation_mask,
        "short": short_mask,
        "exclamation": excl_mask,
        "question": quest_mask,
        "mention": mention_mask,
    }

    results: dict[str, dict[str, Any]] = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        if count == 0:
            results[name] = {
                "count": 0,
                "accuracy": None,
                "macro_f1": None,
                "roc_auc": None,
                "log_loss": None,
            }
            continue
        y_s = y[mask]
        p_s = p[mask]
        pred_s = preds[mask]
        auc = float(roc_auc_score(y_s, p_s)) if len(np.unique(y_s)) == 2 else None
        results[name] = {
            "count": count,
            "accuracy": float(accuracy_score(y_s, pred_s)),
            "macro_f1": float(f1_score(y_s, pred_s, average="macro", zero_division=0)),
            "roc_auc": auc,
            "log_loss": _binary_log_loss_from_probs(p_s, y_s),
        }
    return results


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T in (0.05, 10.0) minimizing validation NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"Expected val_logits of shape (N, 2), got {logits.shape}")
    if len(labels) != logits.shape[0]:
        raise ValueError(f"val_logits ({logits.shape[0]}) and val_labels ({len(labels)}) length mismatch")

    res = minimize_scalar(
        lambda t: _nll_from_logits(logits, labels, temperature=t),
        bounds=(0.05, 10.0),
        method="bounded",
    )
    return float(res.x)


def evaluate_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
    texts: Sequence[str] | None = None,
    clean_mask: np.ndarray | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate 2-class logits with optional temperature scaling, clean-test mask, and slices."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected logits of shape (N, 2), got {arr.shape}")
    if len(y) != arr.shape[0]:
        raise ValueError(f"logits ({arr.shape[0]}) and labels ({len(y)}) length mismatch")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    probs = softmax_np(arr / float(temperature))
    probs_pos = probs[:, 1]
    preds = np.argmax(probs, axis=1)

    auc = float(roc_auc_score(y, probs_pos)) if len(np.unique(y)) == 2 else None
    result: dict[str, Any] = {
        "n_samples": int(len(y)),
        "temperature": float(temperature),
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "roc_auc": auc,
        "log_loss": _nll_from_logits(arr, y, temperature=temperature),
        "ece": compute_ece(probs_pos, y),
        "confusion_matrix": confusion_matrix(y, preds, labels=[0, 1]).tolist(),
    }

    if clean_mask is not None:
        mask = np.asarray(clean_mask, dtype=bool)
        if len(mask) != len(y):
            raise ValueError(f"clean_mask length ({len(mask)}) != labels length ({len(y)})")
        clean_count = int(mask.sum())
        result["clean_n_samples"] = clean_count
        if clean_count > 0:
            y_c = y[mask]
            p_c = probs_pos[mask]
            pred_c = preds[mask]
            result["clean_accuracy"] = float(accuracy_score(y_c, pred_c))
            result["clean_macro_f1"] = float(f1_score(y_c, pred_c, average="macro", zero_division=0))
            result["clean_roc_auc"] = (
                float(roc_auc_score(y_c, p_c)) if len(np.unique(y_c)) == 2 else None
            )
            result["clean_log_loss"] = _nll_from_logits(arr[mask], y_c, temperature=temperature)
            result["clean_ece"] = compute_ece(p_c, y_c)
        else:
            result["clean_accuracy"] = None
            result["clean_macro_f1"] = None
            result["clean_roc_auc"] = None
            result["clean_log_loss"] = None
            result["clean_ece"] = None

    if texts is not None:
        result["slices"] = compute_slice_metrics(texts, probs_pos, y)

    return result


def _extract_split_metrics(metrics: dict[str, Any], split: str) -> dict[str, Any]:
    for key in (f"{split}_calibrated", split, f"{split}_uncalibrated"):
        val = metrics.get(key)
        if isinstance(val, dict) and "accuracy" in val:
            return val
    if split == "test" and "accuracy" in metrics:
        return metrics
    return {}


def _fmt_float(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "-"
    try:
        return f"{float(val) * 100:.2f}%"
    except (TypeError, ValueError):
        return "-"


def update_benchmark_table(
    results_dir: str | Path = "results",
    artifacts_dir: str | Path = "artifacts",
) -> str:
    """Aggregate all artifacts/*/metrics.json into results/benchmarks.md."""
    art_root = Path(artifacts_dir)
    res_root = Path(results_dir)
    res_root.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, list[str]]] = []
    if art_root.exists():
        for metrics_path in sorted(art_root.glob("*/metrics.json")):
            run_dir = metrics_path.parent
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            meta_path = run_dir / "meta.json"
            meta: dict[str, Any] = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            run_name = str(meta.get("run_name") or run_dir.name)
            track = str(meta.get("track") or run_name)
            model_type = str(meta.get("model_type") or "-")
            val_m = _extract_split_metrics(metrics, "val")
            test_m = _extract_split_metrics(metrics, "test")

            neg_acc = None
            slices = test_m.get("slices")
            if isinstance(slices, dict) and isinstance(slices.get("negation"), dict):
                neg_acc = slices["negation"].get("accuracy")

            temp = meta.get("temperature", test_m.get("temperature", val_m.get("temperature")))
            size_mb = meta.get("checkpoint_size_mb")

            cols = [
                track,
                run_name,
                model_type,
                _fmt_pct(val_m.get("accuracy")),
                _fmt_pct(test_m.get("accuracy")),
                _fmt_pct(test_m.get("clean_accuracy")),
                _fmt_float(test_m.get("macro_f1")),
                _fmt_float(test_m.get("roc_auc")),
                _fmt_float(test_m.get("log_loss")),
                _fmt_float(test_m.get("ece")),
                _fmt_pct(neg_acc),
                _fmt_float(temp, digits=3),
                _fmt_float(size_mb, digits=2) if size_mb is not None else "-",
            ]
            rows.append((track, run_name, cols))

    rows.sort(key=lambda item: (item[0], item[1]))

    header = (
        "# Sentiment140 Multi-Track Benchmark Results\n\n"
        "| Track | Run | Model | Val Acc | Test Acc | Clean Test Acc | Test Macro-F1 | "
        "Test ROC-AUC | Test Log-Loss | Test ECE | Negation Acc | Temp (T) | Size (MB) |\n"
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    body_lines = ["| " + " | ".join(cols) + " |" for _, _, cols in rows]
    if not body_lines:
        body_lines = ["| - | _No completed runs yet_ | - | - | - | - | - | - | - | - | - | - | - |"]

    md = header + "\n".join(body_lines) + "\n"
    out_path = res_root / "benchmarks.md"
    out_path.write_text(md, encoding="utf-8")
    return md
