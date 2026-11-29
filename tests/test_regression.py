"""End-to-end track verification and regression tests across all tracks.

Runnable per-track via pytest -k, e.g.:
    pytest tests/test_regression.py -k "legacy or track1"
    pytest tests/test_regression.py -k "track2"
    pytest tests/test_regression.py -k "track3"
    pytest tests/test_regression.py -k "track4"
Or across the full completed project:
    pytest tests/test_pipeline.py tests/test_regression.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEGACY_SCRIPTS = [
    "cnn_main.py",
    "lstm_main.py",
    "stacked_lstm.py",
    "transformer_main.py",
    "lstm_interaction.py",
]

STRESS_PROMPTS: list[tuple[str, int]] = [
    ("I love this movie!", 1),
    ("This is awful.", 0),
    ("Not bad at all", 1),
    ("I wanted to love it, but it was a complete waste of time", 0),
    ("Couldn't be happier!", 1),
    ("@alice omg this update is sooo sick!! :D", 1),
    ("@bob smdh broke again... &amp; no fix??", 0),
]

EXPECTED_TEST_ROWS = 320_000


def _load_json(path: Path) -> dict[str, Any]:
    assert path.exists(), f"Missing required file: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected JSON object in {path}"
    return data


def _extract_split_metrics(metrics: dict[str, Any], split: str, calibrated: bool = True) -> dict[str, Any]:
    """Flexible accessor supporting both flat (val/test) and nested (calibrated/uncalibrated) layouts."""
    if calibrated:
        candidates = [
            (f"{split}_calibrated",),
            ("calibrated", split),
            (split, "calibrated"),
            (split,),
        ]
    else:
        candidates = [
            (f"{split}_uncalibrated",),
            (f"{split}_raw",),
            ("uncalibrated", split),
            (split, "uncalibrated"),
            ("raw", split),
            (split, "raw"),
        ]

    for path in candidates:
        cur: Any = metrics
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, dict) and "accuracy" in cur:
            return cur

    raise KeyError(
        f"Could not find {'calibrated' if calibrated else 'uncalibrated'} '{split}' metrics in keys={list(metrics.keys())}"
    )


def _extract_temperature(meta: dict[str, Any], metrics: dict[str, Any]) -> float:
    for container in (meta, metrics):
        for key in ("temperature", "calibrated_temperature", "temp", "T"):
            if key in container and container[key] is not None:
                return float(container[key])
    raise KeyError(
        f"No temperature found in meta ({list(meta.keys())}) or metrics ({list(metrics.keys())})"
    )


def _extract_negation_accuracy(split_metrics: dict[str, Any]) -> float:
    slices = split_metrics.get("slices", {})
    assert isinstance(slices, dict) and "negation" in slices, (
        f"Missing negation slice in metrics: {list(slices.keys()) if isinstance(slices, dict) else slices}"
    )
    neg = slices["negation"]
    assert "accuracy" in neg, f"Missing accuracy in negation slice: {neg}"
    return float(neg["accuracy"])


def _validate_run_artifacts(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    assert run_dir.exists() and run_dir.is_dir(), f"Run directory does not exist: {run_dir}"

    meta = _load_json(run_dir / "meta.json")
    metrics = _load_json(run_dir / "metrics.json")

    temp = _extract_temperature(meta, metrics)
    assert np.isfinite(temp) and temp > 0.0, f"Invalid temperature {temp} in {run_dir}"

    val_path = run_dir / "val_logits.npy"
    test_path = run_dir / "test_logits.npy"
    assert val_path.exists(), f"Missing {val_path}"
    assert test_path.exists(), f"Missing {test_path}"

    val_logits = np.load(val_path)
    test_logits = np.load(test_path)

    assert val_logits.ndim == 2 and val_logits.shape[1] == 2 and val_logits.shape[0] > 0, (
        f"Unexpected val_logits shape in {run_dir}: {val_logits.shape}"
    )
    assert test_logits.shape == (EXPECTED_TEST_ROWS, 2), (
        f"Unexpected test_logits shape in {run_dir}: {test_logits.shape} != ({EXPECTED_TEST_ROWS}, 2)"
    )
    assert np.isfinite(val_logits).all(), f"NaN/Inf in {val_path}"
    assert np.isfinite(test_logits).all(), f"NaN/Inf in {test_path}"

    return meta, metrics


def _parse_predicted_label(pred_item: Any) -> int:
    """Normalize prediction outputs from SentimentPredictor.predict() to binary int {0, 1}."""
    if isinstance(pred_item, (int, np.integer)):
        return int(pred_item)
    if isinstance(pred_item, dict):
        if "label_id" in pred_item:
            return int(pred_item["label_id"])
        if "pred" in pred_item:
            return int(pred_item["pred"])
        if "label" in pred_item:
            val = pred_item["label"]
            if isinstance(val, (int, np.integer)):
                return int(val)
            if isinstance(val, str):
                low = val.strip().lower()
                if "pos" in low:
                    return 1
                if "neg" in low:
                    return 0
    if isinstance(pred_item, str):
        low = pred_item.strip().lower()
        if "pos" in low:
            return 1
        if "neg" in low:
            return 0
    raise AssertionError(f"Unrecognized prediction item format: {pred_item!r}")


def _run_predict_smoke_and_stress(run_dir: Path, check_polarities: bool = False) -> list[int]:
    import predict

    texts = [p for p, _ in STRESS_PROMPTS]
    predictor = predict.SentimentPredictor.from_run_dir(str(run_dir))

    logits = np.asarray(predictor.predict_logits(texts), dtype=np.float32)
    assert logits.shape == (len(texts), 2)
    assert np.isfinite(logits).all()

    preds = predictor.predict(texts)
    assert len(preds) == len(texts)
    pred_labels = [_parse_predicted_label(item) for item in preds]
    assert all(lbl in (0, 1) for lbl in pred_labels)

    # Also smoke-test CLI invocation on a tricky HTML + mention prompt
    cli_cmd = [
        sys.executable,
        str(ROOT / "predict.py"),
        "--run-dir",
        str(run_dir),
        "--text",
        STRESS_PROMPTS[-1][0],
    ]
    proc = subprocess.run(cli_cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=180)
    assert proc.returncode == 0, (
        f"predict.py CLI failed for {run_dir}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip(), f"predict.py produced empty stdout for {run_dir}"

    if check_polarities:
        mismatches = []
        for (prompt, expected), got in zip(STRESS_PROMPTS, pred_labels):
            if got != expected:
                mismatches.append((prompt, expected, got))
        assert not mismatches, f"Stress-test polarity mismatches in {run_dir.name}: {mismatches}"

    return pred_labels


def test_legacy_scripts_deleted() -> None:
    remaining = [name for name in LEGACY_SCRIPTS if (ROOT / name).exists()]
    assert not remaining, f"Legacy scripts must be deleted: {remaining}"


def test_all_completed_artifacts_valid() -> None:
    assert ARTIFACTS_DIR.exists(), f"Missing artifacts directory: {ARTIFACTS_DIR}"
    run_dirs = [
        p for p in sorted(ARTIFACTS_DIR.iterdir())
        if p.is_dir() and (p / "meta.json").exists()
    ]
    assert len(run_dirs) > 0, "No completed run directories found under artifacts/"
    for run_dir in run_dirs:
        _validate_run_artifacts(run_dir)


def test_track1_tfidf_regression() -> None:
    run_dir = ARTIFACTS_DIR / "track1_tfidf"
    _, metrics = _validate_run_artifacts(run_dir)

    test_cal = _extract_split_metrics(metrics, "test", calibrated=True)
    assert test_cal["accuracy"] >= 0.815, f"Track 1 test acc {test_cal['accuracy']:.4f} < 0.815"
    assert test_cal["clean_accuracy"] >= 0.810, (
        f"Track 1 clean test acc {test_cal['clean_accuracy']:.4f} < 0.810"
    )
    assert test_cal["roc_auc"] >= 0.895, f"Track 1 ROC-AUC {test_cal['roc_auc']:.4f} < 0.895"

    # Calibration improves or preserves NLL/ECE on validation (and test)
    val_cal = _extract_split_metrics(metrics, "val", calibrated=True)
    val_uncal = _extract_split_metrics(metrics, "val", calibrated=False)
    assert val_cal["log_loss"] <= val_uncal["log_loss"] + 1e-4, (
        f"Track 1 calibration degraded val NLL: {val_cal['log_loss']:.5f} > {val_uncal['log_loss']:.5f}"
    )
    assert val_cal["ece"] <= val_uncal["ece"] + 1e-2 or val_cal["log_loss"] < val_uncal["log_loss"], (
        f"Track 1 calibration failed to improve/preserve NLL/ECE: cal={val_cal}, uncal={val_uncal}"
    )

    _run_predict_smoke_and_stress(run_dir, check_polarities=False)


def test_track2a_textcnn_regression() -> None:
    run_dir = ARTIFACTS_DIR / "track2a_textcnn"
    _, metrics = _validate_run_artifacts(run_dir)

    bundle_path = run_dir / "bundle.pt"
    assert bundle_path.exists(), f"Missing checkpoint bundle: {bundle_path}"
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    assert size_mb <= 40.0, f"Track 2a bundle too large: {size_mb:.2f} MB > 40 MB"

    test_cal = _extract_split_metrics(metrics, "test", calibrated=True)
    assert test_cal["accuracy"] >= 0.825, f"Track 2a test acc {test_cal['accuracy']:.4f} < 0.825"

    neg_acc = _extract_negation_accuracy(test_cal)
    assert 0.0 <= neg_acc <= 1.0

    _run_predict_smoke_and_stress(run_dir, check_polarities=False)


def test_track2b_attnbilstm_regression() -> None:
    run_dir = ARTIFACTS_DIR / "track2b_attnbilstm"
    _, metrics = _validate_run_artifacts(run_dir)

    bundle_path = run_dir / "bundle.pt"
    assert bundle_path.exists(), f"Missing checkpoint bundle: {bundle_path}"
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    assert size_mb <= 40.0, f"Track 2b bundle too large: {size_mb:.2f} MB > 40 MB"

    test_cal = _extract_split_metrics(metrics, "test", calibrated=True)
    assert test_cal["accuracy"] >= 0.825, f"Track 2b test acc {test_cal['accuracy']:.4f} < 0.825"

    # Track 2b >= Track 1
    t1_metrics = _load_json(ARTIFACTS_DIR / "track1_tfidf" / "metrics.json")
    t1_acc = _extract_split_metrics(t1_metrics, "test", calibrated=True)["accuracy"]
    assert test_cal["accuracy"] >= t1_acc, (
        f"Track 2b test acc ({test_cal['accuracy']:.4f}) < Track 1 ({t1_acc:.4f})"
    )

    neg_acc = _extract_negation_accuracy(test_cal)
    assert 0.0 <= neg_acc <= 1.0

    _run_predict_smoke_and_stress(run_dir, check_polarities=False)


def test_track3a_twitter_roberta_regression() -> None:
    run_dir = ARTIFACTS_DIR / "track3a_twitter_roberta"
    _, metrics = _validate_run_artifacts(run_dir)

    test_cal = _extract_split_metrics(metrics, "test", calibrated=True)
    t3_acc = test_cal["accuracy"]
    t3_neg = _extract_negation_accuracy(test_cal)

    assert t3_acc >= 0.865, f"Track 3a test acc {t3_acc:.4f} < 0.865"

    # Must clearly beat Track 1 and Track 2a/2b on overall AND negation slice
    for baseline_name in ("track1_tfidf", "track2a_textcnn", "track2b_attnbilstm"):
        base_dir = ARTIFACTS_DIR / baseline_name
        assert (base_dir / "metrics.json").exists(), f"Missing baseline metrics for {baseline_name}"
        base_test = _extract_split_metrics(_load_json(base_dir / "metrics.json"), "test", calibrated=True)
        base_acc = base_test["accuracy"]
        base_neg = _extract_negation_accuracy(base_test)
        assert t3_acc > base_acc, f"Track 3a acc ({t3_acc:.4f}) did not beat {baseline_name} ({base_acc:.4f})"
        assert t3_neg > base_neg, (
            f"Track 3a negation acc ({t3_neg:.4f}) did not beat {baseline_name} ({base_neg:.4f})"
        )

    _run_predict_smoke_and_stress(run_dir, check_polarities=True)


def test_track4_ensemble_and_reports_regression() -> None:
    run_dir = ARTIFACTS_DIR / "track4_ensemble"
    _, metrics = _validate_run_artifacts(run_dir)

    ens_test = _extract_split_metrics(metrics, "test", calibrated=True)
    ens_val = _extract_split_metrics(metrics, "val", calibrated=True)

    single_tracks = [
        "track1_tfidf",
        "track2a_textcnn",
        "track2b_attnbilstm",
        "track3a_twitter_roberta",
    ]
    best_single_test_acc = -1.0
    best_single_val_nll = float("inf")
    for name in single_tracks:
        m = _load_json(ARTIFACTS_DIR / name / "metrics.json")
        t_acc = _extract_split_metrics(m, "test", calibrated=True)["accuracy"]
        v_nll = _extract_split_metrics(m, "val", calibrated=True)["log_loss"]
        best_single_test_acc = max(best_single_test_acc, t_acc)
        best_single_val_nll = min(best_single_val_nll, v_nll)

    assert ens_test["accuracy"] >= best_single_test_acc - 0.001, (
        f"Track 4 test acc ({ens_test['accuracy']:.4f}) < best single ({best_single_test_acc:.4f}) - 0.001"
    )
    assert ens_val["log_loss"] <= best_single_val_nll + 1e-6, (
        f"Track 4 val NLL ({ens_val['log_loss']:.5f}) > best single ({best_single_val_nll:.5f})"
    )

    benchmarks_md = RESULTS_DIR / "benchmarks.md"
    noise_audit_md = RESULTS_DIR / "noise_audit.md"
    assert benchmarks_md.exists() and benchmarks_md.stat().st_size > 0, "Missing or empty results/benchmarks.md"
    assert noise_audit_md.exists() and noise_audit_md.stat().st_size > 0, "Missing or empty results/noise_audit.md"

    _run_predict_smoke_and_stress(run_dir, check_polarities=True)
