"""Standalone CLI for evaluating saved run logits and summarizing benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.sentiment.artifacts import _json_default
from src.sentiment.config import DEFAULT_SEED
from src.sentiment.data import load_sentiment140_splits
from src.sentiment.metrics import (
    evaluate_predictions,
    fit_temperature,
    update_benchmark_table,
)


def evaluate_run_dir(
    run_dir: str | Path,
    train_path: str | Path = "train.jsonl",
    test_path: str | Path = "test.jsonl",
    cache_dir: str | Path = "artifacts/splits",
    seed: int = DEFAULT_SEED,
    write: bool = False,
) -> dict[str, Any]:
    """Evaluate a saved run's val_logits.npy and test_logits.npy against canonical splits."""
    run_path = Path(run_dir)
    val_logits = np.load(run_path / "val_logits.npy")
    test_logits = np.load(run_path / "test_logits.npy")

    meta_path = run_path / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    splits = load_sentiment140_splits(
        train_path=train_path,
        test_path=test_path,
        cache_dir=cache_dir,
        seed=seed,
    )

    fitted_temp = fit_temperature(val_logits, splits.val_labels)
    used_temp = float(meta.get("temperature", fitted_temp))

    val_cal = evaluate_predictions(
        val_logits, splits.val_labels, texts=splits.val_texts, temperature=used_temp
    )
    test_cal = evaluate_predictions(
        test_logits,
        splits.test_labels,
        texts=splits.test_texts,
        clean_mask=splits.test_clean_mask,
        temperature=used_temp,
    )

    report: dict[str, Any] = {
        "run_dir": str(run_path),
        "temperature": used_temp,
        "temperature_meta": meta.get("temperature"),
        "temperature_fitted": fitted_temp,
        "val": val_cal,
        "test": test_cal,
        "val_uncalibrated": evaluate_predictions(
            val_logits, splits.val_labels, texts=splits.val_texts, temperature=1.0
        ),
        "val_calibrated": val_cal,
        "test_uncalibrated": evaluate_predictions(
            test_logits,
            splits.test_labels,
            texts=splits.test_texts,
            clean_mask=splits.test_clean_mask,
            temperature=1.0,
        ),
        "test_calibrated": test_cal,
    }

    if write:
        (run_path / "metrics.json").write_text(
            json.dumps(report, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Sentiment140 runs and update benchmarks.")
    parser.add_argument("--run-dir", type=str, default=None, help="Path to a run directory with logits.")
    parser.add_argument(
        "--summarize-all",
        action="store_true",
        help="Aggregate all artifacts/*/metrics.json into results/benchmarks.md.",
    )
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--train-path", type=str, default="train.jsonl")
    parser.add_argument("--test-path", type=str, default="test.jsonl")
    parser.add_argument("--cache-dir", type=str, default="artifacts/splits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--write", action="store_true", help="Write evaluated metrics back to run-dir/metrics.json.")
    args = parser.parse_args()

    if not args.run_dir and not args.summarize_all:
        parser.error("Provide --run-dir <dir> and/or --summarize-all")

    if args.run_dir:
        report = evaluate_run_dir(
            run_dir=args.run_dir,
            train_path=args.train_path,
            test_path=args.test_path,
            cache_dir=args.cache_dir,
            seed=args.seed,
            write=args.write,
        )
        print(json.dumps(report, indent=2, default=_json_default))

    if args.summarize_all:
        md = update_benchmark_table(results_dir=args.results_dir, artifacts_dir=args.artifacts_dir)
        print(md)


if __name__ == "__main__":
    main()
