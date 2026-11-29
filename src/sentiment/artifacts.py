"""Standardized run artifact serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_run_outputs(
    run_dir: str | Path,
    meta: dict[str, Any],
    val_logits: np.ndarray,
    test_logits: np.ndarray,
    metrics: dict[str, Any],
) -> None:
    """Write meta.json, val_logits.npy (float32), test_logits.npy (float32), and metrics.json."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_arr = np.asarray(val_logits, dtype=np.float32)
    test_arr = np.asarray(test_logits, dtype=np.float32)

    np.save(out_dir / "val_logits.npy", val_arr)
    np.save(out_dir / "test_logits.npy", test_arr)

    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
