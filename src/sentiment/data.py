"""Canonical leak-free Sentiment140 dataset loader with caching."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from src.sentiment.config import DEFAULT_SEED, RAW_TO_BINARY


@dataclass
class SplitBundle:
    """Canonical train/val/test splits and audit metadata."""

    train_texts: list[str]
    train_labels: np.ndarray
    val_texts: list[str]
    val_labels: np.ndarray
    test_texts: list[str]
    test_labels: np.ndarray
    test_clean_mask: np.ndarray
    stats: dict[str, Any]


def _read_jsonl(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_label = int(row["label"])
            if raw_label not in RAW_TO_BINARY:
                raise ValueError(
                    f"Unexpected raw label {raw_label!r} at {path}:{line_num}; "
                    f"expected one of {sorted(RAW_TO_BINARY.keys())}"
                )
            texts.append(str(row["text"]))
            labels.append(RAW_TO_BINARY[raw_label])
    return texts, labels


def _cache_signature(train_path: Path, test_path: Path, val_ratio: float, seed: int) -> dict[str, Any]:
    train_stat = train_path.stat()
    test_stat = test_path.stat()
    return {
        "train_path": os.path.abspath(train_path),
        "train_size": train_stat.st_size,
        "train_mtime_ns": train_stat.st_mtime_ns,
        "test_path": os.path.abspath(test_path),
        "test_size": test_stat.st_size,
        "test_mtime_ns": test_stat.st_mtime_ns,
        "val_ratio": float(val_ratio),
        "seed": int(seed),
        "schema_version": 1,
    }


def load_sentiment140_splits(
    train_path: str | Path = "train.jsonl",
    test_path: str | Path = "test.jsonl",
    cache_dir: str | Path | None = "artifacts/splits",
    val_ratio: float = 0.10,
    seed: int = DEFAULT_SEED,
) -> SplitBundle:
    """Load, clean, deduplicate, and split Sentiment140 with zero train/val overlap.

    - Remaps raw labels {0, 2} strictly to {0, 1}.
    - Drops any exact-stripped text in train.jsonl that appears with conflicting labels.
    - Deduplicates exact-stripped train texts prior to stratified train/val splitting,
      guaranteeing zero train/val overlap.
    - Preserves all test rows in original order and computes ``test_clean_mask``
      (True where exact stripped test text does not appear in raw train.jsonl).
    - Caches the resulting SplitBundle in ``<cache_dir>/sentiment140_seed<seed>.pkl``.
    """
    train_p = Path(train_path)
    test_p = Path(test_path)
    sig = _cache_signature(train_p, test_p, val_ratio, seed)

    cache_file: Path | None = None
    if cache_dir is not None:
        cache_file = Path(cache_dir) / f"sentiment140_seed{seed}.pkl"
        if cache_file.exists():
            try:
                with cache_file.open("rb") as fh:
                    cached = pickle.load(fh)
                if isinstance(cached, dict) and cached.get("signature") == sig:
                    bundle = cached["bundle"]
                    if isinstance(bundle, SplitBundle):
                        return bundle
            except Exception:
                pass

    raw_train_texts, raw_train_labels = _read_jsonl(train_p)
    test_texts, test_labels_list = _read_jsonl(test_p)

    # Track label bitmask per exact stripped text: 1 -> label 0, 2 -> label 1, 3 -> conflict.
    label_mask: dict[str, int] = {}
    first_text: dict[str, str] = {}
    key_counts: dict[str, int] = {}

    for text, label in zip(raw_train_texts, raw_train_labels):
        key = text.strip()
        bit = 1 if label == 0 else 2
        prev = label_mask.get(key)
        if prev is None:
            label_mask[key] = bit
            first_text[key] = text
            key_counts[key] = 1
        else:
            label_mask[key] = prev | bit
            key_counts[key] += 1

    raw_train_stripped_set = set(label_mask.keys())

    clean_unique_texts: list[str] = []
    clean_unique_labels: list[int] = []
    conflicting_unique_texts = 0
    conflicting_train_rows = 0
    duplicate_train_rows_removed = 0

    for key, mask in label_mask.items():
        count = key_counts[key]
        if mask == 3:
            conflicting_unique_texts += 1
            conflicting_train_rows += count
        else:
            clean_unique_texts.append(first_text[key])
            clean_unique_labels.append(0 if mask == 1 else 1)
            if count > 1:
                duplicate_train_rows_removed += count - 1

    unique_labels_arr = np.asarray(clean_unique_labels, dtype=np.int64)
    n_unique = len(clean_unique_texts)
    if n_unique < 2:
        raise ValueError(f"Not enough unique non-conflicting train rows to split: {n_unique}")

    # Stratify when both classes have enough samples for the requested val_ratio.
    class_counts = np.bincount(unique_labels_arr, minlength=2)
    n_val_est = int(round(n_unique * val_ratio)) if isinstance(val_ratio, float) else int(val_ratio)
    can_stratify = (
        int(class_counts[0]) >= 2
        and int(class_counts[1]) >= 2
        and n_val_est >= 2
        and (n_unique - n_val_est) >= 2
    )
    stratify_arg = unique_labels_arr if can_stratify else None

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        clean_unique_texts,
        unique_labels_arr,
        test_size=val_ratio,
        random_state=seed,
        stratify=stratify_arg,
    )

    train_labels = np.asarray(train_labels, dtype=np.int64)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    test_labels = np.asarray(test_labels_list, dtype=np.int64)

    test_clean_mask = np.fromiter(
        (t.strip() not in raw_train_stripped_set for t in test_texts),
        dtype=bool,
        count=len(test_texts),
    )

    # Sanity assertion: zero exact-stripped overlap between train and val.
    train_val_overlap = len(
        {t.strip() for t in train_texts}.intersection(t.strip() for t in val_texts)
    )
    if train_val_overlap != 0:
        raise RuntimeError(f"Train/val leakage detected: {train_val_overlap} overlapping texts")

    test_clean_rows = int(test_clean_mask.sum())
    test_overlap_rows = int(len(test_texts) - test_clean_rows)

    stats: dict[str, Any] = {
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "raw_train_rows": len(raw_train_texts),
        "raw_train_unique_stripped": len(raw_train_stripped_set),
        "conflicting_unique_texts": conflicting_unique_texts,
        "conflicting_train_rows": conflicting_train_rows,
        "duplicate_train_rows_removed": duplicate_train_rows_removed,
        "dedup_clean_train_val_rows": n_unique,
        "train_rows": len(train_texts),
        "val_rows": len(val_texts),
        "test_rows": len(test_texts),
        "train_pos_rate": float(train_labels.mean()) if len(train_labels) else 0.0,
        "val_pos_rate": float(val_labels.mean()) if len(val_labels) else 0.0,
        "test_pos_rate": float(test_labels.mean()) if len(test_labels) else 0.0,
        "train_val_exact_overlap": train_val_overlap,
        "test_clean_rows": test_clean_rows,
        "test_overlap_rows": test_overlap_rows,
        "test_overlap_rate": float(test_overlap_rows / len(test_texts)) if test_texts else 0.0,
    }

    bundle = SplitBundle(
        train_texts=list(train_texts),
        train_labels=train_labels,
        val_texts=list(val_texts),
        val_labels=val_labels,
        test_texts=test_texts,
        test_labels=test_labels,
        test_clean_mask=test_clean_mask,
        stats=stats,
    )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_file.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as fh:
            pickle.dump({"signature": sig, "bundle": bundle}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_file)

    return bundle
