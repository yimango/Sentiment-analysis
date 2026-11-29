"""Shared constants and reproducibility utilities for Sentiment140."""

from __future__ import annotations

import os
import random

import numpy as np

LABEL_MAP: dict[int, str] = {0: "Negative", 1: "Positive"}
RAW_TO_BINARY: dict[int, int] = {0: 0, 2: 1}
DEFAULT_SEED: int = 42


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) RNGs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
