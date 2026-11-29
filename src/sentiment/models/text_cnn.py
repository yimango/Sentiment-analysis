"""Track 2a: Multi-Scale TextCNN with Masked Max + Mean Pooling."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_FILL_VALUE = -1e4  # Safe for both fp16 and bf16


class TextCNN(nn.Module):
    """Multi-scale 1D CNN for tweet sentiment classification.

    Architecture:
      Embedding(padding_idx=pad_idx)
      -> SpatialDropout1D (permute + nn.Dropout1d)
      -> parallel Conv1d(embed_dim, num_filters, k) + BatchNorm1d + GELU
      -> Masked Global Max Pool + Masked Global Mean Pool (strictly padding-invariant)
      -> Concat (len(kernel_sizes) * num_filters * 2)
      -> LayerNorm -> Dropout -> Linear(num_classes)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 192,
        num_filters: int = 128,
        kernel_sizes: Sequence[int] = (2, 3, 4, 5),
        dropout: float = 0.4,
        embed_dropout: float = 0.3,
        num_classes: int = 2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.num_filters = int(num_filters)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.max_kernel_size = max(self.kernel_sizes)
        self.dropout_p = float(dropout)
        self.embed_dropout_p = float(embed_dropout)
        self.num_classes = int(num_classes)
        self.pad_idx = int(pad_idx)

        self.config: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "num_filters": self.num_filters,
            "kernel_sizes": list(self.kernel_sizes),
            "dropout": self.dropout_p,
            "embed_dropout": self.embed_dropout_p,
            "num_classes": self.num_classes,
            "pad_idx": self.pad_idx,
        }

        self.embedding = nn.Embedding(
            self.vocab_size,
            self.embed_dim,
            padding_idx=self.pad_idx,
        )
        self.embed_dropout = nn.Dropout1d(p=self.embed_dropout_p)

        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=self.embed_dim,
                        out_channels=self.num_filters,
                        kernel_size=k,
                    ),
                    nn.BatchNorm1d(self.num_filters),
                    nn.GELU(),
                )
                for k in self.kernel_sizes
            ]
        )

        feat_dim = len(self.kernel_sizes) * self.num_filters * 2
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(p=self.dropout_p)
        self.fc = nn.Linear(feat_dim, self.num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass returning (B, num_classes) unnormalized logits."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids (batch, seq_len), got shape {tuple(input_ids.shape)}"
            )

        seq_len = input_ids.size(1)
        if seq_len < self.max_kernel_size:
            pad_right = self.max_kernel_size - seq_len
            input_ids = F.pad(input_ids, (0, pad_right), value=self.pad_idx)

        token_mask = input_ids != self.pad_idx  # (B, L)
        emb = self.embedding(input_ids)  # (B, L, E)
        emb = emb * token_mask.unsqueeze(-1).to(emb.dtype)

        # SpatialDropout1D operates on (B, C, L), dropping entire embedding channels across L
        x = self.embed_dropout(emb.transpose(1, 2))  # (B, E, L)

        pooled: list[torch.Tensor] = []
        for k, conv_block in zip(self.kernel_sizes, self.convs):
            h = conv_block(x)  # (B, C, L_out)

            # A conv window is valid iff all k tokens inside it are non-pad.
            # This guarantees exact invariance to arbitrary trailing padding in eval().
            # For ultra-short inputs (valid_len < k), fall back strictly to window 0.
            win_mask = token_mask.unfold(dimension=1, size=k, step=1).all(dim=-1)
            has_valid = win_mask.any(dim=1, keepdim=True)
            fallback = torch.zeros_like(win_mask)
            fallback[:, 0] = True
            win_mask = torch.where(has_valid, win_mask, fallback)  # (B, L_out)

            mask_exp = win_mask.unsqueeze(1)  # (B, 1, L_out)
            h_max = h.masked_fill(~mask_exp, MASK_FILL_VALUE).max(dim=-1).values

            mask_f = mask_exp.to(h.dtype)
            h_mean = (h * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)

            pooled.append(h_max)
            pooled.append(h_mean)

        feat = torch.cat(pooled, dim=1)
        feat = self.dropout(self.norm(feat))
        return self.fc(feat)
