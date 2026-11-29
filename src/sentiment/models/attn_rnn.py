"""Track 2b: Packed 2-Layer BiLSTM with Additive Self-Attention + Mean + Max Pooling."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

MASK_FILL_VALUE = -1e4  # Safe for both fp16 and bf16


class AttentionBiLSTM(nn.Module):
    """Packed Bidirectional LSTM with 3-way masked pooling for tweet sentiment.

    Architecture:
      Embedding(padding_idx=pad_idx)
      -> SpatialDropout1D (permute + nn.Dropout1d)
      -> pack_padded_sequence (lengths clamped >=1 on CPU, enforce_sorted=False)
      -> 2-layer BiLSTM -> pad_packed_sequence(total_length=L)
      -> Masked Additive Self-Attention + Masked Mean + Masked Max Pooling
      -> Concat (6 * hidden_dim)
      -> LayerNorm -> Dropout -> Linear(num_classes)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 192,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.35,
        embed_dropout: float = 0.3,
        num_classes: int = 2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
        self.embed_dropout_p = float(embed_dropout)
        self.num_classes = int(num_classes)
        self.pad_idx = int(pad_idx)

        self.config: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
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

        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0,
        )

        out_dim = self.hidden_dim * 2
        self.attn = nn.Sequential(
            nn.Linear(out_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )

        feat_dim = out_dim * 3  # 6 * hidden_dim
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
        mask = input_ids != self.pad_idx  # (B, L)

        # Ensure every sequence has at least position 0 active (matches lengths >= 1)
        has_valid = mask.any(dim=1, keepdim=True)
        fallback = torch.zeros_like(mask)
        fallback[:, 0] = True
        eff_mask = torch.where(has_valid, mask, fallback)

        lengths = eff_mask.sum(dim=1).clamp(min=1).to(dtype=torch.int64, device="cpu")

        emb = self.embedding(input_ids)  # (B, L, E)
        emb = emb * eff_mask.unsqueeze(-1).to(emb.dtype)
        emb = self.embed_dropout(emb.transpose(1, 2)).transpose(1, 2)

        packed = pack_padded_sequence(
            emb,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )  # (B, L, 2*H)

        # 1. Masked Additive Self-Attention pooling
        attn_scores = self.attn(h).squeeze(-1)  # (B, L)
        attn_scores = attn_scores.masked_fill(~eff_mask, MASK_FILL_VALUE)
        attn_weights = torch.softmax(attn_scores.float(), dim=-1).to(h.dtype)
        h_attn = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)  # (B, 2*H)

        # 2. Masked Mean pooling
        mask_f = eff_mask.unsqueeze(-1).to(h.dtype)  # (B, L, 1)
        h_mean = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        # 3. Masked Max pooling
        h_max = h.masked_fill(~eff_mask.unsqueeze(-1), MASK_FILL_VALUE).max(dim=1).values

        feat = torch.cat([h_attn, h_mean, h_max], dim=1)  # (B, 6*H)
        feat = self.dropout(self.norm(feat))
        return self.fc(feat)
