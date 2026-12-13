"""Stage 1 Baseline: Discrete-token Score-to-Performance Transformer (no emotion, no error channel)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import STAGE1_BINS, TARGET_BOUNDS, TARGET_NAMES


class ScoreTokenizer:
    """Convert raw score features (N, 18) into discrete score token indices."""

    # Vocabulary sizes for 8 discrete score attributes per note
    VOCAB_SIZES: List[int] = [
        88,  # pitch (MIDI 21..108)
        32,  # log_score_dur
        32,  # log_prev_ioi
        32,  # log_next_ioi
        16,  # beat_phase (0..2pi)
        8,   # chord_size (1..8)
        4,   # voice role (0=single/melody, 1=top, 2=inner, 3=bass)
        16,  # difficulty bucket (density + leap)
    ]

    @staticmethod
    def encode(score_feats: np.ndarray, pitches: np.ndarray) -> np.ndarray:
        """Encode (N, 18) score features + (N,) MIDI pitches into (N, 8) int64 token IDs."""
        n = len(pitches)
        toks = np.zeros((n, 8), dtype=np.int64)
        if n == 0:
            return toks
        toks[:, 0] = np.clip(pitches - 21, 0, 87)
        # score_feats indices: 4=log_score_dur, 5=log_prev_ioi, 6=log_next_ioi
        toks[:, 1] = np.clip((score_feats[:, 4] / 3.5 * 31.0).astype(np.int64), 0, 31)
        toks[:, 2] = np.clip((score_feats[:, 5] / 3.5 * 31.0).astype(np.int64), 0, 31)
        toks[:, 3] = np.clip((score_feats[:, 6] / 3.5 * 31.0).astype(np.int64), 0, 31)
        # beat phase from sin/cos (indices 7, 8)
        angle = np.arctan2(score_feats[:, 7], score_feats[:, 8])  # [-pi, pi]
        phase01 = (angle + np.pi) / (2.0 * np.pi)
        toks[:, 4] = np.clip((phase01 * 16.0).astype(np.int64), 0, 15)
        # chord size (index 10 = min(size, 8)/8)
        toks[:, 5] = np.clip(np.round(score_feats[:, 10] * 8.0).astype(np.int64) - 1, 0, 7)
        # voice role: 12=is_melody_top, 13=is_inner_voice, 11=rel_pitch_in_chord
        role = np.where(
            score_feats[:, 13] > 0.5,
            2,
            np.where(score_feats[:, 12] > 0.5, 1, np.where(score_feats[:, 11] < 0.25, 3, 0)),
        )
        toks[:, 6] = role.astype(np.int64)
        # combined density + leap bucket (indices 14, 15)
        diff_idx = np.clip(0.5 * score_feats[:, 14] + 0.5 * score_feats[:, 15], 0.0, 1.5) / 1.5
        toks[:, 7] = np.clip((diff_idx * 15.0).astype(np.int64), 0, 15)
        return toks


class TargetQuantizer:
    """Uniform bin quantizer for discrete performance tokens (fit/configured on train bounds)."""

    def __init__(self, bin_counts: Optional[Dict[str, int]] = None) -> None:
        self.bin_counts = dict(bin_counts or STAGE1_BINS)
        self.edges: Dict[str, np.ndarray] = {}
        self.centers: Dict[str, np.ndarray] = {}
        for name in TARGET_NAMES:
            lo, hi = TARGET_BOUNDS[name]
            nb = self.bin_counts[name]
            e = np.linspace(lo, hi, nb + 1, dtype=np.float32)
            self.edges[name] = e
            self.centers[name] = 0.5 * (e[:-1] + e[1:])

    def encode(self, targets: np.ndarray) -> np.ndarray:
        """Quantize (..., 5) continuous targets into (..., 5) int64 bin indices."""
        out = np.zeros(targets.shape, dtype=np.int64)
        for k, name in enumerate(TARGET_NAMES):
            nb = self.bin_counts[name]
            e = self.edges[name]
            idx = np.searchsorted(e[1:-1], targets[..., k], side="right")
            out[..., k] = np.clip(idx, 0, nb - 1)
        return out

    def decode(self, token_ids: np.ndarray) -> np.ndarray:
        """Map (..., 5) discrete bin indices back to quantized continuous bin centers."""
        out = np.zeros(token_ids.shape, dtype=np.float32)
        for k, name in enumerate(TARGET_NAMES):
            nb = self.bin_counts[name]
            c = self.centers[name]
            out[..., k] = c[np.clip(token_ids[..., k], 0, nb - 1)]
        return out

    def state_dict(self) -> Dict[str, object]:
        return {
            "bin_counts": self.bin_counts,
            "edges": {k: v.tolist() for k, v in self.edges.items()},
            "centers": {k: v.tolist() for k, v in self.centers.items()},
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, object]) -> "TargetQuantizer":
        obj = cls(bin_counts=d["bin_counts"])  # type: ignore[arg-type]
        obj.edges = {k: np.array(v, dtype=np.float32) for k, v in d["edges"].items()}  # type: ignore[union-attr]
        obj.centers = {k: np.array(v, dtype=np.float32) for k, v in d["centers"].items()}  # type: ignore[union-attr]
        return obj


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class Stage1BaselineTransformer(nn.Module):
    """Discrete score-token to discrete performance-token Transformer (cross-entropy floor)."""

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        bin_counts: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.bin_counts = dict(bin_counts or STAGE1_BINS)

        self.token_embs = nn.ModuleList(
            [nn.Embedding(v, d_model) for v in ScoreTokenizer.VOCAB_SIZES]
        )
        self.in_norm = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=2048)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)

        self.heads = nn.ModuleDict(
            {name: nn.Linear(d_model, self.bin_counts[name]) for name in TARGET_NAMES}
        )

    def forward(
        self,
        score_tokens: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            score_tokens: (B, L, 8) int64 score attribute tokens
            pad_mask: (B, L) bool True where padded
        Returns:
            dict mapping target name -> (B, L, num_bins) logits
        """
        h = torch.zeros(
            score_tokens.size(0),
            score_tokens.size(1),
            self.d_model,
            device=score_tokens.device,
            dtype=torch.float32,
        )
        for idx, emb in enumerate(self.token_embs):
            h = h + emb(score_tokens[:, :, idx])
        h = self.pos_enc(self.in_norm(h))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.out_norm(h)
        return {name: head(h) for name, head in self.heads.items()}

    def compute_loss(
        self,
        score_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = self.forward(score_tokens, pad_mask=pad_mask)
        valid = ~pad_mask
        total_loss = torch.tensor(0.0, device=score_tokens.device)
        per_dim: Dict[str, float] = {}
        for k, name in enumerate(TARGET_NAMES):
            dim_logits = logits[name][valid]
            dim_targets = target_tokens[:, :, k][valid]
            loss_k = F.cross_entropy(dim_logits, dim_targets)
            total_loss = total_loss + loss_k
            per_dim[name] = float(loss_k.item())
        return total_loss / len(TARGET_NAMES), per_dim

    @torch.no_grad()
    def predict_continuous(
        self,
        score_tokens: torch.Tensor,
        quantizer: TargetQuantizer,
        pad_mask: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
    ) -> np.ndarray:
        """Predict quantized continuous (B, L, 5) performance targets."""
        self.eval()
        logits = self.forward(score_tokens, pad_mask=pad_mask)
        b, seq_len, _ = score_tokens.shape
        pred_ids = np.zeros((b, seq_len, len(TARGET_NAMES)), dtype=np.int64)
        for k, name in enumerate(TARGET_NAMES):
            l_k = logits[name]
            if temperature > 0.0:
                probs = F.softmax(l_k / temperature, dim=-1)
                sampled = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).reshape(b, seq_len)
                pred_ids[:, :, k] = sampled.cpu().numpy()
            else:
                pred_ids[:, :, k] = l_k.argmax(dim=-1).cpu().numpy()
        return quantizer.decode(pred_ids)
