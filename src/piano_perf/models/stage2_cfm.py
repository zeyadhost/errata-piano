"""Stage 2 Expression: Continuous Conditional Flow Matching (OT-CFM) Transformer.

Conditions on:
  - Continuous score features (18 dims) + pitch embedding
  - 3D emotion vector (valence, arousal, tension) in [-1, 1]^3
  - Pretrained sentence encoder embedding (384-d from all-MiniLM-L6-v2)
  - Optional external affect-state sequence (used by Stage 3 recurrent module)

Trained via Optimal-Transport Conditional Flow Matching (Rectified Flow) directly in
continuous expressive space (log_sec_per_beat, onset_dev_sec, log_dur_ratio,
velocity_norm, pedal_level) — no quantization cross-entropy.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage1_baseline import SinusoidalPositionalEncoding
from ..config import SCORE_FEAT_NAMES, TARGET_BOUNDS, TARGET_NAMES


class TimeSinusoidalEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 2.0 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.size(-1)))
        return self.mlp(emb)


class AdaLNTransformerBlock(nn.Module):
    """Transformer block with Adaptive LayerNorm (AdaLN-Zero style) conditioning on flow time + emotion."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        # Predict (shift1, scale1, gate1, shift2, scale2, gate2) from conditioning vector
        self.ada_lin = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        # Near-zero initialization for stable residual flow training
        nn.init.zeros_(self.ada_lin[-1].weight)
        nn.init.zeros_(self.ada_lin[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            cond: (B, D) or (B, L, D)
            pad_mask: (B, L) bool True where padded
        """
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_lin(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale1) + shift1
        attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + torch.tanh(gate1 + 0.5) * attn_out
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + torch.tanh(gate2 + 0.5) * self.ff(h2)
        return x


class TargetNormalizer:
    """Standardize continuous (N, 5) expressive targets using train split mean/std."""

    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None) -> None:
        self.mean = np.zeros(len(TARGET_NAMES), dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = np.ones(len(TARGET_NAMES), dtype=np.float32) if std is None else np.maximum(np.asarray(std, dtype=np.float32), 1e-4)

    def fit(self, y: np.ndarray) -> "TargetNormalizer":
        self.mean = y.mean(axis=0).astype(np.float32)
        self.std = np.maximum(y.std(axis=0).astype(np.float32), 1e-3)
        return self

    def normalize(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.mean) / self.std).astype(np.float32)

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        out = (z * self.std + self.mean).astype(np.float32)
        for k, name in enumerate(TARGET_NAMES):
            lo, hi = TARGET_BOUNDS[name]
            out[..., k] = np.clip(out[..., k], lo, hi)
        return out

    def state_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, d: Dict[str, list]) -> "TargetNormalizer":
        return cls(mean=np.array(d["mean"], dtype=np.float32), std=np.array(d["std"], dtype=np.float32))


class Stage2CFMModel(nn.Module):
    """Continuous Conditional Flow Matching (OT-CFM) model for expressive piano performance."""

    def __init__(
        self,
        score_dim: int = len(SCORE_FEAT_NAMES),
        target_dim: int = len(TARGET_NAMES),
        text_dim: int = 384,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_ff: int = 512,
        dropout: float = 0.1,
        use_emotion_vec: bool = True,
        use_text_emb: bool = True,
        cond_dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.target_dim = target_dim
        self.use_emotion_vec = use_emotion_vec
        self.use_text_emb = use_text_emb
        self.cond_dropout_prob = cond_dropout_prob

        # Score encoder
        self.pitch_emb = nn.Embedding(88, d_model)
        self.score_proj = nn.Linear(score_dim, d_model)
        self.score_norm = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=2048)

        # Flow state x_t projection
        self.xt_proj = nn.Linear(target_dim, d_model)

        # Conditioning encoders
        self.time_emb = TimeSinusoidalEmbedding(d_model)
        self.vat_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.null_vat = nn.Parameter(torch.zeros(1, d_model))
        self.null_text = nn.Parameter(torch.zeros(1, d_model))
        # Domain conditioning embedding (0=ASAP Disklavier, 1=MAESTRO, 2=PianoCoRe AMT, 3=EMOPIA)
        self.domain_emb = nn.Embedding(4, d_model)
        nn.init.zeros_(self.domain_emb.weight)

        self.blocks = nn.ModuleList(
            [AdaLNTransformerBlock(d_model, nhead, dim_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.velocity_head = nn.Linear(d_model, target_dim)

    def _build_cond(
        self,
        t: torch.Tensor,
        vat: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        affect_cond: Optional[torch.Tensor] = None,
        drop_mask_vat: Optional[torch.Tensor] = None,
        drop_mask_text: Optional[torch.Tensor] = None,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = t.size(0)
        c = self.time_emb(t)
        if domain_ids is not None:
            c = c + self.domain_emb(torch.clamp(domain_ids, 0, 3))
        else:
            c = c + self.domain_emb(torch.zeros(b, dtype=torch.long, device=t.device))

        if self.use_emotion_vec and vat is not None:
            v_emb = self.vat_proj(vat)
            if drop_mask_vat is not None:
                v_emb = torch.where(drop_mask_vat.unsqueeze(-1), self.null_vat.expand(b, -1), v_emb)
            c = c + v_emb
        else:
            c = c + self.null_vat.expand(b, -1)

        if self.use_text_emb and text_emb is not None:
            t_emb = self.text_proj(text_emb)
            if drop_mask_text is not None:
                t_emb = torch.where(drop_mask_text.unsqueeze(-1), self.null_text.expand(b, -1), t_emb)
            c = c + t_emb
        else:
            c = c + self.null_text.expand(b, -1)

        if affect_cond is not None:
            # affect_cond can be (B, D) or (B, L, D)
            if affect_cond.dim() == 3:
                c = c.unsqueeze(1) + affect_cond
            else:
                c = c + affect_cond
        return c

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
        affect_cond: Optional[torch.Tensor] = None,
        drop_mask_vat: Optional[torch.Tensor] = None,
        drop_mask_text: Optional[torch.Tensor] = None,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity field v_theta(x_t, t | score, vat, text, affect, domain)."""
        pitch_idx = torch.clamp(pitches - 21, 0, 87)
        h_score = self.score_norm(self.score_proj(score_feats) + self.pitch_emb(pitch_idx))
        h = self.pos_enc(h_score + self.xt_proj(x_t))
        cond = self._build_cond(t, vat, text_emb, affect_cond, drop_mask_vat, drop_mask_text, domain_ids=domain_ids)
        for blk in self.blocks:
            h = blk(h, cond, pad_mask=pad_mask)
        return self.velocity_head(self.final_norm(h))

    def compute_cfm_loss(
        self,
        x_1: torch.Tensor,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        pad_mask: torch.Tensor,
        affect_cond: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Optimal-Transport Conditional Flow Matching loss: E ||v_theta(x_t, t) - (x_1 - x_0)||^2."""
        b = x_1.size(0)
        device = x_1.device
        x_0 = torch.randn_like(x_1)
        # Stratified-like continuous t in [1e-4, 1 - 1e-4]
        t = torch.rand(b, device=device) * (1.0 - 2e-4) + 1e-4
        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x_0 + t_view * x_1
        u_t = x_1 - x_0

        drop_vat = None
        drop_text = None
        if self.training and self.cond_dropout_prob > 0:
            drop_vat = torch.rand(b, device=device) < self.cond_dropout_prob
            drop_text = torch.rand(b, device=device) < self.cond_dropout_prob

        v_pred = self.forward(
            x_t, t, score_feats, pitches, vat, text_emb,
            pad_mask=pad_mask, affect_cond=affect_cond,
            drop_mask_vat=drop_vat, drop_mask_text=drop_text,
        )
        sq_err = (v_pred - u_t) ** 2  # (B, L, 5)
        valid = (~pad_mask).unsqueeze(-1).float()
        if sample_weights is not None:
            w = sample_weights.view(b, 1, 1) * valid
            loss = (sq_err * w).sum() / torch.clamp(w.sum() * self.target_dim, min=1.0)
        else:
            loss = (sq_err * valid).sum() / torch.clamp(valid.sum() * self.target_dim, min=1.0)

        per_dim = {}
        denom = torch.clamp(valid.sum(), min=1.0)
        for k, name in enumerate(TARGET_NAMES):
            per_dim[name] = float(((sq_err[:, :, k:k+1] * valid).sum() / denom).item())
        return loss, per_dim

    @torch.no_grad()
    def sample(
        self,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
        affect_cond: Optional[torch.Tensor] = None,
        num_steps: int = 16,
        cfg_scale: float = 1.5,
        seed: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Integrate learned ODE dx/dt = v_theta(x, t) from t=0 -> t=1 via Heun (RK2) solver."""
        self.eval()
        b, seq_len, _ = score_feats.shape
        device = score_feats.device
        if noise is not None:
            x = noise.clone().to(device)
        else:
            gen = torch.Generator(device=device)
            if seed is not None:
                gen.manual_seed(seed)
            x = torch.randn((b, seq_len, self.target_dim), generator=gen, device=device)

        dt = 1.0 / float(num_steps)
        use_cfg = cfg_scale > 1.0 and (self.use_emotion_vec or self.use_text_emb)
        all_drop = torch.ones(b, dtype=torch.bool, device=device) if use_cfg else None

        def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
            t_vec = torch.full((b,), t_val, device=device, dtype=torch.float32)
            v_cond = self.forward(
                x_cur, t_vec, score_feats, pitches, vat, text_emb,
                pad_mask=pad_mask, affect_cond=affect_cond,
            )
            if not use_cfg:
                return v_cond
            v_uncond = self.forward(
                x_cur, t_vec, score_feats, pitches, vat, text_emb,
                pad_mask=pad_mask, affect_cond=affect_cond,
                drop_mask_vat=all_drop, drop_mask_text=all_drop,
            )
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        for step in range(num_steps):
            t0 = step * dt
            t1 = min(1.0, (step + 1) * dt)
            v0 = eval_v(x, t0)
            x_euler = x + dt * v0
            if step < num_steps - 1:
                v1 = eval_v(x_euler, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_euler
        return x
