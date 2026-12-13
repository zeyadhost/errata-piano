"""Stage 5 Self-Evolution: LoRA adapters, neural performance Critic, and mistake logger.

Each self-evolution round:
  1. Generates takes from the current policy (with Stage 4 imperfection kept separate).
  2. Scores every generated take with the deterministic evaluation harness + neural Critic.
  3. Logs rejected outputs and explicit diagnostic failure reasons to a JSONL mistake log.
  4. Tunes LoRA adapters (rank r, alpha) on the CFM Transformer via contrastive/weighted
     flow matching (moving toward accepted/reference trajectories and away from rejected
     mistake trajectories) mixed with 5-10% replay of earlier training data.
  5. Evaluates improvement per round AND forgetting on held-out anchor pieces.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TARGET_NAMES


class LoRALinear(nn.Module):
    """Drop-in low-rank adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)

        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)


def inject_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_suffixes: Tuple[str, ...] = ("ff.0", "ff.3", "ada_lin.1", "velocity_head", "vat_proj.2", "text_proj.2"),
) -> Tuple[int, int]:
    """Freeze all base parameters and wrap selected Linear submodules with LoRA adapters.

    Returns:
        (trainable_params, total_params)
    """
    for p in model.parameters():
        p.requires_grad = False

    replaced = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(full_name.endswith(suf) for suf in target_suffixes):
            continue
        parts = full_name.split(".")
        parent = model
        for p_name in parts[:-1]:
            parent = getattr(parent, p_name)
        setattr(parent, parts[-1], LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert replaced > 0 and trainable > 0, "LoRA injection matched zero layers!"
    return trainable, total


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Save only LoRA adapter parameters (compact checkpoint)."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def load_lora_state_dict(model: nn.Module, lora_state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(lora_state, strict=False)


class PerformanceCritic(nn.Module):
    """Neural critic scoring how closely a (score, expressive_targets, vat) sequence matches real human takes.

    Trained to discriminate real human performances (label=1) from perturbed / degraded
    model takes (label=0), outputting a calibrated quality probability in [0, 1].
    """

    def __init__(self, score_dim: int = 18, target_dim: int = len(TARGET_NAMES), hidden: int = 128) -> None:
        super().__init__()
        in_dim = score_dim + target_dim + 3
        self.conv1 = nn.Conv1d(in_dim, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, hidden)
        self.norm2 = nn.GroupNorm(8, hidden)
        self.norm3 = nn.GroupNorm(8, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        score_feats: torch.Tensor,
        targets: torch.Tensor,
        vat: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return scalar logit per sequence (B,)."""
        b, seq_len, _ = score_feats.shape
        vat_exp = vat.unsqueeze(1).expand(b, seq_len, 3)
        x = torch.cat([score_feats, targets, vat_exp], dim=-1).transpose(1, 2)  # (B, C, L)
        h = F.gelu(self.norm1(self.conv1(x)))
        h = F.gelu(self.norm2(self.conv2(h))) + h
        h = F.gelu(self.norm3(self.conv3(h))) + h
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(1).float()
            denom = torch.clamp(valid.sum(dim=-1), min=1.0)
            h_mean = (h * valid).sum(dim=-1) / denom
            h_std = torch.sqrt(torch.clamp(((h - h_mean.unsqueeze(-1)) ** 2 * valid).sum(dim=-1) / denom, min=1e-6))
        else:
            h_mean = h.mean(dim=-1)
            h_std = h.std(dim=-1, unbiased=False)
        return self.head(torch.cat([h_mean, h_std], dim=-1)).squeeze(-1)


@dataclass
class MistakeLogEntry:
    round_idx: int
    sample_id: str
    piece_key: str
    composite_score: float
    critic_prob: float
    vel_mae: float
    mean_jsd: float
    emotion_match: float
    rejected: bool
    reasons: List[str]


def diagnose_rejection_reasons(
    vel_mae: float,
    jsds: Dict[str, float],
    emotion_match: float,
    critic_prob: float,
    vel_std_pred: float,
    vel_std_ref: float,
) -> List[str]:
    """Produce explicit, machine-auditable failure reasons for the self-evolution mistake log."""
    reasons: List[str] = []
    if vel_mae > 14.0:
        reasons.append(f"high_velocity_mae({vel_mae:.1f})")
    if vel_std_pred < 0.65 * max(vel_std_ref, 1.0):
        reasons.append(f"velocity_flatness(pred_std={vel_std_pred:.1f}<ref={vel_std_ref:.1f})")
    if jsds.get("jsd_ioi", 0.0) > 0.12:
        reasons.append(f"excessive_ioi_jsd({jsds['jsd_ioi']:.3f})")
    if jsds.get("jsd_duration", 0.0) > 0.12:
        reasons.append(f"excessive_duration_jsd({jsds['jsd_duration']:.3f})")
    if jsds.get("jsd_pedal", 0.0) > 0.18:
        reasons.append(f"pedal_distribution_mismatch({jsds['jsd_pedal']:.3f})")
    if jsds.get("jsd_velocity", 0.0) > 0.14:
        reasons.append(f"velocity_distribution_mismatch({jsds['jsd_velocity']:.3f})")
    if emotion_match < 0.5:
        reasons.append(f"emotion_mismatch(score={emotion_match:.2f})")
    if critic_prob < 0.45:
        reasons.append(f"low_critic_realism({critic_prob:.3f})")
    if not reasons:
        reasons.append("below_round_acceptance_quantile")
    return reasons


def write_mistake_log(entries: List[MistakeLogEntry], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(asdict(e)) + "\n")
    return p
