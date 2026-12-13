"""Stage 3 Affect State: Recurrent GRU affect-state module across phrases and sessions.

Maintains a persistent internal affect vector h_k ∈ R^{affect_dim} per performer identity:
  - Evolves across musical phrases/windows within a piece (capturing musical tension buildup,
    fatigue/momentum, and interpretive arc -> measurable within-piece drift).
  - Carries over across sessions (consecutive pieces) for a single performer identity p
    via a learned performer identity prior + session carry-over state.
  - Injects projected affect state into the Stage 2 CFM vector field.
  - Supports explicit ablation (`disable_affect=True`) to test whether removing the module
    measurably alters the rendered performance output.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage2_cfm import Stage2CFMModel
from ..config import SCORE_FEAT_NAMES, TARGET_NAMES


class RecurrentAffectModule(nn.Module):
    """Phrase-level GRU carrying internal affect state within a piece and across performer sessions."""

    def __init__(
        self,
        num_performers: int,
        score_dim: int = len(SCORE_FEAT_NAMES),
        target_dim: int = len(TARGET_NAMES),
        affect_dim: int = 32,
        d_model: int = 192,
        phrase_len: int = 32,
    ) -> None:
        super().__init__()
        self.num_performers = max(num_performers, 2)
        self.affect_dim = affect_dim
        self.d_model = d_model
        self.phrase_len = phrase_len

        # Performer identity prior embedding (index 0 = unknown/generic performer)
        self.performer_emb = nn.Embedding(self.num_performers, affect_dim)
        # Input to GRU cell: phrase score summary (score_dim*2) + external VAT (3) + prev perf summary (target_dim) + performer emb
        in_dim = score_dim * 2 + 3 + target_dim + affect_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, affect_dim * 2),
            nn.SiLU(),
            nn.Linear(affect_dim * 2, affect_dim),
        )
        self.gru_cell = nn.GRUCell(affect_dim, affect_dim)
        # Soft identity anchor gate so performer state drifts within piece yet stays anchored to identity across sessions
        self.anchor_gate = nn.Linear(affect_dim * 2, affect_dim)
        # Project affect state into CFM AdaLN conditioning space
        self.to_cfm_cond = nn.Sequential(
            nn.Linear(affect_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Auxiliary predictor: predicts phrase expressive mean (5D) + performer identity logits
        # so affect state learns genuinely informative performer/phrase dynamics
        self.phrase_summary_head = nn.Linear(affect_dim, target_dim)
        self.performer_probe_head = nn.Linear(affect_dim, self.num_performers)

    def init_session_state(
        self,
        performer_ids: torch.Tensor,
        prev_session_state: Optional[torch.Tensor] = None,
        carry_decay: float = 0.65,
    ) -> torch.Tensor:
        """Initialize piece affect state from performer identity prior (+ optional prior session state)."""
        p_prior = torch.tanh(self.performer_emb(performer_ids))
        if prev_session_state is None:
            return p_prior
        return (1.0 - carry_decay) * p_prior + carry_decay * prev_session_state

    def rollout(
        self,
        score_feats: torch.Tensor,
        vat: torch.Tensor,
        performer_ids: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
        prev_targets: Optional[torch.Tensor] = None,
        prev_session_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll out phrase-level affect trajectory over a note sequence (B, L, score_dim).

        Returns:
            affect_cond_seq: (B, L, d_model) note-aligned conditioning broadcast from phrase states
            affect_states:   (B, K, affect_dim) sequence of phrase affect vectors
            final_state:     (B, affect_dim) end-of-piece affect state for cross-session carry-over
        """
        b, seq_len, s_dim = score_feats.shape
        device = score_feats.device
        p_ids = torch.clamp(performer_ids, 0, self.num_performers - 1)
        p_prior = torch.tanh(self.performer_emb(p_ids))
        h = self.init_session_state(p_ids, prev_session_state=prev_session_state)

        step = self.phrase_len
        num_phrases = max(1, (seq_len + step - 1) // step)
        states: List[torch.Tensor] = []
        cond_chunks: List[torch.Tensor] = []

        prev_perf_summary = torch.zeros(b, len(TARGET_NAMES), device=device, dtype=score_feats.dtype)

        for k in range(num_phrases):
            s0 = k * step
            s1 = min(seq_len, (k + 1) * step)
            chunk_s = score_feats[:, s0:s1, :]
            if pad_mask is not None:
                valid = (~pad_mask[:, s0:s1]).unsqueeze(-1).float()
                denom = torch.clamp(valid.sum(dim=1), min=1.0)
                s_mean = (chunk_s * valid).sum(dim=1) / denom
                s_std = torch.sqrt(torch.clamp(((chunk_s - s_mean.unsqueeze(1)) ** 2 * valid).sum(dim=1) / denom, min=1e-6))
            else:
                s_mean = chunk_s.mean(dim=1)
                s_std = chunk_s.std(dim=1, unbiased=False)

            u_raw = torch.cat([s_mean, s_std, vat, prev_perf_summary, p_prior], dim=-1)
            u = self.in_proj(u_raw)
            h_next = self.gru_cell(u, h)
            # Gentle anchor toward performer identity so identity persists while state drifts organically
            g = torch.sigmoid(self.anchor_gate(torch.cat([h_next, p_prior], dim=-1))) * 0.25
            h = (1.0 - g) * h_next + g * p_prior
            states.append(h)

            c_k = self.to_cfm_cond(h).unsqueeze(1).expand(b, s1 - s0, self.d_model)
            cond_chunks.append(c_k)

            # Update causal previous-phrase performance summary (strictly causal: uses phrase k for phrase k+1)
            if prev_targets is not None:
                chunk_y = prev_targets[:, s0:s1, :]
                if pad_mask is not None:
                    prev_perf_summary = (chunk_y * valid).sum(dim=1) / denom
                else:
                    prev_perf_summary = chunk_y.mean(dim=1)
            else:
                prev_perf_summary = self.phrase_summary_head(h)

        affect_states = torch.stack(states, dim=1)       # (B, K, affect_dim)
        affect_cond_seq = torch.cat(cond_chunks, dim=1)  # (B, L, d_model)
        return affect_cond_seq, affect_states, h


class Stage3AffectCFMModel(nn.Module):
    """Wraps Stage 2 CFM backbone with Stage 3 RecurrentAffectModule and clean ablation switch."""

    def __init__(
        self,
        cfm_backbone: Stage2CFMModel,
        num_performers: int,
        affect_dim: int = 32,
        phrase_len: int = 32,
    ) -> None:
        super().__init__()
        self.cfm = cfm_backbone
        self.affect = RecurrentAffectModule(
            num_performers=num_performers,
            score_dim=len(SCORE_FEAT_NAMES),
            target_dim=len(TARGET_NAMES),
            affect_dim=affect_dim,
            d_model=cfm_backbone.d_model,
            phrase_len=phrase_len,
        )

    def compute_loss(
        self,
        x_1: torch.Tensor,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: torch.Tensor,
        text_emb: torch.Tensor,
        performer_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        aux_weight: float = 0.20,
        id_weight: float = 0.15,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        affect_cond, affect_states, final_state = self.affect.rollout(
            score_feats=score_feats,
            vat=vat,
            performer_ids=performer_ids,
            pad_mask=pad_mask,
            prev_targets=x_1,
        )
        cfm_loss, per_dim = self.cfm.compute_cfm_loss(
            x_1=x_1,
            score_feats=score_feats,
            pitches=pitches,
            vat=vat,
            text_emb=text_emb,
            pad_mask=pad_mask,
            affect_cond=affect_cond,
            sample_weights=sample_weights,
        )

        # Auxiliary phrase expressive mean prediction loss (grounds affect state in performance)
        b, seq_len, _ = x_1.shape
        step = self.affect.phrase_len
        num_p = affect_states.size(1)
        phrase_targets = []
        for k in range(num_p):
            s0 = k * step
            s1 = min(seq_len, (k + 1) * step)
            valid = (~pad_mask[:, s0:s1]).unsqueeze(-1).float()
            denom = torch.clamp(valid.sum(dim=1), min=1.0)
            phrase_targets.append((x_1[:, s0:s1, :] * valid).sum(dim=1) / denom)
        y_phrase = torch.stack(phrase_targets, dim=1)  # (B, K, 5)
        y_phrase_hat = self.affect.phrase_summary_head(affect_states)
        aux_loss = F.mse_loss(y_phrase_hat, y_phrase)

        # Performer identity classification loss on non-unknown performers (id > 0)
        known_mask = performer_ids > 0
        if known_mask.any():
            mean_state = affect_states.mean(dim=1)
            logits = self.affect.performer_probe_head(mean_state[known_mask])
            id_loss = F.cross_entropy(logits, performer_ids[known_mask])
        else:
            id_loss = torch.tensor(0.0, device=x_1.device)

        total = cfm_loss + aux_weight * aux_loss + id_weight * id_loss
        per_dim["cfm_loss"] = float(cfm_loss.item())
        per_dim["aux_phrase_loss"] = float(aux_loss.item())
        per_dim["performer_id_loss"] = float(id_loss.item())
        return total, per_dim

    @torch.no_grad()
    def sample(
        self,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: torch.Tensor,
        text_emb: torch.Tensor,
        performer_ids: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
        prev_session_state: Optional[torch.Tensor] = None,
        disable_affect: bool = False,
        num_steps: int = 16,
        cfg_scale: float = 1.5,
        seed: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate performance targets + return phrase affect states and final session state."""
        self.eval()
        affect_cond, affect_states, final_state = self.affect.rollout(
            score_feats=score_feats,
            vat=vat,
            performer_ids=performer_ids,
            pad_mask=pad_mask,
            prev_targets=None,
            prev_session_state=prev_session_state,
        )
        cond_in = None if disable_affect else affect_cond
        x_hat = self.cfm.sample(
            score_feats=score_feats,
            pitches=pitches,
            vat=vat,
            text_emb=text_emb,
            pad_mask=pad_mask,
            affect_cond=cond_in,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            seed=seed,
            noise=noise,
        )
        return x_hat, affect_states, final_state
