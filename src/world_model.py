"""Ensemble World Model, Low-Bit Quantization, and Conformal CEM Planner.

Supports:
- Continuous-control state/latent EnsembleWorldModel (dynamics + reward head).
- Post-training symmetric fake-quantization (INT8 / INT4) for testing
  deterministic quantization-error exploitation (cf. arXiv:2611.11780).
- ConformalCEMPlanner supporting 5 planning modes on the EXACT same model:
    1. 'standard' : Standard CEM (no uncertainty penalty)
    2. 'ensemble' : MOPO/MOReL-style heuristic ensemble-std penalty
    3. 'dither'   : Dithered CEM (additive calibrated dither noise)
    4. 'naive_cp' : Standard (unweighted) split conformal pessimistic CEM
    5. 'ps_cwm'   : Planner-Shift Conformal World Model (ours)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator


def quantize_tensor_symmetric(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric uniform quantization to `bits`-bit signed integers."""
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class DynamicsMember(nn.Module):
    """Single residual MLP world-model member predicting (delta_s, reward)."""

    def __init__(self, state_dim: int, act_dim: int, hidden_dim: int = 256, predict_reward: bool = True):
        super().__init__()
        self.predict_reward = predict_reward
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, state_dim)
        self.rew_head = nn.Linear(hidden_dim, 1) if predict_reward else None

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.net(torch.cat([s, a], dim=-1))
        next_s = s + self.delta_head(h)
        rew = self.rew_head(h).squeeze(-1) if self.rew_head is not None else None
        return next_s, rew


class EnsembleWorldModel(nn.Module):
    """Ensemble of E dynamics+reward models with batched bmm inference and optional quantization."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        ensemble_size: int = 5,
        hidden_dim: int = 256,
        predict_reward: bool = True,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.ensemble_size = ensemble_size
        self.predict_reward = predict_reward
        self.members = nn.ModuleList(
            [DynamicsMember(state_dim, act_dim, hidden_dim, predict_reward) for _ in range(ensemble_size)]
        )
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))
        self.register_buffer("a_mean", torch.zeros(act_dim))
        self.register_buffer("a_std", torch.ones(act_dim))
        self._cached_weights = None

    def set_normalizer(self, states: torch.Tensor, actions: torch.Tensor):
        self.s_mean.copy_(states.mean(dim=0))
        self.s_std.copy_(states.std(dim=0).clamp(min=1e-3))
        self.a_mean.copy_(actions.mean(dim=0))
        self.a_std.copy_(actions.std(dim=0).clamp(min=1e-3))

    def apply_weight_quantization(self, bits: int):
        """In-place post-training symmetric weight quantization (e.g., 4 or 8 bits)."""
        self._cached_weights = None
        with torch.no_grad():
            for p in self.members.parameters():
                p.copy_(quantize_tensor_symmetric(p, bits))

    def cache_batched_weights(self):
        """Stack all E member weights once after training for single-kernel bmm rollouts."""
        w_layers, b_layers, ln_w, ln_b = [], [], [], []
        for idx in [0, 3, 6]:
            w_layers.append(torch.stack([m.net[idx].weight.T for m in self.members], dim=0).contiguous())
            b_layers.append(torch.stack([m.net[idx].bias for m in self.members], dim=0).unsqueeze(1).contiguous())
            ln_w.append(torch.stack([m.net[idx + 1].weight for m in self.members], dim=0).unsqueeze(1).contiguous())
            ln_b.append(torch.stack([m.net[idx + 1].bias for m in self.members], dim=0).unsqueeze(1).contiguous())
        dw = torch.stack([m.delta_head.weight.T for m in self.members], dim=0).contiguous()
        db = torch.stack([m.delta_head.bias for m in self.members], dim=0).unsqueeze(1).contiguous()
        rw = torch.stack([m.rew_head.weight.T for m in self.members], dim=0).contiguous() if self.predict_reward else None
        rb = torch.stack([m.rew_head.bias for m in self.members], dim=0).unsqueeze(1).contiguous() if self.predict_reward else None
        self._cached_weights = (w_layers, b_layers, ln_w, ln_b, dw, db, rw, rb)

    def step_all(
        self, s: torch.Tensor, a: torch.Tensor, dither_std: float = 0.0
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Predict next state and reward for all E members in a single batched bmm pass."""
        if self._cached_weights is None and not self.training:
            self.cache_batched_weights()

        sn = (s - self.s_mean) / self.s_std
        an = (a - self.a_mean) / self.a_std
        if self._cached_weights is not None:
            w_layers, b_layers, ln_w, ln_b, dw, db, rw, rb = self._cached_weights
            x = torch.cat([sn, an], dim=-1).unsqueeze(0).expand(self.ensemble_size, -1, -1)
            for W, B, lw, lb in zip(w_layers, b_layers, ln_w, ln_b):
                h = torch.bmm(x, W) + B
                h = (h - h.mean(dim=-1, keepdim=True)) / (h.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
                x = F.silu(h * lw + lb)
            ns_n = sn.unsqueeze(0) + (torch.bmm(x, dw) + db)
            next_all = ns_n * self.s_std + self.s_mean
            rew_all = (torch.bmm(x, rw) + rb).squeeze(-1) if self.predict_reward else None
            if dither_std > 0.0:
                next_all = next_all + dither_std * self.s_std * torch.randn_like(next_all)
                if rew_all is not None:
                    rew_all = rew_all + dither_std * torch.randn_like(rew_all)
            return next_all, rew_all

        next_list, rew_list = [], []
        for m in self.members:
            ns_n, r = m(sn, an)
            ns = ns_n * self.s_std + self.s_mean
            if dither_std > 0.0:
                ns = ns + dither_std * self.s_std * torch.randn_like(ns)
                if r is not None:
                    r = r + dither_std * torch.randn_like(r)
            next_list.append(ns)
            if r is not None:
                rew_list.append(r)
        next_all = torch.stack(next_list, dim=0)
        rew_all = torch.stack(rew_list, dim=0) if self.predict_reward else None
        return next_all, rew_all

    def rollout(
        self,
        s0: torch.Tensor,
        actions: torch.Tensor,
        dither_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Open-loop rollout of ensemble mean trajectory + per-step disagreement.

        Args:
            s0: (B, state_dim)
            actions: (B, H, act_dim)
        Returns:
            dict with:
              states: (B, H+1, state_dim)  -- ensemble-mean states
              rewards: (B, H)              -- ensemble-mean rewards (if predict_reward)
              state_std: (B, H)            -- RMS ensemble state disagreement per step
              rew_std: (B, H)              -- ensemble reward std per step
        """
        B, H, _ = actions.shape
        states = [s0]
        rewards, state_stds, rew_stds = [], [], []
        cur = s0
        for h in range(H):
            next_all, rew_all = self.step_all(cur, actions[:, h], dither_std=dither_std)
            cur = next_all.mean(dim=0)
            # RMS state disagreement across ensemble members
            s_std = next_all.std(dim=0).pow(2).mean(dim=-1).sqrt().clamp(min=1e-4)
            states.append(cur)
            state_stds.append(s_std)
            if rew_all is not None:
                rewards.append(rew_all.mean(dim=0))
                rew_stds.append(rew_all.std(dim=0).clamp(min=1e-4))
        out = {
            "states": torch.stack(states, dim=1),
            "state_std": torch.stack(state_stds, dim=1),
        }
        if self.predict_reward:
            out["rewards"] = torch.stack(rewards, dim=1)
            out["rew_std"] = torch.stack(rew_stds, dim=1)
        return out


def extract_trajectory_features(
    s0: torch.Tensor,
    actions: torch.Tensor,
    rollout_out: Dict[str, torch.Tensor],
    s_mean: torch.Tensor,
    s_std: torch.Tensor,
) -> torch.Tensor:
    """Non-degenerate trajectory-shift summary phi(a, hat_z_{1:H} - z_0) for density ratio w(x).

    Excludes constant s0 (which has zero variance within a CEM batch and would make
    Q_plan singular). Captures action statistics, imagined displacement/velocity norms,
    and ensemble disagreement — a compact (2*D_a + 6)-dim vector that varies cleanly
    across every CEM candidate.
    """
    states_n = (rollout_out["states"] - s_mean) / s_std   # (B, H+1, D_s)
    disp_n = states_n[:, -1] - states_n[:, 0]             # (B, D_s)
    disp_norm = disp_n.norm(dim=-1, keepdim=True)         # (B, 1)
    disp_max = disp_n.abs().max(dim=-1, keepdim=True).values
    step_norms = (states_n[:, 1:] - states_n[:, :-1]).norm(dim=-1)  # (B, H)
    act_mean = actions.mean(dim=1)                        # (B, D_a)
    act_rms = actions.pow(2).mean(dim=1).sqrt()           # (B, D_a)
    s_std_mean = rollout_out["state_std"].mean(dim=1, keepdim=True)
    s_std_max = rollout_out["state_std"].max(dim=1, keepdim=True).values
    return torch.cat(
        [
            act_mean,
            act_rms,
            disp_norm,
            disp_max,
            step_norms.mean(dim=1, keepdim=True),
            step_norms.max(dim=1, keepdim=True).values,
            s_std_mean,
            s_std_max,
        ],
        dim=-1,
    )


class ConformalCEMPlanner:
    """Unified CEM planner supporting Standard, Ensemble, Dither, Naive-CP, and PS-CWM."""

    def __init__(
        self,
        model: EnsembleWorldModel,
        horizon: int,
        act_low: np.ndarray,
        act_high: np.ndarray,
        mode: str = "ps_cwm",
        n_samples: int = 256,
        n_iters: int = 5,
        elite_frac: float = 0.1,
        ensemble_beta: float = 1.0,
        dither_std: float = 0.05,
        naive_cp: Optional[SplitConformalCalibrator] = None,
        ps_cp: Optional[PlannerShiftConformalCalibrator] = None,
        objective: str = "reward",  # 'reward' (maximize return) or 'goal' (minimize ||s_H - g||)
    ):
        self.model = model
        self.horizon = horizon
        self.act_low = torch.as_tensor(act_low, dtype=torch.float32)
        self.act_high = torch.as_tensor(act_high, dtype=torch.float32)
        self.mode = mode
        self.n_samples = n_samples
        self.n_iters = n_iters
        self.n_elites = max(4, int(n_samples * elite_frac))
        self.ensemble_beta = ensemble_beta
        self.dither_std = dither_std if mode == "dither" else 0.0
        self.naive_cp = naive_cp
        self.ps_cp = ps_cp
        self.objective = objective

    @torch.no_grad()
    def plan(
        self,
        s0: torch.Tensor,
        goal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Plan an H-step action sequence from s0: (state_dim,).

        Returns:
            best_actions: (H, act_dim)
            info: dict with predicted return/cost, conformal radius q, ood_frac, etc.
        """
        device = s0.device
        act_low = self.act_low.to(device)
        act_high = self.act_high.to(device)
        act_dim = act_low.numel()
        K = self.n_samples

        mean = torch.zeros(self.horizon, act_dim, device=device)
        std = 0.5 * (act_high - act_low).unsqueeze(0).expand(self.horizon, -1).clone()

        s0_b = s0.unsqueeze(0).expand(K, -1)
        last_diag: Dict[str, float] = {}
        best_actions = mean
        best_score = -float("inf")
        best_q = 0.0
        best_sigma = 0.0
        best_raw = 0.0

        for it in range(self.n_iters):
            eps = torch.randn(K, self.horizon, act_dim, device=device)
            actions = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(act_low, act_high)
            if it > 0:
                actions[0] = mean.clamp(act_low, act_high)

            out = self.model.rollout(s0_b, actions, dither_std=self.dither_std)

            if self.objective == "reward":
                # Higher is better
                raw_val = out["rewards"].sum(dim=1)  # (K,)
                sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)  # (K,)
            else:
                assert goal is not None
                # Negative terminal distance (higher is better)
                raw_val = -(out["states"][:, -1] - goal.unsqueeze(0)).norm(dim=-1)
                sigma = out["state_std"][:, -1].clamp(min=1e-4)

            if self.mode in ("standard", "dither"):
                penalty = torch.zeros_like(raw_val)
                q_vals = torch.zeros_like(raw_val)
            elif self.mode == "ensemble":
                penalty = self.ensemble_beta * sigma
                q_vals = torch.full_like(raw_val, self.ensemble_beta)
            elif self.mode == "naive_cp":
                assert self.naive_cp is not None
                q_vals = self.naive_cp.quantile(K, device)
                penalty = sigma * q_vals
            elif self.mode == "ps_cwm":
                assert self.ps_cp is not None
                feats = extract_trajectory_features(
                    s0_b, actions, out, self.model.s_mean, self.model.s_std
                )
                q_vals, diag = self.ps_cp.quantile(feats, return_diagnostics=True, cap_inf=True)
                penalty = sigma * q_vals
                last_diag = {"ood_frac": diag["ood_frac"], "n_eff": diag["n_eff"]}
            else:
                raise ValueError(f"Unknown planner mode: {self.mode}")

            scores = raw_val - penalty  # maximize lower confidence bound
            top_idx = torch.topk(scores, self.n_elites).indices
            elites = actions[top_idx]
            mean = 0.7 * elites.mean(dim=0) + 0.3 * mean
            std = (0.7 * elites.std(dim=0) + 0.3 * std).clamp(min=0.05)

            best_idx = top_idx[0]
            if float(scores[best_idx].item()) > best_score or it == self.n_iters - 1:
                best_score = float(scores[best_idx].item())
                best_actions = actions[best_idx]
                best_q = float(q_vals[best_idx].item())
                best_sigma = float(sigma[best_idx].item())
                best_raw = float(raw_val[best_idx].item())

        info = {
            "pred_val": best_raw,
            "q": best_q,
            "sigma": best_sigma,
            "pessimistic_val": best_score,
            **last_diag,
        }
        return best_actions, info
