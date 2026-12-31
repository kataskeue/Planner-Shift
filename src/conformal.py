"""Planner-Shift Conformal World Models (PS-CWM) — Core Conformal Calibrators.

Implements:
1. SplitConformalCalibrator: Standard (unweighted) split conformal prediction.
2. PlannerShiftConformalCalibrator: Weighted conformal prediction under
   planner-induced covariate shift w(x) = dQ_plan / dP_cal, with vectorized
   GPU weighted-quantile computation and automatic OOD infinite-barrier rejection.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


def _fit_gaussian(X: torch.Tensor, ridge: float = 1e-2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a regularized multivariate Gaussian to X: (N, D) in float64.

    Returns:
        mean: (D,)
        chol_inv_T: (D, D) upper-triangular factor L^{-T} such that
            ||(x - mean) @ chol_inv_T||_2^2 == (x - mean)^T Sigma^{-1} (x - mean)
        logdet: scalar log|Sigma|
    """
    X64 = X.detach().to(torch.float64)
    N, D = X64.shape
    mean = X64.mean(dim=0)
    Xc = X64 - mean
    cov = (Xc.T @ Xc) / max(N - 1, 1)
    # Scale ridge relative to mean diagonal variance for scale invariance
    diag_scale = cov.diag().mean().clamp(min=1e-6)
    cov_reg = cov + (ridge * diag_scale) * torch.eye(D, device=X64.device, dtype=torch.float64)
    L = torch.linalg.cholesky(cov_reg)
    # L L^T = cov_reg  =>  cov_reg^{-1} = L^{-T} L^{-1}
    L_inv = torch.linalg.solve_triangular(
        L, torch.eye(D, device=X64.device, dtype=torch.float64), upper=False
    )
    logdet = 2.0 * torch.log(L.diag()).sum()
    return mean, L_inv.T, logdet


def _gaussian_logpdf(X: torch.Tensor, mean: torch.Tensor, chol_inv_T: torch.Tensor, logdet: torch.Tensor) -> torch.Tensor:
    """Compute multivariate Gaussian log-density for X: (B, D) in float64."""
    X64 = X.detach().to(torch.float64)
    D = X64.shape[-1]
    diff = (X64 - mean) @ chol_inv_T
    maha_sq = (diff * diff).sum(dim=-1)
    return -0.5 * (D * math.log(2.0 * math.pi) + logdet + maha_sq)


class SplitConformalCalibrator:
    """Standard (unweighted) split conformal calibrator.

    Valid ONLY under exchangeability (Q_plan == P_cal). Serves as the
    naive conformal baseline demonstrating coverage collapse under planning.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = float(alpha)
        self.scores: Optional[torch.Tensor] = None
        self.q_naive: float = 0.0

    def fit(self, scores: torch.Tensor) -> "SplitConformalCalibrator":
        s = scores.detach().to(torch.float64).flatten()
        N = s.numel()
        self.scores = torch.sort(s).values
        # Exact finite-sample split conformal quantile: ceil((N+1)(1-alpha))/N
        k = int(math.ceil((N + 1) * (1.0 - self.alpha)))
        if k > N:
            self.q_naive = float("inf")
        else:
            self.q_naive = float(self.scores[max(k - 1, 0)].item())
        return self

    def quantile(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.full((batch_size,), self.q_naive, device=device, dtype=torch.float32)


class PlannerShiftConformalCalibrator:
    """Planner-Shift Weighted Conformal Calibrator (PS-CWM).

    Given calibration trajectory features X_cal: (N, D) and nonconformity scores
    S_cal: (N,), computes exact weighted conformal quantiles for a batch of K
    planner candidates X_query: (K, D) under estimated covariate-shift ratio
    w(x) = (q_plan(x) / p_cal(x))^gamma.

    Key property: When a candidate x_k ventures far outside calibration support,
    w(x_k) >> sum_i w(x_cal_i) => p_{N+1}(x_k) > alpha => q_PS(x_k) = +inf
    (or finite cap inf_val for numeric stability in CEM), automatically blocking
    world-model hacking without manual OOD thresholds.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        ridge: float = 1e-2,
        gamma: float = 0.5,
        inf_cap_mult: float = 5.0,
        max_log_ratio: float = 30.0,
    ):
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.gamma = float(gamma)
        self.inf_cap_mult = float(inf_cap_mult)
        self.max_log_ratio = float(max_log_ratio)

        self.X_cal: Optional[torch.Tensor] = None
        self.S_sorted: Optional[torch.Tensor] = None
        self.cal_mean: Optional[torch.Tensor] = None
        self.cal_chol_inv_T: Optional[torch.Tensor] = None
        self.cal_logdet: Optional[torch.Tensor] = None
        self.cal_logp: Optional[torch.Tensor] = None
        self.s_max: float = 1.0
        self.q_naive: float = 0.0

    def fit(self, X_cal: torch.Tensor, S_cal: torch.Tensor) -> "PlannerShiftConformalCalibrator":
        """Fit calibration distribution P_cal and sort calibration scores once offline."""
        X64 = X_cal.detach().to(torch.float64)
        S64 = S_cal.detach().to(torch.float64).flatten()
        assert X64.shape[0] == S64.shape[0], "X_cal and S_cal must have matching N"

        order = torch.argsort(S64)
        self.S_sorted = S64[order]
        self.X_cal = X64[order]
        self.s_max = float(self.S_sorted[-1].item())

        N = S64.numel()
        k = min(int(math.ceil((N + 1) * (1.0 - self.alpha))), N)
        self.q_naive = float(self.S_sorted[max(k - 1, 0)].item())

        self.cal_mean, self.cal_chol_inv_T, self.cal_logdet = _fit_gaussian(self.X_cal, ridge=self.ridge)
        self.cal_logp = _gaussian_logpdf(self.X_cal, self.cal_mean, self.cal_chol_inv_T, self.cal_logdet)
        return self

    def _compute_log_weights(
        self,
        X_query: torch.Tensor,
        exact_log_w_cal: Optional[torch.Tensor] = None,
        exact_log_w_query: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log likelihood ratios for calibration points (N,) and queries (K,)."""
        if exact_log_w_cal is not None and exact_log_w_query is not None:
            return exact_log_w_cal.to(torch.float64), exact_log_w_query.to(torch.float64)

        Xq64 = X_query.detach().to(torch.float64)
        # Fit Gaussian approximation to current planner proposal Q_plan from the K candidates
        if Xq64.shape[0] >= max(Xq64.shape[1] + 2, 8):
            q_mean, q_chol_inv_T, q_logdet = _fit_gaussian(Xq64, ridge=max(self.ridge, 5e-2))
            logq_cal = _gaussian_logpdf(self.X_cal, q_mean, q_chol_inv_T, q_logdet)
            logq_query = _gaussian_logpdf(Xq64, q_mean, q_chol_inv_T, q_logdet)
        else:
            # Fallback for tiny query batches: pure inverse-density tilt w(x) ~ 1 / p_cal(x)
            logq_cal = torch.zeros_like(self.cal_logp)
            logq_query = torch.zeros(Xq64.shape[0], device=Xq64.device, dtype=torch.float64)

        logp_query = _gaussian_logpdf(Xq64, self.cal_mean, self.cal_chol_inv_T, self.cal_logdet)

        # Tempered likelihood ratio: log w(x) = gamma * (log q_plan(x) - log p_cal(x))
        raw_cal = logq_cal - self.cal_logp
        raw_query = logq_query - logp_query

        # Scale by gamma; if gamma < 1, also normalize gently for high feature dims
        eff_gamma = self.gamma
        log_w_cal = eff_gamma * raw_cal
        log_w_query = eff_gamma * raw_query

        # Shift by max calibration log-weight for numerical stability (invariant to constant scale)
        shift = log_w_cal.max()
        log_w_cal = (log_w_cal - shift).clamp(min=-self.max_log_ratio, max=self.max_log_ratio)
        log_w_query = (log_w_query - shift).clamp(min=-self.max_log_ratio, max=self.max_log_ratio)
        return log_w_cal, log_w_query

    @torch.no_grad()
    def quantile(
        self,
        X_query: torch.Tensor,
        return_diagnostics: bool = False,
        exact_log_w_cal: Optional[torch.Tensor] = None,
        exact_log_w_query: Optional[torch.Tensor] = None,
        cap_inf: bool = True,
    ):
        """Compute exact vectorized weighted conformal quantile for K query trajectories.

        Args:
            X_query: (K, D) trajectory features for K planner candidates.
            return_diagnostics: if True, returns (q, diag_dict) with p_test, n_eff, ood_mask.
            cap_inf: if True, replaces +inf with inf_cap_mult * s_max for smooth CEM sorting.
        """
        assert self.S_sorted is not None, "Call fit() first."
        log_w_cal, log_w_query = self._compute_log_weights(
            X_query, exact_log_w_cal=exact_log_w_cal, exact_log_w_query=exact_log_w_query
        )
        w_cal = torch.exp(log_w_cal)        # (N,)
        w_query = torch.exp(log_w_query)    # (K,)

        W_cal_sum = w_cal.sum()
        denom = W_cal_sum + w_query         # (K,)
        p_test = w_query / denom            # (K,)

        # Effective sample size of calibration distribution under planner shift
        n_eff = float(((W_cal_sum ** 2) / (w_cal.pow(2).sum().clamp(min=1e-30))).item())

        # Vectorized weighted quantile:
        # Need smallest index i such that cumsum(w_cal)[i] >= (1 - alpha) * (W_cal_sum + w_query[k])
        # Equivalently: threshold[k] = (1 - alpha) * denom[k]
        cum_w = torch.cumsum(w_cal, dim=0)  # (N,) monotonically non-decreasing
        thresholds = (1.0 - self.alpha) * denom  # (K,)

        # searchsorted finds first index i where cum_w[i] >= thresholds[k]
        idx = torch.searchsorted(cum_w, thresholds, right=False)  # (K,) in [0, N]
        ood_mask = idx >= self.S_sorted.numel()
        safe_idx = idx.clamp(max=self.S_sorted.numel() - 1)
        q = self.S_sorted[safe_idx].clone()

        if cap_inf:
            # Smoothly growing penalty beyond s_max when p_test > alpha so CEM can still rank OOD candidates
            inf_val = self.inf_cap_mult * max(self.s_max, 1e-6)
            excess = (p_test - self.alpha).clamp(min=0.0) / max(1.0 - self.alpha, 1e-6)
            q = torch.where(ood_mask, inf_val * (1.0 + excess), q)
        else:
            q = torch.where(ood_mask, torch.full_like(q, float("inf")), q)

        q_out = q.to(X_query.dtype)
        if not return_diagnostics:
            return q_out
        return q_out, {
            "p_test": p_test.to(X_query.dtype),
            "n_eff": n_eff,
            "ood_frac": float(ood_mask.float().mean().item()),
            "ood_mask": ood_mask,
        }
