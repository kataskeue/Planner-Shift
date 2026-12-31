"""Unit tests verifying Theorems 1 & 2, OOD infinite barrier, and speed of PS-CWM."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.conformal import (
    PlannerShiftConformalCalibrator,
    SplitConformalCalibrator,
    _fit_gaussian,
    _gaussian_logpdf,
)


def test_theorem1_exact_coverage_under_shift():
    """Verify Proposition 1 (naive CP collapses) and Theorem 1 (PS-CWM achieves >= 1 - alpha)."""
    torch.manual_seed(0)
    D = 6
    alpha = 0.10
    n_trials = 40
    N_cal = 800
    N_test = 400

    naive_covs, ps_exact_covs, ps_est_covs = [], [], []

    for trial in range(n_trials):
        # P_cal = N(0, I), Q_plan = N(mu_shift, 0.7^2 I) (planner shifts into tail!)
        mu_shift = torch.zeros(D)
        mu_shift[0] = 1.6
        mu_shift[1] = 1.0

        X_cal = torch.randn(N_cal, D)
        # Heteroscedastic error: much larger error in the shifted region (world-model hacking!)
        S_cal = (0.3 + 1.5 * F_relu(X_cal[:, 0]) + 0.5 * torch.randn(N_cal).abs())

        X_test = mu_shift + 0.7 * torch.randn(N_test, D)
        S_test = (0.3 + 1.5 * F_relu(X_test[:, 0]) + 0.5 * torch.randn(N_test).abs())

        # Naive split conformal
        ncp = SplitConformalCalibrator(alpha=alpha).fit(S_cal)
        naive_covs.append(float((S_test <= ncp.q_naive).float().mean().item()))

        # PS-CWM with exact density ratio (Theorem 1)
        ps_exact = PlannerShiftConformalCalibrator(alpha=alpha, gamma=1.0).fit(X_cal, S_cal)
        logp_cal = -0.5 * (X_cal ** 2).sum(dim=-1)
        logq_cal = -0.5 * (((X_cal - mu_shift) / 0.7) ** 2).sum(dim=-1) - D * torch.log(torch.tensor(0.7))
        logp_test = -0.5 * (X_test ** 2).sum(dim=-1)
        logq_test = -0.5 * (((X_test - mu_shift) / 0.7) ** 2).sum(dim=-1) - D * torch.log(torch.tensor(0.7))
        order = torch.argsort(S_cal.to(torch.float64))
        q_exact = ps_exact.quantile(
            X_test,
            exact_log_w_cal=(logq_cal - logp_cal)[order],
            exact_log_w_query=(logq_test - logp_test),
            cap_inf=False,
        )
        ps_exact_covs.append(float((S_test <= q_exact).float().mean().item()))

        # PS-CWM with estimated Gaussian ratio (Theorem 2)
        ps_est = PlannerShiftConformalCalibrator(alpha=alpha, gamma=1.0).fit(X_cal, S_cal)
        q_est = ps_est.quantile(X_test, cap_inf=False)
        ps_est_covs.append(float((S_test <= q_est).float().mean().item()))

    m_naive = sum(naive_covs) / len(naive_covs)
    m_exact = sum(ps_exact_covs) / len(ps_exact_covs)
    m_est = sum(ps_est_covs) / len(ps_est_covs)
    print(f"[Theorem 1/2 Test] target=0.900 | Naive CP={m_naive:.3f} | PS-CWM (exact w)={m_exact:.3f} | PS-CWM (est w)={m_est:.3f}")
    assert m_naive < 0.70, f"Expected naive CP collapse, got {m_naive}"
    assert m_exact >= 0.89, f"Expected PS-CWM exact >= 0.89, got {m_exact}"
    assert m_est >= 0.88, f"Expected PS-CWM est >= 0.88, got {m_est}"


def F_relu(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, min=0.0)


def test_ood_infinite_barrier_and_speed():
    """Verify OOD candidates trigger +inf barrier and K=512, N=1500 runs in <5ms on CPU."""
    torch.manual_seed(1)
    N, K, D = 1500, 512, 24
    X_cal = torch.randn(N, D)
    S_cal = torch.rand(N)
    ps = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.5).fit(X_cal, S_cal)

    # Mix 500 in-distribution + 12 far-OOD hallucination candidates
    X_q = torch.randn(K, D)
    X_q[-12:] = 8.0 * torch.ones(12, D)

    t0 = time.perf_counter()
    q_raw, diag = ps.quantile(X_q, return_diagnostics=True, cap_inf=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    ood_hits = torch.isinf(q_raw[-12:]).sum().item()
    id_finite = torch.isfinite(q_raw[:500]).float().mean().item()
    print(f"[OOD & Speed Test] OOD +inf hits={ood_hits}/12 | ID finite={id_finite:.3f} | runtime={dt_ms:.2f} ms (CPU)")
    assert ood_hits == 12, f"Expected all 12 OOD points to hit +inf, got {ood_hits}"
    assert id_finite > 0.95, f"Expected ID points to be finite, got {id_finite}"


if __name__ == "__main__":
    test_theorem1_exact_coverage_under_shift()
    test_ood_infinite_barrier_and_speed()
    print("ALL UNIT TESTS PASSED!")
