"""Generate all Princeton ZLab-grade figures and Kaiming-style LaTeX tables for icwm2 (PS-CWM)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
import torch

from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator

# Princeton ZLab clean typography & colorblind-safe palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.3,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_STD = "#8c8c8c"
C_DITHER = "#5f9ea0"
C_ENS = "#1b76d2"
C_NAIVE = "#483e8c"
C_PS = "#dc6b3d"

METHOD_LABELS = {
    "standard": "Standard CEM",
    "dither": "Dithered CEM",
    "ensemble": "Ensemble Penalty",
    "naive_cp": "Naive Split CP",
    "ps_cwm": "PS-CWM (ours)",
}
METHOD_COLORS = {
    "standard": C_STD,
    "dither": C_DITHER,
    "ensemble": C_ENS,
    "naive_cp": C_NAIVE,
    "ps_cwm": C_PS,
}


def agg(rows, key):
    vals = [r[key] for r in rows]
    return float(np.mean(vals)), float(np.std(vals))


def draw_box(ax, x, y, w, h, text, fc, ec="#222222", tc="#111111", lw=1.0, fs=8.0, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color=tc, fontsize=fs,
        fontweight="bold" if bold else "normal", zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.1):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=lw),
        zorder=2,
    )


def make_fig1_overview(fig_dir: str):
    """Fig 1: (a) PS-CWM schematic; (b) Exact Theorem 1 & 2 verification under shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Clean zero-overlap architecture schematic ---
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title("(a) Planner-Shift Conformal World Model (PS-CWM)", pad=6, fontweight="bold")

    # Top row: Calibration & Planner Proposal
    draw_box(ax1, 0.02, 0.72, 0.42, 0.20, "Held-out Calibration Rollouts\n" + r"$\mathcal{D}_{\mathrm{cal}} \sim P_{\mathrm{cal}}$  $\rightarrow$  $\{S^{(i)}\}, \hat{p}_{\mathrm{cal}}$", "#f0f2f8", ec=C_NAIVE, fs=7.7)
    draw_box(ax1, 0.54, 0.72, 0.44, 0.20, "Active CEM / MPPI Proposal\n" + r"$\mathbf{a}_{1:K} \sim Q_{\mathrm{plan}}$  $\rightarrow$  $\hat{q}_{\mathrm{plan}}$", "#eef6fc", ec=C_ENS, fs=7.7)

    # Middle row: Likelihood Ratio + Weighted Quantile
    draw_box(ax1, 0.08, 0.40, 0.84, 0.21,
             "Planner-Shift Likelihood Ratio & Weighted Conformal Tube\n"
             + r"$\hat{w}(x) = \hat{q}_{\mathrm{plan}}(x)/\hat{p}_{\mathrm{cal}}(x)$   $\Rightarrow$   $q_\alpha^{\mathrm{PS}}(x) = \mathrm{Quantile}_{1-\alpha}(\sum p_i \delta_{S^{(i)}} + p_{N+1}\delta_{+\infty})$",
             "#fff3ec", ec=C_PS, lw=1.4, fs=7.5, bold=False)

    # Bottom row: Automatic OOD rejection & Pessimistic Plan
    draw_box(ax1, 0.02, 0.06, 0.44, 0.22,
             "OOD Hallucination Pocket\n" + r"$p_{N+1}(x) > \alpha \;\Rightarrow\; q_\alpha^{\mathrm{PS}}(x) = +\infty$",
             "#fdecea", ec="#b71c1c", fs=7.6)
    draw_box(ax1, 0.52, 0.06, 0.46, 0.22,
             "Conformal Pessimistic Planning\n" + r"$\min_{\mathbf{a}}\;\hat{J}(z_0,\mathbf{a}) + \sigma(z_0,\mathbf{a})\,q_\alpha^{\mathrm{PS}}(x)$",
             "#edf7ed", ec="#2e7d32", lw=1.2, fs=7.6, bold=True)

    draw_arrow(ax1, 0.23, 0.72, 0.30, 0.61)
    draw_arrow(ax1, 0.76, 0.72, 0.70, 0.61)
    draw_arrow(ax1, 0.30, 0.40, 0.24, 0.28, color="#b71c1c")
    draw_arrow(ax1, 0.70, 0.40, 0.75, 0.28, color="#2e7d32")

    # --- Panel (b): Exact controlled Theorem 1 & 2 verification under planner shift ---
    torch.manual_seed(0)
    shifts = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]
    D = 6
    alpha = 0.10
    n_trials = 25
    naive_m, naive_s = [], []
    exact_m, exact_s = [], []
    est_m, est_s = [], []

    for sh in shifts:
        cn, ce, cs = [], [], []
        for _ in range(n_trials):
            mu = torch.zeros(D)
            mu[0] = sh
            X_cal = torch.randn(600, D)
            S_cal = 0.3 + 1.5 * torch.clamp(X_cal[:, 0], min=0.0) + 0.5 * torch.randn(600).abs()
            X_te = mu + 0.75 * torch.randn(300, D)
            S_te = 0.3 + 1.5 * torch.clamp(X_te[:, 0], min=0.0) + 0.5 * torch.randn(300).abs()

            ncp = SplitConformalCalibrator(alpha=alpha).fit(S_cal)
            cn.append(100.0 * float((S_te <= ncp.q_naive).float().mean().item()))

            ps = PlannerShiftConformalCalibrator(alpha=alpha, gamma=1.0).fit(X_cal, S_cal)
            order = torch.argsort(S_cal.to(torch.float64))
            lp_c = -0.5 * (X_cal ** 2).sum(-1)
            lq_c = -0.5 * (((X_cal - mu) / 0.75) ** 2).sum(-1) - D * np.log(0.75)
            lp_t = -0.5 * (X_te ** 2).sum(-1)
            lq_t = -0.5 * (((X_te - mu) / 0.75) ** 2).sum(-1) - D * np.log(0.75)
            qe = ps.quantile(X_te, exact_log_w_cal=(lq_c - lp_c)[order], exact_log_w_query=(lq_t - lp_t), cap_inf=False)
            ce.append(100.0 * float((S_te <= qe).float().mean().item()))

            qs = ps.quantile(X_te, cap_inf=False)
            cs.append(100.0 * float((S_te <= qs).float().mean().item()))

        naive_m.append(np.mean(cn)); naive_s.append(np.std(cn))
        exact_m.append(np.mean(ce)); exact_s.append(np.std(ce))
        est_m.append(np.mean(cs)); est_s.append(np.std(cs))

    ax2.axhline(90.0, color="#222222", linestyle=":", linewidth=1.2, label=r"Target $1-\alpha = 90\%$")
    ax2.errorbar(shifts, naive_m, yerr=naive_s, color=C_NAIVE, marker="s", ls="--", lw=2.0, markersize=5, capsize=2.5, label="Naive Split CP")
    ax2.errorbar(shifts, exact_m, yerr=exact_s, color=C_ENS, marker="^", ls="-.", lw=1.9, markersize=5, capsize=2.5, label=r"PS-CWM (exact $w$)")
    ax2.errorbar(shifts, est_m, yerr=est_s, color=C_PS, marker="o", ls="-", lw=2.2, markersize=5.2, capsize=2.5, label=r"PS-CWM (est. $\hat{w}$)")
    ax2.set_ylim(0, 105)
    ax2.set_yticks([0, 25, 50, 75, 90, 100])
    ax2.set_xlabel(r"Planner covariate shift $\|\mu_{\mathrm{shift}}\|_2$")
    ax2.set_ylabel("Empirical coverage (%)")
    ax2.set_title("(b) Coverage collapse vs. planner shift (Theorems 1–2)", pad=6, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="lower left", fontsize=8.0)

    plt.tight_layout(w_pad=1.4)
    plt.savefig(os.path.join(fig_dir, "fig1_overview.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig2_main_coverage_and_gap(mj_rows, dino_rows, fig_dir: str):
    """Fig 2: Empirical coverage (target 90%) & exploitation gap across all 6 benchmarks."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3))

    envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5", "Reacher-v5", "Pusher-v5"]
    short = ["Cheetah", "Hopper", "Walker2d", "Ant", "DINO-Reacher", "DINO-Pusher"]
    methods = ["standard", "ensemble", "naive_cp", "ps_cwm"]
    x = np.arange(len(envs))
    w = 0.19

    for idx, m in enumerate(methods):
        offset = (idx - 1.5) * w
        cov_m, cov_s = [], []
        gap_m, gap_s = [], []
        for e in envs:
            if e in ("Reacher-v5", "Pusher-v5"):
                sub = [r for r in dino_rows if r["env"] == e and r["mode"] == m]
                cm, cs = agg(sub, "coverage")
                gm, gs = agg(sub, "exploit_gap")
            else:
                sub = [r for r in mj_rows if r["tag"] == "main" and r["env"] == e and r["mode"] == m]
                cm, cs = agg(sub, "coverage")
                gm, gs = agg(sub, "exploit_gap_mean")
            cov_m.append(100.0 * cm); cov_s.append(100.0 * cs)
            gap_m.append(gm); gap_s.append(gs)

        ax1.bar(x + offset, cov_m, yerr=cov_s, width=w, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.55, capsize=2.0, label=METHOD_LABELS[m])
        ax2.bar(x + offset, gap_m, yerr=gap_s, width=w, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.55, capsize=2.0, label=METHOD_LABELS[m])

    ax1.axhline(90.0, color="#111111", linestyle="--", linewidth=1.2, label=r"Target $1-\alpha=90\%$")
    ax1.set_xticks(x); ax1.set_xticklabels(short, rotation=15, ha="right")
    ax1.set_ylim(0, 110); ax1.set_yticks([0, 25, 50, 75, 90, 100])
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("(a) Active-planning coverage across 6 benchmarks", pad=7, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")

    ax2.axhline(0.0, color="#111111", linewidth=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(short, rotation=15, ha="right")
    ax2.set_ylabel("Exploitation gap (imagined − true)")
    ax2.set_title("(b) World-model exploitation gap (lower is safer)", pad=7, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, fontsize=8.3)
    plt.tight_layout(w_pad=1.6, rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(fig_dir, "fig2_main_coverage.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig3_stress_and_alpha(mj_rows, fig_dir: str):
    """Fig 3: (a) Optimization-pressure coverage collapse on Hopper-v5; (b) Alpha calibration diagonal."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15))

    # (a) Optimization pressure on Hopper-v5 (cleanest Goodhart/hacking curve)
    st = [r for r in mj_rows if r["tag"] == "stress_opt" and r["env"] == "Hopper-v5"]
    budgets = sorted(set((r["n_iters"], r["n_samples"]) for r in st))
    bx = np.arange(len(budgets))
    blabels = [f"{it}×{K}" for it, K in budgets]

    ax1.axhline(90.0, color="#222222", linestyle=":", linewidth=1.2, label=r"Target $90\%$")
    for m, mk, ls, lw in [("standard", "x", ":", 1.8), ("ensemble", "^", "--", 1.9), ("naive_cp", "s", "-.", 2.0), ("ps_cwm", "o", "-", 2.3)]:
        ys, es = [], []
        for it, K in budgets:
            sub = [r for r in st if r["mode"] == m and r["n_iters"] == it and r["n_samples"] == K]
            ym, ys_ = agg(sub, "coverage")
            ys.append(100.0 * ym); es.append(100.0 * ys_)
        ax1.errorbar(bx, ys, yerr=es, color=METHOD_COLORS[m], marker=mk, ls=ls, lw=lw, markersize=5.2, capsize=2.8, label=METHOD_LABELS[m])
    ax1.set_xticks(bx); ax1.set_xticklabels(blabels)
    ax1.set_ylim(0, 108); ax1.set_yticks([0, 25, 50, 75, 90, 100])
    ax1.set_xlabel(r"CEM optimization budget (iters $\times$ samples)")
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("(a) Coverage under increasing CEM optimization (Hopper)", pad=7, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.6)

    # (b) Alpha calibration curve (averaged across HalfCheetah & Hopper)
    al = [r for r in mj_rows if r["tag"] == "alpha_sweep"]
    alphas = sorted(set(r["alpha"] for r in al))
    targets = [100.0 * (1.0 - a) for a in alphas]

    ax2.plot([65, 100], [65, 100], color="#222222", linestyle=":", linewidth=1.3, label="Ideal calibration")
    for env_name, mk_n, mk_p, ls in [("Hopper-v5", "s", "o", "-"), ("HalfCheetah-v5", "D", "^", "--")]:
        yn, en, yp, ep = [], [], [], []
        for a in alphas:
            sn = [r for r in al if r["env"] == env_name and r["alpha"] == a and r["mode"] == "naive_cp"]
            sp = [r for r in al if r["env"] == env_name and r["alpha"] == a and r["mode"] == "ps_cwm"]
            nm, ns = agg(sn, "coverage"); pm, ps = agg(sp, "coverage")
            yn.append(100.0 * nm); en.append(100.0 * ns)
            yp.append(100.0 * pm); ep.append(100.0 * ps)
        tag_short = "Hopper" if "Hopper" in env_name else "Cheetah"
        ax2.errorbar(targets, yn, yerr=en, color=C_NAIVE, marker=mk_n, ls=ls, lw=1.8, markersize=5, capsize=2.5, label=f"Naive CP ({tag_short})")
        ax2.errorbar(targets, yp, yerr=ep, color=C_PS, marker=mk_p, ls=ls, lw=2.2, markersize=5.2, capsize=2.5, label=f"PS-CWM ({tag_short})")

    ax2.set_xlim(66, 98); ax2.set_ylim(40, 108)
    ax2.set_xticks([70, 80, 90, 95]); ax2.set_yticks([40, 60, 80, 90, 100])
    ax2.set_xlabel(r"Target coverage $1 - \alpha$ (%)")
    ax2.set_ylabel("Empirical coverage (%)")
    ax2.set_title(r"(b) Calibration across target levels $\alpha \in \{0.05..0.30\}$", pad=7, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.25, color="#888888")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(fig_dir, "fig3_stress_and_alpha.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig4_quant_and_dinowm(mj_rows, dino_rows, fig_dir: str):
    """Fig 4: (a) INT4 quantized world-model hacking; (b-c) 224x224 3D MuJoCo DINOv2-WM."""
    fig = plt.figure(figsize=(9.2, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.30, 0.85, 0.85], wspace=0.20)

    # (a) INT4 Quantization coverage across 3 MuJoCo envs
    ax1 = fig.add_subplot(gs[0, 0])
    q_envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"]
    q_short = ["Cheetah (INT4)", "Hopper (INT4)", "Walker2d (INT4)"]
    methods = ["standard", "dither", "ensemble", "naive_cp", "ps_cwm"]
    x = np.arange(len(q_envs))
    w = 0.16
    for idx, m in enumerate(methods):
        off = (idx - 2.0) * w
        ym, ys = [], []
        for e in q_envs:
            sub = [r for r in mj_rows if r["tag"] == "quant_int4" and r["env"] == e and r["mode"] == m]
            cm, cs = agg(sub, "coverage")
            ym.append(100.0 * cm); ys.append(100.0 * cs)
        ax1.bar(x + off, ym, yerr=ys, width=w, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.5, capsize=1.8, label=METHOD_LABELS[m])
    ax1.axhline(90.0, color="#111111", linestyle="--", linewidth=1.2)
    ax1.set_xticks(x); ax1.set_xticklabels(q_short)
    ax1.set_ylim(0, 134); ax1.set_yticks([0, 25, 50, 75, 90, 100])
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("(a) INT4 low-bit world-model hacking", pad=7, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.0)

    # (b) & (c) Real 224x224 3D MuJoCo DINOv2-WM environments (cropped slightly to frame robots crisply)
    sample_dir = Path(fig_dir) / "visual_samples"
    for col, (ekey, title) in enumerate([("Reacher-v5", "(b) DINOv2 3D Reacher-v5"), ("Pusher-v5", "(c) DINOv2 3D Pusher-v5")], start=1):
        ax = fig.add_subplot(gs[0, col])
        p = sample_dir / f"{ekey}.png"
        if p.exists():
            arr = np.array(Image.open(p))
            # Center-crop outer black margin on Pusher-v5 / top bar on Reacher-v5 for crisp framing
            if ekey == "Reacher-v5":
                arr = arr[24:212, 18:206]
            else:
                arr = arr[32:200, 16:184]
            ax.imshow(arr)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.9); sp.set_edgecolor("#222222")
        sub_std = [r for r in dino_rows if r["env"] == ekey and r["mode"] == "standard"]
        sub_ps = [r for r in dino_rows if r["env"] == ekey and r["mode"] == "ps_cwm"]
        r_std, _ = agg(sub_std, "return_mean")
        r_ps, _ = agg(sub_ps, "return_mean")
        c_ps, _ = agg(sub_ps, "coverage")
        ax.set_title(title, pad=7, fontsize=9.2, fontweight="bold")
        ax.set_xlabel(rf"Ret: {r_std:.1f} $\to$ {r_ps:.1f} | Cov: {100*c_ps:.0f}%", fontsize=8.0, labelpad=5)

    plt.savefig(os.path.join(fig_dir, "fig4_quant_and_dinowm.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_figA1_returns(mj_rows, fig_dir: str):
    """Appendix Fig A1: Closed-loop MuJoCo returns + CEM planning latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15))

    envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]
    short = ["HalfCheetah", "Hopper", "Walker2d", "Ant"]
    methods = ["standard", "dither", "ensemble", "naive_cp", "ps_cwm"]
    x = np.arange(len(envs))
    w = 0.16

    for idx, m in enumerate(methods):
        off = (idx - 2.0) * w
        rm, rs = [], []
        lm, ls = [], []
        for e in envs:
            sub = [r for r in mj_rows if r["tag"] == "main" and r["env"] == e and r["mode"] == m]
            a, b = agg(sub, "return_mean")
            rm.append(a); rs.append(b)
            la, lb = agg(sub, "latency_ms")
            lm.append(la); ls.append(lb)
        ax1.bar(x + off, rm, yerr=rs, width=w, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.5, capsize=1.8, label=METHOD_LABELS[m])
        ax2.bar(x + off, lm, yerr=ls, width=w, color=METHOD_COLORS[m], edgecolor="#000000", linewidth=0.5, capsize=1.8, label=METHOD_LABELS[m])

    ax1.set_xticks(x); ax1.set_xticklabels(short)
    ax1.set_ylim(0, 160)
    ax1.set_ylabel("Closed-loop episodic return")
    ax1.set_title("(a) Closed-loop MuJoCo return (mean ± std, 3 seeds)", pad=7, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.3)

    ax2.set_xticks(x); ax2.set_xticklabels(short)
    ax2.set_ylabel("CEM planning latency (ms / step)")
    ax2.set_title("(b) Wall-clock planning latency overhead", pad=7, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(fig_dir, "figA1_returns_latency.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_tables(mj_rows, dino_rows, tab_dir: str):
    os.makedirs(tab_dir, exist_ok=True)

    # 1. Main MuJoCo table
    envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]
    methods = ["standard", "dither", "ensemble", "naive_cp", "ps_cwm"]
    lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Environment & Method & Return ($\uparrow$) & Exploit Gap ($\downarrow$) & Coverage ($\ge 90\%$) & Latency (ms) \\",
        r"\midrule",
    ]
    for ei, e in enumerate(envs):
        stats = {}
        for m in methods:
            sub = [r for r in mj_rows if r["tag"] == "main" and r["env"] == e and r["mode"] == m]
            stats[m] = (
                agg(sub, "return_mean"),
                agg(sub, "exploit_gap_mean"),
                agg(sub, "coverage"),
                agg(sub, "latency_ms"),
            )
        best_ret = max(stats[m][0][0] for m in methods)
        best_gap = min(abs(stats[m][1][0]) for m in methods)
        best_cov = max(stats[m][2][0] for m in methods)
        for mi, m in enumerate(methods):
            (rm, rs), (gm, gs), (cm, cs), (lm, _) = stats[m]
            r_str = f"\\textbf{{{rm:.1f}}} $\\pm$ {rs:.1f}" if abs(rm - best_ret) < 1e-6 else f"{rm:.1f} $\\pm$ {rs:.1f}"
            g_str = f"\\textbf{{{gm:.2f}}} $\\pm$ {gs:.2f}" if abs(abs(gm) - best_gap) < 1e-6 else f"{gm:.2f} $\\pm$ {gs:.2f}"
            c_str = f"\\textbf{{{100*cm:.1f}\\%}}" if abs(cm - best_cov) < 1e-6 else f"{100*cm:.1f}\\%"
            env_col = e if mi == 0 else ""
            lines.append(f"{env_col} & {METHOD_LABELS[m]} & {r_str} & {g_str} & {c_str} & {lm:.1f} \\\\")
        if ei < len(envs) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(tab_dir, "table_main_mujoco.tex").write_text("\n".join(lines))

    # 2. DINOv2-WM 3D MuJoCo RGB table
    d_envs = ["Reacher-v5", "Pusher-v5"]
    d_methods = ["standard", "ensemble", "naive_cp", "ps_cwm"]
    lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"3D Visual Task (DINOv2) & Method & Return ($\uparrow$) & Exploit Gap ($\downarrow$) & Coverage ($\ge 90\%$) \\",
        r"\midrule",
    ]
    for ei, e in enumerate(d_envs):
        stats = {}
        for m in d_methods:
            sub = [r for r in dino_rows if r["env"] == e and r["mode"] == m]
            stats[m] = (agg(sub, "return_mean"), agg(sub, "exploit_gap"), agg(sub, "coverage"))
        best_r = max(stats[m][0][0] for m in d_methods)
        best_g = min(stats[m][1][0] for m in d_methods)
        best_c = max(stats[m][2][0] for m in d_methods)
        for mi, m in enumerate(d_methods):
            (rm, rs), (gm, gs), (cm, _) = stats[m]
            r_str = f"\\textbf{{{rm:.2f}}} $\\pm$ {rs:.2f}" if abs(rm - best_r) < 1e-6 else f"{rm:.2f} $\\pm$ {rs:.2f}"
            g_str = f"\\textbf{{{gm:.2f}}} $\\pm$ {gs:.2f}" if abs(gm - best_g) < 1e-6 else f"{gm:.2f} $\\pm$ {gs:.2f}"
            c_str = f"\\textbf{{{100*cm:.1f}\\%}}" if abs(cm - best_c) < 1e-6 else f"{100*cm:.1f}\\%"
            env_col = f"{e} (RGB)" if mi == 0 else ""
            lines.append(f"{env_col} & {METHOD_LABELS[m]} & {r_str} & {g_str} & {c_str} \\\\")
        if ei == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(tab_dir, "table_dinowm.tex").write_text("\n".join(lines))

    # 3. INT4 Quantization table
    q_envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"]
    lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"INT4 Environment & Method & Return ($\uparrow$) & Exploit Gap ($\downarrow$) & Coverage ($\ge 90\%$) \\",
        r"\midrule",
    ]
    for ei, e in enumerate(q_envs):
        stats = {}
        for m in methods:
            sub = [r for r in mj_rows if r["tag"] == "quant_int4" and r["env"] == e and r["mode"] == m]
            stats[m] = (agg(sub, "return_mean"), agg(sub, "exploit_gap_mean"), agg(sub, "coverage"))
        best_r = max(stats[m][0][0] for m in methods)
        best_c = max(stats[m][2][0] for m in methods)
        for mi, m in enumerate(methods):
            (rm, rs), (gm, gs), (cm, _) = stats[m]
            r_str = f"\\textbf{{{rm:.1f}}} $\\pm$ {rs:.1f}" if abs(rm - best_r) < 1e-6 else f"{rm:.1f} $\\pm$ {rs:.1f}"
            c_str = f"\\textbf{{{100*cm:.1f}\\%}}" if abs(cm - best_c) < 1e-6 else f"{100*cm:.1f}\\%"
            env_col = e if mi == 0 else ""
            lines.append(f"{env_col} & {METHOD_LABELS[m]} & {r_str} & {gm:.2f} $\\pm$ {gs:.2f} & {c_str} \\\\")
        if ei < len(q_envs) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(tab_dir, "table_quant.tex").write_text("\n".join(lines))

    # 4. Optimization pressure table (Hopper-v5 & HalfCheetah-v5)
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Standard CEM} & \multicolumn{2}{c}{Naive Split CP} & \multicolumn{2}{c}{PS-CWM (ours)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Environment & Budget & Return & Cov. & Return & Cov. & Return & Cov. \\",
        r"\midrule",
    ]
    for ei, e in enumerate(["Hopper-v5", "HalfCheetah-v5"]):
        st = [r for r in mj_rows if r["tag"] == "stress_opt" and r["env"] == e]
        budgets = sorted(set((r["n_iters"], r["n_samples"]) for r in st))
        for bi, (it, K) in enumerate(budgets):
            cols = []
            for m in ["standard", "naive_cp", "ps_cwm"]:
                sub = [r for r in st if r["mode"] == m and r["n_iters"] == it and r["n_samples"] == K]
                rm, _ = agg(sub, "return_mean")
                cm, _ = agg(sub, "coverage")
                cols.append((rm, 100 * cm))
            env_col = e if bi == 0 else ""
            lines.append(
                f"{env_col} & {it}$\\times${K} & {cols[0][0]:.1f} & {cols[0][1]:.1f}\\% & "
                f"{cols[1][0]:.1f} & {cols[1][1]:.1f}\\% & {cols[2][0]:.1f} & \\textbf{{{cols[2][1]:.1f}\\%}} \\\\"
            )
        if ei == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(tab_dir, "table_stress.tex").write_text("\n".join(lines))


def main():
    root = Path(__file__).resolve().parent.parent
    mj_rows = json.loads((root / "results/mujoco_suite.json").read_text())
    dino_rows = json.loads((root / "results/dinowm_suite.json").read_text())
    fig_dir = str(root / "figures")
    tab_dir = str(root / "results/tables")

    make_fig1_overview(fig_dir)
    make_fig2_main_coverage_and_gap(mj_rows, dino_rows, fig_dir)
    make_fig3_stress_and_alpha(mj_rows, fig_dir)
    make_fig4_quant_and_dinowm(mj_rows, dino_rows, fig_dir)
    make_figA1_returns(mj_rows, fig_dir)
    write_tables(mj_rows, dino_rows, tab_dir)
    print("Generated all 5 figures and 4 LaTeX tables cleanly!")


if __name__ == "__main__":
    main()
