"""Generate ICWM2 coverage-informativeness table, hard-vs-cap table, and non-overlapping fig5_polish.pdf."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
polish = json.load(open(ROOT / "results" / "icwm2_polish.json"))
gsweep = json.load(open(ROOT / "results" / "icwm2_gamma_sweep.json"))

by_env = defaultdict(list)
for r in polish:
    by_env[r["env_name"]].append(r)

g_by_env = defaultdict(list)
for r in gsweep:
    g_by_env[r["env_name"]].append(r)

envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]
env_short = {"HalfCheetah-v5": "HalfCheetah", "Hopper-v5": "Hopper", "Walker2d-v5": "Walker2d", "Ant-v5": "Ant (105D)"}

# 1. table_twosplit_dr.tex: Coverage-Informativeness table (3-way episode-disjoint non-overlapping split + 2-split comparison)
lines = [
    r"\begin{tabular}{@{}l|c|cccc|cccc@{}}",
    r"\toprule",
    r"& Naive & \multicolumn{4}{c|}{3-Way Disjoint ($\gamma=0.20$, Low Abstention)} & \multicolumn{4}{c}{3-Way Disjoint ($\gamma=0.50$, High Coverage)} \\",
    r"Environment ($N_2$, Ret.) & Cov. & Marg. & Inf. & Fin.\ Cov. & Med.\ $q$ & Marg. & Inf. & Fin.\ Cov. & Med.\ $q$ \\",
    r"\midrule",
]
for env in envs:
    rs = g_by_env[env]
    n2 = np.mean([r["n_cal2"] for r in rs])
    ret = np.mean([r["return_mean"] for r in rs])
    nv = np.mean([r["naive_cov"] * 100 for r in rs])
    m20 = np.mean([r["gamma_sweep"]["0.2"]["marginal_cov"] * 100 for r in rs])
    i20 = np.mean([r["gamma_sweep"]["0.2"]["inf_frac"] * 100 for r in rs])
    f20 = np.nanmean([r["gamma_sweep"]["0.2"]["cov_finite"] * 100 for r in rs])
    q20 = np.nanmean([r["gamma_sweep"]["0.2"]["med_q_finite"] for r in rs])
    m50 = np.mean([r["gamma_sweep"]["0.5"]["marginal_cov"] * 100 for r in rs])
    i50 = np.mean([r["gamma_sweep"]["0.5"]["inf_frac"] * 100 for r in rs])
    f50 = np.nanmean([r["gamma_sweep"]["0.5"]["cov_finite"] * 100 for r in rs])
    q50 = np.nanmean([r["gamma_sweep"]["0.5"]["med_q_finite"] for r in rs])
    lines.append(
        f"\\texttt{{{env_short[env]}}} ({n2:.0f}, {ret:.0f}) & {nv:.1f}\\% & "
        f"\\textbf{{{m20:.1f}\\%}} & {i20:.1f}\\% & {f20:.1f}\\% & {q20:.2f} & "
        f"\\textbf{{{m50:.1f}\\%}} & {i50:.1f}\\% & {f50:.1f}\\% & {q50:.2f} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "results" / "tables" / "table_twosplit_dr.tex").write_text("\n".join(lines) + "\n")

# 2. table_hard_vs_cap.tex: Hard Rejection (+inf) vs Finite Cap (5 S_max)
lines2 = [
    r"\begin{tabular}{@{}l|cccc|cccc@{}}",
    r"\toprule",
    r"& \multicolumn{4}{c|}{Finite Cap ($5 S_{\max}$)} & \multicolumn{4}{c}{Hard Rejection ($+\infty$)} \\",
    r"Environment & Cov. (\%) & Return & Gap & OOD (\%) & Cov. (\%) & Return & Gap & OOD (\%) \\",
    r"\midrule",
]
for env in envs:
    rs = by_env[env]
    fc_c = np.mean([r["finite_cap"]["coverage_online"] * 100 for r in rs])
    fc_r = np.mean([r["finite_cap"]["return_mean"] for r in rs])
    fc_g = np.mean([r["finite_cap"]["exploit_gap"] for r in rs])
    fc_o = np.mean([r["finite_cap"]["ood_frac"] * 100 for r in rs])
    hr_c = np.mean([r["hard_reject"]["coverage_online"] * 100 for r in rs])
    hr_r = np.mean([r["hard_reject"]["return_mean"] for r in rs])
    hr_g = np.mean([r["hard_reject"]["exploit_gap"] for r in rs])
    hr_o = np.mean([r["hard_reject"]["ood_frac"] * 100 for r in rs])
    lines2.append(
        f"\\texttt{{{env}}} & {fc_c:.1f} & \\textbf{{{fc_r:.1f}}} & {fc_g:.2f} & {fc_o:.1f} & "
        f"\\textbf{{{hr_c:.1f}}} & {hr_r:.1f} & {hr_g:.2f} & {hr_o:.1f} \\\\"
    )
lines2 += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "results" / "tables" / "table_hard_vs_cap.tex").write_text("\n".join(lines2) + "\n")

# 3. fig5_polish.pdf (2-panel, legends placed cleanly ABOVE subplots so ZERO overlap with bars/lines!)
plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.85))

# Panel A: Coverage-Informativeness Trade-off vs Tempering gamma (HalfCheetah & Ant, 3-way disjoint)
ax = axes[0]
gammas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
gkeys = ["0.05", "0.1", "0.15", "0.2", "0.25", "0.3", "0.4", "0.5", "0.75", "1.0"]

for env, col, mk in [("HalfCheetah-v5", "#2b5c8f", "o"), ("Ant-v5", "#d95f02", "s")]:
    rs = g_by_env[env]
    mc = [np.mean([r["gamma_sweep"][g]["marginal_cov"] * 100 for r in rs]) for g in gkeys]
    fc = [np.nanmean([r["gamma_sweep"][g]["cov_finite"] * 100 for r in rs]) for g in gkeys]
    inf = [np.mean([r["gamma_sweep"][g]["inf_frac"] * 100 for r in rs]) for g in gkeys]
    short = "Cheetah" if "Cheetah" in env else "Ant"
    ax.plot(gammas, mc, f"{mk}-", color=col, lw=2.0, ms=4.5, label=f"{short} Marg. Cov.")
    ax.plot(gammas, fc, f"{mk}--", color=col, lw=1.4, ms=4.0, alpha=0.8, label=f"{short} Finite Cov.")
    ax.plot(gammas, inf, f"{mk}:", color=col, lw=1.4, ms=3.5, alpha=0.65, label=f"{short} $+\\infty$ Rate")

ax.axhline(90.0, color="#b2182b", ls="--", lw=1.1, alpha=0.7)
ax.set_xlabel("Tempering Parameter $\\gamma$")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(-2, 102)
ax.set_xlim(0.02, 1.03)
ax.set_title("(a) Coverage vs.\ $+\\infty$ Abstention (3-Way Disjoint)", pad=32)
ax.legend(frameon=False, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
ax.grid(alpha=0.25)

# Panel B: Adaptive CEM Iteration Ablation M in {1, 3, 6, 12, 18} (legend cleanly above plot!)
ax = axes[1]
Ms = [1, 3, 6, 12, 18]
naive_all = [np.mean([r["iter_ablation"][str(m)]["naive_cov"] * 100 for e in envs for r in by_env[e]]) for m in Ms]
naive_ant = [np.mean([r["iter_ablation"][str(m)]["naive_cov"] * 100 for r in by_env["Ant-v5"]]) for m in Ms]
online_all = [np.mean([r["iter_ablation"][str(m)]["ps_online_cov"] * 100 for e in envs for r in by_env[e]]) for m in Ms]
ts_clf_all = [np.mean([r["iter_ablation"][str(m)]["ts_clf_full_g1"] * 100 for e in envs for r in by_env[e]]) for m in Ms]

ax.plot(Ms, naive_all, "o--", color="#666666", lw=1.8, label="Naive CP (4-env mean)")
ax.plot(Ms, naive_ant, "s:", color="#999999", lw=1.4, label="Naive CP (Ant-v5)")
ax.plot(Ms, online_all, "^-", color="#2b5c8f", lw=1.8, label="Online PS-CWM (4-env)")
ax.plot(Ms, ts_clf_all, "D-", color="#d95f02", lw=2.0, label="Two-Split PS-CWM (4-env)")
ax.axhline(90.0, color="#b2182b", ls="--", lw=1.1, alpha=0.7)
ax.set_xticks(Ms)
ax.set_xlabel("Adaptive CEM Iterations $M$")
ax.set_ylabel("Coverage (%)")
ax.set_ylim(-2, 105)
ax.set_title("(b) Coverage Across Adaptive CEM Iterations", pad=32)
ax.legend(frameon=False, fontsize=7.4, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(ROOT / "figures" / "fig5_polish.pdf", bbox_inches="tight")
print("Regenerated ICWM2 tables and clean non-overlapping fig5_polish.pdf!")
