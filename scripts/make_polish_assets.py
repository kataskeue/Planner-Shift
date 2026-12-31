"""Generate ICWM2 reviewer-polish tables and fig5_polish.pdf from results/icwm2_polish.json."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
data = json.load(open(ROOT / "results" / "icwm2_polish.json"))
by_env = defaultdict(list)
for r in data:
    by_env[r["env_name"]].append(r)

envs = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]
env_short = {"HalfCheetah-v5": "HalfCheetah", "Hopper-v5": "Hopper", "Walker2d-v5": "Walker2d", "Ant-v5": "Ant (105D)"}

# 1. table_twosplit_dr.tex: Two-Split Independent Selected-Plan Calibration & Density-Ratio Comparison
lines = [
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r"Environment & Naive ($\mathcal{D}_{\mathrm{cal}}^{(2)}$) & Online PS & TS-Gauss ($\phi$) & TS-GMM ($\phi{+}z_0$) & TS-LR ($\phi{+}z_0$, $\gamma{=}0.5$) & TS-LR ($\phi{+}z_0$, $\gamma{=}1.0$) \\",
    r"\midrule",
]
for env in envs:
    rs = by_env[env]
    nv = np.mean([r["two_split"]["naive_c2_cov"] * 100 for r in rs])
    on = np.mean([r["finite_cap"]["coverage_online"] * 100 for r in rs])
    tg = np.mean([r["two_split"]["phi__gaussian__g0.5"]["cov"] * 100 for r in rs])
    tm = np.mean([r["two_split"]["phi_plus_z0__gmm__g0.5"]["cov"] * 100 for r in rs])
    tl5 = np.mean([r["two_split"]["phi_plus_z0__classifier_lr__g0.5"]["cov"] * 100 for r in rs])
    tl5_neff = np.mean([r["two_split"]["phi_plus_z0__classifier_lr__g0.5"]["n_eff"] for r in rs])
    tl1 = np.mean([r["two_split"]["phi_plus_z0__classifier_lr__g1.0"]["cov"] * 100 for r in rs])
    lines.append(
        f"\\texttt{{{env}}} & {nv:.1f}\\% & {on:.1f}\\% & {tg:.1f}\\% & {tm:.1f}\\% & "
        f"\\textbf{{{tl5:.1f}\\%}} ($N_{{\\mathrm{{eff}}}}{{=}}{tl5_neff:.0f}$) & \\textbf{{{tl1:.1f}\\%}} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "results" / "tables" / "table_twosplit_dr.tex").write_text("\n".join(lines) + "\n")

# 2. table_hard_vs_cap.tex: Hard Rejection (+inf) vs Finite Cap
lines2 = [
    r"\begin{tabular}{@{}l|cccc|cccc@{}}",
    r"\toprule",
    r"& \multicolumn{4}{c|}{Finite Cap ($5 s_{\max}$)} & \multicolumn{4}{c}{Hard Rejection ($+\infty$)} \\",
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

# 3. fig5_polish.pdf (2-panel)
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45))

# Panel A: Two-Split Independent Selected-Plan Calibration & Density-Ratio Comparison
ax = axes[0]
x = np.arange(len(envs))
w = 0.17
series = [
    ("Naive CP ($\\mathcal{D}_{\\mathrm{cal}}^{(2)}$)", [np.mean([r["two_split"]["naive_c2_cov"] * 100 for r in by_env[e]]) for e in envs], "#999999"),
    ("TS-Gaussian ($\\phi$)", [np.mean([r["two_split"]["phi__gaussian__g0.5"]["cov"] * 100 for r in by_env[e]]) for e in envs], "#6baed6"),
    ("TS-GMM ($\\phi{+}z_0$)", [np.mean([r["two_split"]["phi_plus_z0__gmm__g0.5"]["cov"] * 100 for r in by_env[e]]) for e in envs], "#1b9e77"),
    ("TS-Classifier ($\\phi{+}z_0$, $\\gamma{=}0.5$)", [np.mean([r["two_split"]["phi_plus_z0__classifier_lr__g0.5"]["cov"] * 100 for r in by_env[e]]) for e in envs], "#d95f02"),
]
for idx, (lbl, vals, col) in enumerate(series):
    offs = x + (idx - 1.5) * w
    ax.bar(offs, vals, width=w, color=col, edgecolor="black", lw=0.6, label=lbl)
ax.axhline(90.0, color="#b2182b", ls="--", lw=1.3, label="Target $1-\\alpha = 90\\%$")
ax.set_xticks(x)
ax.set_xticklabels([env_short[e] for e in envs], fontsize=8.5)
ax.set_ylabel("Selected-Plan Coverage (%)")
ax.set_ylim(40, 106)
ax.set_title("(a) Two-Split Selected-Plan Calibration (Thm. 3)")
ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=1)
ax.grid(axis="y", alpha=0.25)

# Panel B: Adaptive CEM Iteration Ablation M in {1, 3, 6, 12, 18} (Mean across all 4 envs + Ant highlight)
ax = axes[1]
Ms = [1, 3, 6, 12, 18]
naive_all = [np.mean([r["iter_ablation"][str(m)]["naive_cov"] * 100 for e in envs for r in by_env[e]]) for m in Ms]
online_all = [np.mean([r["iter_ablation"][str(m)]["ps_online_cov"] * 100 for e in envs for r in by_env[e]]) for m in Ms]
ts_clf_all = [np.mean([r["iter_ablation"][str(m)]["ts_clf_full_g1"] * 100 for e in envs for r in by_env[e]]) for m in Ms]
naive_ant = [np.mean([r["iter_ablation"][str(m)]["naive_cov"] * 100 for r in by_env["Ant-v5"]]) for m in Ms]
ts_ant = [np.mean([r["iter_ablation"][str(m)]["ts_clf_full_g1"] * 100 for r in by_env["Ant-v5"]]) for m in Ms]

ax.plot(Ms, naive_all, "o--", color="#666666", lw=1.8, label="Naive CP (4-env mean)")
ax.plot(Ms, naive_ant, "s:", color="#999999", lw=1.3, label="Naive CP (Ant-v5)")
ax.plot(Ms, online_all, "^-", color="#2b5c8f", lw=1.8, label="Online PS-CWM (4-env mean)")
ax.plot(Ms, ts_clf_all, "D-", color="#d95f02", lw=2.2, label="Two-Split PS-CWM (4-env mean)")
ax.axhline(90.0, color="#b2182b", ls="--", lw=1.2)
ax.set_xticks(Ms)
ax.set_xlabel("Adaptive CEM Iterations $M$")
ax.set_ylabel("Coverage (%)")
ax.set_ylim(0, 106)
ax.set_title("(b) Coverage Across Adaptive CEM Iterations")
ax.legend(frameon=False, fontsize=7.6, loc="lower left")
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(ROOT / "figures" / "fig5_polish.pdf", bbox_inches="tight")
print("Generated table_twosplit_dr.tex, table_hard_vs_cap.tex, and fig5_polish.pdf successfully!")
