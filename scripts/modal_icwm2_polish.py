"""ICWM2 Reviewer-Polish Suite on NVIDIA L4 (MODAL_PROFILE=2):
Reuses ONE trained 5-member ensemble world model per (env, seed) across all 4 MuJoCo envs x 3 seeds (12 containers)
to run all 4 reviewer-requested experiments in ~3 minutes (~$0.40 total):
  1. Independent Selected-Plan Calibration (Two-Split Theorem 3: D_cal^(1) for CEM, D_cal^(2) for certifying a^PS),
     comparing feature map without z_0 vs with PCA(z_0) (non-degenerate across selected plans!).
  2. Density-Ratio Estimator Comparison: Gaussian vs 3-component GMM vs Logistic/MLP Classifier
     (both online inside CEM and for two-split selected-plan calibration).
  3. Adaptive Planning Coverage Ablation: M in {1, 3, 6, 12, 18} CEM iterations across all 4 envs.
  4. Hard Rejection (cap_inf=False, +inf barrier) vs Finite Cap (cap_inf=True): coverage, return, gap, OOD freq.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

app = modal.App("icwm2-pscwm-polish")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libosmesa6", "libglfw3")
    .pip_install(
        "torch==2.5.1",
        "numpy<2",
        "scikit-learn",
        "gymnasium[mujoco]==1.0.0",
        "mujoco>=3.2.0",
    )
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


def _collect_mixed_episodes(env_name: str, n_episodes: int, max_steps: int, seed: int) -> List[Dict]:
    import gymnasium as gym
    import numpy as np

    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    act_low = env.action_space.low
    act_high = env.action_space.high
    act_dim = act_low.shape[0]
    episodes = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        obs_list, act_list, rew_list, next_obs_list = [], [], [], []
        mode = ep % 3
        a_prev = np.zeros(act_dim, dtype=np.float32)
        freq = rng.uniform(0.15, 0.55, size=act_dim)
        phase = rng.uniform(0, 2 * np.pi, size=act_dim)
        amp = rng.uniform(0.4, 0.95, size=act_dim)

        for t in range(max_steps):
            if mode == 0:
                a = 0.7 * a_prev + 0.5 * rng.normal(size=act_dim)
                a_prev = np.clip(a, act_low, act_high)
                action = a_prev.astype(np.float32)
            elif mode == 1:
                action = (amp * np.sin(freq * t + phase) + 0.15 * rng.normal(size=act_dim)).astype(np.float32)
                action = np.clip(action, act_low, act_high)
            else:
                action = rng.uniform(act_low, act_high).astype(np.float32)

            next_obs, rew, term, trunc, _ = env.step(action)
            obs_list.append(obs.astype(np.float32))
            act_list.append(action.astype(np.float32))
            rew_list.append(float(rew))
            next_obs_list.append(next_obs.astype(np.float32))
            obs = next_obs
            if term or trunc:
                break

        episodes.append({
            "obs": np.array(obs_list, dtype=np.float32),
            "act": np.array(act_list, dtype=np.float32),
            "rew": np.array(rew_list, dtype=np.float32),
            "next_obs": np.array(next_obs_list, dtype=np.float32),
        })
    env.close()
    return episodes


def _train_ensemble_world_model(episodes: List[Dict], act_dim: int, state_dim: int, device, seed: int, epochs: int = 35):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.world_model import EnsembleWorldModel

    torch.manual_seed(seed)
    np.random.seed(seed)

    S = torch.tensor(np.concatenate([e["obs"] for e in episodes], axis=0), dtype=torch.float32, device=device)
    A = torch.tensor(np.concatenate([e["act"] for e in episodes], axis=0), dtype=torch.float32, device=device)
    R = torch.tensor(np.concatenate([e["rew"] for e in episodes], axis=0), dtype=torch.float32, device=device)
    NS = torch.tensor(np.concatenate([e["next_obs"] for e in episodes], axis=0), dtype=torch.float32, device=device)

    model = EnsembleWorldModel(state_dim, act_dim, ensemble_size=5, hidden_dim=256, predict_reward=True).to(device)
    model.set_normalizer(S, A)

    N = S.shape[0]
    batch_size = 256
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4) for m in model.members]
    member_indices = [torch.randint(0, N, (N,), device=device) for _ in range(model.ensemble_size)]

    for _ in range(epochs):
        for m_idx, (member, opt) in enumerate(zip(model.members, opts)):
            idx_pool = member_indices[m_idx]
            perm = idx_pool[torch.randperm(N, device=device)]
            for i in range(0, N, batch_size):
                b = perm[i : i + batch_size]
                sn = (S[b] - model.s_mean) / model.s_std
                an = (A[b] - model.a_mean) / model.a_std
                ns_n_target = (NS[b] - model.s_mean) / model.s_std
                ns_n_pred, r_pred = member(sn, an)
                loss = F.mse_loss(ns_n_pred, ns_n_target) + 0.5 * F.mse_loss(r_pred, R[b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 10.0)
                opt.step()

    model.eval()
    return model


def _build_calibration_set(model, cal_episodes: List[Dict], horizon: int, device, max_windows: int = 1200, seed: int = 42):
    import numpy as np
    import torch
    from src.world_model import extract_trajectory_features

    s0_list, a_list, r_true_list = [], [], []
    for ep in cal_episodes:
        T = len(ep["rew"])
        if T < horizon:
            continue
        stride = max(1, (T - horizon) // 25)
        for t in range(0, T - horizon + 1, stride):
            s0_list.append(ep["obs"][t])
            a_list.append(ep["act"][t : t + horizon])
            r_true_list.append(ep["rew"][t : t + horizon].sum())

    if len(s0_list) > max_windows:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(s0_list), size=max_windows, replace=False)
        s0_list = [s0_list[i] for i in pick]
        a_list = [a_list[i] for i in pick]
        r_true_list = [r_true_list[i] for i in pick]

    s0 = torch.tensor(np.array(s0_list), dtype=torch.float32, device=device)
    acts = torch.tensor(np.array(a_list), dtype=torch.float32, device=device)
    r_true = torch.tensor(np.array(r_true_list), dtype=torch.float32, device=device)

    with torch.no_grad():
        out = model.rollout(s0, acts)
        r_hat = out["rewards"].sum(dim=1)
        sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)
        scores = (r_hat - r_true) / sigma
        feats = extract_trajectory_features(s0, acts, out, model.s_mean, model.s_std)

    return s0, feats, scores


def _weighted_quantile_np(S_sorted, log_w_cal, log_w_query, alpha=0.10, cap_inf=True, inf_cap_mult=5.0):
    """Exact vectorized weighted conformal quantile in float64 numpy."""
    import numpy as np

    shift = float(np.max(log_w_cal))
    lwc = np.clip(log_w_cal - shift, -30.0, 30.0)
    lwq = np.clip(log_w_query - shift, -30.0, 30.0)
    w_cal = np.exp(lwc)
    w_q = np.exp(lwq)
    W_sum = float(np.sum(w_cal))
    n_eff = float((W_sum ** 2) / max(float(np.sum(w_cal ** 2)), 1e-30))
    denom = W_sum + w_q
    p_test = w_q / denom
    cum_w = np.cumsum(w_cal)
    thresh = (1.0 - alpha) * denom
    idx = np.searchsorted(cum_w, thresh, side="left")
    ood_mask = idx >= len(S_sorted)
    safe_idx = np.clip(idx, 0, len(S_sorted) - 1)
    q = S_sorted[safe_idx].copy()
    if cap_inf:
        s_max = max(float(S_sorted[-1]), 1e-6)
        inf_val = inf_cap_mult * s_max
        excess = np.maximum(p_test - alpha, 0.0) / max(1.0 - alpha, 1e-6)
        q = np.where(ood_mask, inf_val * (1.0 + excess), q)
    else:
        q = np.where(ood_mask, np.inf, q)
    return q, float(np.mean(ood_mask)), n_eff


def _estimate_log_ratio(X_cal_np, X_q_fit_np, X_q_eval_np, estimator: str, gamma: float = 0.5, seed: int = 0):
    """Fit density ratio log w(x) = gamma * log(q(x) / p_cal(x)) strictly on (X_cal_np, X_q_fit_np),
    and evaluate out-of-sample on X_cal_np and X_q_eval_np."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.mixture import GaussianMixture
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_cal_np)
    Xc = scaler.transform(X_cal_np)
    Xq_fit = scaler.transform(X_q_fit_np)
    Xq_ev = scaler.transform(X_q_eval_np)

    if estimator == "gaussian":
        def fit_g(X, ridge=1e-2):
            mu = X.mean(axis=0)
            cov = np.cov(X, rowvar=False) + ridge * np.eye(X.shape[1])
            sign, logdet = np.linalg.slogdet(cov)
            inv = np.linalg.inv(cov)
            return mu, inv, logdet
        def logpdf(X, mu, inv, logdet):
            d = X - mu
            return -0.5 * (X.shape[1] * math.log(2 * math.pi) + logdet + np.sum((d @ inv) * d, axis=1))
        mc, ic, lc = fit_g(Xc, ridge=1e-2)
        mq, iq, lq = fit_g(Xq_fit, ridge=5e-2)
        raw_c = logpdf(Xc, mq, iq, lq) - logpdf(Xc, mc, ic, lc)
        raw_q = logpdf(Xq_ev, mq, iq, lq) - logpdf(Xq_ev, mc, ic, lc)
        return gamma * raw_c, gamma * raw_q

    elif estimator == "gmm":
        k_c = min(3, max(1, len(Xc) // 50))
        k_q = min(2, max(1, len(Xq_fit) // 25))
        gmm_c = GaussianMixture(n_components=k_c, covariance_type="full", reg_covar=1e-2, random_state=seed).fit(Xc)
        gmm_q = GaussianMixture(n_components=k_q, covariance_type="full", reg_covar=5e-2, random_state=seed).fit(Xq_fit)
        raw_c = gmm_q.score_samples(Xc) - gmm_c.score_samples(Xc)
        raw_q = gmm_q.score_samples(Xq_ev) - gmm_c.score_samples(Xq_ev)
        return gamma * raw_c, gamma * raw_q

    elif estimator in ("classifier_lr", "classifier_mlp"):
        X_all = np.vstack([Xc, Xq_fit])
        y_all = np.concatenate([np.zeros(len(Xc)), np.ones(len(Xq_fit))])
        if estimator == "classifier_lr":
            clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed).fit(X_all, y_all)
        else:
            clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=200, random_state=seed).fit(X_all, y_all)
        prior_shift = math.log(len(Xc) / max(len(Xq_fit), 1))
        pc = np.clip(clf.predict_proba(Xc)[:, 1], 1e-6, 1.0 - 1e-6)
        pq = np.clip(clf.predict_proba(Xq_ev)[:, 1], 1e-6, 1.0 - 1e-6)
        raw_c = np.log(pc / (1.0 - pc)) + prior_shift
        raw_q = np.log(pq / (1.0 - pq)) + prior_shift
        return gamma * raw_c, gamma * raw_q
    else:
        raise ValueError(estimator)


def _run_cem_eval(
    env_name, model, mode, horizon, naive_cp, ps_cp, device,
    n_episodes=6, ep_steps=100, action_chunk=2, n_samples=256, n_iters=5,
    cap_inf=True, seed=0,
):
    """Run closed-loop CEM and collect both closed-loop returns AND executed H-step plan tuples
    (s0, feat, true_score, r_hat, r_true, sigma, q_online, ood_frac) for independent post-hoc / two-split calibration."""
    import gymnasium as gym
    import numpy as np
    import torch
    from src.world_model import extract_trajectory_features

    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    act_low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=device)
    act_high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=device)
    act_dim = act_low.numel()
    n_elites = max(4, int(n_samples * 0.1))

    ep_returns = []
    ood_fracs = []
    hard_reject_steps = 0
    total_plan_steps = 0
    eval_records = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=9000 + seed * 100 + ep)
        eval_env.reset(seed=9000 + seed * 100 + ep)
        ep_ret = 0.0
        t = 0
        plan_step = 0

        while t < ep_steps:
            s0 = torch.tensor(obs, dtype=torch.float32, device=device)
            mean = torch.zeros(horizon, act_dim, device=device)
            std = 0.5 * (act_high - act_low).unsqueeze(0).expand(horizon, -1).clone()
            s0_b = s0.unsqueeze(0).expand(n_samples, -1)

            best_acts = mean
            best_q = 0.0
            best_sigma = 0.0
            best_raw = 0.0
            best_feat = None
            last_ood = 0.0

            with torch.no_grad():
                for it in range(n_iters):
                    eps = torch.randn(n_samples, horizon, act_dim, device=device)
                    actions = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(act_low, act_high)
                    if it > 0:
                        actions[0] = mean.clamp(act_low, act_high)

                    out = model.rollout(s0_b, actions)
                    raw_val = out["rewards"].sum(dim=1)
                    sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)
                    feats = extract_trajectory_features(s0_b, actions, out, model.s_mean, model.s_std)

                    if mode == "standard":
                        q_vals = torch.zeros_like(raw_val)
                    elif mode == "naive_cp":
                        q_vals = naive_cp.quantile(n_samples, device)
                    elif mode == "ps_cwm":
                        q_vals, diag = ps_cp.quantile(feats, return_diagnostics=True, cap_inf=cap_inf)
                        last_ood = diag["ood_frac"]
                    else:
                        raise ValueError(mode)

                    scores_obj = raw_val - sigma * q_vals

                    # Handle hard +inf rejection cleanly: if all candidates are -inf, pick lowest p_test (safest in-support)
                    if not cap_inf and mode == "ps_cwm":
                        finite_mask = torch.isfinite(scores_obj)
                        if not finite_mask.any():
                            hard_reject_steps += 1
                            # Fallback to minimum p_test (closest to calibration support)
                            safe_order = torch.argsort(diag["p_test"])
                            elite_idx = safe_order[:n_elites]
                            best_idx = int(safe_order[0].item())
                        else:
                            elite_idx = torch.topk(scores_obj, k=min(n_elites, int(finite_mask.sum().item())), largest=True).indices
                            best_idx = int(elite_idx[0].item())
                    else:
                        elite_idx = torch.topk(scores_obj, k=n_elites, largest=True).indices
                        best_idx = int(elite_idx[0].item())

                    elites = actions[elite_idx]
                    mean = elites.mean(dim=0)
                    if elites.shape[0] > 1:
                        std = elites.std(dim=0, unbiased=False).clamp(min=0.05)
                    else:
                        std = torch.full_like(mean, 0.25)

                    if it == n_iters - 1:
                        best_acts = actions[best_idx]
                        best_q = float(q_vals[best_idx].item()) if torch.isfinite(q_vals[best_idx]) else float("inf")
                        best_sigma = float(sigma[best_idx].item())
                        best_raw = float(raw_val[best_idx].item())
                        best_feat = feats[best_idx].cpu().numpy()

            total_plan_steps += 1
            ood_fracs.append(last_ood)

            if plan_step % 4 == 0:
                qpos = env.unwrapped.data.qpos.copy()
                qvel = env.unwrapped.data.qvel.copy()
                eval_env.unwrapped.set_state(qpos, qvel)
                true_h_ret = 0.0
                acts_np = best_acts.cpu().numpy()
                for h in range(horizon):
                    _, r_h, term_h, trunc_h, _ = eval_env.step(acts_np[h])
                    true_h_ret += float(r_h)
                    if term_h or trunc_h:
                        break
                true_score = (best_raw - true_h_ret) / max(best_sigma, 1e-4)
                covered_online = 1.0 if (not math.isfinite(best_q) or true_h_ret >= best_raw - best_sigma * best_q) else 0.0
                eval_records.append({
                    "s0": obs.copy(),
                    "feat": best_feat,
                    "true_score": float(true_score),
                    "exploit_gap": float(best_raw - true_h_ret),
                    "covered_online": covered_online,
                    "q_online": float(best_q) if math.isfinite(best_q) else 1e6,
                    "is_inf": 1.0 if not math.isfinite(best_q) else 0.0,
                })

            acts_np = best_acts.cpu().numpy()
            done = False
            for k in range(min(action_chunk, ep_steps - t)):
                obs, rew, term, trunc, _ = env.step(acts_np[k])
                ep_ret += float(rew)
                t += 1
                if term or trunc:
                    done = True
                    break
            plan_step += 1
            if done:
                break

        ep_returns.append(ep_ret)

    env.close()
    eval_env.close()
    return {
        "return_mean": float(np.mean(ep_returns)),
        "exploit_gap": float(np.mean([r["exploit_gap"] for r in eval_records])),
        "coverage_online": float(np.mean([r["covered_online"] for r in eval_records])),
        "ood_frac": float(np.mean(ood_fracs)),
        "hard_fallback_frac": float(hard_reject_steps / max(total_plan_steps, 1)),
        "n_eval": len(eval_records),
        "records": eval_records,
    }


@app.function(image=image, gpu="L4", timeout=600, max_containers=12)
def run_env_seed(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import gymnasium as gym
    import numpy as np
    import torch
    from sklearn.decomposition import PCA
    from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator

    t0 = time.perf_counter()
    env_name = cfg["env_name"]
    horizon = cfg["horizon"]
    seed = cfg["seed"]
    device = torch.device("cuda")

    tmp_env = gym.make(env_name)
    state_dim = tmp_env.observation_space.shape[0]
    act_dim = tmp_env.action_space.shape[0]
    tmp_env.close()

    # 1. Collect training episodes + TWO strictly independent calibration splits (D_cal^(1), D_cal^(2))
    train_eps = _collect_mixed_episodes(env_name, n_episodes=80, max_steps=120, seed=100 + seed)
    cal1_eps = _collect_mixed_episodes(env_name, n_episodes=30, max_steps=120, seed=200 + seed)
    cal2_eps = _collect_mixed_episodes(env_name, n_episodes=30, max_steps=120, seed=300 + seed)

    # 2. Train ONE 5-member ensemble world model and reuse it for ALL 4 experiments!
    model = _train_ensemble_world_model(train_eps, act_dim, state_dim, device, seed=seed, epochs=35)
    s0_c1, X_c1, S_c1 = _build_calibration_set(model, cal1_eps, horizon, device, max_windows=800, seed=42 + seed)
    s0_c2, X_c2, S_c2 = _build_calibration_set(model, cal2_eps, horizon, device, max_windows=800, seed=99 + seed)

    naive_cp = SplitConformalCalibrator(alpha=0.10).fit(S_c1)
    ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35).fit(X_c1, S_c1)

    # Fit PCA on calibration initial states s0_c2 (for state-aware two-split selected-plan calibration)
    s0_c2_np = s0_c2.cpu().numpy()
    pca_k = min(8, state_dim)
    pca_s0 = PCA(n_components=pca_k, random_state=seed).fit(s0_c2_np)
    X_c2_phi = X_c2.cpu().numpy()
    X_c2_full = np.hstack([X_c2_phi, pca_s0.transform(s0_c2_np)])
    S_c2_np = S_c2.cpu().numpy()
    order_c2 = np.argsort(S_c2_np)
    S_c2_sorted = S_c2_np[order_c2]
    X_c2_phi_s = X_c2_phi[order_c2]
    X_c2_full_s = X_c2_full[order_c2]

    # Helper: evaluate two-split independent selected-plan calibration on collected executed plans
    def eval_two_split(records, gamma_val=1.0):
        feats_q = np.array([r["feat"] for r in records])
        s0_q = np.array([r["s0"] for r in records])
        scores_q = np.array([r["true_score"] for r in records])
        feats_q_full = np.hstack([feats_q, pca_s0.transform(s0_q)])

        # Split selected plans in half if needed, or evaluate cross-fit (2-fold on selected plans) so Q_sel fit is also out-of-sample!
        mid = len(records) // 2
        res_ts = {}
        # Naive unweighted on D_cal^(2)
        q_naive2 = float(S_c2_sorted[min(int(math.ceil((len(S_c2_sorted) + 1) * 0.9)) - 1, len(S_c2_sorted) - 1)])
        res_ts["naive_c2_cov"] = float(np.mean(scores_q <= q_naive2))

        for feat_tag, Xc_s, Xq_all in [("phi", X_c2_phi_s, feats_q), ("phi_plus_z0", X_c2_full_s, feats_q_full)]:
            for est in ["gaussian", "gmm", "classifier_lr", "classifier_mlp"]:
                for gam in [0.5, 1.0]:
                    # 2-fold out-of-sample Q_sel estimation so density ratio is strictly independent of test query
                    covs, oods, neffs = [], [], []
                    for fold_tr, fold_te in [(slice(0, mid), slice(mid, len(records))), (slice(mid, len(records)), slice(0, mid))]:
                        if len(Xq_all[fold_tr]) < 10 or len(Xq_all[fold_te]) < 5:
                            continue
                        lwc, lwq = _estimate_log_ratio(Xc_s, Xq_all[fold_tr], Xq_all[fold_te], estimator=est, gamma=gam, seed=seed)
                        q_vec, ood_f, neff = _weighted_quantile_np(S_c2_sorted, lwc, lwq, alpha=0.10, cap_inf=False)
                        covs.append(float(np.mean(scores_q[fold_te] <= q_vec)))
                        oods.append(ood_f)
                        neffs.append(neff)
                    key = f"{feat_tag}__{est}__g{gam}"
                    res_ts[key] = {
                        "cov": float(np.mean(covs)) if covs else 0.0,
                        "ood_frac": float(np.mean(oods)) if oods else 0.0,
                        "n_eff": float(np.mean(neffs)) if neffs else 0.0,
                    }
        return res_ts

    # --- EXP 1 & 2: Main PS-CWM (M=5) + Two-Split Selected-Plan Calibration + Density-Ratio Estimators ---
    main_ps = _run_cem_eval(env_name, model, "ps_cwm", horizon, naive_cp, ps_cp, device, n_episodes=8, ep_steps=100, n_iters=5, cap_inf=True, seed=seed)
    two_split_res = eval_two_split(main_ps["records"])

    # --- EXP 4: Hard Rejection (cap_inf=False) vs Finite Cap (cap_inf=True) ---
    hard_ps = _run_cem_eval(env_name, model, "ps_cwm", horizon, naive_cp, ps_cp, device, n_episodes=8, ep_steps=100, n_iters=5, cap_inf=False, seed=seed)

    # --- EXP 3: Adaptive Planning Coverage Ablation: M in {1, 3, 6, 12, 18} CEM iterations ---
    iter_ablation = {}
    for M in [1, 3, 6, 12, 18]:
        r_naive = _run_cem_eval(env_name, model, "naive_cp", horizon, naive_cp, ps_cp, device, n_episodes=5, ep_steps=80, n_iters=M, cap_inf=True, seed=seed)
        r_ps = _run_cem_eval(env_name, model, "ps_cwm", horizon, naive_cp, ps_cp, device, n_episodes=5, ep_steps=80, n_iters=M, cap_inf=True, seed=seed)
        ts_M = eval_two_split(r_ps["records"])
        iter_ablation[str(M)] = {
            "naive_cov": r_naive["coverage_online"],
            "naive_ret": r_naive["return_mean"],
            "ps_online_cov": r_ps["coverage_online"],
            "ps_ret": r_ps["return_mean"],
            "ps_gap": r_ps["exploit_gap"],
            "ts_gauss_phi_g1": ts_M["phi__gaussian__g1.0"]["cov"],
            "ts_clf_full_g1": ts_M["phi_plus_z0__classifier_lr__g1.0"]["cov"],
            "ts_gmm_full_g1": ts_M["phi_plus_z0__gmm__g1.0"]["cov"],
        }

    elapsed = time.perf_counter() - t0
    out = {
        "env_name": env_name,
        "seed": seed,
        "horizon": horizon,
        "elapsed_s": round(elapsed, 1),
        "finite_cap": {k: v for k, v in main_ps.items() if k != "records"},
        "hard_reject": {k: v for k, v in hard_ps.items() if k != "records"},
        "two_split": two_split_res,
        "iter_ablation": iter_ablation,
    }
    print(
        f"[{env_name:14s} s={seed}] online={100*main_ps['coverage_online']:5.1f}% "
        f"| ts_gmm_full={100*two_split_res['phi_plus_z0__gmm__g1.0']['cov']:5.1f}% "
        f"| ts_clf_full={100*two_split_res['phi_plus_z0__classifier_lr__g1.0']['cov']:5.1f}% "
        f"| hard_ret={hard_ps['return_mean']:6.1f} vs cap_ret={main_ps['return_mean']:6.1f} ({elapsed:.0f}s)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main():
    envs = [
        ("HalfCheetah-v5", 15),
        ("Hopper-v5", 15),
        ("Walker2d-v5", 15),
        ("Ant-v5", 12),
    ]
    jobs = [dict(env_name=e, horizon=h, seed=s) for e, h in envs for s in range(3)]
    print(f"Launching {len(jobs)} ICWM2 polish containers on Modal L4...", flush=True)
    res = list(run_env_seed.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm2_polish.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} runs to {out_p}")
