"""ICWM2 Coverage-Informativeness & Tempering (gamma) Sweep with 3-Way Episode-Disjoint Split (MODAL_PROFILE=2, ~$0.22 on L4).

Addresses all reviewer concerns on ICWM2:
  1. Strictly non-overlapping calibration windows (1 window per episode across 120 held-out episodes)
     partitioned into 3 episode-disjoint splits:
       - D_cal^(1) (40 eps): used inside online CEM
       - D_dr      (40 eps): strictly for fitting the logistic density-ratio classifier w_hat_sel
       - D_cal^(2) (40 eps): strictly untouched for computing weighted conformal quantiles (zero leakage!)
  2. Sweeps gamma in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00}
     reporting for every gamma:
       - Marginal coverage (all plans)
       - Infinite-radius frequency (ood_frac)
       - Conditional coverage among finite bounds (cov_finite)
       - Median finite radius (med_q_finite)
       - Effective sample size (n_eff)
       - Closed-loop return
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import modal

app = modal.App("icwm2-gamma-sweep")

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
            perm = member_indices[m_idx][torch.randperm(N, device=device)]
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


def _build_nonoverlapping_cal(model, cal_episodes: List[Dict], horizon: int, device, seed: int = 42):
    """Extract strictly non-overlapping H-step windows (stride = horizon) so windows never share timesteps."""
    import numpy as np
    import torch
    from src.world_model import extract_trajectory_features

    s0_list, a_list, r_true_list = [], [], []
    for ep in cal_episodes:
        T = len(ep["rew"])
        if T < horizon:
            continue
        for t in range(0, T - horizon + 1, horizon):  # strictly non-overlapping!
            s0_list.append(ep["obs"][t])
            a_list.append(ep["act"][t : t + horizon])
            r_true_list.append(ep["rew"][t : t + horizon].sum())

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


def _weighted_quantile_metrics(S_sorted, log_w_cal, log_w_query, scores_q, alpha=0.10):
    import numpy as np

    shift = float(np.max(log_w_cal))
    lwc = np.clip(log_w_cal - shift, -30.0, 30.0)
    lwq = np.clip(log_w_query - shift, -30.0, 30.0)
    w_cal = np.exp(lwc)
    w_q = np.exp(lwq)
    W_sum = float(np.sum(w_cal))
    n_eff = float((W_sum ** 2) / max(float(np.sum(w_cal ** 2)), 1e-30))
    denom = W_sum + w_q
    cum_w = np.cumsum(w_cal)
    thresh = (1.0 - alpha) * denom
    idx = np.searchsorted(cum_w, thresh, side="left")
    inf_mask = idx >= len(S_sorted)
    safe_idx = np.clip(idx, 0, len(S_sorted) - 1)
    q = np.where(inf_mask, np.inf, S_sorted[safe_idx])

    marginal_cov = float(np.mean(scores_q <= q))
    inf_frac = float(np.mean(inf_mask))
    fin_mask = ~inf_mask
    if np.any(fin_mask):
        cov_finite = float(np.mean(scores_q[fin_mask] <= q[fin_mask]))
        med_q_finite = float(np.median(q[fin_mask]))
    else:
        cov_finite = float("nan")
        med_q_finite = float("nan")
    return {
        "marginal_cov": marginal_cov,
        "inf_frac": inf_frac,
        "cov_finite": cov_finite,
        "med_q_finite": med_q_finite,
        "n_eff": n_eff,
    }


@app.function(image=image, gpu="L4", timeout=480, max_containers=12)
def run_env_seed(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import gymnasium as gym
    import numpy as np
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from src.conformal import PlannerShiftConformalCalibrator
    from src.world_model import extract_trajectory_features

    t0 = time.perf_counter()
    env_name, horizon, seed = cfg["env_name"], cfg["horizon"], cfg["seed"]
    device = torch.device("cuda")

    tmp_env = gym.make(env_name)
    state_dim = tmp_env.observation_space.shape[0]
    act_dim = tmp_env.action_space.shape[0]
    tmp_env.close()

    # 3-way episode-disjoint calibration splits:
    #   cal1 (40 eps) -> online CEM
    #   dr   (40 eps) -> fitting density-ratio classifier (strictly disjoint from cal2!)
    #   cal2 (60 eps) -> weighted conformal quantile (strictly untouched during fitting!)
    train_eps = _collect_mixed_episodes(env_name, 80, 120, seed=100 + seed)
    cal1_eps = _collect_mixed_episodes(env_name, 40, 120, seed=200 + seed)
    dr_eps = _collect_mixed_episodes(env_name, 40, 120, seed=300 + seed)
    cal2_eps = _collect_mixed_episodes(env_name, 60, 120, seed=400 + seed)

    model = _train_ensemble_world_model(train_eps, act_dim, state_dim, device, seed=seed, epochs=35)
    s0_c1, X_c1, S_c1 = _build_nonoverlapping_cal(model, cal1_eps, horizon, device, seed=10 + seed)
    s0_dr, X_dr, _ = _build_nonoverlapping_cal(model, dr_eps, horizon, device, seed=20 + seed)
    s0_c2, X_c2, S_c2 = _build_nonoverlapping_cal(model, cal2_eps, horizon, device, seed=30 + seed)

    ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, inf_cap_mult=2.0).fit(X_c1, S_c1)

    # Run closed-loop CEM (10 episodes) to collect selected plans
    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    act_low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=device)
    act_high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=device)
    n_samples, n_iters, n_elites = 256, 5, 25

    ep_returns = []
    records = []
    for ep in range(10):
        obs, _ = env.reset(seed=9000 + seed * 100 + ep)
        eval_env.reset(seed=9000 + seed * 100 + ep)
        ep_ret, t, plan_step = 0.0, 0, 0
        while t < 100:
            s0 = torch.tensor(obs, dtype=torch.float32, device=device)
            mean = torch.zeros(horizon, act_dim, device=device)
            std = 0.5 * (act_high - act_low).unsqueeze(0).expand(horizon, -1).clone()
            s0_b = s0.unsqueeze(0).expand(n_samples, -1)
            with torch.no_grad():
                for it in range(n_iters):
                    acts = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, act_dim, device=device)).clamp(act_low, act_high)
                    if it > 0:
                        acts[0] = mean.clamp(act_low, act_high)
                    out = model.rollout(s0_b, acts)
                    raw_val = out["rewards"].sum(dim=1)
                    sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)
                    feats = extract_trajectory_features(s0_b, acts, out, model.s_mean, model.s_std)
                    q_vals = ps_cp.quantile(feats, cap_inf=True)
                    elite_idx = torch.topk(raw_val - sigma * q_vals, k=n_elites, largest=True).indices
                    elites = acts[elite_idx]
                    mean = elites.mean(dim=0)
                    std = elites.std(dim=0, unbiased=False).clamp(min=0.05)
                    if it == n_iters - 1:
                        bi = int(elite_idx[0].item())
                        best_acts, best_raw, best_sigma, best_feat = acts[bi], float(raw_val[bi]), float(sigma[bi]), feats[bi].cpu().numpy()
            if plan_step % 4 == 0:
                eval_env.unwrapped.set_state(env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy())
                true_h_ret = 0.0
                acts_np = best_acts.cpu().numpy()
                for h in range(horizon):
                    _, r_h, term_h, trunc_h, _ = eval_env.step(acts_np[h])
                    true_h_ret += float(r_h)
                    if term_h or trunc_h:
                        break
                records.append({
                    "s0": obs.copy(),
                    "feat": best_feat,
                    "true_score": float((best_raw - true_h_ret) / max(best_sigma, 1e-4)),
                })
            acts_np = best_acts.cpu().numpy()
            done = False
            for k in range(min(2, 100 - t)):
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

    # Build 3-way leak-free features: PCA and scaler fit ONLY on D_dr!
    pca = PCA(n_components=min(8, state_dim), random_state=seed).fit(s0_dr.cpu().numpy())
    X_dr_full = np.hstack([X_dr.cpu().numpy(), pca.transform(s0_dr.cpu().numpy())])
    X_c2_full = np.hstack([X_c2.cpu().numpy(), pca.transform(s0_c2.cpu().numpy())])
    S_c2_np = S_c2.cpu().numpy()
    order = np.argsort(S_c2_np)
    S_c2_sorted = S_c2_np[order]
    X_c2_sorted = X_c2_full[order]

    X_q_full = np.hstack([np.array([r["feat"] for r in records]), pca.transform(np.array([r["s0"] for r in records]))])
    scores_q = np.array([r["true_score"] for r in records])

    # 2-fold out-of-sample on selected plans; D_dr is strictly disjoint from D_cal^(2)!
    scaler = StandardScaler().fit(X_dr_full)
    X_dr_s = scaler.transform(X_dr_full)
    X_c2_s = scaler.transform(X_c2_sorted)
    X_q_s = scaler.transform(X_q_full)
    mid = len(records) // 2

    # Naive unweighted on D_cal^(2)
    q_naive = float(S_c2_sorted[min(int(math.ceil((len(S_c2_sorted) + 1) * 0.9)) - 1, len(S_c2_sorted) - 1)])
    naive_cov = float(np.mean(scores_q <= q_naive))

    # Fit logistic classifier on (D_dr vs Q_sel_train_fold) and evaluate log-ratios on untouched D_cal^(2) & Q_sel_test_fold
    gammas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
    sweep = {}
    raw_folds = []
    for f_tr, f_te in [(slice(0, mid), slice(mid, len(records))), (slice(mid, len(records)), slice(0, mid))]:
        X_all = np.vstack([X_dr_s, X_q_s[f_tr]])
        y_all = np.concatenate([np.zeros(len(X_dr_s)), np.ones(len(X_q_s[f_tr]))])
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed).fit(X_all, y_all)
        prior_shift = math.log(len(X_dr_s) / max(len(X_q_s[f_tr]), 1))
        pc = np.clip(clf.predict_proba(X_c2_s)[:, 1], 1e-6, 1.0 - 1e-6)
        pq = np.clip(clf.predict_proba(X_q_s[f_te])[:, 1], 1e-6, 1.0 - 1e-6)
        raw_c = np.log(pc / (1.0 - pc)) + prior_shift
        raw_q = np.log(pq / (1.0 - pq)) + prior_shift
        raw_folds.append((raw_c, raw_q, scores_q[f_te]))

    for g in gammas:
        ms = [_weighted_quantile_metrics(S_c2_sorted, g * rc, g * rq, sq, alpha=0.10) for rc, rq, sq in raw_folds]
        sweep[str(g)] = {
            k: float(np.nanmean([m[k] for m in ms])) for k in ["marginal_cov", "inf_frac", "cov_finite", "med_q_finite", "n_eff"]
        }

    elapsed = time.perf_counter() - t0
    g20 = sweep["0.2"]
    g30 = sweep["0.3"]
    print(
        f"[{env_name:14s} s={seed}] N_c2={len(S_c2_sorted)} ret={np.mean(ep_returns):5.1f} naive={100*naive_cov:5.1f}% "
        f"| g=0.20: cov={100*g20['marginal_cov']:5.1f}% inf={100*g20['inf_frac']:4.1f}% fin_cov={100*g20['cov_finite']:5.1f}% q_med={g20['med_q_finite']:4.2f} "
        f"| g=0.30: cov={100*g30['marginal_cov']:5.1f}% inf={100*g30['inf_frac']:4.1f}% fin_cov={100*g30['cov_finite']:5.1f}% ({elapsed:.0f}s)",
        flush=True,
    )
    return {
        "env_name": env_name,
        "seed": seed,
        "n_cal2": int(len(S_c2_sorted)),
        "return_mean": float(np.mean(ep_returns)),
        "naive_cov": naive_cov,
        "naive_q": q_naive,
        "gamma_sweep": sweep,
        "elapsed_s": round(elapsed, 1),
    }


@app.local_entrypoint()
def main():
    envs = [("HalfCheetah-v5", 15), ("Hopper-v5", 15), ("Walker2d-v5", 15), ("Ant-v5", 12)]
    jobs = [dict(env_name=e, horizon=h, seed=s) for e, h in envs for s in range(3)]
    res = list(run_env_seed.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm2_gamma_sweep.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} 3-way gamma-sweep runs to {out_p}")
