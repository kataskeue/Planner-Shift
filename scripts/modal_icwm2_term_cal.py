"""ICWM2 Targeted Termination-Aware Calibration Experiment on Hopper-v5 & Walker2d-v5 (6 L4 containers, ~$0.06).

Compares on IDENTICAL trained world models, IDENTICAL evaluation episodes, and IDENTICAL CEM settings:
  1. Complete-window calibration (skips episodes shorter than horizon H — excludes 43% Hopper / 34% Walker2d).
  2. Termination-aware i.i.d. calibration (includes ALL episodes, 1 window per episode starting at t=0 so
     calibration samples are strictly i.i.d. across episodes, accumulating realized reward up to termination
     to match evaluation exactly).

Reports marginal coverage, finite-bound coverage, infinite-radius frequency, median finite q, N_eff, and return.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import modal

app = modal.App("icwm2-term-cal")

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
    act_low, act_high = env.action_space.low, env.action_space.high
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
                action = np.clip(amp * np.sin(freq * t + phase) + 0.15 * rng.normal(size=act_dim), act_low, act_high).astype(np.float32)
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


def _train_model(episodes: List[Dict], act_dim: int, state_dim: int, device, seed: int, epochs: int = 35):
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
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4) for m in model.members]
    member_indices = [torch.randint(0, N, (N,), device=device) for _ in range(model.ensemble_size)]

    for _ in range(epochs):
        for m_idx, (member, opt) in enumerate(zip(model.members, opts)):
            perm = member_indices[m_idx][torch.randperm(N, device=device)]
            for i in range(0, N, 256):
                b = perm[i : i + 256]
                sn = (S[b] - model.s_mean) / model.s_std
                an = (A[b] - model.a_mean) / model.a_std
                ns_t = (NS[b] - model.s_mean) / model.s_std
                ns_p, r_p = member(sn, an)
                loss = F.mse_loss(ns_p, ns_t) + 0.5 * F.mse_loss(r_p, R[b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 10.0)
                opt.step()
    model.eval()
    return model


def _build_cal(model, episodes: List[Dict], horizon: int, device, termination_aware: bool, one_per_ep: bool = False):
    """Build calibration set either skipping T<H (complete-window) or including all episodes
    with terminated-return accumulation matching evaluation exactly (termination-aware)."""
    import numpy as np
    import torch
    from src.world_model import extract_trajectory_features

    s0_list, a_list, r_true_list = [], [], []
    excluded = 0
    for ep in episodes:
        T = len(ep["rew"])
        if not termination_aware:
            if T < horizon:
                excluded += 1
                continue
            starts = [0] if one_per_ep else list(range(0, T - horizon + 1, horizon))
            for t in starts:
                s0_list.append(ep["obs"][t])
                a_list.append(ep["act"][t : t + horizon])
                r_true_list.append(float(ep["rew"][t : t + horizon].sum()))
        else:
            # Include EVERY episode! For T < H, pad remaining actions with last action for open-loop
            # world-model rollout while true return accumulates ONLY realized rewards until termination (exact eval convention!).
            starts = [0] if one_per_ep else list(range(0, T, horizon))
            for t in starts:
                s0_list.append(ep["obs"][t])
                act_seg = ep["act"][t : t + horizon]
                if len(act_seg) < horizon:
                    pad = np.repeat(act_seg[-1:], horizon - len(act_seg), axis=0)
                    act_seg = np.concatenate([act_seg, pad], axis=0)
                a_list.append(act_seg)
                r_true_list.append(float(ep["rew"][t : min(t + horizon, T)].sum()))

    s0 = torch.tensor(np.array(s0_list), dtype=torch.float32, device=device)
    acts = torch.tensor(np.array(a_list), dtype=torch.float32, device=device)
    r_true = torch.tensor(np.array(r_true_list), dtype=torch.float32, device=device)

    with torch.no_grad():
        out = model.rollout(s0, acts)
        r_hat = out["rewards"].sum(dim=1)
        sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)
        scores = (r_hat - r_true) / sigma
        feats = extract_trajectory_features(s0, acts, out, model.s_mean, model.s_std)
    return s0, feats, scores, excluded


def _wq_metrics(S_sorted, lwc, lwq, scores_q, alpha=0.10):
    import numpy as np
    shift = float(np.max(lwc))
    w_cal = np.exp(np.clip(lwc - shift, -30.0, 30.0))
    w_q = np.exp(np.clip(lwq - shift, -30.0, 30.0))
    W_sum = float(np.sum(w_cal))
    n_eff = float((W_sum ** 2) / max(float(np.sum(w_cal ** 2)), 1e-30))
    denom = W_sum + w_q
    idx = np.searchsorted(np.cumsum(w_cal), (1.0 - alpha) * denom, side="left")
    inf_mask = idx >= len(S_sorted)
    q = np.where(inf_mask, np.inf, S_sorted[np.clip(idx, 0, len(S_sorted) - 1)])
    fin = ~inf_mask
    return {
        "marginal_cov": float(np.mean(scores_q <= q)),
        "inf_frac": float(np.mean(inf_mask)),
        "cov_finite": float(np.mean(scores_q[fin] <= q[fin])) if np.any(fin) else float("nan"),
        "med_q_finite": float(np.median(q[fin])) if np.any(fin) else float("nan"),
        "n_eff": n_eff,
    }


@app.function(image=image, gpu="L4", timeout=360, max_containers=6)
def run_one(cfg: dict) -> dict:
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

    tmp = gym.make(env_name)
    state_dim, act_dim = tmp.observation_space.shape[0], tmp.action_space.shape[0]
    tmp.close()

    train_eps = _collect_mixed_episodes(env_name, 80, 120, seed=100 + seed)
    # 3 episode-disjoint pools: cal1 (60 eps), dr (60 eps), cal2 (100 eps)
    cal1_eps = _collect_mixed_episodes(env_name, 60, 120, seed=200 + seed)
    dr_eps = _collect_mixed_episodes(env_name, 60, 120, seed=300 + seed)
    cal2_eps = _collect_mixed_episodes(env_name, 100, 120, seed=400 + seed)

    model = _train_model(train_eps, act_dim, state_dim, device, seed=seed, epochs=35)

    # Evaluate BOTH calibration conventions on IDENTICAL evaluation episodes & planner!
    results = {}
    for mode_name, term_aware, one_per_ep in [
        ("complete_window", False, False),
        ("termination_aware_iid", True, True),
        ("termination_aware_all", True, False),
    ]:
        s0_c1, X_c1, S_c1, ex1 = _build_cal(model, cal1_eps, horizon, device, term_aware, one_per_ep)
        s0_dr, X_dr, _, ex_dr = _build_cal(model, dr_eps, horizon, device, term_aware, one_per_ep)
        s0_c2, X_c2, S_c2, ex2 = _build_cal(model, cal2_eps, horizon, device, term_aware, one_per_ep)

        ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, inf_cap_mult=5.0).fit(X_c1, S_c1)

        env = gym.make(env_name)
        eval_env = gym.make(env_name)
        act_low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=device)
        act_high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=device)

        ep_returns, records = [], []
        for ep in range(10):
            obs, _ = env.reset(seed=9000 + seed * 100 + ep)
            eval_env.reset(seed=9000 + seed * 100 + ep)
            ep_ret, t, plan_step = 0.0, 0, 0
            while t < 100:
                s0 = torch.tensor(obs, dtype=torch.float32, device=device)
                mean = torch.zeros(horizon, act_dim, device=device)
                std = 0.5 * (act_high - act_low).unsqueeze(0).expand(horizon, -1).clone()
                s0_b = s0.unsqueeze(0).expand(256, -1)
                with torch.no_grad():
                    for it in range(5):
                        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(256, horizon, act_dim, device=device)).clamp(act_low, act_high)
                        if it > 0:
                            acts[0] = mean.clamp(act_low, act_high)
                        out = model.rollout(s0_b, acts)
                        raw_val = out["rewards"].sum(dim=1)
                        sigma = out["rew_std"].sum(dim=1).clamp(min=1e-4)
                        feats = extract_trajectory_features(s0_b, acts, out, model.s_mean, model.s_std)
                        q_vals = ps_cp.quantile(feats, cap_inf=True)
                        elite_idx = torch.topk(raw_val - sigma * q_vals, k=25, largest=True).indices
                        elites = acts[elite_idx]
                        mean = elites.mean(dim=0)
                        std = elites.std(dim=0, unbiased=False).clamp(min=0.05)
                        if it == 4:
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

        # 3-way leak-free evaluation on D_cal^(2)
        pca = PCA(n_components=min(8, state_dim), random_state=seed).fit(s0_dr.cpu().numpy())
        X_dr_f = np.hstack([X_dr.cpu().numpy(), pca.transform(s0_dr.cpu().numpy())])
        X_c2_f = np.hstack([X_c2.cpu().numpy(), pca.transform(s0_c2.cpu().numpy())])
        S_c2_np = S_c2.cpu().numpy()
        order = np.argsort(S_c2_np)
        S_c2_s = S_c2_np[order]
        X_c2_s = X_c2_f[order]
        X_q_f = np.hstack([np.array([r["feat"] for r in records]), pca.transform(np.array([r["s0"] for r in records]))])
        scores_q = np.array([r["true_score"] for r in records])

        scaler = StandardScaler().fit(X_dr_f)
        X_dr_n, X_c2_n, X_q_n = scaler.transform(X_dr_f), scaler.transform(X_c2_s), scaler.transform(X_q_f)
        mid = len(records) // 2

        q_naive = float(S_c2_s[min(int(math.ceil((len(S_c2_s) + 1) * 0.9)) - 1, len(S_c2_s) - 1)])
        naive_cov = float(np.mean(scores_q <= q_naive))

        raw_folds = []
        for f_tr, f_te in [(slice(0, mid), slice(mid, len(records))), (slice(mid, len(records)), slice(0, mid))]:
            X_all = np.vstack([X_dr_n, X_q_n[f_tr]])
            y_all = np.concatenate([np.zeros(len(X_dr_n)), np.ones(len(X_q_n[f_tr]))])
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_all, y_all)
            pshift = math.log(len(X_dr_n) / max(len(X_q_n[f_tr]), 1))
            pc = np.clip(clf.predict_proba(X_c2_n)[:, 1], 1e-6, 1.0 - 1e-6)
            pq = np.clip(clf.predict_proba(X_q_n[f_te])[:, 1], 1e-6, 1.0 - 1e-6)
            raw_folds.append((np.log(pc / (1.0 - pc)) + pshift, np.log(pq / (1.0 - pq)) + pshift, scores_q[f_te]))

        by_g = {}
        for g in [0.10, 0.20, 0.30, 0.50]:
            ms = [_wq_metrics(S_c2_s, g * rc, g * rq, sq, alpha=0.10) for rc, rq, sq in raw_folds]
            by_g[str(g)] = {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}

        results[mode_name] = {
            "n_cal2": int(len(S_c2_s)),
            "excluded_c2": int(ex2),
            "return_mean": float(np.mean(ep_returns)),
            "naive_cov": naive_cov,
            "naive_q": q_naive,
            "by_gamma": by_g,
        }

    elapsed = time.perf_counter() - t0
    cw = results["complete_window"]
    ti = results["termination_aware_iid"]
    ta = results["termination_aware_all"]
    print(
        f"[{env_name:11s} s={seed}] CW(N={cw['n_cal2']},ex={cw['excluded_c2']}): naive={100*cw['naive_cov']:4.1f}% g0.2=({100*cw['by_gamma']['0.2']['marginal_cov']:4.1f}%/fin={100*cw['by_gamma']['0.2']['cov_finite']:4.1f}%/inf={100*cw['by_gamma']['0.2']['inf_frac']:4.1f}%) "
        f"| Term-IID(N={ti['n_cal2']}): naive={100*ti['naive_cov']:4.1f}% g0.2=({100*ti['by_gamma']['0.2']['marginal_cov']:4.1f}%/fin={100*ti['by_gamma']['0.2']['cov_finite']:4.1f}%/inf={100*ti['by_gamma']['0.2']['inf_frac']:4.1f}%) "
        f"| Term-All(N={ta['n_cal2']}): naive={100*ta['naive_cov']:4.1f}% g0.2=({100*ta['by_gamma']['0.2']['marginal_cov']:4.1f}%/fin={100*ta['by_gamma']['0.2']['cov_finite']:4.1f}%/inf={100*ta['by_gamma']['0.2']['inf_frac']:4.1f}%) ({elapsed:.0f}s)",
        flush=True,
    )
    return {"env_name": env_name, "seed": seed, "elapsed_s": round(elapsed, 1), "results": results}


@app.local_entrypoint()
def main():
    jobs = [dict(env_name=e, horizon=15, seed=s) for e in ["Hopper-v5", "Walker2d-v5"] for s in range(3)]
    res = list(run_one.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm2_term_cal.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} termination-aware runs to {out_p}")
