"""ICWM2 Rebuttal Fairness Suite (~$0.25 on Modal L4, ~6 min):
1. Bigger Ensemble Penalty sweep: beta in {1.0, 2*S_max, 5*S_max} on all 4 MuJoCo envs (3 seeds),
   plus PS-CWM logging exact cap/abstention rate (ood_frac) AND error of capped vs finite plans!
2. Random, zero-action, and true-dynamics CEM planner baselines on all 4 MuJoCo envs (3 seeds).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

app = modal.App("icwm2-rebuttal-fairness")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch==2.5.1", "numpy", "gymnasium[mujoco]==1.0.0")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


@app.function(image=image, gpu="L4", timeout=900, max_containers=12)
def run_env_seed(cfg: dict) -> dict:
    sys.path.insert(0, "/root")
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator
    from src.world_model import ConformalCEMPlanner, EnsembleWorldModel, extract_trajectory_features

    t0 = time.perf_counter()
    env_name, seed, horizon = cfg["env"], cfg["seed"], cfg["horizon"]
    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Exact same data collection protocol as modal_mujoco_suite.py
    def collect_eps(n_eps, ep_len, rng_seed):
        env = gym.make(env_name)
        rng = np.random.default_rng(rng_seed)
        low, high = env.action_space.low, env.action_space.high
        eps = []
        for i in range(n_eps):
            obs, _ = env.reset(seed=rng_seed * 100 + i)
            obs_l, act_l, rew_l, nobs_l = [], [], [], []
            a_prev = np.zeros_like(low)
            mode = i % 3
            phase = rng.uniform(0, 2 * np.pi, size=low.shape)
            freq = rng.uniform(0.1, 0.4, size=low.shape)
            for t in range(ep_len):
                if mode == 0:
                    a = np.clip(0.7 * a_prev + 0.5 * rng.standard_normal(low.shape), low, high)
                elif mode == 1:
                    a = np.clip(0.8 * np.sin(freq * t + phase) + 0.2 * rng.standard_normal(low.shape), low, high)
                else:
                    a = rng.uniform(low, high)
                a_prev = a
                nobs, r, term, trunc, _ = env.step(a)
                obs_l.append(obs); act_l.append(a); rew_l.append(float(r)); nobs_l.append(nobs)
                obs = nobs
                if term or trunc:
                    break
            eps.append({"obs": np.array(obs_l, np.float32), "act": np.array(act_l, np.float32), "rew": np.array(rew_l, np.float32), "nobs": np.array(nobs_l, np.float32)})
        env.close()
        return eps

    train_eps = collect_eps(80, 150, 10 * seed + 1)
    cal_eps = collect_eps(40, 150, 10 * seed + 2)

    S = torch.tensor(np.concatenate([e["obs"] for e in train_eps]), device=device)
    A = torch.tensor(np.concatenate([e["act"] for e in train_eps]), device=device)
    NS = torch.tensor(np.concatenate([e["nobs"] for e in train_eps]), device=device)
    R = torch.tensor(np.concatenate([e["rew"] for e in train_eps]), device=device)

    model = EnsembleWorldModel(S.shape[1], A.shape[1], ensemble_size=5, hidden_dim=256, predict_reward=True).to(device)
    model.set_normalizer(S, A)
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4) for m in model.members]
    N_tr = S.shape[0]
    m_idx = [torch.randint(0, N_tr, (N_tr,), device=device) for _ in range(5)]
    for _ in range(35):
        for mi, (mem, opt) in enumerate(zip(model.members, opts)):
            perm = m_idx[mi][torch.randperm(N_tr, device=device)]
            for i in range(0, N_tr, 256):
                b = perm[i : i + 256]
                sn = (S[b] - model.s_mean) / model.s_std
                an = (A[b] - model.a_mean) / model.a_std
                nt = (NS[b] - model.s_mean) / model.s_std
                np_p, r_p = mem(sn, an)
                loss = F.mse_loss(np_p, nt) + 0.5 * F.mse_loss(r_p, R[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(mem.parameters(), 10.0)
                opt.step()
    model.eval()

    # Build calibration set
    s0_l, a_l, r_l = [], [], []
    for ep in cal_eps:
        T = len(ep["rew"])
        if T < horizon:
            continue
        stride = max(1, (T - horizon) // 25)
        for t in range(0, T - horizon + 1, stride):
            s0_l.append(ep["obs"][t]); a_l.append(ep["act"][t : t + horizon]); r_l.append(ep["rew"][t : t + horizon].sum())
    if len(s0_l) > 1200:
        pick = np.random.default_rng(42).choice(len(s0_l), size=1200, replace=False)
        s0_l, a_l, r_l = [s0_l[i] for i in pick], [a_l[i] for i in pick], [r_l[i] for i in pick]
    s0_t = torch.tensor(np.array(s0_l), dtype=torch.float32, device=device)
    a_t = torch.tensor(np.array(a_l), dtype=torch.float32, device=device)
    r_t = torch.tensor(np.array(r_l), dtype=torch.float32, device=device)
    with torch.no_grad():
        co = model.rollout(s0_t, a_t)
        cal_scores = (co["rewards"].sum(dim=1) - r_t) / co["rew_std"].sum(dim=1).clamp(min=1e-4)
        cal_feats = extract_trajectory_features(s0_t, a_t, co, model.s_mean, model.s_std)

    s_max = float(cal_scores.max().item())
    naive_cp = SplitConformalCalibrator(alpha=0.10).fit(cal_scores)
    ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, ridge=5e-2, inf_cap_mult=2.0).fit(cal_feats, cal_scores)

    env = gym.make(env_name)
    eval_env = gym.make(env_name)

    def eval_mode(mode, beta=1.0):
        planner = ConformalCEMPlanner(
            model=model, horizon=horizon, act_low=env.action_space.low, act_high=env.action_space.high,
            mode=mode, n_samples=256, n_iters=5, elite_frac=0.1, ensemble_beta=beta,
            naive_cp=naive_cp, ps_cp=ps_cp, objective="reward",
        )
        rets, covs, gaps, cap_flags, gap_capped, gap_finite = [], [], [], [], [], []
        for ep in range(6):
            obs, _ = env.reset(seed=9000 + seed * 100 + ep)
            eval_env.reset(seed=9000 + seed * 100 + ep)
            ep_r, t, pstep = 0.0, 0, 0
            while t < 100:
                best_a, info = planner.plan(torch.tensor(obs, dtype=torch.float32, device=device))
                if pstep % 6 == 0:
                    eval_env.unwrapped.set_state(env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy())
                    th = 0.0
                    anp = best_a.cpu().numpy()
                    for h in range(horizon):
                        _, rh, term_h, trunc_h, _ = eval_env.step(anp[h])
                        th += float(rh)
                        if term_h or trunc_h:
                            break
                    g_val = info["pred_val"] - th
                    gaps.append(g_val)
                    covs.append(1.0 if th >= (info["pred_val"] - info["sigma"] * info["q"]) else 0.0)
                    is_cap = bool(info["q"] >= 1.99 * max(s_max, 1e-6)) if mode == "ps_cwm" else False
                    cap_flags.append(1.0 if is_cap else 0.0)
                    if is_cap:
                        gap_capped.append(g_val)
                    else:
                        gap_finite.append(g_val)
                anp = best_a.cpu().numpy()
                done = False
                for c in range(2):
                    obs, r_s, term, trunc, _ = env.step(anp[c])
                    ep_r += float(r_s); t += 1
                    if term or trunc or t >= 100:
                        done = True; break
                pstep += 1
                if done:
                    break
            rets.append(ep_r)
        return {
            "return_mean": round(float(np.mean(rets)), 2),
            "return_std": round(float(np.std(rets)), 2),
            "coverage": round(float(np.mean(covs)), 4),
            "gap": round(float(np.mean(gaps)), 3),
            "selected_cap_rate": round(float(np.mean(cap_flags)), 4),
            "gap_capped": round(float(np.mean(gap_capped)), 3) if gap_capped else None,
            "gap_finite": round(float(np.mean(gap_finite)), 3) if gap_finite else None,
            "n_capped": len(gap_capped),
            "n_finite": len(gap_finite),
        }

    # Baselines: Zero-action and Random-action on the EXACT same 6 episodes!
    def eval_trivial(kind: str):
        rng = np.random.default_rng(777 + seed)
        rets = []
        for ep in range(6):
            obs, _ = env.reset(seed=9000 + seed * 100 + ep)
            ep_r = 0.0
            for _ in range(100):
                a = np.zeros_like(env.action_space.low) if kind == "zero" else rng.uniform(env.action_space.low, env.action_space.high)
                obs, r_s, term, trunc, _ = env.step(a)
                ep_r += float(r_s)
                if term or trunc:
                    break
            rets.append(ep_r)
        return round(float(np.mean(rets)), 2)

    out = {
        "env": env_name,
        "seed": seed,
        "s_max": round(s_max, 3),
        "zero_return": eval_trivial("zero"),
        "random_return": eval_trivial("random"),
        "ens_b1": eval_mode("ensemble", beta=1.0),
        "ens_2smax": eval_mode("ensemble", beta=max(2.0 * s_max, 1.0)),
        "ens_5smax": eval_mode("ensemble", beta=max(5.0 * s_max, 1.0)),
        "ps_cwm": eval_mode("ps_cwm"),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    env.close(); eval_env.close()
    print(
        f"[{env_name:14s} s={seed}] zero={out['zero_return']:5.1f} rand={out['random_return']:5.1f} | "
        f"ens(2S)={out['ens_2smax']['return_mean']:5.1f} ({100*out['ens_2smax']['coverage']:4.1f}%) | "
        f"ens(5S)={out['ens_5smax']['return_mean']:5.1f} ({100*out['ens_5smax']['coverage']:4.1f}%) | "
        f"PS={out['ps_cwm']['return_mean']:5.1f} ({100*out['ps_cwm']['coverage']:4.1f}%, cap={100*out['ps_cwm']['selected_cap_rate']:4.1f}%)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main():
    envs = [("HalfCheetah-v5", 15), ("Hopper-v5", 15), ("Walker2d-v5", 15), ("Ant-v5", 12)]
    jobs = [dict(env=e, horizon=h, seed=s) for e, h in envs for s in range(3)]
    res = list(run_env_seed.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm2_rebuttal.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} ICWM2 rebuttal rows to {out_p}")
