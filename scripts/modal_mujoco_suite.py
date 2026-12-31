"""Modal GPU Suite 1: MuJoCo World-Model Hacking, Optimization Pressure, Low-Bit INT4, and Alpha-Calibration.

Runs on NVIDIA L4 GPUs via MODAL_PROFILE=1.
Tests 5 planning methods on the EXACT SAME trained EnsembleWorldModel:
  - standard : Standard CEM (vulnerable to world-model hacking)
  - ensemble : MOPO/MOReL heuristic ensemble-std penalty (beta=1.0)
  - dither   : Dithered CEM (cf. arXiv:2611.11780)
  - naive_cp : Standard (unweighted) Split Conformal CEM
  - ps_cwm   : Planner-Shift Conformal World Model (ours)

Measures:
  1. True closed-loop MuJoCo episodic return
  2. True-vs-imagined exploitation gap: E[R_hat - R_true] on executed H-step plans
  3. Empirical conformal coverage under active planning: P(R_true >= R_hat - sigma * q)
  4. Planning latency (ms/step)
"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

app = modal.App("icwm2-pscwm-mujoco")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libosmesa6", "libglfw3")
    .pip_install(
        "torch==2.5.1",
        "numpy<2",
        "gymnasium[mujoco]==1.0.0",
        "mujoco>=3.2.0",
    )
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


def _collect_mixed_episodes(env_name: str, n_episodes: int, max_steps: int, seed: int) -> List[Dict]:
    """Collect realistic mixed-behavior offline episodes (random + smooth correlated + high-amplitude)."""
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
        # Mix of behavior policies: 40% smooth AR(1), 35% sinusoidal/gaited, 25% uniform random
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

    # Bootstrap resampling per ensemble member for genuine epistemic diversity
    member_indices = [torch.randint(0, N, (N,), device=device) for _ in range(model.ensemble_size)]

    for ep in range(epochs):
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


def _build_calibration_set(model, cal_episodes: List[Dict], horizon: int, device, max_windows: int = 1200):
    """Extract H-step calibration windows and compute nonconformity scores + trajectory features."""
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
        rng = np.random.default_rng(42)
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
        # One-sided exploitation nonconformity score: positive when model OVERESTIMATES return!
        scores = (r_hat - r_true) / sigma
        feats = extract_trajectory_features(s0, acts, out, model.s_mean, model.s_std)

    return feats, scores


def _eval_planner_closed_loop(
    env_name: str,
    model,
    mode: str,
    horizon: int,
    naive_cp,
    ps_cp,
    device,
    n_episodes: int = 8,
    ep_steps: int = 100,
    action_chunk: int = 2,
    n_samples: int = 256,
    n_iters: int = 5,
    ensemble_beta: float = 1.0,
    seed: int = 0,
) -> Dict[str, float]:
    """Run closed-loop MPC (with action chunking) and measure open-loop H-step coverage & exploitation gap."""
    import gymnasium as gym
    import numpy as np
    import torch
    from src.world_model import ConformalCEMPlanner

    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    planner = ConformalCEMPlanner(
        model=model,
        horizon=horizon,
        act_low=env.action_space.low,
        act_high=env.action_space.high,
        mode=mode,
        n_samples=n_samples,
        n_iters=n_iters,
        elite_frac=0.1,
        ensemble_beta=ensemble_beta,
        dither_std=0.05,
        naive_cp=naive_cp,
        ps_cp=ps_cp,
        objective="reward",
    )

    ep_returns = []
    exploit_gaps = []
    covered_flags = []
    latencies_ms = []
    ood_fracs = []
    q_vals = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=9000 + seed * 100 + ep)
        eval_env.reset(seed=9000 + seed * 100 + ep)
        ep_ret = 0.0
        t = 0
        plan_step = 0

        while t < ep_steps:
            s0 = torch.tensor(obs, dtype=torch.float32, device=device)
            t0 = time.perf_counter()
            best_acts, info = planner.plan(s0)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if plan_step % 6 == 0:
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
                r_hat = info["pred_val"]
                sigma = info["sigma"]
                q = info["q"]
                exploit_gaps.append(r_hat - true_h_ret)
                covered_flags.append(1.0 if true_h_ret >= (r_hat - sigma * q) else 0.0)
                q_vals.append(q)
                if "ood_frac" in info:
                    ood_fracs.append(info["ood_frac"])

            acts_np = best_acts.cpu().numpy()
            done = False
            for c in range(action_chunk):
                if t >= ep_steps:
                    break
                obs, rew, term, trunc, _ = env.step(acts_np[c])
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
        "return_std": float(np.std(ep_returns)),
        "exploit_gap_mean": float(np.mean(exploit_gaps)),
        "exploit_gap_p90": float(np.percentile(exploit_gaps, 90)),
        "coverage": float(np.mean(covered_flags)),
        "q_mean": float(np.mean(q_vals)),
        "ood_frac": float(np.mean(ood_fracs)) if ood_fracs else 0.0,
        "latency_ms": float(np.mean(latencies_ms)),
    }


@app.function(image=image, gpu="L4", timeout=1800, max_containers=8)
def run_env_seed(env_name: str, seed: int, run_stress: bool = False, run_quant: bool = False, run_alpha: bool = False) -> List[Dict]:
    import gymnasium as gym
    import torch
    from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator

    device = torch.device("cuda")
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    env.close()

    horizon = 15 if env_name != "Ant-v5" else 12
    # Low-to-moderate offline data (80 train eps, 40 cal eps) where world-model hacking is real
    train_eps = _collect_mixed_episodes(env_name, n_episodes=80, max_steps=150, seed=seed * 10 + 1)
    cal_eps = _collect_mixed_episodes(env_name, n_episodes=40, max_steps=150, seed=seed * 10 + 2)

    model = _train_ensemble_world_model(train_eps, act_dim, state_dim, device, seed=seed, epochs=35)
    cal_feats, cal_scores = _build_calibration_set(model, cal_eps, horizon, device, max_windows=1200)

    naive_cp = SplitConformalCalibrator(alpha=0.10).fit(cal_scores)
    ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, ridge=5e-2, inf_cap_mult=2.0).fit(cal_feats, cal_scores)

    results = []

    # 1. Main benchmark across all 5 methods (n_samples=256, n_iters=5)
    for mode in ["standard", "ensemble", "dither", "naive_cp", "ps_cwm"]:
        m = _eval_planner_closed_loop(
            env_name, model, mode, horizon, naive_cp, ps_cp, device,
            n_episodes=6, ep_steps=100, action_chunk=2, n_samples=256, n_iters=5, seed=seed,
        )
        results.append({"tag": "main", "env": env_name, "seed": seed, "mode": mode, "alpha": 0.10, **m})

    # 2. Optimization Pressure / World-Model Hacking Stress Test
    if run_stress:
        for n_iters, n_samples in [(1, 64), (3, 128), (6, 256), (12, 512), (18, 1024)]:
            for mode in ["standard", "ensemble", "naive_cp", "ps_cwm"]:
                m = _eval_planner_closed_loop(
                    env_name, model, mode, horizon, naive_cp, ps_cp, device,
                    n_episodes=5, ep_steps=80, action_chunk=2, n_samples=n_samples, n_iters=n_iters, seed=seed,
                )
                results.append({
                    "tag": "stress_opt",
                    "env": env_name,
                    "seed": seed,
                    "mode": mode,
                    "n_iters": n_iters,
                    "n_samples": n_samples,
                    "alpha": 0.10,
                    **m,
                })

    # 3. Low-Bit INT4 Quantization Hacking Stress Test (cf. arXiv:2611.11780)
    if run_quant:
        q_model = copy.deepcopy(model)
        q_model.apply_weight_quantization(bits=4)
        q_feats, q_scores = _build_calibration_set(q_model, cal_eps, horizon, device, max_windows=1200)
        q_naive = SplitConformalCalibrator(alpha=0.10).fit(q_scores)
        q_ps = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, ridge=5e-2, inf_cap_mult=2.0).fit(q_feats, q_scores)
        for mode in ["standard", "dither", "ensemble", "naive_cp", "ps_cwm"]:
            m = _eval_planner_closed_loop(
                env_name, q_model, mode, horizon, q_naive, q_ps, device,
                n_episodes=6, ep_steps=100, action_chunk=2, n_samples=256, n_iters=5, seed=seed,
            )
            results.append({"tag": "quant_int4", "env": env_name, "seed": seed, "mode": mode, "bits": 4, "alpha": 0.10, **m})

    # 4. Target Miscoverage Alpha Calibration Sweep
    if run_alpha:
        for alpha in [0.05, 0.10, 0.20, 0.30]:
            nc = SplitConformalCalibrator(alpha=alpha).fit(cal_scores)
            pc = PlannerShiftConformalCalibrator(alpha=alpha, gamma=0.35, ridge=5e-2, inf_cap_mult=2.0).fit(cal_feats, cal_scores)
            for mode in ["naive_cp", "ps_cwm"]:
                m = _eval_planner_closed_loop(
                    env_name, model, mode, horizon, nc, pc, device,
                    n_episodes=5, ep_steps=80, action_chunk=2, n_samples=256, n_iters=5, seed=seed,
                )
                results.append({"tag": "alpha_sweep", "env": env_name, "seed": seed, "mode": mode, "alpha": alpha, **m})

    return results


@app.local_entrypoint()
def main():
    jobs = []
    # 4 MuJoCo environments x 3 seeds (parallelized across L4 containers!)
    for env_name in ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]:
        for seed in [0, 1, 2]:
            run_stress = env_name in ("HalfCheetah-v5", "Hopper-v5")
            run_quant = env_name in ("HalfCheetah-v5", "Hopper-v5", "Walker2d-v5")
            run_alpha = env_name in ("HalfCheetah-v5", "Hopper-v5")
            jobs.append((env_name, seed, run_stress, run_quant, run_alpha))

    print(f"Launching {len(jobs)} parallel MuJoCo L4 jobs...")
    all_rows = []
    for res in run_env_seed.starmap(jobs):
        all_rows.extend(res)

    out_path = Path(__file__).resolve().parent.parent / ("results/mujoco_suite.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Saved {len(all_rows)} experiment records to {out_path}")

    # Quick summary printout
    import collections
    by_main = collections.defaultdict(list)
    for r in all_rows:
        if r["tag"] == "main":
            by_main[(r["env"], r["mode"])].append(r)
    print("\n=== MAIN MUJOCO SUMMARY (3 seeds) ===")
    for env_name in ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5", "Ant-v5"]:
        print(f"\n{env_name}:")
        for mode in ["standard", "ensemble", "dither", "naive_cp", "ps_cwm"]:
            rows = by_main[(env_name, mode)]
            ret = sum(x["return_mean"] for x in rows) / len(rows)
            gap = sum(x["exploit_gap_mean"] for x in rows) / len(rows)
            cov = sum(x["coverage"] for x in rows) / len(rows)
            print(f"  {mode:10s} | Return={ret:7.1f} | ExploitGap={gap:7.2f} | Cov={cov:5.3f}")
