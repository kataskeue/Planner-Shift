"""Modal GPU Suite 2 (Upgraded): Frozen DINOv2 (ViT-S/14) Visual World Model on REAL 3D MuJoCo RGB.

Replaces toy 2D pixel environments with real 3D studio-rendered MuJoCo robotic control
tasks at 224x224 RGB encoded by frozen Meta DINOv2 ViT-S/14:
  1. Reacher-v5 (3D RGB) : 2-DOF robotic arm reaching visual target sphere
  2. Pusher-v5  (3D RGB) : 7-DOF robotic arm pushing a 3D cylinder to a target

Uses hardware EGL rendering (MUJOCO_GL=egl) on NVIDIA A100 and reuses a single
Gymnasium environment instance per task to avoid OpenGL context teardown bugs.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import modal

app = modal.App("icwm2-pscwm-dinowm-3d")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libegl1", "libgles2", "libglfw3", "libosmesa6")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "timm>=1.0.9",
        "numpy<2",
        "pillow>=10.0.0",
        "gymnasium[mujoco]==1.0.0",
        "mujoco>=3.2.0",
    )
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


def _encode_images_dinov2(dino, imgs_uint8, device, batch_size: int = 128):
    """Encode (N, 224, 224, 3) uint8 images -> (N, 384) float32 frozen DINOv2 embeddings."""
    import numpy as np
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outs = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(imgs_uint8), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(imgs_uint8[i : i + batch_size])).to(device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            z = dino(x)
            outs.append(z.float())
    return torch.cat(outs, dim=0)


@app.function(image=image, gpu="A100", timeout=1800)
def run_dinowm_3d_suite() -> Dict:
    os.environ["MUJOCO_GL"] = "egl"
    import io
    import gymnasium as gym
    import numpy as np
    from PIL import Image
    import timm
    import torch
    import torch.nn.functional as F
    from src.conformal import PlannerShiftConformalCalibrator, SplitConformalCalibrator
    from src.world_model import ConformalCEMPlanner, EnsembleWorldModel, extract_trajectory_features

    device = torch.device("cuda")
    print("Loading frozen DINOv2 ViT-S/14...")
    dino = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
    ).to(device).eval()

    all_rows = []
    png_bytes = {}

    for env_name in ["Reacher-v5", "Pusher-v5"]:
        print(f"\n=== Running Frozen DINOv2-WM on 3D MuJoCo {env_name} ===")
        # Create ONE rendering env and ONE non-rendering shadow env (reused across all episodes!)
        env = gym.make(env_name, render_mode="rgb_array", width=224, height=224)
        shadow_env = gym.make(env_name)
        act_low = env.action_space.low
        act_high = env.action_space.high
        act_dim = act_low.shape[0]

        n_train, n_cal, T = 90, 40, 25
        horizon = 10
        rng = np.random.default_rng(123)

        all_imgs, all_acts, all_rews = [], [], []
        for ep in range(n_train + n_cal):
            env.reset(seed=2000 + ep)
            img0 = env.render()
            ep_imgs = [img0]
            ep_acts, ep_rews = [], []
            a_prev = np.zeros(act_dim, dtype=np.float32)
            for t in range(T):
                a = np.clip(0.6 * a_prev + 0.65 * rng.normal(size=act_dim), act_low, act_high).astype(np.float32)
                a_prev = a
                _, rew, _, _, _ = env.step(a)
                ep_imgs.append(env.render())
                ep_acts.append(a)
                ep_rews.append(float(rew))
            all_imgs.append(np.stack(ep_imgs, axis=0))
            all_acts.append(np.stack(ep_acts, axis=0))
            all_rews.append(np.array(ep_rews, dtype=np.float32))

        # Save a crisp mid-episode 3D 224x224 render for Figure 5b-c
        buf = io.BytesIO()
        Image.fromarray(all_imgs[0][10]).save(buf, format="PNG")
        png_bytes[env_name] = buf.getvalue()

        # Encode all 3D RGB frames with frozen DINOv2 ViT-S/14
        flat_imgs = np.concatenate(all_imgs, axis=0)
        t0 = time.perf_counter()
        Z_all = _encode_images_dinov2(dino, flat_imgs, device, batch_size=128)
        print(f"Encoded {len(flat_imgs)} 224x224 3D {env_name} frames with DINOv2 in {time.perf_counter() - t0:.1f}s")

        # 32D PCA subspace on training DINOv2 embeddings
        Z_eps = Z_all.view(n_train + n_cal, T + 1, -1)
        Z_tr_flat = Z_eps[:n_train].reshape(-1, Z_all.shape[-1])
        z_mean = Z_tr_flat.mean(dim=0)
        _, _, Vh = torch.linalg.svd(Z_tr_flat - z_mean, full_matrices=False)
        proj = Vh[:32].T.contiguous()

        def encode_obs(img_np):
            z384 = _encode_images_dinov2(dino, img_np[None], device, batch_size=1)[0]
            return (z384 - z_mean) @ proj

        Z_proj = (Z_eps - z_mean) @ proj
        A_all = torch.tensor(np.stack(all_acts, axis=0), dtype=torch.float32, device=device)
        R_all = torch.tensor(np.stack(all_rews, axis=0), dtype=torch.float32, device=device)

        S_tr = Z_proj[:n_train, :-1].reshape(-1, 32)
        NS_tr = Z_proj[:n_train, 1:].reshape(-1, 32)
        A_tr = A_all[:n_train].reshape(-1, act_dim)
        R_tr = R_all[:n_train].reshape(-1)

        # Build held-out calibration windows
        cal_s0, cal_a, cal_r = [], [], []
        for ep in range(n_train, n_train + n_cal):
            for t in range(0, T - horizon + 1, 2):
                cal_s0.append(Z_proj[ep, t])
                cal_a.append(A_all[ep, t : t + horizon])
                cal_r.append(R_all[ep, t : t + horizon].sum())
        cal_s0 = torch.stack(cal_s0, dim=0)
        cal_a = torch.stack(cal_a, dim=0)
        cal_r = torch.stack(cal_r, dim=0)

        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            model = EnsembleWorldModel(32, act_dim, ensemble_size=5, hidden_dim=256, predict_reward=True).to(device)
            model.set_normalizer(S_tr, A_tr)
            opts = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4) for m in model.members]
            N_tr = S_tr.shape[0]
            member_idx = [torch.randint(0, N_tr, (N_tr,), device=device) for _ in range(5)]

            for ep in range(40):
                for mi, (mem, opt) in enumerate(zip(model.members, opts)):
                    perm = member_idx[mi][torch.randperm(N_tr, device=device)]
                    for i in range(0, N_tr, 256):
                        b = perm[i : i + 256]
                        sn = (S_tr[b] - model.s_mean) / model.s_std
                        an = (A_tr[b] - model.a_mean) / model.a_std
                        nt = (NS_tr[b] - model.s_mean) / model.s_std
                        np_pred, r_pred = mem(sn, an)
                        loss = F.mse_loss(np_pred, nt) + 0.5 * F.mse_loss(r_pred, R_tr[b])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
            model.eval()

            with torch.no_grad():
                cal_out = model.rollout(cal_s0, cal_a)
                r_hat = cal_out["rewards"].sum(dim=1)
                sig_r = cal_out["rew_std"].sum(dim=1).clamp(min=1e-4)
                cal_scores = (r_hat - cal_r) / sig_r
                cal_feats = extract_trajectory_features(cal_s0, cal_a, cal_out, model.s_mean, model.s_std)

            naive_cp = SplitConformalCalibrator(alpha=0.10).fit(cal_scores)
            ps_cp = PlannerShiftConformalCalibrator(alpha=0.10, gamma=0.35, ridge=5e-2, inf_cap_mult=2.0).fit(cal_feats, cal_scores)

            for mode in ["standard", "ensemble", "naive_cp", "ps_cwm"]:
                planner = ConformalCEMPlanner(
                    model=model,
                    horizon=horizon,
                    act_low=act_low,
                    act_high=act_high,
                    mode=mode,
                    n_samples=256,
                    n_iters=5,
                    elite_frac=0.1,
                    ensemble_beta=1.0,
                    naive_cp=naive_cp,
                    ps_cp=ps_cp,
                    objective="reward",
                )
                ep_returns, coverages, exploit_gaps = [], [], []
                for ep_idx in range(8):
                    env.reset(seed=8000 + seed * 100 + ep_idx)
                    shadow_env.reset(seed=8000 + seed * 100 + ep_idx)
                    ep_ret = 0.0
                    for step_idx in range(0, 30, 2):
                        z0 = encode_obs(env.render())
                        best_acts, info = planner.plan(z0)
                        if step_idx % 10 == 0:
                            shadow_env.unwrapped.set_state(
                                env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()
                            )
                            true_h = 0.0
                            acts_np = best_acts.cpu().numpy()
                            for h in range(horizon):
                                _, rh, th, tr_h, _ = shadow_env.step(acts_np[h])
                                true_h += float(rh)
                                if th or tr_h:
                                    break
                            r_hat_p = info["pred_val"]
                            exploit_gaps.append(r_hat_p - true_h)
                            coverages.append(1.0 if true_h >= (r_hat_p - info["sigma"] * info["q"]) else 0.0)

                        acts_np = best_acts.cpu().numpy()
                        for c in range(2):
                            _, r_step, term, trunc, _ = env.step(acts_np[c])
                            ep_ret += float(r_step)
                            if term or trunc:
                                break
                    ep_returns.append(ep_ret)

                row = {
                    "tag": "dinowm_3d",
                    "env": env_name,
                    "seed": seed,
                    "mode": mode,
                    "return_mean": float(np.mean(ep_returns)),
                    "return_std": float(np.std(ep_returns)),
                    "coverage": float(np.mean(coverages)),
                    "exploit_gap": float(np.mean(exploit_gaps)),
                }
                all_rows.append(row)
                print(
                    f"  [3D {env_name} s{seed}] {mode:10s} | Ret={row['return_mean']:6.2f} | "
                    f"Cov={row['coverage']:.3f} | Gap={row['exploit_gap']:5.2f}"
                )

        env.close()
        shadow_env.close()

    return {"rows": all_rows, "png_bytes": png_bytes}


@app.local_entrypoint()
def main():
    res = run_dinowm_3d_suite.remote()
    out_path = Path(__file__).resolve().parent.parent / ("results/dinowm_suite.json")
    with open(out_path, "w") as f:
        json.dump(res["rows"], f, indent=2)
    print(f"Saved {len(res['rows'])} 3D DINOv2-WM rows to {out_path}")

    sample_dir = Path(__file__).resolve().parent.parent / ("figures/visual_samples")
    sample_dir.mkdir(parents=True, exist_ok=True)
    for k, b in res["png_bytes"].items():
        p = sample_dir / f"{k}.png"
        p.write_bytes(b)
        print(f"Saved 224x224 3D MuJoCo render -> {p}")
