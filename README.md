# Planner-Shift Conformal World Models (PS-CWM)

Code repository accompanying our ICWM 2027 submission *Planner-Shift Conformal World Models*.

## Repository Structure

- `src/conformal.py` — Planner-Shift Conformal Prediction (`PS-CWM`), likelihood-ratio tempering, weighted conformal quantiles, and pessimistic CEM planning objective.
- `src/world_model.py` — Latent dynamics and reward world models (state-space MuJoCo and frozen DINOv2 ViT-S/14 visual world models).
- `scripts/test_conformal.py` — Unit and statistical coverage verification tests.
- `scripts/modal_mujoco_suite.py` — Main MuJoCo continuous-control suite (`HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`, `Ant-v5`), optimization-pressure stress test, INT4 quantization, and $\alpha$-calibration sweeps.
- `scripts/modal_dinowm_suite.py` — Visual 3D MuJoCo (`Reacher-v5` and `Pusher-v5` RGB) with frozen DINOv2 ViT-S/14 encoder.
- `scripts/modal_icwm2_polish.py` — Two-split calibration, density-ratio estimator comparison (Gaussian, GMM, logistic/MLP classifier), hard rejection vs.\ finite cap, and adaptive CEM iteration ablation.
- `scripts/modal_icwm2_gamma_sweep.py` — Three-way episode-disjoint non-overlapping calibration across tempering $\gamma \in [0.05, 1.0]$.
- `scripts/modal_icwm2_term_cal.py` — End-to-end termination-aware calibration protocols on `Hopper-v5` and `Walker2d-v5`.
- `scripts/modal_icwm2_rebuttal.py` — Flat Ensemble Penalty ($\beta \in \{1, 2S_{\max}, 5S_{\max}\}$) sweep, selected-plan cap rates, capped-vs-finite error breakdown, and zero/random-action baselines.
- `scripts/make_figures.py` & `scripts/make_polish_assets.py` — Reproduce all figures (`figures/*.pdf`) and LaTeX tables (`results/tables/*.tex`) from `results/*.json`.
- `THEORY.md` — Theoretical derivations and proofs.

## Reproducing Tests & Figures

```bash
python scripts/test_conformal.py
python scripts/make_figures.py
```
