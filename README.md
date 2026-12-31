# Planner-Shift Conformal World Models

Code repository accompanying our ICWM 2027 submission *Planner-Shift Conformal World Models*.

## Repository Structure

- `src/conformal.py` — Planner-Shift Conformal Prediction (`PS-CWM`), likelihood-ratio tempering, weighted conformal quantiles, and pessimistic CEM planning objective.
- `src/world_model.py` — Latent dynamics and reward world models (state-space MuJoCo and frozen DINOv2 ViT-S/14 visual world models).
- `scripts/test_conformal.py` — Unit and statistical coverage verification tests.
- `scripts/modal_mujoco_suite.py` — State-space MuJoCo (`Reacher-v5`, `Pusher-v5`, `HalfCheetah-v5`) calibration and closed-loop planning benchmark suite.
- `scripts/modal_dinowm_suite.py` — Visual 3D MuJoCo (`Reacher-v5` / `Pusher-v5` RGB) with frozen DINOv2 ViT-S/14 encoder.
- `scripts/make_figures.py` — Reproduces all figures (`figures/*.pdf`) and LaTeX tables directly from `results/*.json`.
- `THEORY.md` — Theoretical derivations and proofs.

## Reproducing Tests & Figures

```bash
python scripts/test_conformal.py
python scripts/make_figures.py
```
