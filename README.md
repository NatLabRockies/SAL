# Safe Active Learning (SAL) for time-dependent semiconductor gas sensor device degradation

Simulation code for a safe active learning campaign that maps how the rectification
factor **R** of a device degrades over time **t** (min), temperature **T** (°C) and
H₂ concentration **G** (ppm), while trying not to drive the device into unsafe
(low-R) conditions.

A Gaussian process (GP) models R(t, T, G). Each iteration fits the GP, chooses the
next (T, G) condition, runs one (simulated) experiment and updates the data set.

## Repository contents

| File | Description |
| --- | --- |
| `sal.py` | `SAL` class: simulator, GP training, safe set, acquisition and the two-phase campaign (`run_sal`). |
| `custom_kernel.py` | `CustomGP`: BoTorch `SingleTaskGP` with an additive RBF + Linear kernel. |
| `logger_manager.py` | Logging set-up (file + console). |
| `run_sal_sim.py` | Example script that runs a full simulated campaign. |

## Installation

Requires Python ≥ 3.10. The code was developed with:

| Package | Version |
| --- | --- |
| torch | 2.2.1 |
| gpytorch | 1.12 |
| botorch | 0.11.3 |
| numpy | 1.26.4 |

```bash
pip install torch==2.2.1 gpytorch==1.12 botorch==0.11.3 numpy==1.26.4
```

## Quick start

```bash
python run_sal_sim.py
```

This seeds the campaign with 4 measurements and runs up to 100 Phase 1 and
100 Phase 2 iterations on the domain T ∈ [300, 600] °C, G ∈ [0, 1000] ppm.

The simulator draws random experiment durations and measurement noise from
NumPy, and GP fitting may use PyTorch's random number generator. For repeatable
runs, set both seeds before calling `run_sal`:

```python
import numpy as np, torch
np.random.seed(0)
torch.manual_seed(0)
```

## Method overview

**Simulated device.** `SAL._rectification_model` gives the true normalized
rectification R ∈ [1, 100], which decays exponentially with T, G and t.
`rectification_factor` adds 10 % Gaussian noise (with a 0.5 floor). Each
experiment takes `MIN_STEP` = 5 min plus N(0, 1 min) jitter.

**Phase 1 (fixed threshold).**
1. Predict R over a look-ahead time window `t_now + [MIN_STEP, t_h_eff]`.
   `t_h_eff` adapts to the 90th percentile of recent experiment durations.
2. A cell (T, G) is *robust-safe* if its lower confidence bound
   (log-normal LCB with multiplier `beta`) stays ≥ `safety_threshold` for at least
   `safe_frac` of the window.
3. Candidates are also restricted to a *trust region*: boxes of half-width
   (`tr_dT`, `tr_dG`) around every measured-safe point. The boxes are tighter
   (`initial_tr_dT`, `initial_tr_dG`) for the first `tr_warmup_iters` post-seed
   points.
4. If no cell is robust-safe, `beta` is relaxed geometrically (`beta_decay`)
   down to `beta_min`.
5. If the set is still empty, the campaign re-measures the last measured-safe
   point 3 times (rescue):
   - ≥ 80 % safe: continue Phase 1.
   - 20–80 % safe: go to Phase 2, starting at 0.9 × the threshold.
   - < 20 % safe: stop the campaign.

**Phase 2 (decaying threshold).** The threshold decays as
τₖ = τ_final + (τ_start − τ_final) · 0.5^(k / `tau_half_life`).
- If robust-safe cells exist, select among them (same rule as Phase 1).
- If none exist, fall back to uncertainty sampling inside the trust region.
- Once τₖ ≤ 1 + `tau_pure_uncertainty_tol`, sample the whole domain by
  uncertainty only.

**Acquisition.** Each candidate cell scores

```
acq = w_unc·U + w_explore·D + w_revisit·R − w_wall·P_wall
```

- **U**: normalized posterior std. For each cell, the mean of its top 20 %
  values over the time window.
- **D**: diversity, i.e. repulsion from measured (T, G) points.
- **R**: revisit bonus, which grows with the time since a cell was last measured.
- **P_wall**: penalty near the T walls and the high-G wall.

**Invalid measurements.** A measurement that is non-finite or below 1 is
rejected. Its (T, G) cell is permanently banned from selection. The campaign
stops if:
- every candidate cell is banned, or
- `max_sequential_failures` consecutive measurements are invalid.

## Main `run_sal` parameters

| Parameter | Meaning |
| --- | --- |
| `T_bounds`, `G_bounds` | Search domain. |
| `T_step`, `G_step` | Candidate grid resolution. |
| `seed_Ts`, `seed_Gs` | Initial conditions (used when `train_X`/`train_Y` are `None`). |
| `safety_threshold` | Minimum acceptable R in Phase 1. |
| `beta`, `safe_frac` | LCB multiplier and the required safe fraction of the time window. |
| `t_horizon`, `t_step` | Initial look-ahead window and its time resolution (min). |
| `enable_tr`, `tr_dT`, `tr_dG` | Trust-region gating and half-widths. |
| `iterations`, `iterations_2` | Number of Phase 1 / Phase 2 iterations. |
| `tau_final`, `tau_half_life` | Phase 2 threshold decay. |
| `sal_models_folder` | Output folder for GP checkpoints. |
| `sal_surfaces_folder` | Output folder for per-iteration surfaces (`None` to disable). |

The docstring of `SAL.run_sal` lists all parameters.

## Outputs

- **`<log_folder>/simulation.log`**: full campaign log (also printed to the console).
- **`<sal_models_folder>/`**, one pair of files per iteration:
  - `sal_gp_model_state_iter_<k>.pth`: GP state dict and transforms.
  - `sal_gp_dataset_iter_<k>.pth`: training data `train_X` (t, T, G) and `train_Y` (R).
  - Rescue measurements are saved as `iter_<kkk>_rescue_<jj>`.
- **`<sal_surfaces_folder>/sal_surfaces_<phase>_iter_<kkk>.pth`**: data on the
  (T, G) grid for visualization:
  - GP mean and std at the current time;
  - robust LCB;
  - acquisition;
  - trust-region mask;
  - metadata.

### Reloading a saved GP

```python
import torch
from custom_kernel import CustomGP

data = torch.load("sal_models_simulation/sal_gp_dataset_iter_10.pth")
pkg = torch.load("sal_models_simulation/sal_gp_model_state_iter_10.pth", weights_only=False)

gp = CustomGP(data["train_X"], data["train_Y"],
              input_transform=pkg["input_transform"],
              outcome_transform=pkg["outcome_transform"])
gp.load_state_dict(pkg["model_state_dict"])
gp.eval()

X = torch.tensor([[60.0, 450.0, 300.0]])  # (t [min], T [°C], G [ppm])
posterior = gp.posterior(X)
print(posterior.mean, posterior.variance.sqrt())
```

## Using your own model or experiment

Every experiment goes through `SAL._run_experiment(T, G, t_prev)`, which returns
`(completion_time, R, R_std)`. You can swap in your own behavior at three levels:
- **Different ground truth:** override `_rectification_model`.
- **Different noise model:** override `rectification_factor`.
- **Real hardware:** override `_run_experiment`.

## How to cite

If you use this code, please cite:

> *Citation will be added upon publication.*

```bibtex
@article{sal_placeholder,
  title   = {TBD},
  author  = {TBD},
  journal = {TBD},
  year    = {TBD},
  doi     = {TBD}
}
```
