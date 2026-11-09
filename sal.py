"""
Safe Active Learning (SAL) for time-dependent device degradation (simulation mode).

A Gaussian process models the rectification factor R(t, T, G) as a function of
time t (min), temperature T (degC) and H2 concentration G (ppm).

Phase 1 only samples (T, G) cells whose lower confidence bound stays above
``safety_threshold`` over a future time window (robust-safe set), restricted to a
trust region around measured-safe points. Phase 2 decays the threshold
exponentially towards ``tau_final`` and ends with pure-uncertainty sampling over
the whole domain.
"""

import math
import os
import time
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models.transforms import Normalize
from botorch.models.transforms.outcome import ChainedOutcomeTransform, Log, Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.distributions import Normal

from custom_kernel import CustomGP
from logger_manager import LoggerManager


class SAL:
    """Safe active learning campaign on a simulated rectification model."""

    def __init__(self, log_folder: str = "sal_logs"):
        torch.set_default_dtype(torch.float64)
        self.logger = LoggerManager.setup_logging("simulation.log", log_folder)

        self._t0_mono: Optional[float] = None

        # Simulated experiment duration (min): MIN_STEP plus Gaussian jitter.
        self.MIN_STEP = 5.0
        self.enable_time_jitter = True
        self.time_jitter_std = 1.0
        self.time_min_increment = 0.5 * self.MIN_STEP

        # Currently applied temperature (degC) and H2 concentration (ppm).
        self._current_T = 300.0
        self._current_G = 0.0

        # (T, G) cells permanently excluded after an invalid measurement.
        self._banned_tg: set[tuple[float, float]] = set()
        self.invalid_count = 0

        # Rolling window of experiment durations used for the adaptive time horizon.
        self._dur_samples: List[float] = []
        self._max_dur_samples = 50
        self._t_horizon_min = 0.1
        self._t_horizon_max = 60.0
        self._t_horizon_factor = 1.0

        self.max_revisits_per_cell = 6

    # ------------------------------------------------------------------
    # Simulated clock and device
    # ------------------------------------------------------------------
    def set_campaign_start(self) -> None:
        """Start the monotonic clock used when no simulated time is given."""
        self._t0_mono = time.monotonic()

    def elapsed_minutes_since(self) -> float:
        """Minutes elapsed since ``set_campaign_start()``."""
        if self._t0_mono is None:
            raise RuntimeError("set_campaign_start() must be called before measuring elapsed time.")
        return (time.monotonic() - self._t0_mono) / 60.0

    def _next_sim_time(self, prev_t: float) -> float:
        """Completion time (min) of the next experiment: prev_t + MIN_STEP + jitter, strictly increasing."""
        base = float(prev_t) + float(self.MIN_STEP)
        if not self.enable_time_jitter or self.time_jitter_std <= 0.0:
            return base

        noise = np.random.normal(loc=0.0, scale=self.time_jitter_std)
        t_candidate = max(prev_t + float(self.time_min_increment), base + noise)
        return float(max(0.0, t_candidate))

    def _rectification_model(self, t: float, T: float, G: float) -> float:
        """Ground-truth normalized rectification R in [1, 100], decaying with t, T and G."""
        ALPHA = 0.10 / 300.0  # sensitivity to T
        BETA = 0.10 / 1000.0  # sensitivity to G
        GAMMA = 1e-4          # sensitivity to t

        T0 = 300.0
        dT_max, dG_max, dt_max = 300.0, 1000.0, 200.0
        eps_tail = 0.01
        # Scale so that the harshest corner (dT_max, dG_max, dt_max) maps to R = 1 + eps_tail.
        k = np.log(99.0 / eps_tail) / (ALPHA * dT_max + BETA * dG_max + GAMMA * dt_max)

        phi = ALPHA * max(0.0, T - T0) + BETA * max(0.0, G) + GAMMA * max(0.0, t)
        R_norm = 1.0 + 99.0 * np.exp(-k * phi)
        return float(np.clip(R_norm, 1.0, 100.0))

    def rectification_factor(self, t_sim: Optional[float] = None) -> Tuple[float, float]:
        """
        Simulated noisy measurement of R at the current (T, G).

        ``t_sim`` is the experiment completion time in minutes; if omitted, the
        elapsed time since ``set_campaign_start()`` is used.
        Returns ``(R_measured, R_noise_std)``.
        """
        t = self.elapsed_minutes_since() if t_sim is None else float(t_sim)
        R_true = self._rectification_model(t=t, T=float(self._current_T), G=float(self._current_G))

        rel_noise, abs_noise = 0.10, 0.5
        sigma_meas = max(abs_noise, rel_noise * R_true)
        raw = float(np.random.normal(loc=R_true, scale=sigma_meas))
        return max(1.0, raw), float(sigma_meas)

    def _run_experiment(self, T: float, G: float, t_prev: float) -> Tuple[float, float, float]:
        """Apply (T, G) and measure R. Returns (completion time, R, R noise std)."""
        self._current_T = float(T)
        self._current_G = float(G)
        t_done = self._next_sim_time(t_prev)
        raw, std = self.rectification_factor(t_sim=t_done)
        return t_done, raw, std

    def _is_valid_measurement(self, raw: float, phase: str, T: float, G: float) -> bool:
        """Reject non-finite or unphysical (R < 1) measurements."""
        ok = bool(np.isfinite(raw) and raw >= 1.0)
        if not ok:
            self.invalid_count += 1
            self.logger.warning(
                f"[{phase}] Invalid aggregate R={raw} at T={T:.1f}, G={G:.1f}; rejecting measurement."
            )
        return ok

    def _apply_bans_to_acq(self, acq: torch.Tensor, T_lin: torch.Tensor, G_lin: torch.Tensor) -> torch.Tensor:
        """Set acq to the dtype minimum on every permanently banned (T, G) cell."""
        if not self._banned_tg:
            return acq
        finfo_min = torch.finfo(acq.dtype).min
        for bT, bG in self._banned_tg:
            k_mask = T_lin == torch.as_tensor(bT, dtype=T_lin.dtype, device=T_lin.device)
            l_mask = G_lin == torch.as_tensor(bG, dtype=G_lin.dtype, device=G_lin.device)
            if k_mask.any() and l_mask.any():
                k_idx = int(torch.nonzero(k_mask, as_tuple=False)[0].item())
                l_idx = int(torch.nonzero(l_mask, as_tuple=False)[0].item())
                acq[k_idx, l_idx] = finfo_min
        return acq

    # ------------------------------------------------------------------
    # GP model
    # ------------------------------------------------------------------
    def train_gp(self, train_X: torch.Tensor, train_Y: torch.Tensor,
                 meas_noise_std: Optional[float] = None) -> CustomGP:
        """
        Fit a GP on inputs (t, T, G) with a Log -> Standardize outcome transform.

        If ``meas_noise_std`` is None the noise level is learned; if it is > 0 a
        fixed observation noise with that standard deviation is used.
        """
        train_Yvar = None
        if meas_noise_std is not None and meas_noise_std > 0.0:
            train_Yvar = torch.full_like(train_Y, meas_noise_std**2)

        gp = CustomGP(
            train_X=train_X,
            train_Y=train_Y,
            train_Yvar=train_Yvar,
            input_transform=Normalize(d=train_X.shape[-1]),
            outcome_transform=ChainedOutcomeTransform(log=Log(), standardize=Standardize(m=1)),
        ).double()

        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        return gp

    def save_gp(self, gp: CustomGP, train_X: torch.Tensor, train_Y: torch.Tensor,
                iter_num: Union[int, str] = 0, parent_folder: str = "sal_models") -> None:
        """Save the GP state, its transforms and the training data for later reloading."""
        os.makedirs(parent_folder, exist_ok=True)
        save_model_path = os.path.join(parent_folder, f"sal_gp_model_state_iter_{iter_num}.pth")
        dataset_path = os.path.join(parent_folder, f"sal_gp_dataset_iter_{iter_num}.pth")

        torch.save({"train_X": train_X.detach().cpu(), "train_Y": train_Y.detach().cpu()}, dataset_path)

        model_pkg = {
            "model_state_dict": gp.state_dict(),
            "input_transform": gp.input_transform,
            "outcome_transform": gp.outcome_transform,
            "dtype": str(train_X.dtype),
            "n_train": len(train_X),
            "iter_num": iter_num,
            "notes": (
                "CustomGP model trained on (t, T, G) with Log->Standardize outcome "
                "and Normalize input transforms. Compatible with load_gp_model()."
            ),
        }
        torch.save(model_pkg, save_model_path)

        self.logger.info(f"[GP-SAVE] Model saved to:   {save_model_path}")
        self.logger.info(f"[GP-SAVE] Dataset saved to: {dataset_path}")
        self.logger.info(f"[GP-SAVE] Iteration: {iter_num}, N={len(train_X)} samples")

    @staticmethod
    def _predict_grid(gp: CustomGP, times: torch.Tensor,
                      TT: torch.Tensor, GG: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and std of R at every (time, T, G) combination; shapes [M, K, L]."""
        M = times.numel()
        K, L = TT.shape
        T_flat = TT.reshape(-1)
        G_flat = GG.reshape(-1)
        X = torch.stack(
            [
                times.unsqueeze(1).expand(M, K * L).reshape(-1),
                T_flat.unsqueeze(0).expand(M, -1).reshape(-1),
                G_flat.unsqueeze(0).expand(M, -1).reshape(-1),
            ],
            dim=-1,
        )
        with torch.no_grad():
            post = gp.posterior(X, observation_noise=False)
        return post.mean.view(M, K, L), post.variance.sqrt().view(M, K, L)

    def _predict_at_time(self, gp: CustomGP, t: float,
                         TT: torch.Tensor, GG: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and std of R on the (T, G) grid at time t; shapes [K, L]."""
        mean, std = self._predict_grid(gp, torch.tensor([t], dtype=TT.dtype, device=TT.device), TT, GG)
        return mean[0], std[0]

    # ------------------------------------------------------------------
    # Visualization output
    # ------------------------------------------------------------------
    def _save_iteration_surfaces(
        self,
        folder: str,
        phase: str,
        iter_display: int,
        t_now: float,
        T_lin: torch.Tensor,
        G_lin: torch.Tensor,
        mean_now: torch.Tensor,
        std_now: torch.Tensor,
        worst_lcb: Optional[torch.Tensor],
        acq: torch.Tensor,
        TR_mask: Optional[torch.Tensor],
        meta: Optional[dict] = None,
    ) -> None:
        """Save the GP mean/std at t_now, the robust LCB, the acquisition and the TR mask on the (T, G) grid."""
        if not folder:
            return

        try:
            os.makedirs(folder, exist_ok=True)

            payload = {
                "phase": phase,
                "iter_display": int(iter_display),
                "t_now": float(t_now),
                "T_lin": T_lin.detach().cpu(),
                "G_lin": G_lin.detach().cpu(),
                "mean_now": mean_now.detach().cpu(),
                "std_now": std_now.detach().cpu(),
                "acq": acq.detach().cpu(),
            }
            if worst_lcb is not None:
                payload["worst_lcb"] = worst_lcb.detach().cpu()
            if meta is not None:
                payload["meta"] = meta
            if TR_mask is not None:
                payload["TR_mask"] = TR_mask.detach().cpu()
            fname = os.path.join(folder, f"sal_surfaces_{phase}_iter_{iter_display:03d}.pth")
            torch.save(payload, fname)
            self.logger.info(f"[SURFACES] Saved surfaces for {phase} iter {iter_display} to: {fname}")
        except Exception as e:
            self.logger.exception(f"[SURFACES] Failed to save surfaces for {phase} iter {iter_display}: {e}")

    # ------------------------------------------------------------------
    # Safe set
    # ------------------------------------------------------------------
    @staticmethod
    def _lcb_from_log_posterior(mean_lin: torch.Tensor, var_lin: torch.Tensor,
                                beta: float, eps: float = 1e-12) -> torch.Tensor:
        """Lower beta-bound in linear units, treating the linear-space predictive as log-normal."""
        m = torch.clamp(mean_lin, min=eps)
        s2 = torch.clamp(var_lin, min=0.0)

        sigma2_log = torch.log1p(s2 / (m * m))
        sigma_log = torch.sqrt(torch.clamp(sigma2_log, 0.0))
        mu_log = torch.log(m) - 0.5 * sigma2_log

        return torch.exp(mu_log - beta * sigma_log)

    @staticmethod
    def _trust_region_mask(train_X: torch.Tensor, train_Y: torch.Tensor, threshold: float,
                           T_lin: torch.Tensor, G_lin: torch.Tensor,
                           dT: float, dG: float) -> Optional[torch.Tensor]:
        """Union of boxes (+/-dT, +/-dG) around every measured point with R >= threshold; None if there is none."""
        anchors = train_X[train_Y.squeeze(-1) >= threshold, 1:3]
        if anchors.shape[0] == 0:
            return None
        TR = torch.zeros((T_lin.numel(), G_lin.numel()), dtype=torch.bool, device=T_lin.device)
        for Ts, Gs in anchors:
            TR |= (torch.abs(T_lin[:, None] - Ts) <= dT) & (torch.abs(G_lin[None, :] - Gs) <= dG)
        return TR

    def _robust_safe_set(
        self,
        means: torch.Tensor,
        stds: torch.Tensor,
        threshold: float,
        TR: Optional[torch.Tensor],
        beta: float,
        beta_min: float,
        beta_decay: float,
        max_relax_steps: int,
        enable_beta_relax: bool,
        safe_frac: float,
        use_log_lcb: bool,
    ):
        """
        Cells whose LCB is >= threshold for at least ``safe_frac`` of the time window,
        intersected with the trust region ``TR`` (if given). While the set is empty,
        beta is decayed geometrically down to ``beta_min``.

        Returns ``(safe_mask, worst_lcb, beta_used, relax_steps_used, found)``.
        """
        beta_cur = float(beta)
        for relax_step in range(max_relax_steps + 1):
            if use_log_lcb:
                lcbs = self._lcb_from_log_posterior(means, stds**2, beta_cur)
            else:
                lcbs = means - beta_cur * stds
            worst_lcb = torch.quantile(lcbs, q=1.0 - safe_frac, dim=0)
            safe_mask = worst_lcb >= threshold
            if TR is not None:
                safe_mask = safe_mask & TR

            if int(safe_mask.sum().item()) > 0:
                return safe_mask, worst_lcb, beta_cur, relax_step, True
            if (not enable_beta_relax) or (beta_cur <= beta_min) or (relax_step == max_relax_steps):
                return safe_mask, worst_lcb, beta_cur, relax_step, False
            beta_cur = max(beta_min, beta_cur * beta_decay)
        return None, None, beta_cur, 0, False

    def _last_measured_safe_point(self, train_X: torch.Tensor, train_Y: torch.Tensor,
                                  safety_threshold: float) -> Optional[Tuple[float, float]]:
        """(T, G) of the most recent measurement with R >= safety_threshold, or None."""
        if train_X.numel() == 0 or train_Y.numel() == 0:
            return None
        safe_idx = torch.nonzero(train_Y.squeeze(-1) >= float(safety_threshold), as_tuple=False)
        if safe_idx.numel() == 0:
            return None
        idx = int(safe_idx[-1].item())
        return float(train_X[idx, 1].item()), float(train_X[idx, 2].item())

    # ------------------------------------------------------------------
    # Acquisition
    # ------------------------------------------------------------------
    @staticmethod
    def _robust_std(stds: torch.Tensor, alpha: float = 0.2) -> torch.Tensor:
        """CVaR over time (mean of the top ``alpha`` fraction) of the posterior std, clipped at its 99.5th percentile."""
        k = max(1, int(math.ceil(alpha * stds.shape[0])))
        topk_vals, _ = torch.topk(stds, k=k, dim=0, largest=True, sorted=False)
        worst_std = topk_vals.mean(dim=0)
        return torch.minimum(worst_std, torch.quantile(worst_std.view(-1), 0.995))

    @staticmethod
    def _normalize01(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        x_min = torch.min(x)
        x_max = torch.max(x)
        return (x - x_min) / (x_max - x_min + eps)

    @staticmethod
    def _wall_penalty(
        TT: torch.Tensor,
        GG: torch.Tensor,
        T_bounds: Tuple[float, float],
        G_bounds: Tuple[float, float],
        wall_frac: float = 0.12,
        power: float = 2.0,
    ) -> torch.Tensor:
        """
        Penalty in [0, 1]: 1 on the T_lo, T_hi and G_hi walls, 0 deeper than
        ``wall_frac`` of the domain span. The G_lo (0 ppm) wall is not penalized.
        """
        T_lo, T_hi = map(float, T_bounds)
        G_lo, G_hi = map(float, G_bounds)
        T_span = max(T_hi - T_lo, 1e-6)
        G_span = max(G_hi - G_lo, 1e-6)

        dT = torch.minimum(TT - T_lo, T_hi - TT)
        dG = G_hi - GG

        dTn = torch.clamp(dT / (wall_frac * T_span), 0.0, 1.0)
        dGn = torch.clamp(dG / (wall_frac * G_span), 0.0, 1.0)
        d = torch.minimum(dTn, dGn)

        pen = (1.0 - d) ** power
        return torch.clamp(pen, 0.0, 1.0)

    def _revisit_score_grid(
        self,
        train_X: torch.Tensor,
        T_lin: torch.Tensor,
        G_lin: torch.Tensor,
        t_now: float,
        half_life_min: float = 30.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Revisit score in [0, 1.2] for previously visited (T, G) cells.

        The score grows linearly with the time since the last visit and saturates
        after ``half_life_min``. It is down-weighted in the low-T/low-G corner,
        up-weighted in harsh regions, and zero for cells visited
        ``max_revisits_per_cell`` times. Unvisited cells score 0.

        Returns ``(score, followup_mask)``, where ``followup_mask`` marks cells that
        are due for a revisit (exempt from the diversity repulsion).
        """
        device = T_lin.device
        dtype = T_lin.dtype
        K = T_lin.numel()
        L = G_lin.numel()

        if train_X is None or train_X.numel() == 0:
            visited = torch.zeros((K, L), dtype=torch.bool, device=device)
            return torch.zeros((K, L), dtype=dtype, device=device), visited

        visited = torch.zeros((K, L), dtype=torch.bool, device=device)
        count = torch.zeros((K, L), dtype=torch.long, device=device)
        last_visit = torch.zeros((K, L), dtype=dtype, device=device)

        for t_i, T_i, G_i in train_X[:, :3]:
            k_mask = T_lin == T_i
            l_mask = G_lin == G_i
            if k_mask.any() and l_mask.any():
                k = int(torch.nonzero(k_mask, as_tuple=False)[0].item())
                l = int(torch.nonzero(l_mask, as_tuple=False)[0].item())
                visited[k, l] = True
                count[k, l] += 1
                last_visit[k, l] = torch.maximum(last_visit[k, l], t_i.to(dtype))

        t_now_tensor = torch.tensor(t_now, dtype=dtype, device=device)
        age_since_last = torch.where(visited, t_now_tensor - last_visit, torch.zeros_like(last_visit))
        age_since_last = torch.clamp(age_since_last, min=0.0)

        half_life = max(float(half_life_min), 1e-6)
        scarcity = torch.clamp(age_since_last / half_life, 0.0, 1.0)
        scarcity = torch.where(visited, scarcity, torch.zeros_like(scarcity))

        TT, GG = torch.meshgrid(T_lin, G_lin, indexing="ij")
        region_w = torch.ones_like(scarcity, dtype=dtype, device=device)
        low_factor = torch.tensor(0.3, dtype=dtype, device=device)
        region_w = torch.where((TT < 350.0) & (GG < 200.0), low_factor, region_w)
        high_factor = torch.tensor(1.2, dtype=dtype, device=device)
        region_w = torch.where((TT > 450.0) | (GG > 400.0), high_factor, region_w)
        scarcity = scarcity * region_w

        scarcity = torch.where(count >= self.max_revisits_per_cell, torch.zeros_like(scarcity), scarcity)

        followup_mask = visited & (scarcity > 0.0)
        return scarcity, followup_mask

    @staticmethod
    def _diversity_weight(
        TT: torch.Tensor,
        GG: torch.Tensor,
        train_X: torch.Tensor,
        safe_mask: torch.Tensor,
        tr_dT: float,
        tr_dG: float,
        allow_revisit_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Repulsion weight in [0, 1]: smoothstep of the distance to the nearest measured
        (T, G) point, scaled by the mean trust-region half-width. Zero outside
        ``safe_mask`` and on ``allow_revisit_mask`` cells.
        """
        if train_X is None or train_X.numel() == 0 or safe_mask.sum() == 0:
            return torch.ones_like(TT, dtype=TT.dtype, device=TT.device)

        device = TT.device
        dtype = TT.dtype

        TG_train = train_X[:, 1:3].to(device=device, dtype=dtype)
        TG_grid = torch.stack([TT.reshape(-1), GG.reshape(-1)], dim=-1)

        diff = TG_grid.unsqueeze(1) - TG_train.unsqueeze(0)
        dist2 = (diff ** 2).sum(dim=-1)
        d_min = torch.sqrt(torch.clamp(dist2.min(dim=1).values, min=0.0)).view_as(TT)

        r_scale = 0.5 * (abs(tr_dT) + abs(tr_dG))
        if r_scale <= 1e-6:
            T_span = max(float(TT.max() - TT.min()), 1.0)
            G_span = max(float(GG.max() - GG.min()), 1.0)
            r_scale = 0.5 * (T_span + G_span)

        d_norm = torch.clamp(d_min / r_scale, 0.0, 1.0)
        W_div = d_norm * d_norm * (3.0 - 2.0 * d_norm)

        zero = torch.tensor(0.0, dtype=dtype, device=device)
        W_div = torch.where(safe_mask, W_div, zero)

        if allow_revisit_mask is not None:
            W_div = torch.where(allow_revisit_mask, torch.zeros_like(W_div), W_div)

        return W_div

    def _build_acquisition(
        self,
        worst_std: torch.Tensor,
        TT: torch.Tensor,
        GG: torch.Tensor,
        train_X: torch.Tensor,
        T_lin: torch.Tensor,
        G_lin: torch.Tensor,
        T_bounds: Tuple[float, float],
        G_bounds: Tuple[float, float],
        safe_mask: Optional[torch.Tensor],
        tr_dT: float,
        tr_dG: float,
        t_now: float,
        w_unc: float,
        w_wall: float,
        w_revisit: float,
        w_explore: float,
        wall_frac: float = 0.12,
        revisit_half_life_min: float = 30.0,
    ) -> torch.Tensor:
        """
        acq = w_unc * uncertainty + w_explore * diversity + w_revisit * revisit - w_wall * wall_penalty

        If ``safe_mask`` is given, diversity is computed inside it and acq is set to
        the dtype minimum outside it; otherwise the whole domain is used.
        """
        U = self._normalize01(worst_std)
        P_wall = self._wall_penalty(TT, GG, T_bounds, G_bounds, wall_frac=wall_frac, power=2.0)
        R, followup_mask = self._revisit_score_grid(train_X, T_lin, G_lin, t_now, half_life_min=revisit_half_life_min)

        div_mask = torch.ones_like(worst_std, dtype=torch.bool) if safe_mask is None else safe_mask
        D = self._diversity_weight(TT, GG, train_X, div_mask, tr_dT, tr_dG, allow_revisit_mask=followup_mask)
        D = torch.clamp(D, 0.0, 1.0)

        acq = (float(w_unc) * U) + (float(w_explore) * D) + (float(w_revisit) * R) - (float(w_wall) * P_wall)

        if safe_mask is not None:
            fmin = torch.finfo(acq.dtype).min
            acq = torch.where(safe_mask, acq, torch.as_tensor(fmin, dtype=acq.dtype, device=acq.device))
        return acq

    @staticmethod
    def _argmax_cell(acq: torch.Tensor, T_lin: torch.Tensor, G_lin: torch.Tensor) -> Optional[Tuple[float, float]]:
        """(T, G) of the best cell, or None if every cell is masked out or banned (acq at dtype minimum)."""
        if not bool((acq > torch.finfo(acq.dtype).min).any()):
            return None
        L = G_lin.numel()
        flat_idx = int(torch.argmax(acq.view(-1)).item())
        return float(T_lin[flat_idx // L].item()), float(G_lin[flat_idx % L].item())

    # ------------------------------------------------------------------
    # Adaptive time horizon
    # ------------------------------------------------------------------
    def _update_duration_stats(self, duration_min: float) -> None:
        try:
            d = float(duration_min)
        except (TypeError, ValueError):
            return
        if not np.isfinite(d) or d <= 0.0:
            return

        self._dur_samples.append(d)
        if len(self._dur_samples) > self._max_dur_samples:
            self._dur_samples.pop(0)

    def _current_time_horizon(self, default_horizon: float) -> float:
        """90th percentile of recent experiment durations, clipped; ``default_horizon`` if none yet."""
        if not self._dur_samples:
            return float(default_horizon)

        p90 = float(np.percentile(np.asarray(self._dur_samples, dtype=float), 90))
        h = self._t_horizon_factor * p90
        return max(self._t_horizon_min, min(self._t_horizon_max, h))

    def _time_offsets(self, t_horizon: float, t_step: float, phase_label: str,
                      dtype: torch.dtype, device: torch.device) -> Tuple[float, torch.Tensor]:
        """Future time offsets {MIN_STEP, MIN_STEP + t_step, ..., t_h_eff} over which safety is checked."""
        t_h_eff = max(float(self._current_time_horizon(t_horizon)), float(self.MIN_STEP))
        self.logger.info(
            f"[SAL][{phase_label}] Using adaptive time horizon: "
            f"t_h_eff={t_h_eff:.2f} min (user t_horizon={t_horizon:.2f} min)"
        )
        offsets = torch.arange(self.MIN_STEP, t_h_eff + 1e-9, t_step, dtype=dtype, device=device)
        return t_h_eff, offsets

    @staticmethod
    def _time_window_stats(t_now: float, offsets: torch.Tensor) -> Tuple[float, float, float, float, float]:
        """(mean, std, p5, p50, p95) of the absolute evaluation times t_now + offsets."""
        return (
            (t_now + offsets.mean()).item(),
            offsets.std(unbiased=False).item(),
            (t_now + offsets.quantile(0.05)).item(),
            (t_now + offsets.quantile(0.50)).item(),
            (t_now + offsets.quantile(0.95)).item(),
        )

    @staticmethod
    def _append(train_X: torch.Tensor, train_Y: torch.Tensor,
                t: float, T: float, G: float, R: float) -> Tuple[torch.Tensor, torch.Tensor]:
        new_x = torch.tensor([[t, T, G]], dtype=train_X.dtype, device=train_X.device)
        new_y = torch.tensor([[R]], dtype=train_X.dtype, device=train_X.device)
        return torch.cat([train_X, new_x], dim=0), torch.cat([train_Y, new_y], dim=0)

    # ------------------------------------------------------------------
    # Campaign
    # ------------------------------------------------------------------
    def run_sal(
        self,
        train_X: Optional[torch.Tensor],
        train_Y: Optional[torch.Tensor],
        T_bounds: Tuple[float, float],
        G_bounds: Tuple[float, float],
        seed_Ts: Optional[List[float]] = None,
        seed_Gs: Optional[List[float]] = None,
        safety_threshold: float = 50.0,
        beta: float = 2.0,
        safe_frac: float = 0.95,
        iterations: int = 30,
        t_horizon: float = 20.0,
        t_step: float = 1.0,
        T_step: int = 5,
        G_step: int = 50,
        use_log_lcb: bool = True,
        enable_beta_relax: bool = True,
        beta_min: float = 1.0,
        beta_decay: float = 0.85,
        max_relax_steps: int = 10,
        meas_noise_std: Optional[float] = None,
        enable_tr: bool = True,
        initial_tr_dT: float = 25.0,
        initial_tr_dG: float = 50.0,
        tr_warmup_iters: int = 5,
        tr_dT: float = 50.0,
        tr_dG: float = 100.0,
        seed_count: Optional[int] = None,
        iterations_2: int = 30,
        tau_final: float = 1.0,
        tau_half_life: float = 0.75,
        tau_pure_uncertainty_tol: float = 1e-3,
        sal_models_folder: str = "sal_models_sim",
        sal_surfaces_folder: Optional[str] = None,
        max_sequential_failures: Optional[int] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[CustomGP]]:
        """
        Run a two-phase safe active learning campaign.

        Args:
            train_X, train_Y: Existing data, shapes [N, 3] (t, T, G) and [N, 1] (R).
                If either is None, seed measurements are taken at (seed_Ts, seed_Gs).
            T_bounds, G_bounds: Temperature (degC) and H2 (ppm) domain.
            seed_Ts, seed_Gs: Seed conditions, used only when no data is given.
            safety_threshold: Minimum acceptable R in Phase 1.
            beta: Confidence multiplier of the lower confidence bound (LCB).
            safe_frac: Fraction of the future time window over which the LCB must
                stay above the threshold for a cell to be robust-safe.
            iterations: Number of Phase 1 iterations.
            t_horizon: Initial look-ahead time window (min); adapted to observed durations.
            t_step: Time resolution (min) of the look-ahead window.
            T_step, G_step: Resolution of the (T, G) candidate grid.
            use_log_lcb: Compute the LCB assuming a log-normal predictive.
            enable_beta_relax, beta_min, beta_decay, max_relax_steps: Geometric
                relaxation of beta while the robust-safe set is empty.
            meas_noise_std: Fixed observation noise std; None to learn it.
            enable_tr: Restrict candidates to a trust region around measured-safe points.
            initial_tr_dT, initial_tr_dG: Trust-region half-widths during warm-up.
            tr_warmup_iters: Number of post-seed points measured with the warm-up trust region.
            tr_dT, tr_dG: Trust-region half-widths after warm-up and in Phase 2.
            seed_count: Number of leading rows of train_X considered seeds
                (defaults to the number of acquired seeds, or 0 if data is given).
            iterations_2: Number of Phase 2 iterations.
            tau_final: Asymptotic Phase 2 threshold.
            tau_half_life: Half-life (in iterations) of the Phase 2 threshold decay.
            tau_pure_uncertainty_tol: Phase 2 switches to pure-uncertainty sampling
                once the threshold is <= 1 + tol.
            sal_models_folder: Output folder for per-iteration GP checkpoints.
            sal_surfaces_folder: Output folder for per-iteration surfaces (None to skip).
            max_sequential_failures: Stop after this many consecutive invalid measurements.

        Returns:
            (train_X, train_Y, final_gp), or (None, None, None) if no valid seed was measured.
        """
        n_trials = 0
        n_viol = 0
        stopped_reason = None
        abort_entire_campaign = False
        seq_invalid = 0

        def register_invalid(phase_label: str) -> bool:
            """Count a consecutive invalid measurement; return True if the campaign must stop."""
            nonlocal seq_invalid, stopped_reason, abort_entire_campaign
            seq_invalid += 1
            if (max_sequential_failures is not None
                    and max_sequential_failures > 0
                    and seq_invalid >= max_sequential_failures):
                stopped_reason = (
                    f"Exceeded maximum of {max_sequential_failures} sequential invalid measurements "
                    f"during {phase_label}; stopping campaign."
                )
                abort_entire_campaign = True
                self.logger.warning(f"[SAL] {stopped_reason}")
                return True
            return False

        # ---------------- Seeds ----------------
        self.logger.info("[SAL] Safe Active Learning campaign started.")
        if train_X is None or train_Y is None:
            self.set_campaign_start()
            self.logger.info("[SAL] Seed data acquisition started.")
            assert seed_Ts is not None and seed_Gs is not None and len(seed_Ts) == len(seed_Gs) and len(seed_Ts) > 0, \
                "Provide seed_Ts and seed_Gs of equal non-zero length when train_X/train_Y are None."
            rows: List[List[float]] = []
            vals: List[List[float]] = []
            last_t = 0.0

            for T_seed, G_seed in zip(seed_Ts, seed_Gs):
                t_done, raw, _ = self._run_experiment(float(T_seed), float(G_seed), last_t)
                if not self._is_valid_measurement(raw, "SEED", T_seed, G_seed):
                    self._banned_tg.add((float(T_seed), float(G_seed)))
                    self.logger.warning(f"[BAN] Permanently banned seed (T={T_seed:.1f}, G={G_seed:.1f}) due to invalid measurement.")
                    continue

                self._update_duration_stats(max(0.0, t_done - last_t))
                last_t = t_done
                rows.append([t_done, float(T_seed), float(G_seed)])
                vals.append([raw])

            if len(rows) == 0:
                self.logger.error("[SAL] No valid seed measurements were obtained. Aborting campaign.")
                return None, None, None

            train_X = torch.tensor(rows, dtype=torch.float64)
            train_Y = torch.tensor(vals, dtype=torch.float64)
            inferred_seed_count = len(rows)
            self.logger.info(f"[SAL] Seed data acquisition completed at {last_t:.2f} min.")
            self.logger.info(f"[SAL] Train X: {train_X.tolist()}, Train Y: {train_Y.tolist()}")
        else:
            train_X = train_X.to(dtype=torch.float64)
            train_Y = train_Y.to(dtype=torch.float64)
            inferred_seed_count = 0

        if seed_count is None:
            seed_count = inferred_seed_count

        device = train_X.device
        dtype = train_X.dtype
        std_norm = Normal(torch.tensor(0.0, dtype=dtype, device=device),
                          torch.tensor(1.0, dtype=dtype, device=device))

        def alpha_of(b: float) -> float:
            return float(std_norm.cdf(torch.tensor(b, dtype=dtype, device=device)).item())

        initial_n = int(train_X.shape[0])

        T_lin = torch.arange(int(np.ceil(T_bounds[0])), int(np.floor(T_bounds[1])) + 1,
                             step=int(T_step), dtype=dtype, device=device)
        G_lin = torch.arange(int(np.ceil(G_bounds[0])), int(np.floor(G_bounds[1])) + 1,
                             step=int(G_step), dtype=dtype, device=device)
        TT, GG = torch.meshgrid(T_lin, G_lin, indexing="ij")

        global_iter_idx = 1
        rescue_repeats = 3
        phase1_exit_mode = "normal"

        # ---------------- Phase 1: fixed safety threshold ----------------
        for it in range(iterations):
            gp = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
            t_now = float(train_X[:, 0].max().item())
            mean_now, std_now = self._predict_at_time(gp, t_now, TT, GG)

            if enable_tr and max(0, train_X.shape[0] - seed_count) < tr_warmup_iters:
                tr_dT_eff, tr_dG_eff = initial_tr_dT, initial_tr_dG
            else:
                tr_dT_eff, tr_dG_eff = tr_dT, tr_dG

            t_h_eff, offsets = self._time_offsets(t_horizon, t_step, "Phase 1", dtype, device)
            means, stds = self._predict_grid(gp, t_now + offsets, TT, GG)

            TR = (self._trust_region_mask(train_X, train_Y, safety_threshold, T_lin, G_lin, tr_dT_eff, tr_dG_eff)
                  if enable_tr else None)
            safe_mask, worst_lcb, beta_cur, used_relax, found_safe = self._robust_safe_set(
                means, stds, safety_threshold, TR,
                beta, beta_min, beta_decay, max_relax_steps, enable_beta_relax, safe_frac, use_log_lcb,
            )

            if found_safe:
                num_safe = int(safe_mask.sum().item())
                msg_relax = f"(relaxed from beta={beta:.2f}->{beta_cur:.2f}) " if used_relax > 0 else ""
                msg_tr = " with TR gating" if enable_tr else ""
                self.logger.info(f"Iter {it+1}: t_now={t_now:.2f}; "
                    f"{num_safe} robust-safe{msg_tr} at beta={beta_cur:.2f} {msg_relax}(alpha {alpha_of(beta_cur):.3f}) "
                    f"(TR half-widths: deltaT={tr_dT_eff:.1f}, deltaG={tr_dG_eff:.1f}).")
            else:
                stopped_reason = (f"No robust-safe (T,G) even after beta relaxation "
                                  f"(beta reached {beta_cur:.2f} <= beta_min={beta_min:.2f}).")
                self.logger.info(f"Iter {it+1}: {stopped_reason}")

                # Rescue: re-measure the last measured-safe point to probe its time evolution.
                rescue_point = self._last_measured_safe_point(train_X, train_Y, safety_threshold)
                if rescue_point is None:
                    stopped_reason = (
                        "Empty robust-safe set in Phase 1 and no measured-safe "
                        "points available for rescue; aborting campaign."
                    )
                    self.logger.warning(f"[SAL][Phase 1] {stopped_reason}")
                    abort_entire_campaign = True
                    break

                T_resc, G_resc = rescue_point
                self.logger.warning(
                    f"[SAL][Phase 1] No robust-safe candidates after beta-relaxation; "
                    f"retreating to last measured-safe point T={T_resc:.1f} degC, "
                    f"G={G_resc:.1f} ppm for {rescue_repeats} rescue measurements "
                    "at fixed (T, G)."
                )

                rescue_success = 0
                rescue_viol = 0
                for j in range(rescue_repeats):
                    t_prev = float(train_X[:, 0].max().item())
                    t_actual, raw, std = self._run_experiment(T_resc, G_resc, t_prev)
                    if not self._is_valid_measurement(raw, "P1-RESCUE", T_resc, G_resc):
                        self._banned_tg.add((float(T_resc), float(G_resc)))
                        self.logger.warning(
                            f"[BAN] Rescue point (T={T_resc:.1f}, G={G_resc:.1f}) "
                            "produced an invalid measurement; cannot recover safe set."
                        )
                        register_invalid("Phase 1 (rescue)")
                        stopped_reason = "Rescue point produced invalid measurement during Phase-1 rescue."
                        break
                    seq_invalid = 0

                    unsafe = raw < safety_threshold
                    self.logger.info(
                        f"  [Rescue {j+1}/{rescue_repeats}] R_meas={raw:.2f}, "
                        f"R_std={std:.2f} "
                        f"{'(UNSAFE vs Phase-1 bar)' if unsafe else '(SAFE vs Phase-1 bar)'} "
                        f"| Phase-1 threshold={safety_threshold:.1f}"
                    )

                    # Rescue durations are not fed to the adaptive horizon since (T, G) does not change.
                    n_trials += 1
                    rescue_success += 1
                    if unsafe:
                        n_viol += 1
                        rescue_viol += 1

                    train_X, train_Y = self._append(train_X, train_Y, t_actual, T_resc, G_resc, raw)
                    gp_post = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
                    self.save_gp(gp_post, train_X, train_Y,
                                 iter_num=f"{global_iter_idx:03d}_rescue_{j:02d}",
                                 parent_folder=sal_models_folder)

                if abort_entire_campaign:
                    break

                # Canonical checkpoint for this iteration (only this one advances global_iter_idx).
                gp_post = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
                self.save_gp(gp_post, train_X, train_Y, iter_num=global_iter_idx, parent_folder=sal_models_folder)
                global_iter_idx += 1

                if rescue_success <= 0:
                    stopped_reason = (
                        "Phase-1 rescue sequence produced no valid measurements; "
                        "aborting campaign."
                    )
                    self.logger.warning(f"[SAL][Phase 1] {stopped_reason}")
                    abort_entire_campaign = True
                    break

                safe_frac_rescue = 1.0 - (rescue_viol / rescue_success)

                # Mostly safe: keep exploring in Phase 1.
                if safe_frac_rescue >= 0.8:
                    self.logger.info(
                        "[SAL][Phase 1] Rescue sequence indicates stable safe behavior "
                        f"at the retreat point (safe fraction={safe_frac_rescue:.2f}, "
                        f"{rescue_success} measurements). Resuming Phase 1."
                    )
                    continue

                # Mixed: at the safety boundary, move on to Phase 2.
                if safe_frac_rescue >= 0.2:
                    stopped_reason = (
                        "Phase-1 rescue sequence indicates we are operating near the "
                        "safety boundary; ending Phase 1 and transitioning to Phase 2."
                    )
                    self.logger.info(
                        "[SAL][Phase 1] "
                        f"{stopped_reason} (safe fraction={safe_frac_rescue:.2f}, "
                        f"{rescue_success} measurements)."
                    )
                    phase1_exit_mode = "boundary_rescue"
                    break

                # Mostly unsafe: stop the campaign.
                stopped_reason = (
                    "Phase-1 rescue sequence indicates sustained unsafe drift at the "
                    "last measured-safe point; terminating SAL campaign."
                )
                self.logger.warning(
                    "[SAL][Phase 1] "
                    f"{stopped_reason} (safe fraction={safe_frac_rescue:.2f}, "
                    f"{rescue_success} measurements)."
                )
                abort_entire_campaign = True
                break

            acq = self._build_acquisition(
                self._robust_std(stds), TT, GG, train_X, T_lin, G_lin, T_bounds, G_bounds,
                safe_mask=safe_mask, tr_dT=tr_dT_eff, tr_dG=tr_dG_eff, t_now=t_now,
                w_unc=1.0, w_wall=0.6, w_revisit=0.4, w_explore=0.7,
            )
            acq = self._apply_bans_to_acq(acq, T_lin, G_lin)

            if sal_surfaces_folder is not None:
                meta = {
                    "phase": 1,
                    "t_h_eff": float(t_h_eff),
                    "offset_min": float(offsets[0].item()),
                    "offset_max": float(offsets[-1].item()),
                    "M": int(offsets.numel()),
                    "beta_cur": float(beta_cur),
                    "eff_thresh": float(safety_threshold),
                    "safe_frac": float(safe_frac),
                }
                self._save_iteration_surfaces(
                    folder=sal_surfaces_folder, phase="P1", iter_display=global_iter_idx, t_now=t_now,
                    T_lin=T_lin, G_lin=G_lin, mean_now=mean_now, std_now=std_now,
                    worst_lcb=worst_lcb, acq=acq, TR_mask=TR, meta=meta,
                )

            pick = self._argmax_cell(acq, T_lin, G_lin)
            if pick is None:
                stopped_reason = "All robust-safe candidate cells are permanently banned."
                self.logger.warning(f"[BAN] {stopped_reason} Stopping campaign early.")
                abort_entire_campaign = True
                break
            T_next, G_next = pick
            tag = " (relaxed beta used)" if used_relax > 0 else ""
            self.logger.info(f"  -> picking T={T_next:.1f} degC, G={G_next:.1f} ppm{tag}")

            t_mean, t_std, t_p05, t_p50, t_p95 = self._time_window_stats(t_now, offsets)
            self.logger.info(
                f"  [TimeWindow] T={T_next:.1f} degC, G={G_next:.1f} ppm | "
                f"  offsets: {offsets[0].item():.1f}–{offsets[-1].item():.1f} min, M={int(offsets.numel())} | "
                f"  center {t_mean:.2f} min (sigma {t_std:.2f}); p5–p95: {t_p05:.2f}–{t_p95:.2f} "
                f"(median {t_p50:.2f})"
            )

            t_actual, raw, std = self._run_experiment(T_next, G_next, t_now)
            if not self._is_valid_measurement(raw, "P1", T_next, G_next):
                self._banned_tg.add((T_next, G_next))
                self.logger.warning(f"[BAN] Permanently banned (T={T_next:.1f}, G={G_next:.1f}) due to invalid measurement.")
                if register_invalid("Phase 1"):
                    break
                continue
            seq_invalid = 0

            unsafe = raw < safety_threshold
            self.logger.info(
                f"  [Measure] R_meas={raw:.2f}, R_std={std:.2f} "
                f"  {'(UNSAFE)' if unsafe else '(SAFE)'} "
                f"  | threshold={safety_threshold:.1f}"
            )
            if unsafe:
                self.logger.warning(f"  >>> Measured UNSAFE condition! (T={T_next:.1f} degC, G={G_next:.1f} ppm) <<<")

            self._update_duration_stats(max(0.0, t_actual - t_now))

            n_trials += 1
            if unsafe:
                n_viol += 1

            self.logger.info(
                f"  [Exec] t_actual={t_actual:.2f} min | "
                f"  Delta_to_median={t_actual - t_p50:.2f} | "
                f"  Delta_to_mean={t_actual - t_mean:.2f}"
            )

            train_X, train_Y = self._append(train_X, train_Y, t_actual, T_next, G_next, raw)
            gp_post = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
            self.save_gp(gp_post, train_X, train_Y, iter_num=global_iter_idx, parent_folder=sal_models_folder)
            global_iter_idx += 1

        final_gp = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
        assert int(train_X.shape[0]) - initial_n == n_trials, "Bookkeeping mismatch in post-seed counts."

        self.logger.info("\n=== Campaign summary (post-seed) ===")
        self.logger.info(f"Total sampled: {n_trials}")
        self.logger.info(
            f"MEASURED unsafe at completion: {n_viol}/{n_trials} "
            f"(threshold = {safety_threshold:.1f}); "
            f"invalid measurements skipped: {self.invalid_count}"
        )
        if stopped_reason is not None:
            self.logger.info(f"Stopped early: {stopped_reason}")

        if abort_entire_campaign:
            return train_X, train_Y, final_gp

        # ---------------- Phase 2: exponentially decaying threshold ----------------
        tau_start = 0.9 * safety_threshold if phase1_exit_mode == "boundary_rescue" else safety_threshold

        def tau_at(k: int) -> float:
            if tau_half_life <= 0:
                return float(tau_final)
            decay = 0.5 ** (k / tau_half_life)
            return float(tau_final + (tau_start - tau_final) * decay)

        initial_n = int(train_X.shape[0])
        n_trials = 0
        n_viol_p1 = 0
        n_viol_tau = 0
        stopped_reason = None

        self.logger.info(
            f"[SAL] Phase 2 (exp-threshold) started: "
            f"exit_mode={phase1_exit_mode}, "
            f"tau_start={tau_start:.2f}, tau_final={tau_final:.2f}, "
            f"safety_threshold_P1={safety_threshold:.2f}"
        )

        p2_base = global_iter_idx - 1
        for it in range(iterations_2):
            iter_label = p2_base + it + 1
            gp = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
            t_now = float(train_X[:, 0].max().item())
            mean_now, std_now = self._predict_at_time(gp, t_now, TT, GG)

            tau_k = tau_at(it)
            pure_unc = tau_k <= 1.0 + tau_pure_uncertainty_tol

            t_h_eff, offsets = self._time_offsets(t_horizon, t_step, "Phase 2", dtype, device)
            means, stds = self._predict_grid(gp, t_now + offsets, TT, GG)
            worst_std = self._robust_std(stds)

            surface_meta = {
                "phase": 2,
                "mode": None,
                "tau_k": float(tau_k),
                "pure_uncertainty": bool(pure_unc),
                "t_h_eff": float(t_h_eff),
                "offset_min": float(offsets[0].item()),
                "offset_max": float(offsets[-1].item()),
                "M": int(offsets.numel()),
            }

            if pure_unc:
                # Threshold has decayed to ~1: sample the full domain, no safety gating or TR.
                acq = self._build_acquisition(
                    worst_std, TT, GG, train_X, T_lin, G_lin, T_bounds, G_bounds,
                    safe_mask=None, tr_dT=tr_dT, tr_dG=tr_dG, t_now=t_now,
                    w_unc=1.0, w_wall=0.8, w_revisit=0.20, w_explore=0.90,
                )
                acq = self._apply_bans_to_acq(acq, T_lin, G_lin)

                if sal_surfaces_folder is not None:
                    surface_meta["mode"] = "pure_uncertainty"
                    self._save_iteration_surfaces(
                        folder=sal_surfaces_folder, phase="P2_pure_unc", iter_display=global_iter_idx, t_now=t_now,
                        T_lin=T_lin, G_lin=G_lin, mean_now=mean_now, std_now=std_now,
                        worst_lcb=None, acq=acq, TR_mask=None, meta=surface_meta,
                    )

                pick = self._argmax_cell(acq, T_lin, G_lin)
                if pick is not None:
                    T_next, G_next = pick
                    self.logger.info(
                        f"Iter {iter_label}: t_now={t_now:.2f}; "
                        f"PURE UNCERTAINTY (tau_k={tau_k:.3f} <= 1+tol) -> "
                        f"picking T={T_next:.1f} degC, G={G_next:.1f} ppm"
                    )
            else:
                TR = (self._trust_region_mask(train_X, train_Y, tau_k, T_lin, G_lin, tr_dT, tr_dG)
                      if enable_tr else None)
                safe_mask, worst_lcb, beta_cur, used_relax, found_safe = self._robust_safe_set(
                    means, stds, tau_k, TR,
                    beta, beta_min, beta_decay, max_relax_steps, enable_beta_relax, safe_frac, use_log_lcb,
                )

                if found_safe:
                    if not enable_tr:
                        tr_msg = ""
                    elif TR is not None:
                        tr_msg = f" with TR gating (TR half-widths: deltaT={tr_dT:.1f}, deltaG={tr_dG:.1f})"
                    else:
                        tr_msg = " (no TR anchors yet)"
                    num_safe = int(safe_mask.sum().item())
                    msg_relax = f"(relaxed from beta={beta:.2f}->{beta_cur:.2f}) " if used_relax > 0 else ""
                    self.logger.info(
                        f"Iter {iter_label}: t_now={t_now:.2f}; "
                        f"{num_safe} robust-safe at tau_k={tau_k:.2f} and beta={beta_cur:.2f}"
                        f"{tr_msg} {msg_relax}(alpha {alpha_of(beta_cur):.3f})"
                    )

                    acq = self._build_acquisition(
                        worst_std, TT, GG, train_X, T_lin, G_lin, T_bounds, G_bounds,
                        safe_mask=safe_mask, tr_dT=tr_dT, tr_dG=tr_dG, t_now=t_now,
                        w_unc=1.0, w_wall=0.6, w_revisit=0.40, w_explore=0.70,
                    )
                    acq = self._apply_bans_to_acq(acq, T_lin, G_lin)

                    if sal_surfaces_folder is not None:
                        surface_meta.update(mode="safe", beta_cur=float(beta_cur),
                                            eff_thresh=float(tau_k), safe_frac=float(safe_frac))
                        self._save_iteration_surfaces(
                            folder=sal_surfaces_folder, phase="P2_safe", iter_display=global_iter_idx, t_now=t_now,
                            T_lin=T_lin, G_lin=G_lin, mean_now=mean_now, std_now=std_now,
                            worst_lcb=worst_lcb, acq=acq, TR_mask=TR, meta=surface_meta,
                        )

                    pick = self._argmax_cell(acq, T_lin, G_lin)
                    if pick is not None:
                        T_next, G_next = pick
                        tag = " (relaxed beta used)" if used_relax > 0 else ""
                        self.logger.info(f"  -> picking T={T_next:.1f} degC, G={G_next:.1f} ppm{tag}")
                else:
                    stopped_reason = (f"No robust-safe (T,G) at tau_k={tau_k:.2f} even after beta relaxation "
                                      f"(beta reached {beta_cur:.2f} <= beta_min={beta_min:.2f}).")
                    self.logger.info(f"Iter {iter_label}: {stopped_reason}")
                    self.logger.info(
                        f"Iter {iter_label}: SAFE MODE FAILED at tau_k={tau_k:.2f} "
                        f"even after beta relaxation (beta reached {beta_cur:.2f} <= beta_min={beta_min:.2f}); "
                        "switching to TR-GATED UNCERTAINTY fallback for this iteration."
                    )

                    # Fallback: uncertainty sampling restricted to the trust region only.
                    acq = self._build_acquisition(
                        worst_std, TT, GG, train_X, T_lin, G_lin, T_bounds, G_bounds,
                        safe_mask=TR, tr_dT=tr_dT, tr_dG=tr_dG, t_now=t_now,
                        w_unc=1.0, w_wall=0.6, w_revisit=0.30, w_explore=0.70,
                    )
                    acq = self._apply_bans_to_acq(acq, T_lin, G_lin)

                    if sal_surfaces_folder is not None:
                        surface_meta["mode"] = "tr_uncertainty_fallback"
                        self._save_iteration_surfaces(
                            folder=sal_surfaces_folder, phase="P2_fallback", iter_display=global_iter_idx, t_now=t_now,
                            T_lin=T_lin, G_lin=G_lin, mean_now=mean_now, std_now=std_now,
                            worst_lcb=None, acq=acq, TR_mask=TR, meta=surface_meta,
                        )

                    pick = self._argmax_cell(acq, T_lin, G_lin)
                    if pick is not None:
                        T_next, G_next = pick
                        self.logger.info(
                            f"Iter {iter_label}: PURE-UNCERTAINTY FALLBACK at tau_k={tau_k:.3f} -> "
                            f"picking T={T_next:.1f} degC, G={G_next:.1f} ppm"
                        )

            if pick is None:
                stopped_reason = "All candidate cells are permanently banned."
                self.logger.warning(f"[BAN] {stopped_reason} Stopping campaign early.")
                break

            t_mean, t_std, t_p05, t_p50, t_p95 = self._time_window_stats(t_now, offsets)
            self.logger.info(
                f"  [TimeWindow] T={T_next:.1f} degC, G={G_next:.1f} ppm | "
                f"offsets: {offsets[0].item():.1f}–{offsets[-1].item():.1f} min, M={int(offsets.numel())} | "
                f"center {t_mean:.2f} min (sigma {t_std:.2f}); p5–p95: {t_p05:.2f}–{t_p95:.2f} "
                f"(median {t_p50:.2f})"
            )

            t_actual, raw, _ = self._run_experiment(T_next, G_next, t_now)
            if not self._is_valid_measurement(raw, "P2", T_next, G_next):
                self._banned_tg.add((T_next, G_next))
                self.logger.warning(f"[BAN] Permanently banned (T={T_next:.1f}, G={G_next:.1f}) due to invalid measurement.")
                if register_invalid("Phase 2"):
                    break
                continue
            seq_invalid = 0

            n_trials += 1
            unsafe_p1 = raw < tau_start
            unsafe_tau = raw < tau_k
            if unsafe_p1:
                n_viol_p1 += 1
            if unsafe_tau:
                n_viol_tau += 1

            self.logger.info(
                f"  [Measure] R_meas={raw:.2f} | "
                f"vs Phase-1 bar ({tau_start:.1f}): {'UNSAFE' if unsafe_p1 else 'SAFE'}; "
                f"vs current tau_k={tau_k:.1f}: {'UNSAFE' if unsafe_tau else 'SAFE'}"
            )

            self._update_duration_stats(max(0.0, t_actual - t_now))

            train_X, train_Y = self._append(train_X, train_Y, t_actual, T_next, G_next, raw)
            gp_post = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
            self.save_gp(gp_post, train_X, train_Y, iter_num=global_iter_idx, parent_folder=sal_models_folder)
            global_iter_idx += 1

        final_gp = self.train_gp(train_X, train_Y, meas_noise_std=meas_noise_std)
        assert int(train_X.shape[0]) - initial_n == n_trials, "Bookkeeping mismatch in post-seed counts."

        self.logger.info("\n=== Phase 2 (exp-threshold w/ TR-gated safe mode + pure-uncertainty tail) summary ===")
        self.logger.info(f"Total sampled (P2): {n_trials}")
        self.logger.info(
            f"MEASURED < Phase-1 threshold ({tau_start:.1f}): {n_viol_p1}/{n_trials}; "
            f"MEASURED < current tau_k at execution: {n_viol_tau}/{n_trials}; "
            f"invalid measurements skipped (total): {self.invalid_count}"
        )
        if stopped_reason is not None:
            self.logger.info(f"Stopped early: {stopped_reason}")

        return train_X, train_Y, final_gp
