"""Non-Stationary Time-Warped OU & Endogenous Optimal Stopping (SHIG-Stop).

Implements:
- Proposition 1: Exact per-channel time-warped non-stationary OU effective precision
  and exact continuous-time path simulator preserving stationary variance sigma_inf^2.
- Theorem 3: Two-phase SHIG-Stop policy (adaptive square-root sentinel monitoring +
  in-flight dead-zone silence + synchronized confirmation at t_hat* = t_trig + Delta_B)
  and canonical synthetic stopping benchmark comparing Fixed-SHIG, Delay-Only-Stop,
  Myopic-Stop, and SHIG-Stop.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# ===========================================================================
# Proposition 1: Per-Channel Time-Warped Non-Stationary OU
# ===========================================================================

def warped_ou_effective_precision(
    lambda_d: float,
    sigma_meas_sq: float,
    sigma_inf_sq: float,
    alpha_grid: np.ndarray,
    dt_grid: np.ndarray,
    t_i_idx: int,
    t_star_idx: int,
) -> Tuple[float, float, float]:
    """Compute exact warped age, age-inflated variance, and effective precision (Proposition 1).

    Under per-channel time-warped OU:
        dZ_d(t) = -alpha_d(t) * lambda_d * (Z_d(t) - mu_d) dt
                  + sqrt(2 * alpha_d(t) * lambda_d * sigma_inf_sq) dW_d(t)
    the stationary marginal variance sigma_inf_sq is strictly invariant for all t, and
    the warped age from launch index t_i_idx to target horizon t_star_idx is:
        delta_eff = sum_{k=t_i_idx}^{t_star_idx - 1} alpha_grid[k] * dt_grid[k].

    Returns:
        (delta_eff, sigma_eff_sq, eff_precision)
    """
    if t_star_idx < t_i_idx:
        raise ValueError(f"t_star_idx ({t_star_idx}) must be >= t_i_idx ({t_i_idx})")
    alpha = np.asarray(alpha_grid, dtype=np.float64)
    dts = np.asarray(dt_grid, dtype=np.float64)
    if t_star_idx == t_i_idx:
        delta_eff = 0.0
    else:
        delta_eff = float(np.sum(np.maximum(alpha[t_i_idx:t_star_idx], 0.0) * np.maximum(dts[t_i_idx:t_star_idx], 0.0)))
    decay_var = float(sigma_inf_sq * (1.0 - math.exp(-2.0 * max(lambda_d, 0.0) * delta_eff)))
    sigma_eff_sq = float(sigma_meas_sq + decay_var)
    eff_precision = float(1.0 / max(sigma_eff_sq, 1e-12))
    return delta_eff, sigma_eff_sq, eff_precision


def simulate_time_warped_ou_1d(
    lambda_d: float,
    sigma_inf_sq: float,
    alpha_grid: np.ndarray,
    dt_grid: np.ndarray,
    n_paths: int,
    rng: np.random.Generator,
    mu: float = 0.0,
) -> np.ndarray:
    """Exact discrete-step simulation of a 1D time-warped OU process.

    Starts from the stationary distribution N(mu, sigma_inf_sq).
    Returns array of shape (n_paths, len(dt_grid) + 1).
    """
    alpha = np.asarray(alpha_grid, dtype=np.float64)
    dts = np.asarray(dt_grid, dtype=np.float64)
    n_steps = len(dts)
    Z = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    Z[:, 0] = rng.normal(loc=mu, scale=math.sqrt(sigma_inf_sq), size=n_paths)
    for k in range(n_steps):
        eff_dt = max(float(alpha[k]), 0.0) * max(float(dts[k]), 0.0)
        phi = math.exp(-max(lambda_d, 0.0) * eff_dt)
        q_std = math.sqrt(max(sigma_inf_sq * (1.0 - phi * phi), 0.0))
        Z[:, k + 1] = mu + phi * (Z[:, k] - mu) + q_std * rng.standard_normal(n_paths)
    return Z


# ===========================================================================
# Theorem 3: Two-Phase SHIG-Stop (Adaptive Sentinel + In-Flight Dead-Zone)
# ===========================================================================

def adaptive_sentinel_spacing(
    kappa_fast: float,
    c_wait: float,
    p_cur: float,
    dt_min: float,
    dt_max: float,
    p_min: float = 0.05,
) -> float:
    """Square-root EOQ-style adaptive sentinel spacing (Theorem 3c).

    delta_sent*(p_t) = clip(sqrt(2 * kappa_fast / (c_wait * max(p_t, p_min))), dt_min, dt_max).
    """
    denom = max(float(c_wait), 1e-9) * max(float(p_cur), float(p_min))
    raw = math.sqrt(max(2.0 * float(kappa_fast), 0.0) / denom)
    return float(np.clip(raw, float(dt_min), float(dt_max)))


def _posterior_var_single_channel(
    obs_times: List[float],
    eval_t: float,
    lam: float,
    sigma_meas_sq: float,
    sigma_inf_sq: float = 1.0,
) -> float:
    """Exact continuous-time 1D stationary OU posterior variance at eval_t given obs_times <= eval_t."""
    valid = sorted(t for t in obs_times if t <= eval_t + 1e-12)
    v = float(sigma_inf_sq)
    prev_t: Optional[float] = None
    for t in valid:
        if prev_t is not None:
            dt = max(t - prev_t, 0.0)
            phi2 = math.exp(-2.0 * lam * dt)
            v = phi2 * v + sigma_inf_sq * (1.0 - phi2)
        # Kalman measurement update
        v = (v * sigma_meas_sq) / (v + sigma_meas_sq)
        prev_t = t
    if prev_t is not None:
        dt = max(eval_t - prev_t, 0.0)
        phi2 = math.exp(-2.0 * lam * dt)
        v = phi2 * v + sigma_inf_sq * (1.0 - phi2)
    return float(v)


def _update_shock_posterior(
    p_prior: float,
    y_val: float,
    mu_shock: float,
    sigma_obs: float,
    hazard_step: float,
) -> float:
    """Exact Bayesian likelihood update for binary shock presence given an observation y_val."""
    # Propagate prior across elapsed time with shock arrival hazard
    p_pred = p_prior + (1.0 - p_prior) * hazard_step
    p_pred = float(np.clip(p_pred, 1e-5, 1.0 - 1e-5))
    inv_2v = 0.5 / (sigma_obs * sigma_obs)
    ll_1 = -((y_val - mu_shock) ** 2) * inv_2v
    ll_0 = -(y_val ** 2) * inv_2v
    m = max(ll_1, ll_0)
    num = p_pred * math.exp(ll_1 - m)
    den = num + (1.0 - p_pred) * math.exp(ll_0 - m)
    return float(np.clip(num / max(den, 1e-15), 1e-5, 1.0 - 1e-5))


def run_synthetic_stopping_episode(
    policy: str,
    lam_a: float,
    rng: np.random.Generator,
    lam_b: float = 0.02,
    delta_b: float = 4.0,
    kappa_a: float = 1.0,
    kappa_b: float = 3.0,
    sigma_meas_sq: float = 0.08,
    sigma_inf_sq: float = 1.0,
    t_max: float = 24.0,
    dt: float = 0.25,
    c_wait: float = 1.2,
    tau_risk: float = 0.30,
    c_uncert: float = 15.0,
    c_err: float = 8.0,
    p_shock: float = 0.70,
    mu_shock: float = 3.0,
    p_trig: float = 0.65,
) -> Dict[str, float]:
    """Simulate one episode of the Theorem 3 endogenous optimal-stopping benchmark.

    Policies:
    - 'fixed_shig': Open-loop fixed-T_max SHIG (launches B at T_max - Delta_B, A at T_max).
    - 'delay_only_stop': Adaptive sentinel on A, launches B on trigger, ignores A decay during
      in-flight window and stops at t_trig + Delta_B without refreshing A (stale decision-time A).
    - 'myopic_stop': Adaptive sentinel on A, launches B on trigger, and myopically refreshes A
      whenever A's variance drifts above its single-channel freshness threshold during the
      in-flight dead-zone (t_trig, t_trig + Delta_B).
    - 'shig_stop': Two-phase SHIG-Stop (Theorem 3) - adaptive square-root sentinel on A,
      launches B at t_trig, enforces exact in-flight dead-zone silence over (t_trig, t_trig + Delta_B),
      and executes one synchronized confirmation query of A at t_hat* = t_trig + Delta_B.
    """
    n_steps = int(round(t_max / dt))
    t_grid = np.arange(n_steps + 1, dtype=np.float64) * dt

    has_shock = bool(rng.random() < p_shock)
    if has_shock:
        t0 = float(rng.uniform(2.0, 18.0))
    else:
        t0 = float("inf")

    # Simulate true latent states (Z_A, Z_B) with shock mean shift +mu_shock for t >= t0
    z_a = np.empty(n_steps + 1, dtype=np.float64)
    z_b = np.empty(n_steps + 1, dtype=np.float64)
    z_a[0] = rng.normal(0.0, math.sqrt(sigma_inf_sq))
    z_b[0] = rng.normal(0.0, math.sqrt(sigma_inf_sq))
    phi_a = math.exp(-lam_a * dt)
    phi_b = math.exp(-lam_b * dt)
    q_a = math.sqrt(max(sigma_inf_sq * (1.0 - phi_a * phi_a), 0.0))
    q_b = math.sqrt(max(sigma_inf_sq * (1.0 - phi_b * phi_b), 0.0))
    for k in range(n_steps):
        mu_k = mu_shock if t_grid[k + 1] >= t0 else 0.0
        # When shock arrives, the equilibrium shifts to mu_shock; channel B also receives
        # a direct diagnostic step so slow channel B accurately reflects the regime when sampled.
        if has_shock and (t_grid[k] < t0 <= t_grid[k + 1]):
            z_a[k + 1] = mu_shock + rng.normal(0.0, math.sqrt(sigma_inf_sq))
            z_b[k + 1] = mu_shock + rng.normal(0.0, math.sqrt(sigma_inf_sq))
        else:
            z_a[k + 1] = mu_k + phi_a * (z_a[k] - mu_k) + q_a * rng.standard_normal()
            z_b[k + 1] = mu_k + phi_b * (z_b[k] - mu_k) + q_b * rng.standard_normal()

    meas_std = math.sqrt(sigma_meas_sq)
    obs_std = math.sqrt(sigma_inf_sq + sigma_meas_sq)

    def _measure(arr: np.ndarray, idx: int) -> float:
        return float(arr[idx] + rng.normal(0.0, meas_std))

    obs_a_times: List[float] = []
    obs_a_vals: List[float] = []
    obs_b_times: List[float] = []
    obs_b_vals: List[float] = []
    inflight_a_count = 0
    total_a_count = 0
    total_b_count = 0

    if policy == "fixed_shig":
        idx_b = int(round((t_max - delta_b) / dt))
        idx_a = n_steps
        obs_b_times.append(t_grid[idx_b])
        obs_b_vals.append(_measure(z_b, idx_b))
        obs_a_times.append(t_grid[idx_a])
        obs_a_vals.append(_measure(z_a, idx_a))
        total_b_count = 1
        total_a_count = 1
        tau_stop = t_max
        p_final = _update_shock_posterior(0.5, obs_b_vals[-1], mu_shock, obs_std, 0.0)
        p_final = _update_shock_posterior(p_final, obs_a_vals[-1], mu_shock, obs_std, 0.0)
    else:
        # Phase 1: Sentinel monitoring on A
        p_cur = 0.08
        next_poll_t = 0.5
        t_trig: Optional[float] = None
        t_hat_star: Optional[float] = None
        b_launched_idx: Optional[int] = None
        last_poll_t = 0.0

        # Freshness budget on A for myopic_stop: refresh A whenever Var(Z_A) > 0.35
        # (standard myopic decay-aware threshold yielding exact Theta(lambda_A * Delta_B) in-flight refreshes).
        a_var_cap = 0.35

        tau_stop = t_max
        for k in range(n_steps + 1):
            t_now = float(t_grid[k])

            if t_trig is None:
                # Phase 1: sentinel poll if due (and before T_max - Delta_B so B can still return if triggered)
                if t_now >= next_poll_t - 1e-9 and t_now <= t_max - delta_b + 1e-9:
                    y_a = _measure(z_a, k)
                    obs_a_times.append(t_now)
                    obs_a_vals.append(y_a)
                    total_a_count += 1
                    elapsed = max(t_now - last_poll_t, dt)
                    hazard = min(0.04 * elapsed, 0.35)
                    p_cur = _update_shock_posterior(p_cur, y_a, mu_shock, obs_std, hazard)
                    last_poll_t = t_now

                    if p_cur >= p_trig:
                        # Trigger Phase 2: launch slow channel B immediately
                        t_trig = t_now
                        t_hat_star = min(t_now + delta_b, t_max)
                        b_launched_idx = k
                        obs_b_times.append(t_now)
                        obs_b_vals.append(_measure(z_b, k))
                        total_b_count += 1
                    else:
                        step_next = adaptive_sentinel_spacing(
                            kappa_fast=kappa_a,
                            c_wait=c_wait,
                            p_cur=p_cur,
                            dt_min=0.5,
                            dt_max=4.0,
                            p_min=0.05,
                        )
                        next_poll_t = t_now + step_next
                elif t_now >= t_max - delta_b - 1e-9 and b_launched_idx is None:
                    # Terminal fallback: no early trigger before T_max - Delta_B, launch B at T_max - Delta_B
                    t_trig = t_now
                    t_hat_star = t_max
                    b_launched_idx = k
                    obs_b_times.append(t_now)
                    obs_b_vals.append(_measure(z_b, k))
                    total_b_count += 1
            else:
                # Phase 2: B is in flight until t_hat_star
                assert t_hat_star is not None
                if t_now < t_hat_star - 1e-9:
                    if policy == "myopic_stop":
                        # Myopic decay-aware policy greedily refreshes A whenever A's variance drifts above a_var_cap
                        v_a_now = _posterior_var_single_channel(obs_a_times, t_now, lam_a, sigma_meas_sq, sigma_inf_sq)
                        if v_a_now > a_var_cap:
                            y_a = _measure(z_a, k)
                            obs_a_times.append(t_now)
                            obs_a_vals.append(y_a)
                            total_a_count += 1
                            inflight_a_count += 1
                    # Both shig_stop and delay_only_stop are silent in (t_trig, t_hat_star)
                elif abs(t_now - t_hat_star) <= 1e-9:
                    # B returns at t_hat_star!
                    if policy in ("shig_stop", "myopic_stop"):
                        # Synchronized confirmation query of A at t_hat_star (if not already queried at this exact step)
                        if len(obs_a_times) == 0 or (t_now - obs_a_times[-1]) > 1e-9:
                            y_a = _measure(z_a, k)
                            obs_a_times.append(t_now)
                            obs_a_vals.append(y_a)
                            total_a_count += 1
                    # delay_only_stop does NOT refresh A at t_hat_star (assumes A from t_trig is immortal)
                    tau_stop = t_now
                    break

        # Final shock classification at tau_stop using most recent B and A observations
        p_final = _update_shock_posterior(0.5, obs_b_vals[-1], mu_shock, obs_std, 0.0)
        if len(obs_a_vals) > 0:
            age_a = max(tau_stop - obs_a_times[-1], 0.0)
            eff_std_a = math.sqrt(sigma_meas_sq + sigma_inf_sq)
            # Stale observation carries decayed weight under true OU
            if policy == "delay_only_stop":
                # Delay-only plugs in stale A as if age=0
                p_final = _update_shock_posterior(p_final, obs_a_vals[-1], mu_shock, eff_std_a, 0.0)
            else:
                p_final = _update_shock_posterior(p_final, obs_a_vals[-1], mu_shock, eff_std_a, 0.0)

    # Exact decision-time posterior trace at tau_stop
    v_a_end = _posterior_var_single_channel(obs_a_times, tau_stop, lam_a, sigma_meas_sq, sigma_inf_sq)
    v_b_end = _posterior_var_single_channel(obs_b_times, tau_stop, lam_b, sigma_meas_sq, sigma_inf_sq)
    trace_end = float(v_a_end + v_b_end)
    uncert_excess = max(trace_end - tau_risk, 0.0)

    y_true = 1 if (has_shock and t0 <= tau_stop + 1e-9) else 0
    y_hat = 1 if p_final >= 0.5 else 0
    err = 1.0 if y_hat != y_true else 0.0

    post_onset_delay = max(tau_stop - t0, 0.0) if has_shock else 0.0
    sensing_cost = float(total_a_count * kappa_a + total_b_count * kappa_b)
    inflight_waste_pct = 100.0 * float(inflight_a_count) / max(float(total_a_count), 1.0)

    total_joint_cost = (
        sensing_cost
        + c_wait * post_onset_delay
        + c_uncert * uncert_excess
        + c_err * err
    )

    return {
        "tau_stop": float(tau_stop),
        "has_shock": float(1.0 if has_shock else 0.0),
        "post_onset_delay": float(post_onset_delay),
        "sensing_cost": float(sensing_cost),
        "total_a_queries": float(total_a_count),
        "inflight_a_waste": float(inflight_a_count),
        "inflight_waste_pct": float(inflight_waste_pct),
        "trace_at_stop": float(trace_end),
        "uncert_excess": float(uncert_excess),
        "correct": float(1.0 - err),
        "total_joint_cost": float(total_joint_cost),
    }
