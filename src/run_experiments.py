"""Suites 2 & 3 Active-Sensing Experiments (De-Slopped, Zero Fake Delays, Real eICU Turnaround).

Benchmarks (4 datasets, 7 ID/OOD test splits):
- Suite 2: UCI Air Quality (1h grid, 0..6h, MOX microsensors vs. reference chemiluminescence analyzers)
- Suite 3A: PhysioNet eICU Demo v2.0.1 (185 US hospitals, 30-min grid 0.5..12h, Non-South ID -> South OOD)
- Suite 3B: PhysioNet Challenge 2012 (12,000 stays, native 1h grid 1..48h, Medical ID -> Surgical OOD)
- Suite 3C: PhysioNet Sepsis 2019 (19,365 stays, native 1h grid 1..36h, Unit 1 ID -> Unit 2 OOD)

Generates:
- results/suite2_telemetry.json
- results/suite3_icu.json
- results/strict_real_chart_audit.json (Zero-imputation true-timestamp EHR replay + mask-only check)
- results/data_quality_audit.json (zero-leakage audit across all 4 datasets)
- results/latency_ablation.json (wall-clock p50/p95 latencies)
"""

from __future__ import annotations

import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message=".*iprint.*")

import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.ou_processes import OUParams, joint_horizon_cov
from src.real_data import (
    load_challenge2012_active,
    load_eicu_multihospital,
    load_sepsis2019_active,
    load_uci_air_quality,
)
from src.shig import (
    EmpiricalOUModel,
    SHIGTabularEngine,
    TurnaroundDist,
    _latest_feasible_launch,
    _parse_jit_quantile_policy,
    _transform_values,
    eddi_select_and_predict,
    fit_empirical_ou_params,
    rl_ppo_select,
    train_eddi_baseline,
    train_rl_ppo_baseline,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


# ===========================================================================
# 1. Calibrated Horizon Classifier Wrapper & Causal Lookup
# ===========================================================================

class PlattCalibratedClf:
    """Wrap any binary classifier with Platt sigmoid calibration fit strictly on calibration split."""

    def __init__(self, base_clf: object) -> None:
        self.base_clf = base_clf
        self.cal_lr = LogisticRegression(C=10.0)
        self._is_cal = False

    def fit_cal(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "PlattCalibratedClf":
        p_raw = np.asarray(self.base_clf.predict_proba(X_cal)[:, 1], dtype=np.float64)
        p_raw = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        logits = np.log(p_raw / (1.0 - p_raw))[:, None]
        self.cal_lr.fit(logits, y_cal)
        self._is_cal = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(self.base_clf.predict_proba(X)[:, 1], dtype=np.float64)
        p_raw = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        if not self._is_cal:
            return np.stack([1.0 - p_raw, p_raw], axis=1)
        logits = np.log(p_raw / (1.0 - p_raw))[:, None]
        return self.cal_lr.predict_proba(logits)


def _build_causal_episode_views(
    X_traj: np.ndarray,
    ou_model: EmpiricalOUModel,
    time_grid: np.ndarray,
    is_dense: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal F_t-measurable query views (ZERO future s > t lookahead, ZERO cross-channel leakage).

    - Z_raw: (N, T, D) standardized raw values (NaN preserved).
    - Z_query: (N, T, D) strictly channel-isolated causal query state at each time_grid[s]:
        * is_dense=True (UCI Air Quality): exact raw value if observed, else forward-only <=2-step hold.
        * is_dense=False (ICU EHR): strictly channel-isolated 1D per-channel causal continuous-time OU filter.
    """
    Z_raw = _transform_values(
        X_traj, ou_model.log_mask, ou_model.clip_low, ou_model.clip_high, ou_model.means, ou_model.stds
    )
    N, T, D = Z_raw.shape
    t_g = np.asarray(time_grid, dtype=np.float64)

    if is_dense:
        Z_query = Z_raw.copy()
        for i in range(N):
            for d in range(D):
                last_v = np.nan
                gap = 0
                for s in range(T):
                    v = Z_raw[i, s, d]
                    if np.isfinite(v):
                        last_v = float(v)
                        gap = 0
                    elif gap < 2 and np.isfinite(last_v):
                        Z_query[i, s, d] = last_v
                        gap += 1
        return Z_raw, Z_query

    params = ou_model.ou_params
    P_inf = np.asarray(params.P_inf, dtype=np.float64)
    R_diag = np.asarray(params.sigma_meas ** 2, dtype=np.float64)
    lams = np.asarray(ou_model.lambdas, dtype=np.float64)

    Z_query = np.zeros((N, T, D), dtype=np.float64)
    for d in range(D):
        p_dd = float(P_inf[d, d])
        r_d = float(R_diag[d])
        lam_d = float(lams[d])
        m = np.zeros(N, dtype=np.float64)
        v = np.full(N, p_dd, dtype=np.float64)
        for s in range(T):
            if s > 0:
                dt = max(float(t_g[s] - t_g[s - 1]), 1e-6)
                phi = float(np.exp(-lam_d * dt))
                m = phi * m
                v = (phi * phi) * v + p_dd * (1.0 - phi * phi)
            col = Z_raw[:, s, d]
            fin = np.isfinite(col)
            if np.any(fin):
                k = v[fin] / (v[fin] + r_d)
                m[fin] = m[fin] + k * (col[fin] - m[fin])
                v[fin] = (1.0 - k) * v[fin]
            out_s = m.copy()
            out_s[fin] = col[fin]
            Z_query[:, s, d] = out_s
    return Z_raw, Z_query


def _build_strict_real_lookup(Z_raw: np.ndarray, T_obs: np.ndarray, time_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build ZERO-IMPUTATION causal lookup (Z_real_val, Z_real_time) carrying ONLY real recorded draws.

    For each (i, s, d): returns the latest actual clinician measurement at s' <= s and its TRUE
    physical measurement timestamp T_obs[i, s', d] <= time_grid[s], or (NaN, NaN) if never charted.
    """
    N, T, D = Z_raw.shape
    val_out = np.full((N, T, D), np.nan, dtype=np.float64)
    time_out = np.full((N, T, D), np.nan, dtype=np.float64)
    for i in range(N):
        for d in range(D):
            last_v = np.nan
            last_t = np.nan
            for s in range(T):
                v = Z_raw[i, s, d]
                if np.isfinite(v):
                    last_v = float(v)
                    ts = float(T_obs[i, s, d]) if (T_obs is not None and np.isfinite(T_obs[i, s, d])) else float(time_grid[s])
                    last_t = min(ts, float(time_grid[s]))
                val_out[i, s, d] = last_v
                time_out[i, s, d] = last_t
    return val_out, time_out


def _ou_impute_horizon_matrix(
    Z_raw: np.ndarray,
    ou_model: EmpiricalOUModel,
    time_grid: np.ndarray,
    t_star: float,
) -> np.ndarray:
    """Compute exact OU posterior mean E[Z_{t*} | Z_raw[0..T-1]] for training/cal classifiers (zero label leakage)."""
    N, T, D = Z_raw.shape
    params = ou_model.ou_params
    out = np.zeros((N, D), dtype=np.float32)
    for i in range(N):
        deliv: List[Tuple[int, float, float]] = []
        for d in range(D):
            obs_t = np.where(np.isfinite(Z_raw[i, :, d]))[0]
            if len(obs_t) > 0:
                last_s = int(obs_t[-1])
                deliv.append((d, float(time_grid[last_s]), float(Z_raw[i, last_s, d])))
        if deliv:
            res = joint_horizon_cov(params, [], t_star, delivered_obs=deliv)
            out[i] = np.asarray(res["mean_star"], dtype=np.float32)
    return out


def _stratified_subsample_indices(y: np.ndarray, max_n: int, seed: int = 2027) -> np.ndarray:
    if len(y) <= max_n:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        take = max(1, int(round(max_n * len(idx) / len(y))))
        chosen.extend(rng.choice(idx, size=min(take, len(idx)), replace=False).tolist())
    return np.array(sorted(chosen[:max_n]), dtype=np.int64)


# ===========================================================================
# 2. Statistical Metrics, ECE, Bootstrap CIs, & Wilcoxon P-Values
# ===========================================================================

def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (y_prob >= bins[b]) & (y_prob <= bins[b + 1])
        else:
            m = (y_prob >= bins[b]) & (y_prob < bins[b + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def _bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    costs: np.ndarray,
    waste_rates: np.ndarray,
    late_rates: np.ndarray,
    decay_rates: np.ndarray,
    n_boot: int = 300,
    seed: int = 2027,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    brier = float(brier_score_loss(y_true, y_prob))
    ece = _compute_ece(y_true, y_prob)

    aurocs, briers = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        pb = y_prob[idx]
        aurocs.append(float(roc_auc_score(yb, pb)))
        briers.append(float(brier_score_loss(yb, pb)))

    return {
        "auroc": auroc,
        "auroc_ci": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))] if aurocs else [auroc, auroc],
        "brier": brier,
        "brier_ci": [float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))] if briers else [brier, brier],
        "ece": ece,
        "cost_mean": float(np.mean(costs)),
        "premature_rate_mean": float(np.mean(waste_rates)),
        "waste_rate_mean": float(np.mean(waste_rates)),
        "late_rate_mean": float(np.mean(late_rates)),
        "decay_waste_rate_mean": float(np.mean(decay_rates)),
    }


def _paired_wilcoxon_brier(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> float:
    loss_a = (p_a - y_true) ** 2
    loss_b = (p_b - y_true) ** 2
    diff = loss_a - loss_b
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        _, pval = wilcoxon(loss_a, loss_b, alternative="two-sided")
        return float(pval)
    except Exception:
        return 1.0


def _paired_bootstrap_auroc_p(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 500,
    seed: int = 2027,
) -> float:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(float(roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])))
    if not diffs:
        return 1.0
    arr = np.asarray(diffs, dtype=np.float64)
    return float(min(1.0, 2.0 * min(float(np.mean(arr >= 0.0)), float(np.mean(arr <= 0.0)))))


# ===========================================================================
# 3. Batched Active-Sensing Evaluation Engine (CRN Stochastic TATs + Strict Real Mode)
# ===========================================================================

def _score_final_posteriors(
    engine: SHIGTabularEngine,
    deliv_lists: List[List[Tuple[int, float, float]]],
    t_star: float,
    chunk_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact OU-tempered posterior probs AND naive stale-plug-in probs at t*."""
    N = len(deliv_lists)
    D = engine.D
    means = np.zeros((N, D), dtype=np.float64)
    covs = np.zeros((N, D, D), dtype=np.float64)
    naive_x = np.zeros((N, D), dtype=np.float32)

    for i, deliv in enumerate(deliv_lists):
        res = joint_horizon_cov(engine.params, [], t_star, delivered_obs=deliv)
        means[i] = np.asarray(res["mean_star"], dtype=np.float64)
        covs[i] = np.asarray(res["cov_star_given_D"], dtype=np.float64)
        latest_t: Dict[int, float] = {}
        for (d, t_o, val) in deliv:
            if d not in latest_t or t_o >= latest_t[d]:
                latest_t[d] = t_o
                naive_x[i, d] = float(val)

    p_tempered = np.zeros(N, dtype=np.float64)
    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        pm, _, _ = engine.predict_from_posteriors_batch(means[start:end], covs[start:end])
        p_tempered[start:end] = pm

    p_naive = np.asarray(engine.clf.predict_proba(naive_x)[:, 1], dtype=np.float64)
    return np.clip(p_tempered, 1e-5, 1.0 - 1e-5), np.clip(p_naive, 1e-5, 1.0 - 1e-5)


def precompute_hindsight_losses(
    engine: SHIGTabularEngine,
    Z_query: np.ndarray,
    y_true: np.ndarray,
    time_grid: np.ndarray,
    t_star: float,
    chunk_size: int = 128,
) -> np.ndarray:
    """Batch-precompute (D,) cohort-level channel losses at optimal Hazard-Decay launch times."""
    N, _, D = Z_query.shape
    params = engine.params
    p_prior = float(np.clip(np.mean(y_true), 1e-4, 1.0 - 1e-4))
    prior_loss = -(y_true * np.log(p_prior) + (1.0 - y_true) * np.log(1.0 - p_prior))
    losses = np.repeat(prior_loss[:, None], D, axis=1)
    pairs: List[Tuple[int, int]] = []
    means_l: List[np.ndarray] = []
    covs_l: List[np.ndarray] = []
    p90_d = engine.tat_dist.p90s()

    for d in range(D):
        tl = _latest_feasible_launch(float(time_grid[0]), t_star, float(p90_d[d]), time_grid)
        if tl is None:
            continue
        l_idx = int(np.argmin(np.abs(time_grid - tl)))
        for i in range(N):
            val = Z_query[i, l_idx, d]
            if np.isfinite(val):
                res_d = joint_horizon_cov(params, [], t_star, delivered_obs=[(d, float(tl), float(val))])
                pairs.append((i, d))
                means_l.append(np.asarray(res_d["mean_star"], dtype=np.float64))
                covs_l.append(np.asarray(res_d["cov_star_given_D"], dtype=np.float64))

    if not pairs:
        return np.mean(losses, axis=0)
    means_arr = np.stack(means_l, axis=0)
    covs_arr = np.stack(covs_l, axis=0)
    probs = np.zeros(len(pairs), dtype=np.float64)
    for st in range(0, len(pairs), chunk_size):
        en = min(len(pairs), st + chunk_size)
        pm, _, _ = engine.predict_from_posteriors_batch(means_arr[st:en], covs_arr[st:en])
        probs[st:en] = pm
    for k, (i, d) in enumerate(pairs):
        p = float(probs[k])
        losses[i, d] = -(y_true[i] * np.log(p) + (1.0 - y_true[i]) * np.log(1.0 - p))
    return np.mean(losses, axis=0)


def evaluate_policy_on_cohort(
    policy_name: str,
    engine: SHIGTabularEngine,
    Z_query: np.ndarray,
    y_true: np.ndarray,
    time_grid: np.ndarray,
    t_star: float,
    budget: float,
    realized_delays: Optional[np.ndarray] = None,
    Z_real_time: Optional[np.ndarray] = None,
    eddi_model: Optional[object] = None,
    ppo_policy: Optional[object] = None,
    hindsight_losses: Optional[np.ndarray] = None,
    chunk_size: int = 64,
    seed: int = 2027,
) -> Dict[str, object]:
    """Run active-sensing rollout across all N episodes with CRN realized turnaround delays.

    When Z_real_time is provided (Strict Real-Charted-Only Replay), each delivered observation is
    stamped with its TRUE physical draw timestamp Z_real_time[i, l_idx, d] <= t_launch (never
    pretending an older draw is fresh), and unmeasured NaN entries deliver zero observation.
    """
    N, T, D = Z_query.shape
    params = engine.params
    rng = np.random.default_rng(seed)

    if realized_delays is not None:
        r_del = np.asarray(realized_delays, dtype=np.float64)
    else:
        r_del = engine.tat_dist.sample_crn_delays(rng, N, T)

    deliv_lists: List[List[Tuple[int, float, float]]] = [[] for _ in range(N)]
    pend_lists: List[List[Tuple[int, float, float, int]]] = [[] for _ in range(N)]  # (d, launch_t, arr_t, l_idx)
    acquired_ever: List[set[int]] = [set() for _ in range(N)]
    all_launches: List[List[Tuple[int, float, float]]] = [[] for _ in range(N)]     # (d, launch_t, arr_t)
    budget_rem = np.full(N, float(budget), dtype=np.float64)
    total_cost = np.zeros(N, dtype=np.float64)

    means_ep = np.zeros((N, D), dtype=np.float64)
    covs_ep = np.zeros((N, D, D), dtype=np.float64)
    p_means_ep = np.zeros(N, dtype=np.float64)
    p_parts_ep = np.zeros((N, engine.M), dtype=np.float64)
    parts_ep = np.zeros((N, engine.M, D), dtype=np.float64)
    dirty_obs = np.ones(N, dtype=bool)
    min_cost = float(np.min(params.costs))
    med_delays = engine.tat_dist.medians()
    p90_delays = engine.tat_dist.p90s()

    def _obs_sample(ep_i: int, l_idx: int, d_ch: int, t_launch: float) -> Optional[Tuple[int, float, float]]:
        val = Z_query[ep_i, l_idx, d_ch]
        if not np.isfinite(val):
            return None
        if Z_real_time is not None:
            rt = Z_real_time[ep_i, l_idx, d_ch]
            if not np.isfinite(rt):
                return None
            t_stamp = float(min(rt, t_launch))
        else:
            t_stamp = float(t_launch)
        return (d_ch, t_stamp, float(val))

    pol = "static_immortal" if policy_name == "early_immortal" else policy_name
    jit_spec = _parse_jit_quantile_policy(pol)
    engine_pols = (
        "shig_hgb", "shig_pfn", "shig_hgb_openloop", "shig_pfn_openloop",
        "static_immortal", "delay_only", "jit_median", "jit_median_ou", "jit_p90", "decay_only",
    )
    is_engine_pol = (pol in engine_pols) or (jit_spec is not None)
    jit_q_delays = (
        np.array([engine.tat_dist.quantile(d, jit_spec[0]) for d in range(D)], dtype=np.float64)
        if jit_spec is not None
        else None
    )

    # Precompute EDDI JIT-Median deadlines per channel
    eddi_jit_deadlines = np.array([
        (_latest_feasible_launch(float(time_grid[0]), t_star, float(med_delays[d]), time_grid) or -1.0)
        for d in range(D)
    ], dtype=np.float64)

    for s_idx, t_now in enumerate(time_grid):
        t_now = float(t_now)
        # 1. Deliver pending orders arriving by t_now
        for i in range(N):
            if not pend_lists[i]:
                continue
            still = []
            for (dp, tlp, arrp, l_idx) in pend_lists[i]:
                if arrp <= t_now + 1e-9:
                    obs = _obs_sample(i, l_idx, dp, tlp)
                    if obs is not None:
                        deliv_lists[i].append(obs)
                    dirty_obs[i] = True
                else:
                    still.append((dp, tlp, arrp, l_idx))
            pend_lists[i] = still

        if budget <= 1e-9:
            continue

        # 2. Select actions
        if is_engine_pol:
            if pol in ("shig_hgb", "shig_pfn", "shig_hgb_openloop", "shig_pfn_openloop"):
                step_min_cost = min_cost
            elif jit_spec is not None and jit_q_delays is not None:
                fc = [float(params.costs[d]) for d in range(D) if t_now + jit_q_delays[d] <= t_star + 1e-9]
                if not fc:
                    continue
                step_min_cost = min(fc)
            else:
                step_min_cost = min_cost

            active_idx = [i for i in range(N) if budget_rem[i] >= step_min_cost - 1e-9]
            if active_idx:
                if pol == "static_immortal":
                    params_pol = engine._immortal_static_params
                    t_pol_star = t_now
                elif pol == "delay_only":
                    params_pol = engine._immortal_delay_params
                    t_pol_star = t_star
                elif jit_spec is not None:
                    params_pol = engine._get_jit_params(jit_spec[0], jit_spec[1])
                    t_pol_star = t_star
                elif pol == "decay_only":
                    params_pol = engine.params
                    t_pol_star = t_now
                    if s_idx > 0:
                        for ep_i in active_idx:
                            if len(deliv_lists[ep_i]) > 0:
                                dirty_obs[ep_i] = True
                else:
                    params_pol = engine.params
                    t_pol_star = t_star

                dirty_idx = [i for i in active_idx if dirty_obs[i]]
                if dirty_idx:
                    empty_dirty = [i for i in dirty_idx if len(deliv_lists[i]) == 0]
                    nonempty_dirty = [i for i in dirty_idx if len(deliv_lists[i]) > 0]
                    if empty_dirty:
                        res_0 = joint_horizon_cov(params_pol, [], t_pol_star, delivered_obs=[])
                        m0 = np.asarray(res_0["mean_star"], dtype=np.float64)[None, :]
                        c0 = np.asarray(res_0["cov_star_given_D"], dtype=np.float64)[None, :, :]
                        pm0, pp0, pt0 = engine.predict_from_posteriors_batch(m0, c0)
                        means_ep[empty_dirty] = m0[0]
                        covs_ep[empty_dirty] = c0[0]
                        p_means_ep[empty_dirty] = pm0[0]
                        p_parts_ep[empty_dirty] = pp0[0]
                        parts_ep[empty_dirty] = pt0[0]
                        for ep_i in empty_dirty:
                            dirty_obs[ep_i] = False
                    if nonempty_dirty:
                        means_d = np.zeros((len(nonempty_dirty), D), dtype=np.float64)
                        covs_d = np.zeros((len(nonempty_dirty), D, D), dtype=np.float64)
                        for k_i, ep_i in enumerate(nonempty_dirty):
                            res_D = joint_horizon_cov(params_pol, [], t_pol_star, delivered_obs=deliv_lists[ep_i])
                            means_d[k_i] = np.asarray(res_D["mean_star"], dtype=np.float64)
                            covs_d[k_i] = np.asarray(res_D["cov_star_given_D"], dtype=np.float64)
                        for st in range(0, len(nonempty_dirty), chunk_size):
                            en = min(len(nonempty_dirty), st + chunk_size)
                            pm, pp, pt = engine.predict_from_posteriors_batch(means_d[st:en], covs_d[st:en])
                            sub_eps = nonempty_dirty[st:en]
                            means_ep[sub_eps] = means_d[st:en]
                            covs_ep[sub_eps] = covs_d[st:en]
                            p_means_ep[sub_eps] = pm
                            p_parts_ep[sub_eps] = pp
                            parts_ep[sub_eps] = pt
                        for ep_i in nonempty_dirty:
                            dirty_obs[ep_i] = False

                empty_step_cache: Dict[Tuple, List[Tuple[int, float]]] = {}
                for ep_i in active_idx:
                    pend_s = [(dp, tlp) for (dp, tlp, _, _) in pend_lists[ep_i]]
                    if len(deliv_lists[ep_i]) == 0 and pol != "random":
                        ckey = (tuple(pend_s), tuple(sorted(acquired_ever[ep_i])), round(float(budget_rem[ep_i]), 6))
                        cached_acts = empty_step_cache.get(ckey)
                        if cached_acts is not None:
                            acts_to_launch = cached_acts
                        else:
                            acts_to_launch, _ = engine.select_actions_from_particles(
                                pol, t_now, t_star, budget_rem[ep_i], time_grid,
                                deliv_lists[ep_i], pend_s, acquired_ever[ep_i],
                                means_ep[ep_i], covs_ep[ep_i],
                                float(p_means_ep[ep_i]), p_parts_ep[ep_i], parts_ep[ep_i],
                            )
                            empty_step_cache[ckey] = acts_to_launch
                    else:
                        acts_to_launch, _ = engine.select_actions_from_particles(
                            pol, t_now, t_star, budget_rem[ep_i], time_grid,
                            deliv_lists[ep_i], pend_s, acquired_ever[ep_i],
                            means_ep[ep_i], covs_ep[ep_i],
                            float(p_means_ep[ep_i]), p_parts_ep[ep_i], parts_ep[ep_i],
                        )
                    for (ds, _) in acts_to_launch:
                        if params.costs[ds] <= budget_rem[ep_i] + 1e-9:
                            d_real = float(r_del[ep_i, s_idx, ds])
                            arr_t = t_now + d_real
                            budget_rem[ep_i] -= float(params.costs[ds])
                            total_cost[ep_i] += float(params.costs[ds])
                            acquired_ever[ep_i].add(ds)
                            all_launches[ep_i].append((ds, t_now, arr_t))
                            if d_real <= 1e-9:
                                obs = _obs_sample(ep_i, s_idx, ds, t_now)
                                if obs is not None:
                                    deliv_lists[ep_i].append(obs)
                                dirty_obs[ep_i] = True
                            else:
                                pend_lists[ep_i].append((ds, t_now, arr_t, s_idx))

        elif pol == "random":
            for i in range(N):
                if budget_rem[i] < min_cost - 1e-9:
                    continue
                pend_chs = {dp for (dp, _, _, _) in pend_lists[i]}
                feas = [
                    d for d in range(D)
                    if d not in acquired_ever[i] and d not in pend_chs
                    and params.costs[d] <= budget_rem[i] + 1e-9
                    and t_now + med_delays[d] <= t_star + 1e-9
                ]
                if feas and (rng.uniform() < 0.25 or s_idx == T - 1):
                    ds = int(rng.choice(feas))
                    d_real = float(r_del[i, s_idx, ds])
                    arr_t = t_now + d_real
                    budget_rem[i] -= float(params.costs[ds])
                    total_cost[i] += float(params.costs[ds])
                    acquired_ever[i].add(ds)
                    all_launches[i].append((ds, t_now, arr_t))
                    if d_real <= 1e-9:
                        obs = _obs_sample(i, s_idx, ds, t_now)
                        if obs is not None:
                            deliv_lists[i].append(obs)
                    else:
                        pend_lists[i].append((ds, t_now, arr_t, s_idx))

        elif pol in ("eddi", "eddi_jit"):
            assert eddi_model is not None
            # Strong EDDI-JIT baseline: launches channels selected by 150-epoch MC EDDI at their JIT-Median deadlines
            due_now = [d for d in range(D) if abs(eddi_jit_deadlines[d] - t_now) <= 1e-9] if pol == "eddi_jit" else list(range(D))
            if not due_now:
                continue
            for i in range(N):
                for _ in range(len(due_now)):
                    if budget_rem[i] < min_cost - 1e-9:
                        break
                    x_vec = np.zeros(D, dtype=np.float32)
                    m_vec = np.zeros(D, dtype=np.float32)
                    for (d_o, _, v_o) in deliv_lists[i]:
                        x_vec[d_o] = float(v_o)
                        m_vec[d_o] = 1.0
                    acts, _ = eddi_select_and_predict(
                        eddi_model, x_vec, m_vec, params.costs, budget_rem[i], acquired_ever[i],
                        n_mc=32, allowed_channels=due_now,
                    )
                    if not acts:
                        break
                    ds = acts[0][0]
                    d_real = float(r_del[i, s_idx, ds])
                    arr_t = t_now + d_real
                    budget_rem[i] -= float(params.costs[ds])
                    total_cost[i] += float(params.costs[ds])
                    acquired_ever[i].add(ds)
                    all_launches[i].append((ds, t_now, arr_t))
                    if d_real <= 1e-9:
                        obs = _obs_sample(i, s_idx, ds, t_now)
                        if obs is not None:
                            deliv_lists[i].append(obs)
                    else:
                        pend_lists[i].append((ds, t_now, arr_t, s_idx))

        elif pol == "rl_ppo":
            assert ppo_policy is not None
            for i in range(N):
                if budget_rem[i] < min_cost - 1e-9:
                    continue
                x_vec = np.zeros(D, dtype=np.float32)
                m_vec = np.zeros(D, dtype=np.float32)
                ages_vec = np.full(D, t_star, dtype=np.float32)
                for (d_o, t_o, v_o) in deliv_lists[i]:
                    x_vec[d_o] = float(v_o)
                    m_vec[d_o] = 1.0
                    ages_vec[d_o] = max(0.0, t_now - float(t_o))
                pend_s = [(dp, tlp) for (dp, tlp, _, _) in pend_lists[i]]
                acts = rl_ppo_select(
                    ppo_policy, x_vec, m_vec, ages_vec, pend_s,
                    med_delays, params.costs, t_now, t_star, budget_rem[i], budget,
                    acquired_ever=acquired_ever[i],
                )
                for (ds, _) in acts:
                    d_real = float(r_del[i, s_idx, ds])
                    arr_t = t_now + d_real
                    budget_rem[i] -= float(params.costs[ds])
                    total_cost[i] += float(params.costs[ds])
                    acquired_ever[i].add(ds)
                    all_launches[i].append((ds, t_now, arr_t))
                    if d_real <= 1e-9:
                        obs = _obs_sample(i, s_idx, ds, t_now)
                        if obs is not None:
                            deliv_lists[i].append(obs)
                    else:
                        pend_lists[i].append((ds, t_now, arr_t, s_idx))

        elif pol == "hindsight_oracle":
            pass
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

    # Cohort-level non-myopic oracle schedule at p90-buffered times
    if pol == "hindsight_oracle":
        assert hindsight_losses is not None
        mean_ch_loss = np.asarray(hindsight_losses, dtype=np.float64)
        p_ref = float(np.clip(np.mean(y_true), 1e-4, 1.0 - 1e-4))
        base_ce = -(p_ref * np.log(p_ref) + (1.0 - p_ref) * np.log(1.0 - p_ref))
        cand_rank = []
        for d in range(D):
            tl = _latest_feasible_launch(float(time_grid[0]), t_star, float(p90_delays[d]), time_grid)
            if tl is None:
                continue
            l_idx = int(np.argmin(np.abs(time_grid - tl)))
            ce_gain = max(1e-6, base_ce - float(mean_ch_loss[d]))
            cand_rank.append((ce_gain / max(float(params.costs[d]), 1e-9), d, tl, l_idx))
        cand_rank.sort(key=lambda x: x[0], reverse=True)
        oracle_sched: List[Tuple[int, float, int]] = []
        b_rem = float(budget)
        for (_, d, tl, l_idx) in cand_rank:
            if params.costs[d] <= b_rem + 1e-9:
                b_rem -= float(params.costs[d])
                oracle_sched.append((d, tl, l_idx))
        for i in range(N):
            for (d, tl, l_idx) in oracle_sched:
                d_real = float(r_del[i, l_idx, d])
                arr_t = tl + d_real
                total_cost[i] += float(params.costs[d])
                all_launches[i].append((d, tl, arr_t))
                if arr_t <= t_star + 1e-9:
                    obs = _obs_sample(i, l_idx, d, tl)
                    if obs is not None:
                        deliv_lists[i].append(obs)

    # Deliver any pending orders arriving by t_star
    for i in range(N):
        for (dp, tlp, arrp, l_idx) in pend_lists[i]:
            if arrp <= t_star + 1e-9:
                obs = _obs_sample(i, l_idx, dp, tlp)
                if obs is not None:
                    deliv_lists[i].append(obs)

    # Waste breakdown: late_rate (missed t*) + decay_waste_rate (decayed >50% before t*)
    waste_rates = np.zeros(N, dtype=np.float64)
    late_rates = np.zeros(N, dtype=np.float64)
    decay_rates = np.zeros(N, dtype=np.float64)
    for i in range(N):
        launches = all_launches[i]
        if not launches:
            continue
        late_c = 0
        dec_c = 0
        for (d, tl, arr_t) in launches:
            if arr_t > t_star + 1e-9:
                late_c += 1
            elif np.exp(-2.0 * float(engine.ou_model.lambdas[d]) * (t_star - tl)) < 0.5:
                dec_c += 1
        late_rates[i] = late_c / len(launches)
        decay_rates[i] = dec_c / len(launches)
        waste_rates[i] = (late_c + dec_c) / len(launches)

    p_tempered, p_naive = _score_final_posteriors(engine, deliv_lists, t_star, chunk_size=chunk_size)
    metrics = _bootstrap_metrics(y_true, p_tempered, total_cost, waste_rates, late_rates, decay_rates)
    metrics["naive_plugin_brier"] = float(brier_score_loss(y_true, p_naive))
    metrics["naive_plugin_ece"] = _compute_ece(y_true, p_naive)
    metrics["naive_plugin_auroc"] = float(roc_auc_score(y_true, p_naive)) if len(np.unique(y_true)) > 1 else 0.5
    metrics["probs"] = p_tempered
    metrics["probs_naive"] = p_naive
    return metrics


# ===========================================================================
# 4. Run Full Pipeline for One Real Dataset + Strict Real-Charted-Only Audit
# ===========================================================================

def _tune_particle_scale(
    policy_name: str,
    engine: SHIGTabularEngine,
    Z_query_cal: np.ndarray,
    y_cal: np.ndarray,
    time_grid: np.ndarray,
    t_star: float,
    mid_budget: float,
    crn_cal_delays: np.ndarray,
    chunk_size: int = 256,
    seed: int = 2027,
) -> float:
    sub = _stratified_subsample_indices(y_cal, max_n=120, seed=seed)
    Zq_sub = Z_query_cal[sub]
    y_sub = y_cal[sub]
    del_sub = crn_cal_delays[sub]
    best_scale = 0.45
    best_brier = 1e9
    for sc in (0.25, 0.45, 0.75, 1.0):
        engine.set_particle_scale(sc)
        ev = evaluate_policy_on_cohort(
            policy_name, engine, Zq_sub, y_sub, time_grid, t_star, budget=mid_budget,
            realized_delays=del_sub, chunk_size=chunk_size, seed=seed,
        )
        if float(ev["brier"]) < best_brier:
            best_brier = float(ev["brier"])
            best_scale = sc
    engine.set_particle_scale(best_scale)
    return best_scale


def run_dataset_benchmark(
    loader_fn,
    run_tabpfn: bool = True,
    max_test_eval: int = 450,
    seed: int = 2027,
) -> Dict[str, object]:
    """Fit OU MLE & models strictly on train/cal, audit B=0 sanity, and sweep 4 budgets with CRN TATs."""
    t_start = time.time()
    splits, meta, audit = loader_fn(seed=seed)
    name = meta["name"]
    time_grid = meta["time_grid"]
    t_star = float(meta["t_star"])
    tat_train: TurnaroundDist = meta["tat_dist"]
    tat_ood: TurnaroundDist = meta.get("tat_dist_ood", tat_train)
    print(f"\n=== [{name}] Running empirical OU MLE & full-strength baseline training ===", flush=True)

    # 1. Fit empirical continuous-time OU decay rates strictly on training trajectories
    X_mle = meta.get("X_mle_train", splits["train"]["X_traj"])
    t_mle = meta.get("time_grid_mle", time_grid)
    ou_model = fit_empirical_ou_params(
        X_mle, t_mle, meta["channel_names"],
        delays=meta["delays"], costs=meta["costs"],
        sigma_assay_sq=meta["sigma_assay_sq"], log_mask=meta["log_mask"],
        max_pair_lag=float(meta["max_pair_lag"]), min_pair_lag=float(meta["min_pair_lag"]),
        n_boot=40, seed=seed,
    )

    # 2. Build strictly causal F_t-measurable views (ZERO future lookahead, ZERO cross-channel leakage)
    is_dense = bool(meta.get("is_dense", False))
    Z_raw_tr, Z_query_tr = _build_causal_episode_views(splits["train"]["X_traj"], ou_model, time_grid, is_dense=is_dense)
    Z_raw_cal, Z_query_cal = _build_causal_episode_views(splits["cal"]["X_traj"], ou_model, time_grid, is_dense=is_dense)
    y_tr = splits["train"]["y"]
    y_cal = splits["cal"]["y"]

    X_tr_imp = _ou_impute_horizon_matrix(Z_raw_tr, ou_model, time_grid, t_star)
    X_cal_imp = _ou_impute_horizon_matrix(Z_raw_cal, ou_model, time_grid, t_star)
    full_cost = float(np.sum(meta["costs"]))
    budgets = [round(frac * full_cost, 2) for frac in (0.15, 0.35, 0.60, 0.85)]

    rng_crn = np.random.default_rng(seed + 99)
    crn_cal_delays = tat_train.sample_crn_delays(rng_crn, len(y_cal), len(time_grid))

    # 3. Fit calibrated HGB horizon predictor + cal-tuned posterior tempering scale
    hgb_base = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=25, l2_regularization=1.0, random_state=seed
    )
    hgb_base.fit(X_tr_imp, y_tr)
    hgb_clf = PlattCalibratedClf(hgb_base).fit_cal(X_cal_imp, y_cal)
    engine_hgb = SHIGTabularEngine(
        ou_model, hgb_clf, n_particles=48, n_outer_mc=16, particle_scale=0.45, tat_dist=tat_train, seed=seed
    )
    sc_hgb = _tune_particle_scale("shig_hgb", engine_hgb, Z_query_cal, y_cal, time_grid, t_star, budgets[1], crn_cal_delays, chunk_size=128, seed=seed)

    # 4. Fit zero-training TabPFN-v2 horizon predictor (GPU) + cal-tuned tempering scale
    engine_pfn: Optional[SHIGTabularEngine] = None
    sc_pfn = 0.45
    if run_tabpfn:
        import torch
        from tabpfn import TabPFNClassifier
        torch.cuda.empty_cache()
        pfn_idx = _stratified_subsample_indices(y_tr, max_n=1024, seed=seed)
        pfn_base = TabPFNClassifier(
            device="cuda", n_estimators=1, fit_mode="fit_with_cache", inference_precision=torch.float32
        )
        pfn_base.fit(X_tr_imp[pfn_idx], y_tr[pfn_idx])
        pfn_cal_idx = _stratified_subsample_indices(y_cal, max_n=350, seed=seed)
        pfn_clf = PlattCalibratedClf(pfn_base).fit_cal(X_cal_imp[pfn_cal_idx], y_cal[pfn_cal_idx])
        engine_pfn = SHIGTabularEngine(
            ou_model, pfn_clf, n_particles=48, n_outer_mc=16, particle_scale=0.45, tat_dist=tat_train, seed=seed
        )
        sc_pfn = _tune_particle_scale("shig_pfn", engine_pfn, Z_query_cal, y_cal, time_grid, t_star, budgets[1], crn_cal_delays, chunk_size=24, seed=seed)
    print(f"  [{name}] Cal-tuned tempering scale: HGB={sc_hgb:.2f}, PFN={sc_pfn:.2f}", flush=True)

    # 5. Train full-strength EDDI (150 epochs, MC EIG) & Vectorized GAE RL-PPO (25,600 episodes)
    t_b0 = time.time()
    eddi_model = train_eddi_baseline(X_tr_imp, y_tr, epochs=150, seed=seed)
    t_eddi = time.time() - t_b0
    t_b1 = time.time()
    tr_sub = _stratified_subsample_indices(y_tr, max_n=2000, seed=seed)
    ppo_policy = train_rl_ppo_baseline(
        np.nan_to_num(Z_query_tr[tr_sub], nan=0.0), y_tr[tr_sub], hgb_clf,
        tat_train.medians(), meta["costs"], time_grid, max_budget=budgets[-1],
        n_updates=200, batch_episodes=128, tat_dist=tat_train, ou_lambdas=ou_model.lambdas, seed=seed,
    )
    t_ppo = time.time() - t_b1
    print(f"  [{name}] Trained 150-ep MC EDDI ({t_eddi:.1f}s) & 25,600-ep GAE RL-PPO ({t_ppo:.1f}s)", flush=True)

    # 6. Evaluate test splits (test_id and test_ood if present)
    eval_splits = [k for k in ("test_id", "test_ood") if k in splits]
    split_results: Dict[str, object] = {}
    strict_real_audit: Dict[str, object] = {}

    for sp_name in eval_splits:
        y_sp_full = splits[sp_name]["y"]
        sub_idx = _stratified_subsample_indices(y_sp_full, max_n=max_test_eval, seed=seed)
        X_sp = splits[sp_name]["X_traj"][sub_idx]
        y_sp = y_sp_full[sub_idx]
        Z_raw_sp, Z_query_sp = _build_causal_episode_views(X_sp, ou_model, time_grid, is_dense=is_dense)

        # Pre-sample Common Random Numbers (CRN) turnaround realizations from held-out OOD/ID TAT dist
        tat_eval = tat_ood if sp_name == "test_ood" else meta.get("tat_dist_id", tat_train)
        crn_delays = tat_eval.sample_crn_delays(np.random.default_rng(seed + (1000 if sp_name == "test_ood" else 500)), len(y_sp), len(time_grid))

        # Sanity check at B = 0 (prior-only must have AUROC == 0.500)
        res_b0 = evaluate_policy_on_cohort(
            "shig_hgb", engine_hgb, Z_query_sp, y_sp, time_grid, t_star, budget=0.0, realized_delays=crn_delays
        )
        assert res_b0["auroc"] < 0.56, f"Leakage warning: B=0 AUROC={res_b0['auroc']:.3f} on {name}/{sp_name}"
        hindsight_mat = precompute_hindsight_losses(engine_hgb, Z_query_sp, y_sp, time_grid, t_star)

        pols_hgb = [
            "random", "early_immortal", "jit_median", "jit_p90", "decay_only",
            "eddi_jit", "rl_ppo", "shig_hgb", "hindsight_oracle",
        ]
        budget_rows = []
        for b in budgets:
            tb = time.time()
            is_mid = abs(b - budgets[1]) < 1e-6  # 35% mid-budget tier
            b_res: Dict[str, object] = {
                "budget": b,
                "policies": {},
                "p_values_vs_shig_hgb": {},
                "p_auroc_vs_shig_hgb": {},
            }
            probs_map: Dict[str, np.ndarray] = {}
            probs_naive_map: Dict[str, np.ndarray] = {}
            for pol in pols_hgb:
                ev = evaluate_policy_on_cohort(
                    pol, engine_hgb, Z_query_sp, y_sp, time_grid, t_star, budget=b,
                    realized_delays=crn_delays, eddi_model=eddi_model, ppo_policy=ppo_policy,
                    hindsight_losses=hindsight_mat, chunk_size=128, seed=seed,
                )
                probs_map[pol] = np.asarray(ev.pop("probs"))
                probs_naive_map[pol] = np.asarray(ev.pop("probs_naive"))
                b_res["policies"][pol] = ev

            if is_mid:
                ev_ol = evaluate_policy_on_cohort(
                    "shig_hgb_openloop", engine_hgb, Z_query_sp, y_sp, time_grid, t_star, budget=b,
                    realized_delays=crn_delays, chunk_size=128, seed=seed,
                )
                probs_map["shig_hgb_openloop"] = np.asarray(ev_ol.pop("probs"))
                ev_ol.pop("probs_naive")
                b_res["policies"]["shig_hgb_openloop"] = ev_ol

            if engine_pfn is not None:
                ev_pfn = evaluate_policy_on_cohort(
                    "shig_pfn", engine_pfn, Z_query_sp, y_sp, time_grid, t_star, budget=b,
                    realized_delays=crn_delays, chunk_size=24, seed=seed,
                )
                probs_map["shig_pfn"] = np.asarray(ev_pfn.pop("probs"))
                ev_pfn.pop("probs_naive")
                b_res["policies"]["shig_pfn"] = ev_pfn

                ev_jmed_pfn = evaluate_policy_on_cohort(
                    "jit_median", engine_pfn, Z_query_sp, y_sp, time_grid, t_star, budget=b,
                    realized_delays=crn_delays, chunk_size=24, seed=seed,
                )
                probs_map["jit_median_pfn"] = np.asarray(ev_jmed_pfn.pop("probs"))
                ev_jmed_pfn.pop("probs_naive")
                b_res["policies"]["jit_median_pfn"] = ev_jmed_pfn

            # Paired tests vs cohort's primary SHIG model (SHIG-HGB on UCI Air Quality; SHIG-PFN on clinical cohorts)
            ref_pol = "shig_hgb" if name == "uci_air_quality" else ("shig_pfn" if "shig_pfn" in probs_map else "shig_hgb")
            for pol, p_arr in probs_map.items():
                if pol != ref_pol:
                    b_res["p_values_vs_shig_hgb"][pol] = _paired_wilcoxon_brier(y_sp, probs_map[ref_pol], p_arr)
                    if is_mid:
                        b_res["p_auroc_vs_shig_hgb"][pol] = _paired_bootstrap_auroc_p(y_sp, probs_map[ref_pol], p_arr, n_boot=500, seed=seed)
            for pol_imm in ("early_immortal", "jit_median", "jit_p90"):
                b_res["p_values_vs_shig_hgb"][f"{pol_imm}_plugin"] = _paired_wilcoxon_brier(y_sp, probs_map[ref_pol], probs_naive_map[pol_imm])
                if is_mid:
                    b_res["p_auroc_vs_shig_hgb"][f"{pol_imm}_plugin"] = _paired_bootstrap_auroc_p(y_sp, probs_map[ref_pol], probs_naive_map[pol_imm], n_boot=500, seed=seed)

            budget_rows.append(b_res)
            print(f"    [{name}/{sp_name}] budget={b:.2f} done in {time.time() - tb:.1f}s", flush=True)

        pareto_auc: Dict[str, float] = {}
        all_pols_present = list(budget_rows[0]["policies"].keys())
        b_arr = np.array([r["budget"] for r in budget_rows], dtype=np.float64)
        for pol in all_pols_present:
            if all(pol in r["policies"] for r in budget_rows):
                aurocs = np.array([r["policies"][pol]["auroc"] for r in budget_rows], dtype=np.float64)
                pareto_auc[pol] = float(np.trapezoid(aurocs, b_arr) / max(b_arr[-1] - b_arr[0], 1e-9))

        split_results[sp_name] = {
            "n_eval": int(len(y_sp)),
            "n_full_split": int(len(y_sp_full)),
            "positive_rate_eval": float(np.mean(y_sp)),
            "b0_sanity_auroc": float(res_b0["auroc"]),
            "budgets": budget_rows,
            "pareto_auroc_avg": pareto_auc,
        }
        print(
            f"  [{name}/{sp_name}] N={len(y_sp)} | B0={res_b0['auroc']:.3f} | "
            + " | ".join(f"{p}:{v:.3f}" for p, v in pareto_auc.items() if p in ("early_immortal", "jit_median", "jit_p90", "eddi_jit", "rl_ppo", "shig_hgb", "shig_pfn")),
            flush=True,
        )

        # Strict Real-Charted-Only Replay (Zero Imputation, True Physical Draw Timestamps!) on OOD ICU splits
        if (not is_dense) and sp_name == "test_ood" and ("T_obs" in splits[sp_name]):
            T_obs_sp = splits[sp_name]["T_obs"][sub_idx]
            Z_real_val, Z_real_time = _build_strict_real_lookup(Z_raw_sp, T_obs_sp, time_grid)
            b_mid = budgets[1]
            # Mask-only presence classifier check (tests how much signal lives purely in observation presence)
            m_tr = np.isfinite(Z_raw_tr[:, -1, :]).astype(np.float32)
            m_sp = np.isfinite(Z_real_val[:, -1, :]).astype(np.float32)
            mask_clf = LogisticRegression(max_iter=300).fit(m_tr, y_tr)
            mask_only_auroc = float(roc_auc_score(y_sp, mask_clf.predict_proba(m_sp)[:, 1]))
            sr_pols: Dict[str, object] = {"mask_only_auroc": mask_only_auroc, "budget": b_mid, "policies": {}}
            for pol in ("early_immortal", "jit_median", "jit_p90", "shig_hgb"):
                ev_sr = evaluate_policy_on_cohort(
                    pol, engine_hgb, Z_real_val, y_sp, time_grid, t_star, budget=b_mid,
                    realized_delays=crn_delays, Z_real_time=Z_real_time, chunk_size=128, seed=seed,
                )
                ev_sr.pop("probs")
                ev_sr.pop("probs_naive")
                sr_pols["policies"][pol] = ev_sr
            if engine_pfn is not None:
                ev_sr_jmed_pfn = evaluate_policy_on_cohort(
                    "jit_median", engine_pfn, Z_real_val, y_sp, time_grid, t_star, budget=b_mid,
                    realized_delays=crn_delays, Z_real_time=Z_real_time, chunk_size=24, seed=seed,
                )
                ev_sr_jmed_pfn.pop("probs")
                ev_sr_jmed_pfn.pop("probs_naive")
                sr_pols["policies"]["jit_median_pfn"] = ev_sr_jmed_pfn

                ev_sr_pfn = evaluate_policy_on_cohort(
                    "shig_pfn", engine_pfn, Z_real_val, y_sp, time_grid, t_star, budget=b_mid,
                    realized_delays=crn_delays, Z_real_time=Z_real_time, chunk_size=24, seed=seed,
                )
                ev_sr_pfn.pop("probs")
                ev_sr_pfn.pop("probs_naive")
                sr_pols["policies"]["shig_pfn"] = ev_sr_pfn
            strict_real_audit[f"{name}_{sp_name}"] = sr_pols
            print(
                f"  [STRICT REAL-CHART AUDIT {name}/{sp_name}] mask_only={mask_only_auroc:.3f} | "
                + " | ".join(f"{k}:{v['auroc']:.3f}" for k, v in sr_pols["policies"].items()),
                flush=True,
            )

    # Half-life + empirical turnaround summary table entries
    halflives = []
    for d_i, ch in enumerate(meta["channel_names"]):
        lam = float(ou_model.lambdas[d_i])
        lo = float(ou_model.lambda_ci_low[d_i])
        hi = float(ou_model.lambda_ci_high[d_i])
        halflives.append({
            "channel": ch,
            "delay": float(tat_train.quantile(d_i, 0.50)),
            "delay_p90": float(tat_train.quantile(d_i, 0.90)),
            "cost": float(meta["costs"][d_i]),
            "lambda_hat": lam,
            "half_life": float(np.log(2.0) / max(lam, 1e-6)),
            "half_life_ci": [float(np.log(2.0) / max(hi, 1e-6)), float(np.log(2.0) / max(lo, 1e-6))],
        })

    print(f"=== [{name}] Completed in {time.time() - t_start:.1f}s ===", flush=True)
    return {
        "meta": {
            "name": name,
            "time_unit": meta["time_unit"],
            "t_star": t_star,
            "n_channels": len(meta["channel_names"]),
            "full_panel_cost": full_cost,
            "budgets": budgets,
        },
        "audit": audit,
        "empirical_ou": halflives,
        "splits": split_results,
        "strict_real_audit": strict_real_audit,
        "_engines": (ou_model, engine_hgb, engine_pfn),
    }


def benchmark_latencies(ou_model: EmpiricalOUModel, engine_hgb: SHIGTabularEngine, engine_pfn: Optional[SHIGTabularEngine]) -> Dict[str, object]:
    """Measure p50/p95 per-step wall-clock inference latency across single-patient calls."""
    from src.shig import plan_shig_kalman_budget

    D = ou_model.ou_params.n_channels
    t_grid = np.arange(0.5, 12.5, 0.5, dtype=np.float64)
    t_star = float(t_grid[-1])
    b_mid = float(np.sum(ou_model.ou_params.costs) * 0.35)

    for _ in range(5):
        plan_shig_kalman_budget(ou_model.ou_params, 0.5, t_star, b_mid, time_grid=t_grid, tat_dist=engine_hgb.tat_dist)
        engine_hgb.select_actions("shig_hgb", 0.5, t_star, b_mid, t_grid, [(0, 0.5, 0.4)], [], {0})

    t_kalman = []
    for _ in range(300):
        t0 = time.perf_counter()
        plan_shig_kalman_budget(ou_model.ou_params, 0.5, t_star, b_mid, time_grid=t_grid, tat_dist=engine_hgb.tat_dist)
        t_kalman.append((time.perf_counter() - t0) * 1000.0)

    t_hgb = []
    for _ in range(200):
        t0 = time.perf_counter()
        engine_hgb.select_actions("shig_hgb", 0.5, t_star, b_mid, t_grid, [(0, 0.5, 0.4)], [], {0})
        t_hgb.append((time.perf_counter() - t0) * 1000.0)

    t_pfn_fast1 = []
    if engine_pfn is not None:
        for _ in range(5):
            engine_pfn.select_actions("shig_pfn", 0.5, t_star, b_mid, t_grid, [(0, 0.5, 0.4)], [], {0})
        for _ in range(40):
            t0 = time.perf_counter()
            engine_pfn.select_actions("shig_pfn", 0.5, t_star, b_mid, t_grid, [(0, 0.5, 0.4)], [], {0})
            t_pfn_fast1.append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(np.mean(a))}

    return {
        "hardware": "Intel Core Ultra 7 255H CPU + NVIDIA RTX 5060 Laptop GPU (8GB)",
        "n_channels": D,
        "shig_kalman_cpu": _stats(t_kalman),
        "shig_hgb_cpu": _stats(t_hgb),
        "shig_pfn_cuda_fast1": _stats(t_pfn_fast1),
    }


def _run_or_load(cache_key: str, loader_fn, run_tabpfn: bool = True, max_test_eval: int = 450, need_engines: bool = False):
    cpath = RESULTS_DIR / f"cache_{cache_key}.json"
    if cpath.exists() and (not need_engines):
        print(f"Loaded cached {cpath.name}", flush=True)
        return json.loads(cpath.read_text(encoding="utf-8")), None
    res = run_dataset_benchmark(loader_fn, run_tabpfn=run_tabpfn, max_test_eval=max_test_eval)
    engines = res.pop("_engines")
    cpath.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res, engines


def main() -> None:
    parser = argparse.ArgumentParser(description="Run de-slopped Suites 2 & 3 active-sensing benchmarks.")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "uci_air_quality", "eicu_multihospital", "challenge2012", "sepsis2019", "refresh_strict", "finalize"],
        help="Run a single dataset in an isolated process or finalize combined JSON outputs.",
    )
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    loaders = {
        "uci_air_quality": load_uci_air_quality,
        "eicu_multihospital": load_eicu_multihospital,
        "challenge2012": load_challenge2012_active,
        "sepsis2019": load_sepsis2019_active,
    }

    if args.only == "refresh_strict":
        import torch
        from tabpfn import TabPFNClassifier
        seed = 2027
        # 1. Re-run UCI Air Quality (fast ~30s) so p_values_vs_shig_hgb uses shig_hgb as reference
        c_air = RESULTS_DIR / "cache_uci_air_quality.json"
        if c_air.exists():
            c_air.unlink()
        _run_or_load("uci_air_quality", load_uci_air_quality, run_tabpfn=True, max_test_eval=450)
        # 2. Add same-backbone jit_median_pfn to cached strict_real_audit on challenge2012 & sepsis2019
        for key in ("challenge2012", "sepsis2019"):
            cpath = RESULTS_DIR / f"cache_{key}.json"
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            sr_key = f"{key}_test_ood"
            if sr_key in cached.get("strict_real_audit", {}) and "jit_median_pfn" in cached["strict_real_audit"][sr_key]["policies"]:
                print(f"[{key}] jit_median_pfn already present in strict_real_audit.", flush=True)
                continue
            splits, meta, _ = loaders[key](seed=seed)
            time_grid = meta["time_grid"]
            t_star = float(meta["t_star"])
            tat_train = meta["tat_dist"]
            tat_ood = meta.get("tat_dist_ood", tat_train)
            ou_model = fit_empirical_ou_params(
                meta.get("X_mle_train", splits["train"]["X_traj"]), meta.get("time_grid_mle", time_grid),
                meta["channel_names"], delays=meta["delays"], costs=meta["costs"],
                sigma_assay_sq=meta["sigma_assay_sq"], log_mask=meta["log_mask"],
                max_pair_lag=float(meta["max_pair_lag"]), min_pair_lag=float(meta["min_pair_lag"]),
                n_boot=0, seed=seed,
            )
            Z_raw_tr, _ = _build_causal_episode_views(splits["train"]["X_traj"], ou_model, time_grid, is_dense=False)
            Z_raw_cal, Z_query_cal = _build_causal_episode_views(splits["cal"]["X_traj"], ou_model, time_grid, is_dense=False)
            y_tr, y_cal = splits["train"]["y"], splits["cal"]["y"]
            X_tr_imp = _ou_impute_horizon_matrix(Z_raw_tr, ou_model, time_grid, t_star)
            X_cal_imp = _ou_impute_horizon_matrix(Z_raw_cal, ou_model, time_grid, t_star)
            b_mid = float(cached["meta"]["budgets"][1])
            torch.cuda.empty_cache()
            pfn_idx = _stratified_subsample_indices(y_tr, max_n=512, seed=seed)
            pfn_base = TabPFNClassifier(device="cuda", n_estimators=1, fit_mode="fit_with_cache", inference_precision=torch.float32)
            pfn_base.fit(X_tr_imp[pfn_idx], y_tr[pfn_idx])
            pfn_cal_idx = _stratified_subsample_indices(y_cal, max_n=350, seed=seed)
            pfn_clf = PlattCalibratedClf(pfn_base).fit_cal(X_cal_imp[pfn_cal_idx], y_cal[pfn_cal_idx])
            engine_pfn = SHIGTabularEngine(ou_model, pfn_clf, n_particles=16, n_outer_mc=12, particle_scale=0.45, tat_dist=tat_train, seed=seed)
            crn_cal = tat_train.sample_crn_delays(np.random.default_rng(seed + 99), len(y_cal), len(time_grid))
            _tune_particle_scale("shig_pfn", engine_pfn, Z_query_cal, y_cal, time_grid, t_star, b_mid, crn_cal, chunk_size=256, seed=seed)

            y_sp_full = splits["test_ood"]["y"]
            sub_idx = _stratified_subsample_indices(y_sp_full, max_n=450, seed=seed)
            X_sp = splits["test_ood"]["X_traj"][sub_idx]
            y_sp = y_sp_full[sub_idx]
            Z_raw_sp, _ = _build_causal_episode_views(X_sp, ou_model, time_grid, is_dense=False)
            T_obs_sp = splits["test_ood"]["T_obs"][sub_idx]
            Z_real_val, Z_real_time = _build_strict_real_lookup(Z_raw_sp, T_obs_sp, time_grid)
            crn_delays = tat_ood.sample_crn_delays(np.random.default_rng(seed + 1000), len(y_sp), len(time_grid))

            ev_sr_jmed_pfn = evaluate_policy_on_cohort(
                "jit_median", engine_pfn, Z_real_val, y_sp, time_grid, t_star, budget=b_mid,
                realized_delays=crn_delays, Z_real_time=Z_real_time, chunk_size=256, seed=seed,
            )
            ev_sr_jmed_pfn.pop("probs")
            ev_sr_jmed_pfn.pop("probs_naive")
            cached["strict_real_audit"][sr_key]["policies"]["jit_median_pfn"] = ev_sr_jmed_pfn
            cpath.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            print(f"[{key}] Updated strict_real_audit jit_median_pfn={ev_sr_jmed_pfn['auroc']:.3f} (plug={ev_sr_jmed_pfn['naive_plugin_auroc']:.3f})", flush=True)
        print(f"refresh_strict finished in {time.time() - t_all:.1f}s")
        return

    if args.only in loaders:
        key = args.only
        lat_path = RESULTS_DIR / "latency_ablation.json"
        need_lat = (key == "eicu_multihospital") and (not lat_path.exists())
        res, engs = _run_or_load(key, loaders[key], run_tabpfn=True, max_test_eval=450, need_engines=need_lat)
        if need_lat and engs is not None:
            ou_e, eng_hgb_e, eng_pfn_e = engs
            lat = benchmark_latencies(ou_e, eng_hgb_e, eng_pfn_e)
            lat_path.write_text(json.dumps(lat, indent=2), encoding="utf-8")
            print("Latency audit (16-ch eICU):", json.dumps(lat), flush=True)
        print(f"\n[{key}] Finished in {time.time() - t_all:.1f}s")
        return

    res_air, _ = _run_or_load("uci_air_quality", load_uci_air_quality, run_tabpfn=True, max_test_eval=450)
    suite2 = {"uci_air_quality": res_air}
    (RESULTS_DIR / "suite2_telemetry.json").write_text(json.dumps(suite2, indent=2), encoding="utf-8")

    lat_path = RESULTS_DIR / "latency_ablation.json"
    need_lat = not lat_path.exists()
    res_eicu, eicu_engs = _run_or_load("eicu_multihospital", load_eicu_multihospital, run_tabpfn=True, max_test_eval=450, need_engines=need_lat)
    if need_lat and eicu_engs is not None:
        ou_e, eng_hgb_e, eng_pfn_e = eicu_engs
        lat = benchmark_latencies(ou_e, eng_hgb_e, eng_pfn_e)
        lat_path.write_text(json.dumps(lat, indent=2), encoding="utf-8")
        print("Latency audit (16-ch eICU):", json.dumps(lat), flush=True)

    res_c12, _ = _run_or_load("challenge2012", load_challenge2012_active, run_tabpfn=True, max_test_eval=450)
    res_sep, _ = _run_or_load("sepsis2019", load_sepsis2019_active, run_tabpfn=True, max_test_eval=450)
    suite3 = {"eicu_multihospital": res_eicu, "challenge2012": res_c12, "sepsis2019": res_sep}
    (RESULTS_DIR / "suite3_icu.json").write_text(json.dumps(suite3, indent=2), encoding="utf-8")

    # Save unified Strict Real-Charted-Only zero-imputation audit
    strict_all: Dict[str, object] = {}
    for res_d in (res_eicu, res_c12, res_sep):
        strict_all.update(res_d.get("strict_real_audit", {}))
    (RESULTS_DIR / "strict_real_chart_audit.json").write_text(json.dumps(strict_all, indent=2), encoding="utf-8")

    # Unified zero-leakage data quality audit
    audit_all = {
        "uci_air_quality": res_air["audit"],
        "eicu_multihospital": res_eicu["audit"],
        "challenge2012": res_c12["audit"],
        "sepsis2019": res_sep["audit"],
        "all_zero_overlap": all(
            a["leakage_overlap"] == 0
            for a in (res_air["audit"], res_eicu["audit"], res_c12["audit"], res_sep["audit"])
        ),
    }
    (RESULTS_DIR / "data_quality_audit.json").write_text(json.dumps(audit_all, indent=2), encoding="utf-8")
    print(f"\nALL DE-SLOPPED SUITES COMPLETE in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
