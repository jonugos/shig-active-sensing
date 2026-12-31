"""Suite 4: Two-Phase Synchronized Stopping (SHIG-Stop) (ICML 2027).

Generates:
- results/suite4_stopping.json containing:
  - exp4a_synthetic_theorem3: Theorem 3 dual-regret sweep over Delta_B * lambda_A in {0.25..10.0}
  - exp4b_eicu_ood_stopping: Real rolling 12h ICU decompensation early stopping on 53 unseen
    eICU South OOD hospitals (30-min grid + MC OU posterior confirmation + reversible triage)
  - exp4c_sepsis_ood_stopping: Real rolling 36h Sepsis-3 early stopping on Unit 2 (Hospital B) OOD
    (native 1-hour grid, strictly channel-isolated 1D causal EHR replay + MC OU confirmation)
"""

from __future__ import annotations

import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import io
import json
import time
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*iprint.*")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src.ou_processes import joint_horizon_cov
from src.ou_stopping import (
    adaptive_sentinel_spacing,
    run_synthetic_stopping_episode,
)
from src.real_data import (
    EICU_CHANNELS,
    EICU_LAB_MAP,
    PAPER3_RAW_CACHE,
    SEP_CHANNELS,
    SEP_EICU_MAP,
    _build_clinical_tat_dist,
    _stratified_split_indices,
    _verify_disjoint_ids,
    extract_eicu_empirical_tats,
    load_eicu_multihospital,
)
from src.run_experiments import PlattCalibratedClf, _build_causal_episode_views
from src.shig import EmpiricalOUModel, SHIGTabularEngine, fit_empirical_ou_params


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        _, p = wilcoxon(diff, alternative="two-sided")
        return float(p)
    except Exception:
        return 1.0


def _select_top_channels_train(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    cand_idx: List[int],
    costs: np.ndarray,
    k: int,
) -> List[int]:
    """Select top-k confirmation channels strictly on train by |corr(Z, y)| / cost."""
    scores = []
    yf = np.asarray(y_tr, dtype=np.float64)
    for d in cand_idx:
        col = np.nan_to_num(Z_tr[:, d], nan=0.0).astype(np.float64)
        if np.std(col) < 1e-9 or np.std(yf) < 1e-9:
            sc = 0.0
        else:
            sc = abs(float(np.corrcoef(col, yf)[0, 1])) / max(float(costs[d]), 1e-9)
        scores.append((sc, d))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scores[:k]]


# ===========================================================================
# Exp 4A: Synthetic Theorem 3 Dual-Regret Sweep
# ===========================================================================

def run_exp4a_synthetic(seed: int = 2027, n_episodes: int = 800) -> dict:
    ratios = [0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    delta_b = 4.0
    policies = ["fixed_shig", "delay_only_stop", "myopic_stop", "shig_stop"]
    sweep: List[dict] = []

    for r_idx, ratio in enumerate(ratios):
        lam_a = float(ratio / delta_b)
        per_pol: Dict[str, Dict[str, List[float]]] = {
            p: {
                "tau_stop": [],
                "post_onset_delay": [],
                "sensing_cost": [],
                "inflight_waste_pct": [],
                "trace_at_stop": [],
                "correct": [],
                "total_joint_cost": [],
            }
            for p in policies
        }
        for ep in range(n_episodes):
            ep_seed = seed * 10000 + r_idx * 1000 + ep
            for p in policies:
                rng = np.random.default_rng(ep_seed)
                out = run_synthetic_stopping_episode(policy=p, lam_a=lam_a, rng=rng, delta_b=delta_b, dt=0.1)
                for k in per_pol[p]:
                    per_pol[p][k].append(out[k])

        row = {"delta_b_lambda_a": float(ratio), "lambda_a": lam_a, "policies": {}}
        shig_j = np.asarray(per_pol["shig_stop"]["total_joint_cost"], dtype=np.float64)
        for p in policies:
            j_arr = np.asarray(per_pol[p]["total_joint_cost"], dtype=np.float64)
            row["policies"][p] = {
                "post_onset_delay": float(np.mean(per_pol[p]["post_onset_delay"])),
                "sensing_cost": float(np.mean(per_pol[p]["sensing_cost"])),
                "inflight_waste_pct": float(np.mean(per_pol[p]["inflight_waste_pct"])),
                "trace_at_stop": float(np.mean(per_pol[p]["trace_at_stop"])),
                "accuracy": float(np.mean(per_pol[p]["correct"])),
                "total_joint_cost": float(np.mean(j_arr)),
                "total_joint_cost_std": float(np.std(j_arr)),
                "p_vs_shig_stop": 1.0 if p == "shig_stop" else _wilcoxon_p(shig_j, j_arr),
            }
        sweep.append(row)
        print(
            f"[Exp 4A] ratio={ratio:4.2f} | "
            f"Fixed J={row['policies']['fixed_shig']['total_joint_cost']:.2f} | "
            f"DelayOnly J={row['policies']['delay_only_stop']['total_joint_cost']:.2f} | "
            f"Myopic J={row['policies']['myopic_stop']['total_joint_cost']:.2f} (waste={row['policies']['myopic_stop']['inflight_waste_pct']:.1f}%) | "
            f"SHIG-Stop J={row['policies']['shig_stop']['total_joint_cost']:.2f} (waste={row['policies']['shig_stop']['inflight_waste_pct']:.1f}%)"
        )
    return {"n_episodes_per_point": n_episodes, "delta_b": delta_b, "sweep": sweep}


# ===========================================================================
# Shared Reversible Two-Phase Triage Evaluator with Exact MC OU Posterior (Fix 2)
# ===========================================================================

def _evaluate_real_triage_policy(
    policy: str,
    Z_query: np.ndarray,       # (N, T, D) strictly causal channel-isolated query values
    t_grid: np.ndarray,        # (T,)
    t_onset: np.ndarray,       # (N,) onset time or np.inf if no event
    y_ever: np.ndarray,        # (N,) 1 if event in episode else 0
    ou_model: EmpiricalOUModel,
    sentinel_clf: PlattCalibratedClf,
    confirm_clf: PlattCalibratedClf,
    confirm_engine: SHIGTabularEngine,
    fast_idx: List[int],
    conf_med: List[int],
    conf_slow: List[int],
    delays: np.ndarray,
    costs: np.ndarray,
    realized_delays: np.ndarray,  # (N, T, D) CRN stochastic turnaround realizations
    p_trig: float,
    p_conf: float,
    c_wait: float,
    c_err: float,
    dt_min: float,
    dt_max: float,
    slow_reuse_window: float,
) -> Dict[str, object]:
    """Run reversible two-phase triage policy under CRN stochastic hospital turnaround & OU MC confirmation."""
    N, T, D = Z_query.shape
    t_max = float(t_grid[-1])
    delta_slow = float(np.max(delays[conf_slow])) if conf_slow else 0.0
    delta_med = float(np.max(delays[conf_med])) if conf_med else 0.0
    kappa_fast = float(np.sum(costs[fast_idx]))
    kappa_med = float(np.sum(costs[conf_med]))
    kappa_slow = float(np.sum(costs[conf_slow]))
    conf_all = list(conf_slow) + list(conf_med)

    # Vectorized sentinel probabilities across all (N, T)
    n_fast = len(fast_idx)
    X_sent = Z_query[:, :, fast_idx].reshape(N * T, n_fast)
    p_sent_all = sentinel_clf.predict_proba(X_sent)[:, 1].reshape(N, T)

    tau_arr = np.empty(N, dtype=np.float64)
    cost_arr = np.empty(N, dtype=np.float64)
    waste_pct_arr = np.empty(N, dtype=np.float64)
    score_arr = np.empty(N, dtype=np.float64)
    yhat_arr = np.empty(N, dtype=np.int64)

    def _nearest_idx(t_val: float) -> int:
        return int(np.argmin(np.abs(t_grid - t_val)))

    def _ceil_idx(t_val: float) -> int:
        return int(np.clip(np.searchsorted(t_grid, t_val - 1e-9, side="left"), 0, T - 1))

    def _score_ou_mc(deliv: List[Tuple[int, float, float]], eval_t: float) -> float:
        res = joint_horizon_cov(ou_model.ou_params, [], eval_t, delivered_obs=deliv)
        pm, _, _ = confirm_engine.predict_from_posterior(res["mean_star"], res["cov_star_given_D"])
        return float(pm)

    def _score_stale_plugin(deliv: List[Tuple[int, float, float]]) -> float:
        x_nv = np.zeros((1, D), dtype=np.float32)
        latest_t: Dict[int, float] = {}
        for (cd, td, vd) in deliv:
            if cd not in latest_t or td >= latest_t[cd]:
                latest_t[cd] = td
                x_nv[0, cd] = float(vd)
        return float(confirm_clf.predict_proba(x_nv)[0, 1])

    for i in range(N):
        if policy == "fixed_shig":
            idx_s = _nearest_idx(max(t_max - delta_slow, float(t_grid[0])))
            idx_m = _nearest_idx(max(t_max - delta_med, float(t_grid[0])))
            idx_f = T - 1
            deliv: List[Tuple[int, float, float]] = []
            for grp, gi in ((conf_slow, idx_s), (conf_med, idx_m), (fast_idx, idx_f)):
                tg = float(t_grid[gi])
                for c in grp:
                    v = Z_query[i, gi, c]
                    if np.isfinite(v):
                        deliv.append((c, tg, float(v)))
            pm = _score_ou_mc(deliv, t_max)
            tau_arr[i] = t_max
            cost_arr[i] = kappa_slow + kappa_med + kappa_fast
            waste_pct_arr[i] = 0.0
            score_arr[i] = pm
            yhat_arr[i] = 1 if pm >= p_conf else 0
            continue

        # Reversible Two-Phase Triage (Delay-Only-Stop, Myopic-Stop, SHIG-Stop)
        k = 0
        next_poll_t = float(t_grid[0])
        deliv = []
        tot_c = 0.0
        inf_c = 0.0
        last_slow_t = -1e9
        stopped = False
        triggered_any = False
        max_conf_p = 0.0
        max_sent_p = 0.0

        while k < T:
            t_now = float(t_grid[k])
            if t_now > t_max - dt_min + 1e-9:
                break
            if t_now >= next_poll_t - 1e-9:
                tot_c += kappa_fast
                for c in fast_idx:
                    v = Z_query[i, k, c]
                    if np.isfinite(v):
                        deliv.append((c, t_now, float(v)))
                p_cur = float(p_sent_all[i, k])
                max_sent_p = max(max_sent_p, p_cur)

                if p_cur >= p_trig:
                    triggered_any = True
                    # Real CRN stochastic turnaround completion of the ordered multi-assay confirmation panel
                    panel_del = max([float(realized_delays[i, k, c]) for c in conf_all] + [0.0])
                    arr_t = min(t_now + panel_del, t_max)
                    tau_k = max(_ceil_idx(arr_t), min(k + 1, T - 1)) if panel_del > 1e-6 else k
                    tau_t = float(t_grid[tau_k])

                    # Order slow confirmation channels (reuse recent slow draw within half-life unless myopic)
                    if (t_now - last_slow_t) >= slow_reuse_window or policy == "myopic_stop":
                        tot_c += kappa_slow
                        for c in conf_slow:
                            v = Z_query[i, k, c]
                            if np.isfinite(v):
                                deliv.append((c, t_now, float(v)))
                        last_slow_t = t_now

                    tot_c += kappa_med
                    if policy == "delay_only_stop":
                        # Launches medium immediately at t_now, does NOT refresh fast at tau_t, plugs in stale values
                        for c in conf_med:
                            v = Z_query[i, k, c]
                            if np.isfinite(v):
                                deliv.append((c, t_now, float(v)))
                        pm = _score_stale_plugin(deliv)
                    elif policy == "myopic_stop":
                        # Launches medium at t_now, myopically re-polls fast across in-flight dead-zone (k+1..tau_k-1)
                        for c in conf_med:
                            v = Z_query[i, k, c]
                            if np.isfinite(v):
                                deliv.append((c, t_now, float(v)))
                        for ik in range(k + 1, tau_k):
                            tot_c += kappa_fast
                            inf_c += kappa_fast
                            tik = float(t_grid[ik])
                            for c in fast_idx:
                                v = Z_query[i, ik, c]
                                if np.isfinite(v):
                                    deliv.append((c, tik, float(v)))
                        if tau_k > k:
                            tot_c += kappa_fast
                            for c in fast_idx:
                                v = Z_query[i, tau_k, c]
                                if np.isfinite(v):
                                    deliv.append((c, tau_t, float(v)))
                        pm = _score_ou_mc(deliv, tau_t)
                    elif policy == "shig_stop":
                        # Exact Theorem 3b: in-flight silence over (k, tau_k), backward-synchronized med at tau_t - delta_med,
                        # single synchronized fast confirmation at tau_t, scored via MC OU posterior integration!
                        med_k = _nearest_idx(max(tau_t - delta_med, t_now))
                        t_med = float(t_grid[med_k])
                        for c in conf_med:
                            v = Z_query[i, med_k, c]
                            if np.isfinite(v):
                                deliv.append((c, t_med, float(v)))
                        if tau_k > k:
                            tot_c += kappa_fast
                            for c in fast_idx:
                                v = Z_query[i, tau_k, c]
                                if np.isfinite(v):
                                    deliv.append((c, tau_t, float(v)))
                        pm = _score_ou_mc(deliv, tau_t)
                    else:
                        raise ValueError(f"Unknown policy: {policy}")

                    max_conf_p = max(max_conf_p, pm)
                    if pm >= p_conf:
                        tau_arr[i] = tau_t
                        cost_arr[i] = tot_c
                        waste_pct_arr[i] = 100.0 * inf_c / max(tot_c, 1e-9)
                        score_arr[i] = pm
                        yhat_arr[i] = 1
                        stopped = True
                        break
                    else:
                        # Negative confirmation: resume Phase 1 sentinel monitoring from tau_k + 1
                        k = tau_k + 1
                        next_poll_t = float(t_grid[k]) if k < T else t_max + 1.0
                        continue
                else:
                    step_next = adaptive_sentinel_spacing(
                        kappa_fast=kappa_fast,
                        c_wait=c_wait,
                        p_cur=p_cur,
                        dt_min=dt_min,
                        dt_max=dt_max,
                        p_min=0.05,
                    )
                    next_poll_t = t_now + step_next
            k += 1

        if not stopped:
            # Never confirmed positive by T_max -> declare negative without unprompted terminal lab dump
            tau_arr[i] = t_max
            cost_arr[i] = tot_c
            waste_pct_arr[i] = 100.0 * inf_c / max(tot_c, 1e-9)
            score_arr[i] = max_conf_p if triggered_any else (0.5 * max_sent_p)
            yhat_arr[i] = 0

    ev_mask = y_ever == 1
    post_delay_all = np.where(ev_mask, np.maximum(tau_arr - t_onset, 0.0), 0.0)
    post_delay_ev = post_delay_all[ev_mask] if np.any(ev_mask) else np.zeros(1)
    lead_saved_ev = (t_max - tau_arr[ev_mask]) if np.any(ev_mask) else np.zeros(1)
    err = (yhat_arr != y_ever).astype(np.float64)
    joint_cost = cost_arr + c_wait * post_delay_all + c_err * err

    return {
        "metrics": {
            "detection_auroc": float(roc_auc_score(y_ever, score_arr)) if len(np.unique(y_ever)) > 1 else 0.5,
            "f1": float(f1_score(y_ever, yhat_arr, zero_division=0)),
            "post_onset_delay_h": float(np.mean(post_delay_ev)),
            "lead_time_saved_vs_fixed_h": float(np.mean(lead_saved_ev)),
            "sensing_cost": float(np.mean(cost_arr)),
            "premature_waste_pct": float(np.mean(waste_pct_arr)),
            "total_joint_cost": float(np.mean(joint_cost)),
            "mean_tau_h": float(np.mean(tau_arr)),
            "p_trig": float(p_trig),
            "p_conf": float(p_conf),
        },
        "joint_cost_vec": joint_cost,
    }


def _tune_triage_thresholds_on_cal(
    policy: str,
    Z_cal: np.ndarray,
    t_grid: np.ndarray,
    t_onset_cal: np.ndarray,
    y_ever_cal: np.ndarray,
    ou_model: EmpiricalOUModel,
    sentinel_clf: PlattCalibratedClf,
    confirm_clf: PlattCalibratedClf,
    confirm_engine: SHIGTabularEngine,
    fast_idx: List[int],
    conf_med: List[int],
    conf_slow: List[int],
    delays: np.ndarray,
    costs: np.ndarray,
    realized_delays_cal: np.ndarray,
    c_wait: float,
    c_err: float,
    dt_min: float,
    dt_max: float,
    slow_reuse_window: float,
    ptrig_grid: Tuple[float, ...],
    pconf_grid: Tuple[float, ...],
) -> Tuple[float, float]:
    best_j = float("inf")
    best_pair = (ptrig_grid[0], pconf_grid[0])
    pts = (1.0,) if policy == "fixed_shig" else ptrig_grid
    for pt in pts:
        for pc in pconf_grid:
            res = _evaluate_real_triage_policy(
                policy, Z_cal, t_grid, t_onset_cal, y_ever_cal,
                ou_model, sentinel_clf, confirm_clf, confirm_engine,
                fast_idx, conf_med, conf_slow, delays, costs, realized_delays_cal,
                p_trig=pt, p_conf=pc, c_wait=c_wait, c_err=c_err,
                dt_min=dt_min, dt_max=dt_max, slow_reuse_window=slow_reuse_window,
            )
            jv = float(res["metrics"]["total_joint_cost"])
            if jv < best_j:
                best_j = jv
                best_pair = (pt, pc)
    return best_pair


# ===========================================================================
# Exp 4B: Real eICU South Hospitals OOD 12h Rolling Acute Decompensation Stopping
# ===========================================================================

def run_exp4b_eicu_ood(seed: int = 2027) -> dict:
    """Rolling 30-min early decompensation surveillance on 53 unseen US South hospitals (eICU OOD)."""
    splits, meta, _ = load_eicu_multihospital(seed=seed)
    t_grid = meta["time_grid"]  # 0.5..12.0h (24 steps)
    channels = meta["channel_names"]
    tat_train = meta["tat_dist"]
    tat_ood = meta["tat_dist_ood"]
    delays = tat_train.medians()
    # Electronic bedside monitor vitals ($0.50/channel = $3.00/sweep) vs. CMS lab assay costs
    costs = meta["costs"].copy()
    costs[:6] = 0.5
    fast_idx = [0, 1, 2, 3, 4, 5]
    med_all = [7, 8, 9, 10, 11, 12, 13]
    slow_all = [14, 15]

    ou_model = fit_empirical_ou_params(
        meta.get("X_mle_train", splits["train"]["X_traj"]), meta.get("time_grid_mle", t_grid),
        channels, delays, costs,
        sigma_assay_sq=meta["sigma_assay_sq"], log_mask=meta["log_mask"],
        max_pair_lag=48.0, min_pair_lag=0.4, n_boot=0, seed=seed,
    )

    map_ci = channels.index("MAP")
    lac_ci = channels.index("Lactate")
    hr_ci = channels.index("HR")

    sp_data: Dict[str, dict] = {}
    for k in ("train", "cal", "test_ood"):
        X_raw = splits[k]["X_traj"]
        _, Z_q = _build_causal_episode_views(X_raw, ou_model, t_grid, is_dense=False)
        N_s, T_s, _ = X_raw.shape
        t_ons = np.full(N_s, np.inf, dtype=np.float64)
        for i in range(N_s):
            # Rolling acute decompensation onset after initial 1.0h stabilization: MAP < 62 or Lactate >= 2.2 or HR > 130
            for ti in range(2, T_s):
                mp = X_raw[i, ti, map_ci]
                lc = X_raw[i, ti, lac_ci]
                hr = X_raw[i, ti, hr_ci]
                hit = (np.isfinite(mp) and mp < 62.0) or (np.isfinite(lc) and lc >= 2.2) or (np.isfinite(hr) and hr > 130.0)
                if hit:
                    t_ons[i] = float(t_grid[ti])
                    break
        y_ev = np.isfinite(t_ons).astype(np.int64)
        sp_data[k] = {"Z_query": Z_q, "t_onset": t_ons, "y_ever": y_ev}

    def _build_step_sets(sp: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Z, ons = sp["Z_query"], sp["t_onset"]
        _, T_s, _ = Z.shape
        Xs_l, ys_l, Xc_l, yc_l = [], [], [], []
        for ti in range(1, T_s, 2):
            tv = float(t_grid[ti])
            Xs_l.append(Z[:, ti, :][:, fast_idx])
            ys_l.append((ons <= tv + 2.0).astype(np.int64))
            Xc_l.append(np.nan_to_num(Z[:, ti, :], nan=0.0))
            yc_l.append((ons <= tv + 0.5).astype(np.int64))
        return np.vstack(Xs_l), np.concatenate(ys_l), np.vstack(Xc_l), np.concatenate(yc_l)

    Xs_tr, ys_tr, Xc_tr, yc_tr = _build_step_sets(sp_data["train"])
    Xs_ca, ys_ca, Xc_ca, yc_ca = _build_step_sets(sp_data["cal"])

    conf_slow = _select_top_channels_train(Xc_tr, yc_tr, slow_all, costs, k=1)
    conf_med = _select_top_channels_train(Xc_tr, yc_tr, med_all, costs, k=2)

    sent_base = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=seed)
    sent_base.fit(Xs_tr, ys_tr)
    sentinel_clf = PlattCalibratedClf(sent_base).fit_cal(Xs_ca, ys_ca)

    conf_base = HistGradientBoostingClassifier(max_depth=4, max_iter=180, learning_rate=0.05, random_state=seed)
    conf_base.fit(Xc_tr, yc_tr)
    confirm_clf = PlattCalibratedClf(conf_base).fit_cal(Xc_ca, yc_ca)
    confirm_engine = SHIGTabularEngine(ou_model, confirm_clf, n_particles=24, n_outer_mc=8, particle_scale=0.15, seed=seed)

    rng_tat = np.random.default_rng(seed + 404)
    crn_cal = tat_train.sample_crn_delays(rng_tat, len(sp_data["cal"]["y_ever"]), len(t_grid))
    crn_ood = tat_ood.sample_crn_delays(rng_tat, len(sp_data["test_ood"]["y_ever"]), len(t_grid))

    c_wait = 10.0
    c_err = 90.0
    policies = ["fixed_shig", "delay_only_stop", "myopic_stop", "shig_stop"]
    results_pol: Dict[str, dict] = {}
    j_vecs: Dict[str, np.ndarray] = {}

    for p in policies:
        pt, pc = _tune_triage_thresholds_on_cal(
            p, sp_data["cal"]["Z_query"], t_grid, sp_data["cal"]["t_onset"], sp_data["cal"]["y_ever"],
            ou_model, sentinel_clf, confirm_clf, confirm_engine,
            fast_idx, conf_med, conf_slow, delays, costs, crn_cal,
            c_wait=c_wait, c_err=c_err, dt_min=0.5, dt_max=2.5, slow_reuse_window=4.0,
            ptrig_grid=(0.15, 0.25, 0.35, 0.45),
            pconf_grid=(0.25, 0.35, 0.45, 0.55),
        )
        ev = _evaluate_real_triage_policy(
            p, sp_data["test_ood"]["Z_query"], t_grid, sp_data["test_ood"]["t_onset"], sp_data["test_ood"]["y_ever"],
            ou_model, sentinel_clf, confirm_clf, confirm_engine,
            fast_idx, conf_med, conf_slow, delays, costs, crn_ood,
            p_trig=pt, p_conf=pc, c_wait=c_wait, c_err=c_err,
            dt_min=0.5, dt_max=2.5, slow_reuse_window=4.0,
        )
        results_pol[p] = ev["metrics"]
        j_vecs[p] = ev["joint_cost_vec"]

    for p in policies:
        results_pol[p]["p_vs_shig_stop"] = 1.0 if p == "shig_stop" else _wilcoxon_p(j_vecs["shig_stop"], j_vecs[p])

    n_ood = int(len(sp_data["test_ood"]["y_ever"]))
    n_ev = int(np.sum(sp_data["test_ood"]["y_ever"]))
    med_ons = float(np.median(sp_data["test_ood"]["t_onset"][sp_data["test_ood"]["y_ever"] == 1])) if n_ev > 0 else 0.0
    print(
        f"[Exp 4B eICU South OOD] N={n_ood} ({n_ev} decomp, med_onset={med_ons:.1f}h) | "
        f"Fixed J={results_pol['fixed_shig']['total_joint_cost']:.2f} (delay={results_pol['fixed_shig']['post_onset_delay_h']:.2f}h) | "
        f"DelayOnly J={results_pol['delay_only_stop']['total_joint_cost']:.2f} | "
        f"Myopic J={results_pol['myopic_stop']['total_joint_cost']:.2f} (waste={results_pol['myopic_stop']['premature_waste_pct']:.1f}%) | "
        f"SHIG-Stop J={results_pol['shig_stop']['total_joint_cost']:.2f} (delay={results_pol['shig_stop']['post_onset_delay_h']:.2f}h, AUROC={results_pol['shig_stop']['detection_auroc']:.3f}, F1={results_pol['shig_stop']['f1']:.3f})",
        flush=True,
    )
    return {
        "n_test_ood": n_ood,
        "n_events": n_ev,
        "median_onset_h": med_ons,
        "c_wait": c_wait,
        "c_err": c_err,
        "conf_channels": [channels[i] for i in conf_slow + conf_med],
        "policies": results_pol,
    }


# ===========================================================================
# Exp 4D: Real PhysioNet Sepsis 2019 Unit 2 OOD 36h Rolling Sepsis-3 Stopping
# ===========================================================================

def run_exp4d_sepsis_ood(seed: int = 2027) -> dict:
    csv_path = PAPER3_RAW_CACHE / "sepsis2019" / "Dataset.csv"
    df = pd.read_csv(csv_path)
    df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)

    channels = list(SEP_CHANNELS)
    eicu_tats = extract_eicu_empirical_tats(allowed_stay_ids=None)
    td_sep = _build_clinical_tat_dist(channels, SEP_EICU_MAP, eicu_tats)
    delays = td_sep.medians()
    costs = np.array([0.5] * 6 + [4.0, 12.0, 12.0, 14.0] + [12.0, 12.0, 11.0, 11.0, 11.0, 11.0] + [14.0, 13.0], dtype=np.float64)
    log_mask = np.array([False] * 6 + [False, False, False, True] + [True, True, False, True, False, True] + [True, True], dtype=bool)
    sigma_assay_sq = np.full(len(channels), 0.08, dtype=np.float64)
    t_grid = np.arange(1.0, 37.0, 1.0, dtype=np.float64)
    fast_idx = [0, 1, 2, 3, 4, 5]
    med_all = [7, 8, 9, 10, 11, 12, 13, 14, 15]
    slow_all = [16, 17]

    early3 = df[df["ICULOS"] <= 3].groupby("Patient_ID").agg(
        s3=("SepsisLabel", "max"), min_i=("ICULOS", "min"), u1=("Unit1", "first"), u2=("Unit2", "first")
    )
    in36 = df[df["ICULOS"] <= 36].groupby("Patient_ID").agg(max_los36=("ICULOS", "max"))
    sep_rows = df[(df["ICULOS"] > 3) & (df["ICULOS"] <= 36) & (df["SepsisLabel"] == 1)]
    first_sep = sep_rows.groupby("Patient_ID")["ICULOS"].min()

    elig = early3.join(in36)
    elig["t_onset"] = elig.index.map(first_sep).fillna(np.inf)
    elig["y_ever"] = np.isfinite(elig["t_onset"]).astype(np.int64)
    elig = elig[(elig["min_i"] <= 3) & (elig["s3"] == 0) & ((elig["max_los36"] >= 36) | (elig["y_ever"] == 1))]

    u1_df = elig[elig["u1"] == 1]
    u2_df = elig[elig["u2"] == 1]
    u1_pids = np.array(sorted(u1_df.index.tolist()), dtype=np.int64)
    u1_y = u1_df.loc[u1_pids, "y_ever"].to_numpy(dtype=np.int64)
    tr_rel, cal_rel = _stratified_split_indices(u1_y, (0.70, 0.30), seed=seed)

    rng = np.random.default_rng(seed)
    def _subsample(pids: np.ndarray, ys: np.ndarray, max_ctrl: int) -> np.ndarray:
        pos = pids[ys == 1]
        neg = pids[ys == 0]
        if len(neg) > max_ctrl:
            neg = np.sort(rng.choice(neg, size=max_ctrl, replace=False))
        return np.sort(np.concatenate([pos, neg]))

    tr_pids = set(_subsample(u1_pids[tr_rel], u1_y[tr_rel], max_ctrl=1800).tolist())
    cal_pids = set(_subsample(u1_pids[cal_rel], u1_y[cal_rel], max_ctrl=300).tolist())

    u2_pids_all = np.array(sorted(u2_df.index.tolist()), dtype=np.int64)
    u2_y_all = u2_df.loc[u2_pids_all, "y_ever"].to_numpy(dtype=np.int64)
    u2_pos = u2_pids_all[u2_y_all == 1]
    u2_neg = u2_pids_all[u2_y_all == 0]
    n_neg_take = max(500 - len(u2_pos), 0)
    u2_neg_take = np.sort(rng.choice(u2_neg, size=min(n_neg_take, len(u2_neg)), replace=False))
    ood_pids = set(np.concatenate([u2_pos, u2_neg_take]).tolist()) - tr_pids - cal_pids

    _verify_disjoint_ids(
        {"train": np.array(sorted(tr_pids)), "cal": np.array(sorted(cal_pids)), "test_ood": np.array(sorted(ood_pids))},
        "sepsis2019_ood_stopping",
    )

    keep_pids = tr_pids | cal_pids | ood_pids
    sub_df = df[(df["Patient_ID"].isin(keep_pids)) & (df["ICULOS"] <= 36)].copy()
    col_vals = [sub_df.columns.get_loc(c) for c in channels]
    col_los = sub_df.columns.get_loc("ICULOS")

    buckets: Dict[str, Tuple[List[np.ndarray], List[float], List[int]]] = {
        "train": ([], [], []), "cal": ([], [], []), "test_ood": ([], [], []),
    }
    for pid, grp in sub_df.groupby("Patient_ID", sort=False):
        sname = "train" if pid in tr_pids else ("cal" if pid in cal_pids else "test_ood")
        arr = grp.to_numpy(dtype=np.float64)
        iculos = arr[:, col_los]
        vals = arr[:, col_vals]
        traj = np.full((len(t_grid), len(channels)), np.nan, dtype=np.float32)
        prev_h = -1.0
        for ti, h_lim in enumerate(t_grid):
            in_b = (iculos > prev_h) & (iculos <= h_lim)
            prev_h = h_lim
            if np.any(in_b):
                sb = vals[in_b]
                for ci in range(len(channels)):
                    col_c = sb[:, ci]
                    fin = col_c[np.isfinite(col_c)]
                    if len(fin) > 0:
                        traj[ti, ci] = float(fin[-1])
        buckets[sname][0].append(traj)
        buckets[sname][1].append(float(elig.loc[pid, "t_onset"]))
        buckets[sname][2].append(int(elig.loc[pid, "y_ever"]))

    X_tr_raw = np.stack(buckets["train"][0], axis=0).astype(np.float32)
    ou_model = fit_empirical_ou_params(
        X_tr_raw, t_grid, channels, delays, costs, log_mask, sigma_assay_sq,
        max_pair_lag=36.0, min_pair_lag=0.9, n_boot=0, seed=seed,
    )

    # Strictly channel-isolated 1D causal continuous-time OU views (Fix 1)
    sp_data: Dict[str, dict] = {}
    for k, (xs, ons, ys) in buckets.items():
        X_arr = np.stack(xs, axis=0).astype(np.float32)
        _, Z_q = _build_causal_episode_views(X_arr, ou_model, t_grid, is_dense=False)
        sp_data[k] = {
            "Z_query": Z_q,
            "t_onset": np.array(ons, dtype=np.float64),
            "y_ever": np.array(ys, dtype=np.int64),
        }

    def _build_step_sets(sp: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Z, ons = sp["Z_query"], sp["t_onset"]
        N, T, D = Z.shape
        Xs_l, ys_l, Xc_l, yc_l = [], [], [], []
        for ti in range(T):
            tv = float(t_grid[ti])
            Xs_l.append(Z[:, ti, :][:, fast_idx])
            ys_l.append((ons <= tv + 6.0).astype(np.int64))
            Xc_l.append(np.nan_to_num(Z[:, ti, :], nan=0.0))
            yc_l.append((ons <= tv + 3.0).astype(np.int64))
        return np.vstack(Xs_l), np.concatenate(ys_l), np.vstack(Xc_l), np.concatenate(yc_l)

    Xs_tr, ys_tr, Xc_tr, yc_tr = _build_step_sets(sp_data["train"])
    Xs_ca, ys_ca, Xc_ca, yc_ca = _build_step_sets(sp_data["cal"])

    # Targeted ~35%-budget confirmation panel chosen strictly on Unit 1 train
    conf_slow = _select_top_channels_train(Xc_tr, yc_tr, slow_all, costs, k=1)
    conf_med = _select_top_channels_train(Xc_tr, yc_tr, med_all, costs, k=3)

    sent_base = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=seed)
    sent_base.fit(Xs_tr, ys_tr)
    sentinel_clf = PlattCalibratedClf(sent_base).fit_cal(Xs_ca, ys_ca)

    conf_base = HistGradientBoostingClassifier(max_depth=4, max_iter=180, learning_rate=0.05, random_state=seed)
    conf_base.fit(Xc_tr, yc_tr)
    confirm_clf = PlattCalibratedClf(conf_base).fit_cal(Xc_ca, yc_ca)
    confirm_engine = SHIGTabularEngine(ou_model, confirm_clf, n_particles=24, n_outer_mc=8, particle_scale=0.15, seed=seed)

    rng_tat = np.random.default_rng(seed + 505)
    crn_cal = td_sep.sample_crn_delays(rng_tat, len(sp_data["cal"]["y_ever"]), len(t_grid))
    crn_ood = td_sep.sample_crn_delays(rng_tat, len(sp_data["test_ood"]["y_ever"]), len(t_grid))

    c_wait = 8.0
    c_err = 90.0
    policies = ["fixed_shig", "delay_only_stop", "myopic_stop", "shig_stop"]
    results_pol: Dict[str, dict] = {}
    j_vecs: Dict[str, np.ndarray] = {}

    for p in policies:
        pt, pc = _tune_triage_thresholds_on_cal(
            p, sp_data["cal"]["Z_query"], t_grid, sp_data["cal"]["t_onset"], sp_data["cal"]["y_ever"],
            ou_model, sentinel_clf, confirm_clf, confirm_engine,
            fast_idx, conf_med, conf_slow, delays, costs, crn_cal,
            c_wait=c_wait, c_err=c_err, dt_min=1.0, dt_max=6.0, slow_reuse_window=8.0,
            ptrig_grid=(0.12, 0.18, 0.25, 0.35),
            pconf_grid=(0.15, 0.22, 0.30, 0.40),
        )
        ev = _evaluate_real_triage_policy(
            p, sp_data["test_ood"]["Z_query"], t_grid, sp_data["test_ood"]["t_onset"], sp_data["test_ood"]["y_ever"],
            ou_model, sentinel_clf, confirm_clf, confirm_engine,
            fast_idx, conf_med, conf_slow, delays, costs, crn_ood,
            p_trig=pt, p_conf=pc, c_wait=c_wait, c_err=c_err,
            dt_min=1.0, dt_max=6.0, slow_reuse_window=8.0,
        )
        results_pol[p] = ev["metrics"]
        j_vecs[p] = ev["joint_cost_vec"]

    for p in policies:
        results_pol[p]["p_vs_shig_stop"] = 1.0 if p == "shig_stop" else _wilcoxon_p(j_vecs["shig_stop"], j_vecs[p])

    n_ood = int(len(sp_data["test_ood"]["y_ever"]))
    n_ev = int(np.sum(sp_data["test_ood"]["y_ever"]))
    med_ons = float(np.median(sp_data["test_ood"]["t_onset"][sp_data["test_ood"]["y_ever"] == 1]))
    print(
        f"[Exp 4D Sepsis OOD] N={n_ood} ({n_ev} onsets, med_onset={med_ons:.1f}h) | "
        f"Fixed J={results_pol['fixed_shig']['total_joint_cost']:.2f} (delay={results_pol['fixed_shig']['post_onset_delay_h']:.2f}h) | "
        f"DelayOnly J={results_pol['delay_only_stop']['total_joint_cost']:.2f} | "
        f"Myopic J={results_pol['myopic_stop']['total_joint_cost']:.2f} (waste={results_pol['myopic_stop']['premature_waste_pct']:.1f}%) | "
        f"SHIG-Stop J={results_pol['shig_stop']['total_joint_cost']:.2f} (delay={results_pol['shig_stop']['post_onset_delay_h']:.2f}h, AUROC={results_pol['shig_stop']['detection_auroc']:.3f}, F1={results_pol['shig_stop']['f1']:.3f})"
    )
    return {
        "n_test_ood": n_ood,
        "n_events": n_ev,
        "median_onset_h": med_ons,
        "c_wait": c_wait,
        "c_err": c_err,
        "conf_channels": [channels[i] for i in conf_slow + conf_med],
        "policies": results_pol,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "exp4a_synthetic_theorem3": run_exp4a_synthetic(seed=2027, n_episodes=800),
        "exp4b_eicu_ood_stopping": run_exp4b_eicu_ood(seed=2027),
        "exp4c_sepsis_ood_stopping": run_exp4d_sepsis_ood(seed=2027),
        "elapsed_seconds": 0.0,
    }
    out["elapsed_seconds"] = float(time.perf_counter() - t0)
    out_path = RESULTS_DIR / "suite4_stopping.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
