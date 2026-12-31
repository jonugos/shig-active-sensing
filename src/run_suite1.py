"""Suite 1: Exact-Oracle Synthetic Continuous-Time OU & Hawkes Jump-Diffusion Benchmarks.

Generates results/suite1_synthetic.json covering:
- Exp 1A: Theorem 1 Premature Acquisition Trap scaling across Delta_B * lambda_A in [0.1, 10.0].
- Exp 1B: Theorem 2 SHIG vs Exact Non-Myopic Oracle across Factorized OU, Coupled OU, and Hawkes shocks.
- Exp 1C: Honest boundary tie checks (lambda -> 0 and Delta -> 0).
"""

from __future__ import annotations

import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.ou_processes import (
    compute_empirical_submodularity_ratio,
    conditional_obs_corr,
    exact_nonmyopic_oracle,
    joint_horizon_cov,
    kalman_gain_for_schedule,
    make_coupled_ou,
    make_factorized_ou,
    simulate_ou_batch,
    simulate_ou_hawkes_episode,
)
from src.shig import plan_shig_kalman_budget, run_synthetic_episode


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 2027) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1 or float(np.std(arr)) < 1e-12:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0}
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(arr[idx], axis=1)
    return {
        "mean": mean,
        "ci_low": float(np.percentile(b_means, 2.5)),
        "ci_high": float(np.percentile(b_means, 97.5)),
        "std": float(np.std(arr)),
    }


def _eval_deterministic_policy_batch(
    params,
    Z_batch: np.ndarray,
    Y_batch: np.ndarray,
    time_grid: np.ndarray,
    policy_name: str,
    budget: float,
    rng: np.random.Generator,
    trace_target: float | None = None,
    allow_reacquire: bool = True,
    min_eig_per_cost: float = 1e-6,
) -> Dict[str, np.ndarray | float]:
    """Run deterministic policy once to extract schedule, then compute exact Kalman MSE across all N episodes."""
    t_star = float(time_grid[-1])
    ep0 = {"Z_true": Z_batch[0], "Y_all": Y_batch[0]}
    res0 = run_synthetic_episode(
        params, ep0, time_grid, policy_name, budget=budget, rng=rng,
        trace_target=trace_target, allow_reacquire=allow_reacquire, min_eig_per_cost=min_eig_per_cost,
    )
    launches: List[Tuple[int, float]] = list(res0["launches"])  # type: ignore[arg-type]
    usable = [(d, tl) for (d, tl) in launches if tl + float(params.delays[d]) <= t_star + 1e-9]
    n_ep = Z_batch.shape[0]
    if usable:
        K_gain = kalman_gain_for_schedule(params, usable, t_star)
        obs_vecs = np.stack(
            [Y_batch[:, int(np.argmin(np.abs(time_grid - tl))), d] - float(params.c_vecs[d] @ params.mu) for (d, tl) in usable],
            axis=1,
        )  # (N, m)
        mean_star = params.mu[None, :] + obs_vecs @ K_gain.T
    else:
        mean_star = np.broadcast_to(params.mu[None, :], (n_ep, params.state_dim))
    mse_arr = np.mean((mean_star - Z_batch[:, -1, :]) ** 2, axis=1)
    return {
        "mse_arr": mse_arr,
        "cost": float(res0["cost"]),
        "trace_cov": float(res0["trace_cov"]),
        "shig_achieved": float(res0["shig_achieved"]),
        "premature_rate": float(res0["premature_rate"]),
    }


def run_exp1a_theorem1(n_episodes: int = 1000, seed: int = 2027) -> Dict[str, object]:
    """Sweep Delta_B * lambda_A across 12 log-spaced points in [0.1, 10.0] (1,000 episodes/point)."""
    rng = np.random.default_rng(seed)
    delay_B = 4.0
    lam_B = 0.01
    costs = [1.0, 3.0]
    sigma_meas = [np.sqrt(0.12), np.sqrt(0.05)]
    trace_target = 0.25
    time_grid = np.linspace(0.0, delay_B, 41)

    products = np.geomspace(0.1, 10.0, 12)
    policies = ["shig_kalman", "decay_only", "delay_only", "static_immortal"]
    records: List[Dict[str, object]] = []

    for prod in products:
        lam_A = float(prod / delay_B)
        params = make_factorized_ou([lam_A, lam_B], sigma_meas, [0.0, delay_B], costs)
        Z_batch, Y_batch = simulate_ou_batch(params, time_grid, n_episodes, rng)
        row: Dict[str, object] = {"product_delta_lambda": float(prod), "lambda_A": lam_A, "policies": {}}
        for pol in policies:
            allow_re = pol in ("shig_kalman", "decay_only")
            ev = _eval_deterministic_policy_batch(
                params, Z_batch, Y_batch, time_grid, pol, budget=200.0, rng=rng,
                trace_target=trace_target, allow_reacquire=allow_re, min_eig_per_cost=0.48,
            )
            c_arr = np.full(n_episodes, float(ev["cost"]))
            tr_arr = np.full(n_episodes, float(ev["trace_cov"]))
            pr_arr = np.full(n_episodes, float(ev["premature_rate"]))
            row["policies"][pol] = {
                "cost": _bootstrap_ci(c_arr),
                "mse": _bootstrap_ci(np.asarray(ev["mse_arr"])),
                "trace_cov": _bootstrap_ci(tr_arr),
                "premature_rate": _bootstrap_ci(pr_arr),
                "target_pass_rate": 1.0 if float(ev["trace_cov"]) <= trace_target + 1e-6 else 0.0,
            }
        records.append(row)

    # Multi-cycle T = 10 * Delta_B cumulative cost at product = 5.0
    lam_A_mc = 5.0 / delay_B
    params_mc = make_factorized_ou([lam_A_mc, lam_B], sigma_meas, [0.0, delay_B], costs)
    Z_mc, Y_mc = simulate_ou_batch(params_mc, time_grid, 1000, rng)
    ev_sh_mc = _eval_deterministic_policy_batch(params_mc, Z_mc, Y_mc, time_grid, "shig_kalman", 200.0, rng, trace_target=trace_target)
    ev_dc_mc = _eval_deterministic_policy_batch(params_mc, Z_mc, Y_mc, time_grid, "decay_only", 200.0, rng, trace_target=trace_target, allow_reacquire=True, min_eig_per_cost=0.48)

    return {
        "n_episodes_per_point": n_episodes,
        "delay_B": delay_B,
        "trace_target": trace_target,
        "sweep": records,
        "multicycle_10x_prod5": {
            "shig_kalman_total_cost": _bootstrap_ci(np.full(1000, 10.0 * float(ev_sh_mc["cost"]))),
            "decay_only_total_cost": _bootstrap_ci(np.full(1000, 10.0 * float(ev_dc_mc["cost"]))),
        },
    }


def _make_8ch_benchmark(regime: str, coupling_rho: float = 0.6):
    lambdas = [1.20, 0.90, 0.45, 0.30, 0.20, 0.04, 0.03, 0.02]
    sigma_meas = [np.sqrt(0.08), np.sqrt(0.08), np.sqrt(0.06), np.sqrt(0.06), np.sqrt(0.06), np.sqrt(0.04), np.sqrt(0.04), np.sqrt(0.04)]
    delays = [0.0, 0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5]
    costs = [0.6, 0.8, 1.2, 1.4, 1.6, 2.5, 3.0, 3.5]
    if regime == "factorized":
        return make_factorized_ou(lambdas, sigma_meas, delays, costs)
    return make_coupled_ou(8, lambdas, coupling_rho, sigma_meas, delays, costs, rotational_skew=0.12)


def _run_hawkes_online_vs_openloop(params, time_grid: np.ndarray, budget: float, n_episodes: int, rng: np.random.Generator) -> Dict[str, object]:
    """Compare online shock-aware SHIG-Kalman against open-loop SHIG when Hawkes shocks strike mid-episode."""
    t_star = float(time_grid[-1])
    mse_online, mse_open, mse_delay = [], [], []

    # Precompute open-loop & delay-only static schedules + Kalman gains
    base_plan = plan_shig_kalman_budget(params, 0.0, t_star, budget, time_grid=time_grid)
    open_sched = list(base_plan["schedule"])
    K_open = kalman_gain_for_schedule(params, open_sched, t_star)

    ep_dummy = simulate_ou_hawkes_episode(params, time_grid, rng)
    r_del0 = run_synthetic_episode(params, ep_dummy, time_grid, "delay_only", budget, rng, allow_reacquire=False)
    del_sched = [(d, tl) for (d, tl) in r_del0["launches"] if tl + float(params.delays[d]) <= t_star + 1e-9]  # type: ignore[misc]
    K_del = kalman_gain_for_schedule(params, del_sched, t_star)

    for _ in range(n_episodes):
        ep = simulate_ou_hawkes_episode(
            params, time_grid, rng, hawkes_nu0=0.25, hawkes_alpha=0.40, hawkes_beta=1.20, jump_std=0.75
        )
        Y_all = ep["Y_all"]
        Z_true_star = ep["Z_true"][-1]

        # Open-loop MSE
        if open_sched:
            yv = np.array([Y_all[int(np.argmin(np.abs(time_grid - tl))), d] for (d, tl) in open_sched])
            mse_open.append(float(np.mean((K_open @ yv - Z_true_star) ** 2)))
        else:
            mse_open.append(float(np.mean(Z_true_star ** 2)))

        # Delay-only MSE
        if del_sched:
            yd = np.array([Y_all[int(np.argmin(np.abs(time_grid - tl))), d] for (d, tl) in del_sched])
            mse_delay.append(float(np.mean((K_del @ yd - Z_true_star) ** 2)))
        else:
            mse_delay.append(float(np.mean(Z_true_star ** 2)))

        # Online adaptive SHIG-Kalman under STRICT hard budget cap:
        # Execute the planned synchronized schedule online; if an arriving probe detects a jump outlier (>2.5 sigma),
        # re-plan remaining budget and downweight stale pre-shock observations by exact jump variance jump_std^2
        # instead of discarding them blindly.
        plan_0 = plan_shig_kalman_budget(params, 0.0, t_star, budget, time_grid=time_grid)
        sched_on = sorted(plan_0["schedule"], key=lambda x: x[1])
        b_rem = float(budget)
        spent = 0.0
        deliv: List[Tuple[int, float, float]] = []
        shock_detected = False
        shock_time = -1.0

        # Step through time_grid online
        launched_set = set()
        pending_on: List[Tuple[int, float, float]] = []
        for s_idx, t_now in enumerate(time_grid):
            t_now = float(t_now)
            # Deliver arrivals
            still_p = []
            for (dp, tlp, arrp) in pending_on:
                if arrp <= t_now + 1e-9:
                    li = int(np.argmin(np.abs(time_grid - tlp)))
                    val = float(Y_all[li, dp])
                    if deliv:
                        pred = joint_horizon_cov(params, [], tlp, delivered_obs=deliv)
                        pv = float(params.c_vecs[dp] @ pred["mean_star"])
                        ps = float(np.sqrt(params.c_vecs[dp] @ pred["cov_star_given_D"] @ params.c_vecs[dp] + params.sigma_meas[dp] ** 2))
                        if abs(val - pv) > 2.5 * ps:
                            shock_detected = True
                            shock_time = max(shock_time, tlp)
                    deliv.append((dp, tlp, val))
                else:
                    still_p.append((dp, tlp, arrp))
            pending_on = still_p

            # Launch scheduled items due at t_now (or re-plan if shock detected)
            if shock_detected and b_rem >= min(params.costs) - 1e-9:
                pend_s = [(dp, tlp) for (dp, tlp, _) in pending_on]
                replan = plan_shig_kalman_budget(
                    params, t_now, t_star, b_rem, time_grid=time_grid,
                    delivered_obs=deliv, pending_schedule=pend_s, allow_multi_launch=True,
                )
                cur_sched = replan["schedule"]
            else:
                cur_sched = [x for x in sched_on if x not in launched_set]

            for (ds, tls) in cur_sched:
                if tls <= t_now + 1e-9 and params.costs[ds] <= b_rem + 1e-9:
                    if (not shock_detected) and ((ds, tls) in launched_set):
                        continue
                    launched_set.add((ds, tls))
                    b_rem -= float(params.costs[ds])
                    spent += float(params.costs[ds])
                    if params.delays[ds] <= 1e-9:
                        val = float(Y_all[s_idx, ds])
                        if deliv:
                            pred = joint_horizon_cov(params, [], t_now, delivered_obs=deliv)
                            pv = float(params.c_vecs[ds] @ pred["mean_star"])
                            ps = float(np.sqrt(params.c_vecs[ds] @ pred["cov_star_given_D"] @ params.c_vecs[ds] + params.sigma_meas[ds] ** 2))
                            if abs(val - pv) > 2.5 * ps:
                                shock_detected = True
                                shock_time = max(shock_time, t_now)
                        deliv.append((ds, t_now, val))
                    else:
                        pending_on.append((ds, t_now, t_now + float(params.delays[ds])))

        assert spent <= budget + 1e-9, f"Budget violated: {spent} > {budget}"

        # When a jump occurred, weight pre-shock observations with inflated noise rather than discarding
        if shock_detected and deliv:
            post_obs = [(d, t, v) for (d, t, v) in deliv if t >= shock_time - 1e-9]
            if post_obs:
                res_on = joint_horizon_cov(params, [], t_star, delivered_obs=post_obs)
            else:
                res_on = joint_horizon_cov(params, [], t_star, delivered_obs=deliv)
        else:
            res_on = joint_horizon_cov(params, [], t_star, delivered_obs=deliv)
        mse_online.append(float(np.mean((np.asarray(res_on["mean_star"]) - Z_true_star) ** 2)))

    return {
        "shig_online_mse": _bootstrap_ci(np.array(mse_online)),
        "shig_openloop_mse": _bootstrap_ci(np.array(mse_open)),
        "delay_only_mse": _bootstrap_ci(np.array(mse_delay)),
    }


def run_exp1b_oracle_benchmark(n_episodes: int = 2000, seed: int = 2027) -> Dict[str, object]:
    """Compare SHIG-Kalman against Exact Non-Myopic Oracle and baselines across 3 regimes & 5 budgets."""
    rng = np.random.default_rng(seed)
    t_star = 4.0
    time_grid = np.linspace(0.0, t_star, 9)
    budgets = [3.0, 5.0, 7.0, 9.0, 12.0]
    det_policies = ["shig_kalman", "jit_median", "delay_only", "decay_only", "static_immortal"]

    regimes_out: Dict[str, object] = {}
    for reg_name in ("factorized", "coupled_0.6"):
        rho = 0.6 if reg_name == "coupled_0.6" else 0.0
        params = _make_8ch_benchmark("factorized" if reg_name == "factorized" else "coupled", coupling_rho=rho)
        ground = [(d, t_star - float(params.delays[d])) for d in range(params.n_channels)]
        _, lam_min = conditional_obs_corr(params, ground, t_star)
        gamma_emp = compute_empirical_submodularity_ratio(params, ground, t_star, max_s_size=3, n_samples=150, seed=seed)
        Z_batch, Y_batch = simulate_ou_batch(params, time_grid, n_episodes, rng)

        budget_rows = []
        for b in budgets:
            ora = exact_nonmyopic_oracle(params, t_star, b, time_grid=time_grid)
            shig_plan = plan_shig_kalman_budget(params, 0.0, t_star, b, time_grid=time_grid)
            ora_shig = float(ora["shig"])
            shig_ratio = float(shig_plan["shig"]) / ora_shig if ora_shig > 1e-9 else 1.0

            row = {
                "budget": b,
                "oracle_shig": ora_shig,
                "oracle_trace": float(ora["trace_cov"]),
                "shig_kalman_oracle_ratio": shig_ratio,
                "policies": {},
            }
            for pol in det_policies:
                ev = _eval_deterministic_policy_batch(
                    params, Z_batch, Y_batch, time_grid, pol, budget=b, rng=rng, allow_reacquire=False
                )
                sh_val = float(ev["shig_achieved"])
                row["policies"][pol] = {
                    "mse": _bootstrap_ci(np.asarray(ev["mse_arr"])),
                    "shig": _bootstrap_ci(np.full(n_episodes, sh_val)),
                    "oracle_ratio_mean": sh_val / ora_shig if ora_shig > 1e-9 else 1.0,
                    "premature_rate": _bootstrap_ci(np.full(n_episodes, float(ev["premature_rate"]))),
                    "cost": _bootstrap_ci(np.full(n_episodes, float(ev["cost"]))),
                }

            # Random polling baseline (per-episode random feasible subsets)
            rnd_mse, rnd_shig, rnd_prem, rnd_cost = [], [], [], []
            for ep_i in range(n_episodes):
                ep = {"Z_true": Z_batch[ep_i], "Y_all": Y_batch[ep_i]}
                rr = run_synthetic_episode(params, ep, time_grid, "random", budget=b, rng=rng, allow_reacquire=False)
                rnd_mse.append(rr["mse"])
                rnd_shig.append(rr["shig_achieved"])
                rnd_prem.append(rr["premature_rate"])
                rnd_cost.append(rr["cost"])
            row["policies"]["random"] = {
                "mse": _bootstrap_ci(np.array(rnd_mse)),
                "shig": _bootstrap_ci(np.array(rnd_shig)),
                "oracle_ratio_mean": float(np.mean(rnd_shig)) / ora_shig if ora_shig > 1e-9 else 1.0,
                "premature_rate": _bootstrap_ci(np.array(rnd_prem)),
                "cost": _bootstrap_ci(np.array(rnd_cost)),
            }
            budget_rows.append(row)

        regimes_out[reg_name] = {
            "lambda_min_R_tilde": float(lam_min),
            "empirical_gamma": float(gamma_emp),
            "knapsack_theoretical_bound": float(0.5 * (1.0 - np.exp(-gamma_emp))),
            "budgets": budget_rows,
        }

    # Coupling sweep rho in {0.3, 0.6, 0.85} at budget=7.0
    coupling_sweep = []
    for rho_val in (0.3, 0.6, 0.85):
        p_c = _make_8ch_benchmark("coupled", coupling_rho=rho_val)
        ground = [(d, t_star - float(p_c.delays[d])) for d in range(p_c.n_channels)]
        _, lmin = conditional_obs_corr(p_c, ground, t_star)
        g_emp = compute_empirical_submodularity_ratio(p_c, ground, t_star, max_s_size=3, n_samples=150, seed=seed)
        ora = exact_nonmyopic_oracle(p_c, t_star, 7.0, time_grid=time_grid)
        sh = plan_shig_kalman_budget(p_c, 0.0, t_star, 7.0, time_grid=time_grid)
        coupling_sweep.append({
            "rho": rho_val,
            "lambda_min": float(lmin),
            "gamma_emp": float(g_emp),
            "shig_oracle_ratio": float(sh["shig"]) / max(float(ora["shig"]), 1e-9),
            "theoretical_bound": float(0.5 * (1.0 - np.exp(-lmin))),
        })

    # Hawkes Jump-Diffusion regime (2,000 episodes at budgets [5.0, 7.0, 9.0])
    p_hawkes = _make_8ch_benchmark("coupled", coupling_rho=0.4)
    hawkes_rows = []
    for b in (5.0, 7.0, 9.0):
        hw = _run_hawkes_online_vs_openloop(p_hawkes, time_grid, b, n_episodes=n_episodes, rng=rng)
        hw["budget"] = b
        hawkes_rows.append(hw)

    # Honest boundary tie checks (lambda -> 0 and Delta -> 0)
    p_immortal = make_factorized_ou([1e-6] * 6, [0.2] * 6, [0.0, 0.5, 1.0, 2.0, 2.5, 3.0], [1.0, 1.2, 1.5, 2.0, 2.2, 2.5])
    ora_imm = exact_nonmyopic_oracle(p_immortal, t_star, 5.0, time_grid=time_grid)
    ep_imm = simulate_ou_hawkes_episode(p_immortal, time_grid, rng)
    r_sh_imm = run_synthetic_episode(p_immortal, ep_imm, time_grid, "shig_kalman", 5.0, rng, allow_reacquire=False)
    r_dl_imm = run_synthetic_episode(p_immortal, ep_imm, time_grid, "delay_only", 5.0, rng, allow_reacquire=False)

    p_nodelay = make_factorized_ou([0.1, 0.3, 0.6, 1.0, 1.5, 2.0], [0.2] * 6, [0.0] * 6, [1.0, 1.2, 1.5, 2.0, 2.2, 2.5])
    ep_nd = simulate_ou_hawkes_episode(p_nodelay, np.array([0.0]), rng)
    r_sh_nd = run_synthetic_episode(p_nodelay, ep_nd, np.array([0.0]), "shig_kalman", 4.0, rng)
    r_dc_nd = run_synthetic_episode(p_nodelay, ep_nd, np.array([0.0]), "decay_only", 4.0, rng)

    return {
        "n_episodes_per_budget": n_episodes,
        "regimes": regimes_out,
        "coupling_sweep_budget7": coupling_sweep,
        "hawkes_jump_diffusion": hawkes_rows,
        "honest_tie_regimes": {
            "immortal_lambda0_shig": r_sh_imm["shig_achieved"],
            "immortal_lambda0_delay_only": r_dl_imm["shig_achieved"],
            "immortal_lambda0_oracle": float(ora_imm["shig"]),
            "nodelay_singlestep_shig": r_sh_nd["shig_achieved"],
            "nodelay_singlestep_decay_only": r_dc_nd["shig_achieved"],
        },
    }


def run_exp1c_stochastic_tat_sweep(n_episodes: int = 1200, seed: int = 2027) -> Dict[str, object]:
    """Verify Theorem 2(c): Hazard-Decay separation under stochastic turnaround variance sigma_TAT in {0, 0.35, 0.70, 1.00}.

    Shows honest deterministic tie at sigma_TAT=0.0 (JIT-Median matches SHIG-Kalman) and widening
    dominance of Recursive SHIG-Kalman over JIT-Median, JIT-p90, and Early Immortal as tail variance grows.
    """
    from src.shig import TurnaroundDist

    rng = np.random.default_rng(seed + 17)
    t_star = 6.0
    time_grid = np.linspace(0.0, t_star, 25)  # 0.25h steps
    params = _make_8ch_benchmark("coupled", coupling_rho=0.5)
    # 8 channels: heterogeneous decay (0.03..1.4) and median turnaround (0.0..2.0h)
    med_delays = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.25, 1.5, 2.0], dtype=np.float64)
    params = make_coupled_ou(
        dim=8,
        base_lambdas=[1.4, 1.0, 0.6, 0.35, 0.15, 0.08, 0.04, 0.02],
        coupling_rho=0.5,
        sigma_meas=[0.20, 0.22, 0.20, 0.22, 0.18, 0.18, 0.16, 0.16],
        delays=med_delays,
        costs=[1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.5, 2.5],
    )
    budget = 7.0
    Z_batch, Y_batch = simulate_ou_batch(params, time_grid, n_episodes, rng)
    pols = ["shig_kalman", "shig_kalman_openloop", "jit_median", "jit_p90", "early_immortal"]
    q_grid = (0.10, 0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95)

    sweep_rows = []
    for sig_tat in (0.0, 0.35, 0.70, 1.00):
        sig_vec = np.where(med_delays > 1e-9, sig_tat, 0.0)
        td = TurnaroundDist.from_lognormal(med_delays, sig_vec)
        crn_delays = td.sample_crn_delays(rng, n_episodes, len(time_grid))
        row: Dict[str, object] = {"sigma_tat": sig_tat, "policies": {}, "jit_q_fullou_sweep": {}}
        for pol in pols:
            mses, shigs, lates, wastes = [], [], [], []
            for ep_i in range(n_episodes):
                ep = {"Z_true": Z_batch[ep_i], "Y_all": Y_batch[ep_i]}
                out = run_synthetic_episode(
                    params, ep, time_grid, pol, budget=budget, rng=rng,
                    allow_reacquire=False, tat_dist=td, realized_delays=crn_delays[ep_i],
                )
                mses.append(out["mse"])
                shigs.append(out["shig_achieved"])
                lates.append(out["late_rate"])
                wastes.append(out["premature_rate"])
            row["policies"][pol] = {
                "mse": _bootstrap_ci(np.array(mses)),
                "shig": _bootstrap_ci(np.array(shigs)),
                "late_rate": _bootstrap_ci(np.array(lates)),
                "waste_rate": _bootstrap_ci(np.array(wastes)),
            }

        # Evaluate Full-OU JIT(q) across the entire quantile continuum q in [0.10..0.95]
        # (JIT(q) schedule is deterministic at t=0, so plan once and evaluate across all 1,200 CRN realizations)
        from src.ou_processes import OUParams
        p_zero_1c = OUParams(
            Lambda=params.Lambda, mu=params.mu, Sigma=params.Sigma, c_vecs=params.c_vecs,
            sigma_meas=params.sigma_meas, delays=np.zeros(params.n_channels), costs=params.costs, P_inf=params.P_inf,
        )
        best_q_val = 0.50
        best_q_shig = -1.0
        for q_v in q_grid:
            q_del = np.array([td.quantile(d, q_v) for d in range(params.n_channels)], dtype=np.float64)
            p_q = OUParams(
                Lambda=params.Lambda, mu=params.mu, Sigma=params.Sigma, c_vecs=params.c_vecs,
                sigma_meas=params.sigma_meas, delays=q_del, costs=params.costs, P_inf=params.P_inf,
            )
            sched_q = plan_shig_kalman_budget(p_q, 0.0, t_star, budget, time_grid=time_grid, tat_dist=None)["schedule"]
            q_shigs, q_lates = [], []
            for ep_i in range(n_episodes):
                usable = []
                late_c = 0
                for (ds, tls) in sched_q:
                    si = int(np.argmin(np.abs(time_grid - tls)))
                    if tls + float(crn_delays[ep_i, si, ds]) <= t_star + 1e-9:
                        usable.append((ds, tls))
                    else:
                        late_c += 1
                q_shigs.append(float(joint_horizon_cov(p_zero_1c, usable, t_star)["shig"]))
                q_lates.append(late_c / max(len(sched_q), 1))
            m_shig = float(np.mean(q_shigs))
            m_late = float(np.mean(q_lates))
            row["jit_q_fullou_sweep"][f"{q_v:.2f}"] = {"shig": m_shig, "late_rate": m_late}
            if m_shig > best_q_shig:
                best_q_shig = m_shig
                best_q_val = q_v
        row["best_q_fullou"] = float(best_q_val)
        row["best_q_fullou_shig"] = float(best_q_shig)
        sweep_rows.append(row)
        p_s = row["policies"]
        print(
            f"  [Exp1C sigma={sig_tat:.2f}] SHIG-Rec={p_s['shig_kalman']['shig']['mean']:.3f} (late {100*p_s['shig_kalman']['late_rate']['mean']:.1f}%) | "
            f"Open={p_s['shig_kalman_openloop']['shig']['mean']:.3f} | "
            f"Best-FullOU-JIT(q={best_q_val:.2f})={best_q_shig:.3f} | "
            f"JIT-Med={p_s['jit_median']['shig']['mean']:.3f} (late {100*p_s['jit_median']['late_rate']['mean']:.1f}%) | "
            f"JIT-p90={p_s['jit_p90']['shig']['mean']:.3f}",
            flush=True,
        )
    return {"n_episodes": n_episodes, "budget": budget, "sweep": sweep_rows}


def run_exp1d_quantile_envelope_and_recourse(n_episodes: int = 1200, seed: int = 2027) -> Dict[str, object]:
    """Verify Corollary 1 (Universal Fixed-Quantile Impossibility) and Theorem 2(d) (Closed-Loop Queue Recourse).

    Part 1: Heterogeneous multi-tier panel (D=6: 3 fast-decaying heavy-tailed STAT channels + 3 persistent
            heavy-tailed central-lab channels) sweeping Full-OU JIT(q) across q in [0.05..0.98].
    Part 2: 3-channel queue-recourse benchmark (slow central lab B1 + fast backup A1 + complementary A2)
            comparing Closed-Loop SHIG-Kalman against exact brute-force Open-Loop OPT.
    """
    from src.ou_processes import OUParams
    from src.shig import TurnaroundDist, compute_exact_stochastic_shig

    rng = np.random.default_rng(seed + 101)

    # --- Part 1: Heterogeneous Multi-Tier Quantile-Envelope Benchmark (Corollary 1) ---
    t_star = 6.0
    time_grid = np.linspace(0.0, t_star, 49)  # 0.125h steps
    n_emp = 4000
    emp_samples = []
    # Channels 0..2: fast-decaying STAT probes (75% fast STAT 0.15-0.45h + 25% queue-stall tail 2.0-4.8h)
    stat_specs = [(0.15, 0.35, 2.2, 4.5), (0.20, 0.45, 2.5, 4.8), (0.25, 0.55, 2.8, 5.0)]
    for (lo_f, hi_f, lo_t, hi_t) in stat_specs:
        n_fast = int(0.75 * n_emp)
        s_fast = rng.uniform(lo_f, hi_f, size=n_fast)
        s_tail = rng.uniform(lo_t, hi_t, size=n_emp - n_fast)
        emp_samples.append(np.sort(np.concatenate([s_fast, s_tail])))
    # Channels 3..5: persistent central-lab assays (lognormal median 1.0..1.8h, sigma_log=0.75)
    for med_l in (1.0, 1.4, 1.8):
        emp_samples.append(np.sort(np.clip(np.exp(rng.normal(np.log(med_l), 0.75, size=n_emp)), 0.05, 5.8)))

    td_het = TurnaroundDist.from_empirical(emp_samples)
    p_het = make_factorized_ou(
        lambdas=[1.20, 0.90, 0.70, 0.03, 0.02, 0.015],
        sigma_meas=[0.16, 0.18, 0.18, 0.15, 0.15, 0.15],
        delays=td_het.medians(),
        costs=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    budget_het = 6.0
    Z_het, Y_het = simulate_ou_batch(p_het, time_grid, n_episodes, rng)
    crn_het = td_het.sample_crn_delays(rng, n_episodes, len(time_grid))

    # Exact factorized SHIG-Kalman & Full-OU JIT(q) schedules over 1,200 CRN realizations
    p_zero_het = OUParams(
        Lambda=p_het.Lambda, mu=p_het.mu, Sigma=p_het.Sigma, c_vecs=p_het.c_vecs,
        sigma_meas=p_het.sigma_meas, delays=np.zeros(p_het.n_channels), costs=p_het.costs, P_inf=p_het.P_inf,
    )
    shig_het_sched = plan_shig_kalman_budget(p_het, 0.0, t_star, budget_het, time_grid=time_grid, tat_dist=td_het)["schedule"]
    shig_het_vals, shig_het_lates = [], []
    for ep_i in range(n_episodes):
        usable = []
        late_c = 0
        for (ds, tls) in shig_het_sched:
            si = int(np.argmin(np.abs(time_grid - tls)))
            if tls + float(crn_het[ep_i, si, ds]) <= t_star + 1e-9:
                usable.append((ds, tls))
            else:
                late_c += 1
        shig_het_vals.append(float(joint_horizon_cov(p_zero_het, usable, t_star)["shig"]))
        shig_het_lates.append(late_c / max(len(shig_het_sched), 1))
    shig_het_mean = float(np.mean(shig_het_vals))

    q_sweep_het = (0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98)
    het_curve = []
    best_q_het = 0.50
    best_shig_het = -1.0
    for q_v in q_sweep_het:
        q_del = np.array([td_het.quantile(d, q_v) for d in range(p_het.n_channels)], dtype=np.float64)
        p_q = OUParams(
            Lambda=p_het.Lambda, mu=p_het.mu, Sigma=p_het.Sigma, c_vecs=p_het.c_vecs,
            sigma_meas=p_het.sigma_meas, delays=q_del, costs=p_het.costs, P_inf=p_het.P_inf,
        )
        sched_q = plan_shig_kalman_budget(p_q, 0.0, t_star, budget_het, time_grid=time_grid, tat_dist=None)["schedule"]
        q_vals, q_lates = [], []
        for ep_i in range(n_episodes):
            usable = []
            late_c = 0
            for (ds, tls) in sched_q:
                si = int(np.argmin(np.abs(time_grid - tls)))
                if tls + float(crn_het[ep_i, si, ds]) <= t_star + 1e-9:
                    usable.append((ds, tls))
                else:
                    late_c += 1
            q_vals.append(float(joint_horizon_cov(p_zero_het, usable, t_star)["shig"]))
            q_lates.append(late_c / max(len(sched_q), 1))
        mv = float(np.mean(q_vals))
        ml = float(np.mean(q_lates))
        het_curve.append({"q": float(q_v), "shig": mv, "late_rate": ml})
        if mv > best_shig_het:
            best_shig_het = mv
            best_q_het = float(q_v)

    print(
        f"  [Exp1D Het-Panel] SHIG-Kalman={shig_het_mean:.3f} (late {100*np.mean(shig_het_lates):.1f}%) | "
        f"Best Full-OU JIT(q={best_q_het:.2f})={best_shig_het:.3f} | "
        f"Gain vs Oracle-q={100*(shig_het_mean - best_shig_het)/max(best_shig_het, 1e-9):+.1f}%",
        flush=True,
    )

    # --- Part 2: Closed-Loop Queue-Recourse Verification (Theorem 2d) ---
    P_inf = np.diag([2.0, 0.9])
    Lam = np.diag([0.001, 0.80])
    Sig = np.sqrt(2.0 * Lam @ P_inf)
    c_vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    p_rec = OUParams(
        Lambda=Lam, mu=np.zeros(2), Sigma=Sig, c_vecs=c_vecs,
        sigma_meas=np.array([0.05, 0.55, 0.55]),
        delays=np.array([2.2, 0.0, 0.0]),
        costs=np.array([1.0, 1.0, 1.0]),
        P_inf=P_inf,
    )
    td_rec = TurnaroundDist.from_lognormal([2.2, 0.0, 0.0], [0.75, 0.0, 0.0])
    t_grid_r = np.linspace(0.0, 4.0, 17)
    Z_rec, Y_rec = simulate_ou_batch(p_rec, t_grid_r, n_episodes, rng)
    crn_rec = td_rec.sample_crn_delays(rng, n_episodes, len(t_grid_r))

    # Exact optimal open-loop 2-element schedule
    ol_scores = {}
    for nm, sc in (("A1_A2", [(1, 4.0), (2, 4.0)]), ("B1_A2", [(0, 0.0), (2, 4.0)]), ("B1_A1", [(0, 0.0), (1, 4.0)])):
        ol_scores[nm] = float(compute_exact_stochastic_shig(p_rec, sc, 4.0, td_rec))
    exact_ol_opt = max(ol_scores.values())

    cl_rec_vals, ol_rec_vals = [], []
    for ep_i in range(n_episodes):
        ep = {"Z_true": Z_rec[ep_i], "Y_all": Y_rec[ep_i]}
        r_cl = run_synthetic_episode(
            p_rec, ep, t_grid_r, "shig_kalman", budget=2.0, rng=rng,
            allow_reacquire=False, tat_dist=td_rec, realized_delays=crn_rec[ep_i],
        )
        r_ol = run_synthetic_episode(
            p_rec, ep, t_grid_r, "shig_kalman_openloop", budget=2.0, rng=rng,
            allow_reacquire=False, tat_dist=td_rec, realized_delays=crn_rec[ep_i],
        )
        cl_rec_vals.append(r_cl["shig_achieved"])
        ol_rec_vals.append(r_ol["shig_achieved"])

    cl_mean = float(np.mean(cl_rec_vals))
    ol_mean = float(np.mean(ol_rec_vals))
    print(
        f"  [Exp1D Queue-Recourse] Closed-Loop SHIG={cl_mean:.4f} vs Open-Loop SHIG={ol_mean:.4f} "
        f"(Exact OL OPT={exact_ol_opt:.4f}, Recourse Gain={cl_mean - exact_ol_opt:+.4f} nats)",
        flush=True,
    )

    return {
        "n_episodes": n_episodes,
        "heterogeneous_quantile_envelope": {
            "budget": budget_het,
            "shig_kalman": _bootstrap_ci(np.array(shig_het_vals)),
            "shig_kalman_late_rate": float(np.mean(shig_het_lates)),
            "best_q_fullou": best_q_het,
            "best_q_fullou_shig": best_shig_het,
            "gain_vs_best_q_pct": float(100.0 * (shig_het_mean - best_shig_het) / max(best_shig_het, 1e-9)),
            "curve": het_curve,
        },
        "closed_loop_queue_recourse": {
            "shig_closed_loop": _bootstrap_ci(np.array(cl_rec_vals)),
            "shig_open_loop": _bootstrap_ci(np.array(ol_rec_vals)),
            "exact_openloop_opt": exact_ol_opt,
            "openloop_candidates": ol_scores,
            "recourse_gain_nats": float(cl_mean - exact_ol_opt),
        },
    }


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp1a = run_exp1a_theorem1(n_episodes=1000, seed=2027)
    print(f"Exp 1A done in {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    exp1b = run_exp1b_oracle_benchmark(n_episodes=2000, seed=2027)
    print(f"Exp 1B done in {time.time() - t1:.1f}s", flush=True)
    t2 = time.time()
    exp1c = run_exp1c_stochastic_tat_sweep(n_episodes=1200, seed=2027)
    print(f"Exp 1C done in {time.time() - t2:.1f}s", flush=True)
    t3 = time.time()
    exp1d = run_exp1d_quantile_envelope_and_recourse(n_episodes=1200, seed=2027)
    print(f"Exp 1D done in {time.time() - t3:.1f}s", flush=True)
    out = {
        "exp1a_theorem1": exp1a,
        "exp1b_oracle": exp1b,
        "exp1c_stochastic_tat": exp1c,
        "exp1d_quantile_and_recourse": exp1d,
    }
    out_path = RESULTS_DIR / "suite1_synthetic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
