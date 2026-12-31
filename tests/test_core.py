"""Unit tests verifying Theorems 1 & 2, exact OU identities, MLE recovery, and zero-leakage checks."""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*iprint.*")

import numpy as np
import pytest

from src.ou_processes import (
    compute_empirical_submodularity_ratio,
    conditional_obs_corr,
    effective_precision,
    exact_nonmyopic_oracle,
    joint_horizon_cov,
    make_coupled_ou,
    make_factorized_ou,
    simulate_ou_hawkes_episode,
)
from src.shig import fit_empirical_ou_params, plan_shig_kalman_budget, run_synthetic_episode


def _verify_disjoint_ids(splits: dict[str, np.ndarray]) -> int:
    keys = list(splits.keys())
    overlap = 0
    for i in range(len(keys)):
        si = set(np.asarray(splits[keys[i]]).tolist())
        for j in range(i + 1, len(keys)):
            sj = set(np.asarray(splits[keys[j]]).tolist())
            overlap += len(si & sj)
    if overlap > 0:
        raise AssertionError(f"Leakage detected: {overlap} overlapping IDs")
    return overlap


def test_ou_stationary_and_backward_variance_consistency() -> None:
    """Forward Kalman variance agrees to <1e-12 with exact age-attenuated precision w_d(delta)."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        lam = float(rng.uniform(0.05, 3.0))
        s_inf_sq = float(rng.uniform(0.3, 4.0))
        s_meas_sq = float(rng.uniform(0.02, 0.8))
        delta = float(rng.uniform(0.0, 8.0))
        rho_sq = s_inf_sq / (s_inf_sq + s_meas_sq)

        var_fwd = s_inf_sq * (1.0 - rho_sq * np.exp(-2.0 * lam * delta))
        w_d = effective_precision(lam, s_meas_sq, s_inf_sq, delta)
        var_bwd = 1.0 / (1.0 / s_inf_sq + w_d)
        assert abs(var_fwd - var_bwd) < 1e-12

        params = make_factorized_ou([lam], [np.sqrt(s_meas_sq)], [0.0], [1.0], stationary_vars=[s_inf_sq])
        res = joint_horizon_cov(params, [(0, 10.0 - delta)], t_star=10.0)
        var_joint = float(res["cov_star_given_DPS"][0, 0])
        assert abs(var_joint - var_fwd) < 1e-11

    assert effective_precision(1.0, 0.1, 1.0, 100.0) < 1e-50


def test_logdet_exact_submodularity() -> None:
    """Verify exact diminishing returns Delta(e | A) >= Delta(e | B) for A subset B (Theorem 2a)."""
    rng = np.random.default_rng(123)
    K, D = 3, 6
    c_vecs = rng.normal(size=(D, K))
    params_ind = make_factorized_ou(
        lambdas=[0.2, 0.4, 0.8, 1.2, 0.3, 0.9],
        sigma_meas=[0.2] * D,
        delays=[0.0, 0.5, 1.0, 1.5, 0.2, 2.0],
        costs=[1.0] * D,
    )
    t_star = 4.0
    ground = [(d, t_star - float(params_ind.delays[d])) for d in range(D)]
    for _ in range(300):
        perm = rng.permutation(D)
        a_sz = int(rng.integers(0, D - 2))
        b_sz = int(rng.integers(a_sz, D - 1))
        e = int(perm[D - 1])
        A = [ground[i] for i in perm[:a_sz]]
        B = [ground[i] for i in perm[:b_sz]]
        fA = float(joint_horizon_cov(params_ind, A, t_star)["shig"])
        fAe = float(joint_horizon_cov(params_ind, A + [ground[e]], t_star)["shig"])
        fB = float(joint_horizon_cov(params_ind, B, t_star)["shig"])
        fBe = float(joint_horizon_cov(params_ind, B + [ground[e]], t_star)["shig"])
        assert (fAe - fA) >= (fBe - fB) - 1e-12

    Sigma_star = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.4], [-0.3, 0.4, 1.0]])
    for _ in range(200):
        perm = rng.permutation(D)
        a_sz = int(rng.integers(0, D - 2))
        b_sz = int(rng.integers(a_sz, D - 1))
        e = int(perm[D - 1])

        def logdet_fn(idxs: np.ndarray) -> float:
            prec = np.zeros((K, K))
            for idx in idxs:
                w = effective_precision(0.5, 0.1, 1.0, float(idx) * 0.3)
                prec += w * np.outer(c_vecs[idx], c_vecs[idx])
            _, ld = np.linalg.slogdet(np.eye(K) + Sigma_star @ prec)
            return 0.5 * ld

        dA = logdet_fn(np.append(perm[:a_sz], e)) - logdet_fn(perm[:a_sz])
        dB = logdet_fn(np.append(perm[:b_sz], e)) - logdet_fn(perm[:b_sz])
        assert dA >= dB - 1e-12


def test_lyapunov_backward_dominance() -> None:
    """Verify I(Z_{t*}; Y_d(t2)) > I(Z_{t*}; Y_d(t1)) for t1 < t2 <= t* - delay even with rotational skew."""
    params = make_coupled_ou(
        dim=4,
        base_lambdas=[0.4, 0.7, 1.1, 0.5],
        coupling_rho=0.65,
        sigma_meas=[0.25, 0.25, 0.25, 0.25],
        delays=[0.0, 1.0, 0.5, 2.0],
        costs=[1.0] * 4,
        rotational_skew=0.45,
        c_vecs=np.array([
            [1.0, 0.3, -0.2, 0.1],
            [0.0, 1.0, 0.4, -0.2],
            [0.2, -0.3, 1.0, 0.5],
            [-0.1, 0.2, 0.3, 1.0],
        ]),
    )
    t_star = 6.0
    for d in range(4):
        times = np.linspace(0.0, t_star - float(params.delays[d]), 15)
        vals = [float(joint_horizon_cov(params, [(d, float(t))], t_star)["shig"]) for t in times]
        assert np.all(np.diff(vals) > 0.0), f"Backward dominance violated on channel {d}: {vals}"


def test_das_kempe_spectral_lower_bound() -> None:
    """Verify empirical Das-Kempe ratio gamma >= lambda_min(R_tilde) across coupled & repeated-sample OU."""
    rng = np.random.default_rng(7)
    for trial in range(15):
        dim = 4
        rho = float(rng.uniform(0.2, 0.85))
        skew = float(rng.uniform(-0.3, 0.3))
        params = make_coupled_ou(
            dim=dim,
            base_lambdas=rng.uniform(0.2, 1.2, size=dim),
            coupling_rho=rho,
            sigma_meas=rng.uniform(0.15, 0.5, size=dim),
            delays=[0.0, 0.5, 1.0, 1.5],
            costs=[1.0] * dim,
            rotational_skew=skew,
        )
        t_star = 4.0
        if trial % 2 == 0:
            ground = [(d, t_star - float(params.delays[d])) for d in range(dim)]
        else:
            ground = [(0, 1.0), (0, 2.5), (0, 4.0), (1, 2.0), (1, 3.5)]
        _, lam_min = conditional_obs_corr(params, ground, t_star)
        gamma_emp = compute_empirical_submodularity_ratio(params, ground, t_star, max_s_size=3)
        assert lam_min > 0.0
        assert gamma_emp >= lam_min - 1e-10, f"gamma_emp={gamma_emp} < lambda_min={lam_min}"


def test_theorem1_premature_acquisition_trap() -> None:
    """Verify all regimes of Theorem 1: premature failure (1a) & linear excess cost (1c) vs SHIG-Kalman."""
    rng = np.random.default_rng(2027)
    lam_B = 0.01
    delay_B = 4.0
    costs = [1.0, 3.0]
    sigma_meas = [np.sqrt(0.12), np.sqrt(0.05)]
    trace_target = 0.25

    decay_costs = []
    shig_costs = []
    delay_traces = []
    products = [0.25, 1.0, 4.0, 10.0]
    for prod in products:
        lam_A = prod / delay_B
        params = make_factorized_ou([lam_A, lam_B], sigma_meas, [0.0, delay_B], costs)
        time_grid = np.linspace(0.0, delay_B, 41)
        ep = simulate_ou_hawkes_episode(params, time_grid, rng)

        res_shig = run_synthetic_episode(
            params, ep, time_grid, "shig_kalman", budget=200.0, rng=rng, trace_target=trace_target
        )
        res_delay = run_synthetic_episode(
            params, ep, time_grid, "delay_only", budget=200.0, rng=rng, trace_target=trace_target, allow_reacquire=True
        )
        res_decay = run_synthetic_episode(
            params, ep, time_grid, "decay_only", budget=200.0, rng=rng,
            trace_target=trace_target, allow_reacquire=True, min_eig_per_cost=0.48,
        )
        shig_costs.append(res_shig["cost"])
        decay_costs.append(res_decay["cost"])
        delay_traces.append(res_delay["trace_cov"])

        assert abs(res_shig["cost"] - 4.0) < 1e-6
        assert res_shig["trace_cov"] <= trace_target + 1e-6

    assert delay_traces[-1] > 0.90 > trace_target
    assert decay_costs[-1] > 3.0 * decay_costs[0]
    assert decay_costs[-1] > 5.0 * shig_costs[-1]


def test_shig_vs_exact_oracle_ratio() -> None:
    """Verify SHIG-Kalman exceeds theoretical guarantee and achieves >0.95 mean oracle ratio."""
    rng = np.random.default_rng(99)
    ratios = []
    for i in range(12):
        D = 6
        if i < 6:
            params = make_factorized_ou(
                lambdas=rng.uniform(0.1, 1.5, size=D),
                sigma_meas=rng.uniform(0.15, 0.45, size=D),
                delays=rng.uniform(0.0, 3.0, size=D),
                costs=rng.uniform(0.8, 3.5, size=D),
            )
            bound = 0.5 * (1.0 - np.exp(-1.0))
        else:
            params = make_coupled_ou(
                dim=D,
                base_lambdas=rng.uniform(0.15, 1.2, size=D),
                coupling_rho=0.6,
                sigma_meas=rng.uniform(0.15, 0.45, size=D),
                delays=rng.uniform(0.0, 3.0, size=D),
                costs=rng.uniform(0.8, 3.5, size=D),
            )
            t_star = 4.0
            ground = [(d, t_star - float(params.delays[d])) for d in range(D)]
            _, lam_min = conditional_obs_corr(params, ground, t_star)
            bound = 0.5 * (1.0 - np.exp(-lam_min))

        t_star = 4.0
        budget = float(np.sum(params.costs) * 0.45)
        ora = exact_nonmyopic_oracle(params, t_star, budget)
        shig = plan_shig_kalman_budget(params, 0.0, t_star, budget)
        if float(ora["shig"]) > 1e-8:
            r = float(shig["shig"]) / float(ora["shig"])
            assert r >= bound - 1e-9, f"Ratio {r} below theoretical bound {bound}"
            ratios.append(r)
    assert float(np.mean(ratios)) > 0.95


def test_ou_mle_recovery() -> None:
    """Verify fit_empirical_ou_params recovers true continuous-time OU decay rates."""
    rng = np.random.default_rng(1234)
    true_lams = np.array([0.05, 0.25, 1.2])
    params = make_factorized_ou(true_lams, [0.2, 0.2, 0.2], [0.0, 0.5, 1.0], [1.0, 1.0, 1.0])
    t_grid = np.linspace(0.0, 24.0, 49)
    trajs = []
    for _ in range(180):
        ep = simulate_ou_hawkes_episode(params, t_grid, rng)
        y = ep["Y_all"].copy()
        miss = rng.uniform(size=y.shape) < 0.25
        y[miss] = np.nan
        trajs.append(y)
    X = np.stack(trajs, axis=0)
    fit = fit_empirical_ou_params(
        X, t_grid, ["c0", "c1", "c2"], delays=np.array([0.0, 0.5, 1.0]), costs=np.array([1.0, 1.0, 1.0]),
        sigma_assay_sq=np.array([0.04, 0.04, 0.04]), n_boot=0,
    )
    rel_err = np.abs(fit.lambdas - true_lams) / true_lams
    assert np.all(rel_err < 0.25), f"Estimated {fit.lambdas} vs true {true_lams}"
    lyap = fit.ou_params.Lambda @ fit.ou_params.P_inf + fit.ou_params.P_inf @ fit.ou_params.Lambda.T
    assert float(np.min(np.linalg.eigvalsh(0.5 * (lyap + lyap.T)))) > 0.0


def test_plan_shig_kalman_matches_joint_cov() -> None:
    """Verify fast one-pass Schur plan_shig_kalman_budget matches exact joint_horizon_cov to <1e-11."""
    params = make_coupled_ou(
        dim=6,
        base_lambdas=[0.2, 0.5, 0.9, 1.3, 0.4, 0.8],
        coupling_rho=0.6,
        sigma_meas=[0.2, 0.25, 0.15, 0.3, 0.2, 0.25],
        delays=[0.0, 0.5, 1.0, 1.5, 2.0, 0.5],
        costs=[1.0, 1.5, 2.0, 1.2, 1.8, 0.9],
        rotational_skew=0.25,
    )
    t_star = 4.0
    delivered = [(0, 1.0, 0.5), (2, 1.5, -0.3)]
    pending = [(4, 2.0)]
    plan = plan_shig_kalman_budget(
        params, t_now=2.0, t_star=t_star, budget_rem=3.8,
        delivered_obs=delivered, pending_schedule=pending,
    )
    exact = joint_horizon_cov(params, plan["schedule"], t_star, delivered_obs=delivered, pending_schedule=pending)
    assert abs(float(plan["shig"]) - float(exact["shig"])) < 1e-11


def test_zero_split_leakage_helper() -> None:
    """Verify disjoint ID check catches overlap and accepts clean splits."""
    clean = {"train": np.array([1, 2, 3]), "cal": np.array([4, 5]), "test": np.array([6, 7])}
    assert _verify_disjoint_ids(clean) == 0
    dirty = {"train": np.array([1, 2, 3]), "test": np.array([3, 4])}
    with pytest.raises(AssertionError):
        _verify_disjoint_ids(dirty)


def test_multilag_joint_ou_mle_no_spurious_clamp() -> None:
    """Verify multi-lag joint (rho0^2, lambda) MLE recovers slow decay even when 1-step corr > 0.96."""
    rng = np.random.default_rng(777)
    true_lams = np.array([0.02, 0.15])
    params = make_factorized_ou(true_lams, [0.10, 0.15], [0.0, 1.0], [1.0, 1.0])
    t_grid = np.arange(0.0, 48.0, 1.0)
    trajs = np.stack([simulate_ou_hawkes_episode(params, t_grid, rng)["Y_all"] for _ in range(160)], axis=0)
    fit = fit_empirical_ou_params(
        trajs, t_grid, ["slow", "fast"], delays=np.array([0.0, 1.0]), costs=np.array([1.0, 1.0]),
        max_pair_lag=24.0, min_pair_lag=0.5, n_boot=12, seed=777,
    )
    assert fit.lambdas[0] > 0.005 and fit.lambdas[0] < 0.05, f"Spurious clamp on slow channel: {fit.lambdas[0]}"
    assert abs(fit.lambdas[1] - 0.15) / 0.15 < 0.30
    assert fit.lambda_ci_high[0] > fit.lambda_ci_low[0]


def test_causal_kalman_view_zero_future_leakage() -> None:
    """Verify modifying future X_traj[:, t+1:, :] changes ZERO entries of Z_query[:, :t+1, :]."""
    from src.run_experiments import _build_causal_episode_views

    rng = np.random.default_rng(42)
    params = make_coupled_ou(dim=4, base_lambdas=[0.05, 0.2, 0.4, 0.8], coupling_rho=0.5,
                             sigma_meas=[0.2] * 4, delays=[0.0, 0.0, 2.0, 4.0], costs=[1.0] * 4)
    t_grid = np.arange(0.0, 24.0, 2.0)
    X_base = np.stack([simulate_ou_hawkes_episode(params, t_grid, rng)["Y_all"] for _ in range(40)], axis=0)
    # Introduce realistic 60% EHR sparsity
    miss = rng.uniform(size=X_base.shape) < 0.60
    X_base[miss] = np.nan
    ou_mod = fit_empirical_ou_params(
        X_base, t_grid, [f"c{i}" for i in range(4)], delays=params.delays, costs=params.costs, n_boot=0
    )
    X_mod = X_base.copy()
    cutoff = 5
    X_mod[:, cutoff + 1 :, :] = 99.0  # extreme future shock after cutoff

    for dense_flag in (False, True):
        _, Zq_a = _build_causal_episode_views(X_base, ou_mod, t_grid, is_dense=dense_flag)
        _, Zq_b = _build_causal_episode_views(X_mod, ou_mod, t_grid, is_dense=dense_flag)
        diff = np.nan_to_num(Zq_a[:, : cutoff + 1, :] - Zq_b[:, : cutoff + 1, :], nan=0.0)
        assert float(np.max(np.abs(diff))) == 0.0, f"Future lookahead detected (is_dense={dense_flag})!"


def test_proposition1_time_warped_ou_invariance() -> None:
    """Verify Proposition 1: time-warped OU preserves exact stationary variance and warped covariance."""
    from src.ou_stopping import simulate_time_warped_ou_1d, warped_ou_effective_precision

    rng = np.random.default_rng(2027)
    lam_d = 0.25
    sigma_inf_sq = 1.6
    sigma_meas_sq = 0.12
    # Non-stationary per-channel clock warp: calm (0.6x), acute surge (3.5x), recovery (1.2x)
    alpha_grid = np.array([0.6, 0.6, 0.8, 3.5, 4.0, 3.0, 1.5, 1.2, 1.0, 0.7], dtype=np.float64)
    dt_grid = np.full(len(alpha_grid), 0.5, dtype=np.float64)

    Z = simulate_time_warped_ou_1d(lam_d, sigma_inf_sq, alpha_grid, dt_grid, n_paths=40000, rng=rng)
    # 1. Stationary variance invariance across every non-stationary step
    emp_vars = np.var(Z, axis=0)
    assert np.all(np.abs(emp_vars - sigma_inf_sq) / sigma_inf_sq < 0.03), f"Variance drift: {emp_vars}"

    # 2. Exact cross-time covariance = sigma_inf_sq * exp(-lam_d * delta_eff)
    t_i, t_star = 2, 8
    delta_eff, sigma_eff_sq, eff_prec = warped_ou_effective_precision(
        lam_d, sigma_meas_sq, sigma_inf_sq, alpha_grid, dt_grid, t_i, t_star
    )
    emp_cov = float(np.cov(Z[:, t_i], Z[:, t_star])[0, 1])
    theory_cov = float(sigma_inf_sq * np.exp(-lam_d * delta_eff))
    assert abs(emp_cov - theory_cov) / theory_cov < 0.04, f"emp_cov={emp_cov} vs theory={theory_cov}"

    # 3. Exact posterior variance from warped effective precision matches Bayes rule
    y_obs = Z[:, t_i] + rng.normal(0.0, np.sqrt(sigma_meas_sq), size=Z.shape[0])
    # Conditional variance of Z_{t*} given y_obs at t_i
    beta = theory_cov / (sigma_inf_sq + sigma_meas_sq)
    emp_post_var = float(np.var(Z[:, t_star] - beta * y_obs))
    # Analytical backward-channel precision form: Var(Z_{t*}|Y_i) = 1 / (1/sigma_inf_sq + eff_prec_exact)
    # Note exact Gaussian formula: sigma_inf_sq - theory_cov^2 / (sigma_inf_sq + sigma_meas_sq)
    theory_post_var = float(sigma_inf_sq - (theory_cov ** 2) / (sigma_inf_sq + sigma_meas_sq))
    assert abs(emp_post_var - theory_post_var) < 0.03
    assert eff_prec > 0.0 and sigma_eff_sq > sigma_meas_sq


def test_theorem3b_inflight_deadzone_dominance() -> None:
    """Verify Theorem 3b: intermediate in-flight A queries yield 0% marginal gain at t_hat* once fresh A is queried."""
    from src.ou_stopping import _posterior_var_single_channel

    lam_a = 1.5
    sigma_meas_sq = 0.08
    sigma_inf_sq = 1.0
    t_trig = 6.0
    t_hat_star = 10.0

    # Schedule 1 (SHIG-Stop): only t_trig + synchronized confirmation at t_hat_star (0 in-flight queries)
    v_shig = _posterior_var_single_channel([t_trig, t_hat_star], t_hat_star, lam_a, sigma_meas_sq, sigma_inf_sq)

    # Schedule 2 (Myopic-Stop): 15 intermediate in-flight queries during (t_trig, t_hat_star) + confirmation at t_hat_star
    inflight_times = [t_trig] + list(np.linspace(t_trig + 0.25, t_hat_star - 0.25, 15)) + [t_hat_star]
    v_myopic = _posterior_var_single_channel(inflight_times, t_hat_star, lam_a, sigma_meas_sq, sigma_inf_sq)

    # Under fast decay, any intermediate in-flight query decays away before t_hat_star and adds negligible
    # precision once a fresh confirmation query is placed at t_hat_star (here < 0.004 variance difference
    # despite 15x extra sensing cost).
    assert v_shig <= 0.075
    assert abs(v_shig - v_myopic) < 0.005


def test_theorem3_shig_stop_beats_openloop_and_myopic() -> None:
    """Verify Theorem 3: SHIG-Stop strictly dominates Fixed-SHIG, Delay-Only-Stop, and Myopic-Stop."""
    from src.ou_stopping import run_synthetic_stopping_episode

    policies = ["fixed_shig", "delay_only_stop", "myopic_stop", "shig_stop"]
    means = {}
    wastes = {}
    for p in policies:
        js, ws = [], []
        for ep in range(120):
            rng = np.random.default_rng(5000 + ep)
            out = run_synthetic_stopping_episode(policy=p, lam_a=1.25, rng=rng, delta_b=4.0, dt=0.1)
            js.append(out["total_joint_cost"])
            ws.append(out["inflight_waste_pct"])
        means[p] = float(np.mean(js))
        wastes[p] = float(np.mean(ws))

    assert wastes["shig_stop"] == 0.0
    assert wastes["myopic_stop"] > 50.0
    assert means["shig_stop"] < means["fixed_shig"]
    assert means["shig_stop"] < means["delay_only_stop"]
    assert means["shig_stop"] < means["myopic_stop"]


def test_channel_isolated_causal_view_zero_cross_channel_leakage() -> None:
    """Verify Fix 1: modifying channels d' != 0 changes ZERO entries of Z_query[:, :, 0] on irregular EHR."""
    from src.run_experiments import _build_causal_episode_views

    rng = np.random.default_rng(2027)
    params = make_coupled_ou(
        dim=4, base_lambdas=[0.05, 0.2, 0.4, 0.8], coupling_rho=0.6,
        sigma_meas=[0.2] * 4, delays=[0.0, 0.0, 2.0, 4.0], costs=[1.0] * 4,
    )
    t_grid = np.arange(0.0, 24.0, 2.0)
    X_base = np.stack([simulate_ou_hawkes_episode(params, t_grid, rng)["Y_all"] for _ in range(40)], axis=0)
    miss = rng.uniform(size=X_base.shape) < 0.60
    X_base[miss] = np.nan
    ou_mod = fit_empirical_ou_params(
        X_base, t_grid, [f"c{i}" for i in range(4)], delays=params.delays, costs=params.costs, n_boot=0
    )
    X_mod = X_base.copy()
    X_mod[:, :, 1:] = 999.0  # extreme perturbation on all other channels d' != 0

    _, Zq_a = _build_causal_episode_views(X_base, ou_mod, t_grid, is_dense=False)
    _, Zq_b = _build_causal_episode_views(X_mod, ou_mod, t_grid, is_dense=False)
    diff = np.nan_to_num(Zq_a[:, :, 0] - Zq_b[:, :, 0], nan=0.0)
    assert float(np.max(np.abs(diff))) == 0.0, "Cross-channel counterfactual leakage detected!"


def test_model_consistent_baseline_posteriors() -> None:
    """Verify Fix 4: delay_only is age-invariant (lambda ~ 0) while decay_only variance grows with elapsed time."""
    from sklearn.linear_model import LogisticRegression
    from src.shig import SHIGTabularEngine

    rng = np.random.default_rng(101)
    params = make_factorized_ou([0.5, 0.1], [0.2, 0.2], [0.0, 2.0], [1.0, 2.0])
    t_grid = np.arange(0.0, 10.0, 1.0)
    X = np.stack([simulate_ou_hawkes_episode(params, t_grid, rng)["Y_all"] for _ in range(80)], axis=0)
    ou_mod = fit_empirical_ou_params(X, t_grid, ["fast", "slow"], delays=params.delays, costs=params.costs, n_boot=0)
    clf = LogisticRegression().fit(X[:, -1, :], (X[:, -1, 0] > 0).astype(int))
    eng = SHIGTabularEngine(ou_mod, clf, n_particles=16, n_outer_mc=8, seed=101)

    # Delay-only uses _immortal_delay_params: variance at t* is invariant to observation age
    v_del_0 = float(joint_horizon_cov(eng._immortal_delay_params, [], 8.0, delivered_obs=[(0, 0.0, 1.0)])["cov_star_given_D"][0, 0])
    v_del_7 = float(joint_horizon_cov(eng._immortal_delay_params, [], 8.0, delivered_obs=[(0, 7.0, 1.0)])["cov_star_given_D"][0, 0])
    assert abs(v_del_0 - v_del_7) < 1e-4

    # Decay-only uses true params at t_now: posterior variance strictly grows as t_now advances without new obs
    v_dec_1 = float(joint_horizon_cov(eng.params, [], 1.0, delivered_obs=[(0, 0.0, 1.0)])["cov_star_given_D"][0, 0])
    v_dec_5 = float(joint_horizon_cov(eng.params, [], 5.0, delivered_obs=[(0, 0.0, 1.0)])["cov_star_given_D"][0, 0])
    assert v_dec_5 > v_dec_1 + 0.20


def test_stochastic_shig_exact_monotone_submodularity() -> None:
    """Verify Theorem 2(a): SHIG_F(S; t^*) = E_A[I(Z_{t^*}; Y_{S_A})] is strictly monotone submodular."""
    from src.shig import TurnaroundDist, compute_exact_stochastic_shig

    rng = np.random.default_rng(2027)
    D = 5
    params = make_factorized_ou(
        lambdas=[0.05, 0.20, 0.50, 0.90, 1.40],
        sigma_meas=[0.20, 0.25, 0.20, 0.30, 0.15],
        delays=[1.5, 1.0, 0.5, 0.2, 0.0],
        costs=[1.0] * D,
    )
    tat_dist = TurnaroundDist.from_lognormal([1.5, 1.0, 0.5, 0.2, 0.0], [0.6, 0.5, 0.5, 0.4, 0.0])
    t_star = 4.0
    ground = [(0, 1.5), (1, 2.2), (2, 3.1), (3, 3.6), (4, 4.0)]

    for _ in range(120):
        perm = rng.permutation(D)
        a_sz = int(rng.integers(0, D - 2))
        b_sz = int(rng.integers(a_sz, D - 1))
        e = int(perm[D - 1])
        A = [ground[i] for i in perm[:a_sz]]
        B = [ground[i] for i in perm[:b_sz]]
        fA = compute_exact_stochastic_shig(params, A, t_star, tat_dist)
        fAe = compute_exact_stochastic_shig(params, A + [ground[e]], t_star, tat_dist)
        fB = compute_exact_stochastic_shig(params, B, t_star, tat_dist)
        fBe = compute_exact_stochastic_shig(params, B + [ground[e]], t_star, tat_dist)
        assert (fAe - fA) >= -1e-12
        assert (fAe - fA) >= (fBe - fB) - 1e-11


def test_hazard_decay_balance_equation() -> None:
    """Verify Theorem 2(c): interior lead-time optimum satisfies f(l*)/F(l*) = -I'(l*)/I(l*) and beats JIT-Median."""
    from scipy.optimize import minimize_scalar
    from src.shig import TurnaroundDist

    lam = 0.08
    sig_m_sq = 0.08
    sig_inf_sq = 1.0
    tat = TurnaroundDist.from_lognormal([1.0], [0.7])

    def I_fn(lead: float) -> float:
        w = float(effective_precision(lam, sig_m_sq, sig_inf_sq, lead))
        return 0.5 * float(np.log1p(sig_inf_sq * w))

    res = minimize_scalar(lambda l: -(tat.cdf(0, l) * I_fn(l)), bounds=(0.05, 8.0), method="bounded")
    l_star = float(res.x)
    assert 1.1 < l_star < 7.5  # strictly interior, well ahead of median=1.0

    # Check exact first-order Hazard-Decay Balance: f(l*)/F(l*) == -I'(l*)/I(l*)
    eps = 1e-5
    lhs = tat.pdf(0, l_star) / max(tat.cdf(0, l_star), 1e-12)
    i_prime = (I_fn(l_star + eps) - I_fn(l_star - eps)) / (2.0 * eps)
    rhs = -i_prime / I_fn(l_star)
    assert abs(lhs - rhs) / max(rhs, 1e-6) < 1e-3, f"Hazard-Decay mismatch: lhs={lhs} vs rhs={rhs}"

    # Verify persistent channel (lam -> 0.002) achieves > 1.80x JIT-Median expected MI
    lam_slow = 0.002
    I_med = 0.5 * float(np.log1p(sig_inf_sq * effective_precision(lam_slow, sig_m_sq, sig_inf_sq, 1.0))) * tat.cdf(0, 1.0)
    I_opt = 0.5 * float(np.log1p(sig_inf_sq * effective_precision(lam_slow, sig_m_sq, sig_inf_sq, 6.0))) * tat.cdf(0, 6.0)
    assert I_opt / I_med > 1.80


def test_overdue_pending_survival_triggers_backup() -> None:
    """Verify overdue slow lab (q_p < 0.25) is dropped from pending conditioning so SHIG triggers backup."""
    from src.shig import TurnaroundDist

    params = make_factorized_ou([0.1, 0.5], [0.15, 0.15], [1.0, 0.0], [2.0, 1.0])
    tat = TurnaroundDist.from_lognormal([1.0, 0.0], [0.5, 0.0])
    # Slow channel 0 launched at t=2.5 for t*=4.0; by t_now=3.9 it has waited 1.4h with only 0.1h left
    q_p = tat.conditional_on_time_prob(0, elapsed=1.4, rem_to_star=0.1)
    assert q_p < 0.20, f"Expected low conditional survival q_p, got {q_p}"
    plan = plan_shig_kalman_budget(
        params, t_now=3.9, t_star=4.0, budget_rem=1.2,
        time_grid=np.linspace(0.0, 4.0, 41),
        delivered_obs=[], pending_schedule=[(0, 2.5)], tat_dist=tat,
    )
    chosen_chs = [d for (d, _) in plan["schedule"]]
    assert 1 in chosen_chs, f"Expected fast backup channel 1 to be scheduled, got {chosen_chs}"


def test_eicu_zero_hospital_and_patient_leakage() -> None:
    """Verify eICU multi-hospital loader has 0 hospital/patient overlap and empirical TAT distributions."""
    from src.real_data import load_eicu_multihospital

    splits, meta, audit = load_eicu_multihospital(seed=2027)
    assert audit["leakage_overlap"] == 0
    assert _verify_disjoint_ids({k: v["hospital_id"] for k, v in splits.items()}) == 0
    assert _verify_disjoint_ids({k: v["unique_pid"] for k, v in splits.items()}) == 0
    assert _verify_disjoint_ids({k: v["stay_id"] for k, v in splits.items()}) == 0
    assert len(splits["test_ood"]["y"]) >= 350
    assert int(np.sum(splits["test_ood"]["y"])) >= 40
    td = meta["tat_dist"]
    # Vitals deterministic 0h; central lab Creatinine has realistic positive median (25-70 min) and p90 > median
    cr_idx = meta["channel_names"].index("Creatinine")
    assert td.quantile(0, 0.5) == 0.0
    assert 0.35 <= td.quantile(cr_idx, 0.5) <= 1.25
    assert td.quantile(cr_idx, 0.9) > td.quantile(cr_idx, 0.5)


def test_vectorized_ppo_and_mc_eddi_smoke() -> None:
    """Verify upgraded MC EDDI and vectorized GAE RL-PPO train cleanly without NaNs."""
    from sklearn.linear_model import LogisticRegression
    from src.shig import TurnaroundDist, eddi_select_and_predict, rl_ppo_select, train_eddi_baseline, train_rl_ppo_baseline

    rng = np.random.default_rng(77)
    N, T, D = 120, 8, 5
    X = rng.normal(size=(N, T, D)).astype(np.float32)
    y = (X[:, -1, 0] + 0.8 * X[:, -1, 1] > 0.0).astype(np.int64)
    clf = LogisticRegression().fit(X[:, -1, :], y)
    td = TurnaroundDist.from_lognormal([0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 0.4, 0.4, 0.5, 0.5])
    costs = np.array([1.0, 1.0, 2.0, 2.0, 3.0], dtype=np.float64)
    t_grid = np.arange(0.0, float(T), 1.0)

    eddi = train_eddi_baseline(X[:, -1, :], y, epochs=10, seed=77)
    acts_e, pm_e = eddi_select_and_predict(eddi, np.zeros(D, dtype=np.float32), np.zeros(D, dtype=np.float32), costs, 4.0, set())
    assert 0.0 <= pm_e <= 1.0 and len(acts_e) <= 1

    ppo = train_rl_ppo_baseline(X, y, clf, td.medians(), costs, t_grid, max_budget=5.0, n_updates=5, batch_episodes=32, tat_dist=td, seed=77)
    acts_p = rl_ppo_select(ppo, np.zeros(D, dtype=np.float32), np.zeros(D, dtype=np.float32), np.full(D, 7.0, dtype=np.float32), [], td.medians(), costs, 2.0, 7.0, 4.0, 5.0)
    assert len(acts_p) <= 1


def test_stiefel_whitened_particles_exact_orthogonality() -> None:
    """Verify Polar Stiefel-whitened antithetic particles have exact zero mean and I_D sample covariance."""
    from src.shig import _make_stiefel_antithetic_xi

    for D in (8, 16, 20):
        xi = _make_stiefel_antithetic_xi(48, D, seed=2027)
        M = xi.shape[0]
        assert M >= 2 * D
        assert np.max(np.abs(np.mean(xi, axis=0))) < 1e-13
        emp_cov = (xi.T @ xi) / float(M)
        assert np.max(np.abs(emp_cov - np.eye(D))) < 1e-12, f"Non-orthogonal particle cov for D={D}"


def test_gauss_hermite_1d_eig_deterministic_and_accurate() -> None:
    """Verify 7-node Gauss-Hermite 1D EIG has zero outer-MC variance and matches 40,000-draw MC ground truth."""
    from sklearn.linear_model import LogisticRegression
    from src.shig import SHIGTabularEngine, _binary_entropy

    rng = np.random.default_rng(2027)
    params = make_factorized_ou([0.1, 0.4, 0.2], [0.25, 0.25, 0.25], [0.0, 1.0, 2.0], [1.0, 1.0, 1.0])
    t_grid = np.arange(0.0, 6.0, 1.0)
    X = np.stack([simulate_ou_hawkes_episode(params, t_grid, rng)["Y_all"] for _ in range(150)], axis=0)
    y = (X[:, -1, 0] - 0.8 * X[:, -1, 1] + 0.5 * X[:, -1, 2] > 0.0).astype(np.int64)
    ou_mod = fit_empirical_ou_params(X, t_grid, ["c0", "c1", "c2"], delays=params.delays, costs=params.costs, n_boot=0)
    clf = LogisticRegression().fit(X[:, -1, :], y)
    eng = SHIGTabularEngine(ou_mod, clf, n_particles=48, particle_scale=0.5, seed=2027)
    _, p_parts, parts = eng.predict_from_posterior(np.zeros(3), eng.params.P_inf)
    ctx = eng._prepare_cond_ctx(eng.params, 5.0, t_grid, [], [])
    mi1 = eng.estimate_target_shig(eng.params, parts, p_parts, np.zeros(3), eng.params.P_inf, [(0, 5.0)], 5.0, cond_ctx=ctx)
    mi2 = eng.estimate_target_shig(eng.params, parts, p_parts, np.zeros(3), eng.params.P_inf, [(0, 5.0)], 5.0, cond_ctx=ctx)
    assert mi1 == mi2, "Gauss-Hermite 1D EIG must be strictly deterministic"

    # Compare against 40,000-sample MC integration over the same M particles
    s_i = ctx["idx_map"][(0, 5.0)]
    b_vec = (ctx["cov_Z_inv"] @ ctx["full_ZY"][:, [s_i]])[:, 0]
    r_s = max(1e-6, float(ctx["full_YY"][s_i, s_i] - b_vec @ ctx["full_ZY"][:, s_i]))
    r0 = r_s * (eng.particle_scale ** 2)
    mu_y = parts @ b_vec
    mc_rng = np.random.default_rng(999)
    idx_mc = mc_rng.integers(0, eng.M, size=40000)
    y_mc = mu_y[idx_mc] + np.sqrt(r0) * mc_rng.normal(size=40000)
    diff = y_mc[:, None] - mu_y[None, :]
    lw = -0.5 * (diff * diff) / r0
    lw -= np.max(lw, axis=1, keepdims=True)
    w = np.exp(lw)
    w /= np.sum(w, axis=1, keepdims=True)
    p_cond = w @ p_parts
    mi_mc = float(_binary_entropy(np.array([np.mean(p_parts)]))[0] - np.mean(_binary_entropy(p_cond)))
    assert abs(mi1 - mi_mc) < 3e-3, f"GH7 EIG {mi1:.5f} diverged from 40k-MC {mi_mc:.5f}"


def test_exact_stochastic_shig_kalman_marginal_gain() -> None:
    """Verify plan_shig_kalman_budget matches exact 2^|S| compute_exact_stochastic_shig under stochastic TAT."""
    from src.shig import TurnaroundDist, compute_exact_stochastic_shig, plan_shig_kalman_budget

    params = make_coupled_ou(
        dim=3, base_lambdas=[0.05, 0.25, 0.6], coupling_rho=0.65,
        sigma_meas=[0.2, 0.2, 0.2], delays=[2.0, 1.0, 0.0], costs=[1.0, 1.0, 1.0],
    )
    tat = TurnaroundDist.from_lognormal([2.0, 1.0, 0.0], [0.7, 0.6, 0.0])
    t_grid = np.linspace(0.0, 4.0, 41)
    plan = plan_shig_kalman_budget(params, t_now=0.0, t_star=4.0, budget_rem=2.0, time_grid=t_grid, tat_dist=tat)
    sched = plan["schedule"]
    assert len(sched) == 2
    exact_val = compute_exact_stochastic_shig(params, sched, t_star=4.0, tat_dist=tat)
    assert abs(float(plan["shig"]) - exact_val) < 1e-6, f"Planner SHIG_F {plan['shig']:.6f} != exact {exact_val:.6f}"


def test_corollary1_universal_fixed_quantile_impossibility() -> None:
    """Verify Corollary 1: sup_{q in (0,1]} SHIG_F(JIT(q))/SHIG_F(S*) <= 2/3 + eps (K=2) and <= 1/K + eps (K=4)."""
    from src.shig import TurnaroundDist, compute_exact_stochastic_shig, optimal_channel_launch_time

    t_star = 10.0
    n_grid = 2000

    def _make_smooth_two_scale_cdf_samples(q_fast: float, eps_gap: float, l_fast: float, l_tail: float) -> np.ndarray:
        """Construct smooth strictly increasing empirical quantile table matching F(l_fast)=q_fast, F(l_tail)=q_fast*(1+eps_gap)."""
        u = np.linspace(1e-4, 1.0 - 1e-4, n_grid)
        q_mid = q_fast * (1.0 + eps_gap)
        out = np.empty_like(u)
        m1 = u <= q_fast
        m2 = (u > q_fast) & (u <= q_mid)
        m3 = u > q_mid
        out[m1] = l_fast * (u[m1] / q_fast)
        out[m2] = l_fast + (l_tail - l_fast) * ((u[m2] - q_fast) / max(q_mid - q_fast, 1e-9))
        out[m3] = l_tail + (t_star - l_tail) * ((u[m3] - q_mid) / max(1.0 - q_mid, 1e-9))
        return out

    # (i) K = 2 equal-SNR channels: sup_q SHIG_F(JIT(q)) / SHIG_F(S*) <= 2/3 + 0.03
    sig_sq = 1.0 / (np.exp(2.0 * 1.0) - 1.0)  # I_0 = 1.0 nat on both channels
    p2 = make_factorized_ou([2.5, 1e-4], [np.sqrt(sig_sq), np.sqrt(sig_sq)], [0.0, 0.0], [1.0, 1.0])
    s_fast = _make_smooth_two_scale_cdf_samples(0.50, 0.04, l_fast=0.01, l_tail=5.0)
    s_pers = np.linspace(0.01, t_star, n_grid)
    td2 = TurnaroundDist.from_empirical([s_fast, s_pers])
    t_grid_fine = np.linspace(0.0, t_star, 2001)
    opt_sched2 = [
        (0, optimal_channel_launch_time(p2, td2, 0, 0.0, t_star, t_grid_fine)[0]),
        (1, optimal_channel_launch_time(p2, td2, 1, 0.0, t_star, t_grid_fine)[0]),
    ]
    opt_val2 = compute_exact_stochastic_shig(p2, opt_sched2, t_star, td2)
    sup_q2 = 0.0
    for q in np.linspace(0.01, 0.99, 99):
        sq = [(d, max(0.0, t_star - td2.quantile(d, float(q)))) for d in range(2)]
        sup_q2 = max(sup_q2, compute_exact_stochastic_shig(p2, sq, t_star, td2))
    ratio2 = sup_q2 / opt_val2
    assert ratio2 <= (2.0 / 3.0) + 0.03, f"K=2 equal-SNR ratio {ratio2:.4f} exceeded 2/3 + 0.03"

    # (ii) K = 4 multi-timescale tiers: sup_q SHIG_F(JIT(q)) / SHIG_F(S*) <= 1/4 + 0.05
    K = 4
    eps_tier = 0.08
    qs = [eps_tier ** (K - 1 - d) for d in range(K)]  # [eps^3, eps^2, eps, 1.0]
    C_val = 0.003
    sig_meas4 = [float(np.sqrt(1.0 / (np.exp(2.0 * (C_val / qd)) - 1.0))) for qd in qs]
    lams4 = [4.0, 4.0, 4.0, 1e-4]
    p4 = make_factorized_ou(lams4, sig_meas4, [0.0] * K, [1.0] * K)
    n_grid4 = 40000

    def _make_smooth_cdf4(q_fast: float, eps_gap: float, l_fast: float, l_tail: float) -> np.ndarray:
        u = np.linspace(1e-5, 1.0 - 1e-5, n_grid4)
        q_mid = q_fast * (1.0 + eps_gap)
        out = np.empty_like(u)
        m1 = u <= q_fast
        m2 = (u > q_fast) & (u <= q_mid)
        m3 = u > q_mid
        out[m1] = l_fast * (u[m1] / q_fast)
        out[m2] = l_fast + (l_tail - l_fast) * ((u[m2] - q_fast) / max(q_mid - q_fast, 1e-9))
        out[m3] = l_tail + (t_star - l_tail) * ((u[m3] - q_mid) / max(1.0 - q_mid, 1e-9))
        return out

    samples4 = [
        _make_smooth_cdf4(qs[d], eps_tier, l_fast=1e-4, l_tail=5.0)
        if d < K - 1
        else np.linspace(0.01, t_star, n_grid4)
        for d in range(K)
    ]
    td4 = TurnaroundDist.from_empirical(samples4)
    opt_sched4 = [
        (d, max(0.0, t_star - (1e-4 if d < K - 1 else t_star)))
        for d in range(K)
    ]
    opt_val4 = compute_exact_stochastic_shig(p4, opt_sched4, t_star, td4)
    sup_q4 = 0.0
    for q in np.concatenate([np.geomspace(1e-4, 0.2, 60), np.linspace(0.01, 0.99, 99)]):
        sq = [(d, max(0.0, t_star - td4.quantile(d, float(q)))) for d in range(K)]
        sup_q4 = max(sup_q4, compute_exact_stochastic_shig(p4, sq, t_star, td4))
    ratio4 = sup_q4 / opt_val4
    assert ratio4 <= (1.0 / K) + 0.05, f"K=4 tier ratio {ratio4:.4f} exceeded 1/4 + 0.05"


def test_exact_queue_filtration_pending_mixture_and_recourse() -> None:
    """Verify Theorem 2(d): exact 2^{|P|+|S|} pending filtration match and strict closed-loop queue-recourse gain."""
    from src.ou_processes import OUParams, simulate_ou_batch
    from src.shig import TurnaroundDist, compute_exact_stochastic_shig

    # (a) Exact match of plan_shig_kalman_budget with partial-survival pending order against brute-force 2^{|P|+|S|}
    params_p = make_coupled_ou(
        dim=3, base_lambdas=[0.05, 0.25, 0.6], coupling_rho=0.65,
        sigma_meas=[0.2, 0.2, 0.2], delays=[1.5, 1.0, 0.0], costs=[1.0, 1.0, 1.0],
    )
    tat_p = TurnaroundDist.from_lognormal([1.5, 1.0, 0.0], [0.7, 0.6, 0.0])
    t_grid = np.linspace(0.0, 4.0, 41)
    # Channel 0 was launched at t=2.0, now t_now=3.0 (elapsed=1.0, rem=1.0 -> partial survival q_p in (0, 1))
    qp0 = tat_p.conditional_on_time_prob(0, elapsed=1.0, rem_to_star=1.0)
    assert 0.15 < qp0 < 0.85
    plan_p = plan_shig_kalman_budget(
        params_p, t_now=3.0, t_star=4.0, budget_rem=1.0, time_grid=t_grid,
        delivered_obs=[], pending_schedule=[(0, 2.0)], tat_dist=tat_p,
    )
    sched_p = plan_p["schedule"]
    assert len(sched_p) == 1
    d_sel, t_sel = sched_p[0]
    p_sel = tat_p.cdf(d_sel, 4.0 - t_sel)
    p_zero = OUParams(
        Lambda=params_p.Lambda, mu=params_p.mu, Sigma=params_p.Sigma,
        c_vecs=params_p.c_vecs, sigma_meas=params_p.sigma_meas,
        delays=np.zeros(3), costs=params_p.costs, P_inf=params_p.P_inf,
    )
    # Brute-force E_{A_0 ~ Bern(qp0)}[p_sel * (MI({0, sel}) - MI({0})) if A_0=1 else p_sel * MI({sel})]
    mi_0 = float(joint_horizon_cov(p_zero, [(0, 2.0)], 4.0)["shig"])
    mi_s = float(joint_horizon_cov(p_zero, [(d_sel, t_sel)], 4.0)["shig"])
    mi_0s = float(joint_horizon_cov(p_zero, [(0, 2.0), (d_sel, t_sel)], 4.0)["shig"])
    exact_marg = p_sel * (qp0 * (mi_0s - mi_0) + (1.0 - qp0) * mi_s)
    assert abs(float(plan_p["shig"]) - exact_marg) < 1e-6, f"Filtration SHIG {plan_p['shig']:.6f} != exact {exact_marg:.6f}"

    # (b) 3-channel queue-recourse system: B1 slow persistent on Z0, A1 fast backup on Z0, A2 fast complementary on Z1
    # Satisfies Delta_{A1|B1} < I_{A2} < I_{A1} and p * (I_hi - I_1) > (1 - p) * I_2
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
    tat_rec = TurnaroundDist.from_lognormal([2.2, 0.0, 0.0], [0.75, 0.0, 0.0])
    t_grid_r = np.linspace(0.0, 4.0, 17)
    # High survival for pending B1 (launched at t=0.0, checked at t=0.5 -> q_B1 > 0.75): chooses complementary A2 (ch 2)
    q_hi = tat_rec.conditional_on_time_prob(0, elapsed=0.5, rem_to_star=3.5)
    assert q_hi > 0.75
    pl_hi = plan_shig_kalman_budget(p_rec, t_now=0.5, t_star=4.0, budget_rem=1.0, time_grid=t_grid_r, pending_schedule=[(0, 0.0)], tat_dist=tat_rec)
    assert pl_hi["schedule"][0][0] == 2, f"Expected complementary A2 when B1 on track, got {pl_hi['schedule']}"

    # Stalled pending B1 (same launch at t=0.0, checked at t=3.75 -> q_B1 < 0.15): switches to backup A1 (ch 1)
    q_lo = tat_rec.conditional_on_time_prob(0, elapsed=3.75, rem_to_star=0.25)
    assert q_lo < 0.15
    pl_lo = plan_shig_kalman_budget(p_rec, t_now=3.75, t_star=4.0, budget_rem=1.0, time_grid=t_grid_r, pending_schedule=[(0, 0.0)], tat_dist=tat_rec)
    assert pl_lo["schedule"][0][0] == 1, f"Expected backup A1 when B1 stalled, got {pl_lo['schedule']}"

    # Over 1,000 CRN episodes, Closed-Loop SHIG-Kalman strictly beats exact brute-force Open-Loop OPT
    rng = np.random.default_rng(2027)
    Z_b, Y_b = simulate_ou_batch(p_rec, t_grid_r, 1000, rng)
    crn = tat_rec.sample_crn_delays(rng, 1000, len(t_grid_r))
    best_open_shig = 0.0
    for sched_ol in ([(1, 4.0), (2, 4.0)], [(0, 0.0), (2, 4.0)], [(0, 0.0), (1, 4.0)]):
        best_open_shig = max(best_open_shig, compute_exact_stochastic_shig(p_rec, sched_ol, 4.0, tat_rec))
    cl_vals = []
    for ep_i in range(1000):
        res_cl = run_synthetic_episode(
            p_rec, {"Z_true": Z_b[ep_i], "Y_all": Y_b[ep_i]}, t_grid_r,
            "shig_kalman", budget=2.0, rng=rng, allow_reacquire=False,
            tat_dist=tat_rec, realized_delays=crn[ep_i],
        )
        cl_vals.append(res_cl["shig_achieved"])
    assert float(np.mean(cl_vals)) > best_open_shig + 0.04, (
        f"Closed-loop SHIG ({np.mean(cl_vals):.4f}) did not strictly beat Open-Loop OPT ({best_open_shig:.4f})"
    )
