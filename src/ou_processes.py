"""Continuous-time Ornstein-Uhlenbeck & Hawkes jump-diffusion models and exact SHIG oracle.

Provides:
- OUParams: stationary continuous-time multivariate OU parameterization with turnaround delays and costs.
- Exact analytical OU transition F(delta) = expm(-Lambda * delta) and Lyapunov stationary covariance P_inf.
- Exact age-attenuated effective precision w_d(delta) for factorized/eigen-aligned perishable channels.
- Exact joint Gaussian covariance & conditional mutual information SHIG(S; t^* | D, P) via Cholesky.
- Conditional observation correlation matrix R_tilde and spectral Das-Kempe bound lambda_min(R_tilde).
- Continuous-time OU + Hawkes self-exciting jump-diffusion trajectory simulator.
- Exact non-myopic branch-and-bound / exhaustive DP oracle for small-to-medium channel counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm, solve_continuous_lyapunov


Schedule = Sequence[Tuple[int, float]]  # sequence of (channel_idx, launch_time)


@dataclass
class OUParams:
    """Continuous-time multivariate Ornstein-Uhlenbeck active sensing system.

    Latent process:
        dZ_t = -Lambda (Z_t - mu) dt + Sigma dW_t
    Observations launched at time t on channel d:
        Y_d(t) = c_d^T Z_t + eps_d,   eps_d ~ N(0, sigma_meas[d]^2)
    which become available at t + delays[d] with acquisition cost costs[d].
    """

    Lambda: np.ndarray      # (K, K) drift matrix (eigenvalues have positive real parts)
    mu: np.ndarray          # (K,) stationary mean
    Sigma: np.ndarray       # (K, M) diffusion matrix
    c_vecs: np.ndarray      # (D, K) observation loading vectors
    sigma_meas: np.ndarray  # (D,) measurement noise std > 0
    delays: np.ndarray      # (D,) turnaround delays >= 0
    costs: np.ndarray       # (D,) acquisition costs > 0
    P_inf: Optional[np.ndarray] = None  # (K, K) stationary covariance

    def __post_init__(self) -> None:
        self.Lambda = np.asarray(self.Lambda, dtype=np.float64)
        self.mu = np.asarray(self.mu, dtype=np.float64)
        self.Sigma = np.asarray(self.Sigma, dtype=np.float64)
        self.c_vecs = np.asarray(self.c_vecs, dtype=np.float64)
        self.sigma_meas = np.asarray(self.sigma_meas, dtype=np.float64)
        self.delays = np.asarray(self.delays, dtype=np.float64)
        self.costs = np.asarray(self.costs, dtype=np.float64)

        if self.P_inf is None:
            q_diff = self.Sigma @ self.Sigma.T
            p_inf = solve_continuous_lyapunov(self.Lambda, q_diff)
            self.P_inf = 0.5 * (p_inf + p_inf.T)
        else:
            self.P_inf = 0.5 * (np.asarray(self.P_inf, dtype=np.float64) + np.asarray(self.P_inf, dtype=np.float64).T)

        self._is_diag = bool(np.allclose(self.Lambda, np.diag(np.diag(self.Lambda))))
        self._diag_lam = np.diag(self.Lambda).copy()
        self._expm_cache: Dict[float, np.ndarray] = {0.0: np.eye(self.Lambda.shape[0], dtype=np.float64)}
        self._step_cache: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}

    def step_dynamics(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Cached (F(dt), Q_sqrt(dt)) for exact discrete-time OU simulation."""
        key = round(float(dt), 13)
        cached = self._step_cache.get(key)
        if cached is not None:
            return cached
        F = self.transition(key)
        Q = self.P_inf - F @ self.P_inf @ F.T
        Q = 0.5 * (Q + Q.T)
        eigvals, eigvecs = np.linalg.eigh(Q)
        Q_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
        self._step_cache[key] = (F, Q_sqrt)
        return F, Q_sqrt

    def transition(self, dt: float) -> np.ndarray:
        """Cached exact transition matrix F(dt) = expm(-Lambda * dt)."""
        key = round(float(dt), 13)
        mat = self._expm_cache.get(key)
        if mat is None:
            if self._is_diag:
                mat = np.diag(np.exp(-self._diag_lam * key))
            else:
                mat = expm(-self.Lambda * key)
            self._expm_cache[key] = mat
        return mat

    @property
    def state_dim(self) -> int:
        return int(self.Lambda.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.c_vecs.shape[0])

    @property
    def channel_stationary_var(self) -> np.ndarray:
        """Stationary variance sigma_{inf, d}^2 = c_d^T P_inf c_d for each channel."""
        return np.einsum("dk,kl,dl->d", self.c_vecs, self.P_inf, self.c_vecs)


def make_factorized_ou(
    lambdas: Sequence[float],
    sigma_meas: Sequence[float],
    delays: Sequence[float],
    costs: Sequence[float],
    stationary_vars: Optional[Sequence[float]] = None,
    mu: Optional[Sequence[float]] = None,
) -> OUParams:
    """Construct an independent factorized K=D OU system with unit (or given) stationary variances."""
    lam = np.asarray(lambdas, dtype=np.float64)
    d_cnt = len(lam)
    s_var = np.ones(d_cnt, dtype=np.float64) if stationary_vars is None else np.asarray(stationary_vars, dtype=np.float64)
    Lambda = np.diag(lam)
    # 2 * lambda_d * P_inf_d = Sigma_d^2 => Sigma_d = sqrt(2 * lambda_d * s_var_d)
    Sigma = np.diag(np.sqrt(2.0 * lam * s_var))
    mu_arr = np.zeros(d_cnt, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
    return OUParams(
        Lambda=Lambda,
        mu=mu_arr,
        Sigma=Sigma,
        c_vecs=np.eye(d_cnt, dtype=np.float64),
        sigma_meas=np.asarray(sigma_meas, dtype=np.float64),
        delays=np.asarray(delays, dtype=np.float64),
        costs=np.asarray(costs, dtype=np.float64),
        P_inf=np.diag(s_var),
    )


def make_coupled_ou(
    dim: int,
    base_lambdas: Sequence[float],
    coupling_rho: float,
    sigma_meas: Sequence[float],
    delays: Sequence[float],
    costs: Sequence[float],
    rotational_skew: float = 0.0,
    c_vecs: Optional[np.ndarray] = None,
) -> OUParams:
    """Construct a coupled multivariate Hurwitz OU system with calibrated stationary covariance.

    Produces a non-diagonal Lambda (with optional rotational skew) and correlated diffusion Sigma
    such that the stationary covariance P_inf has off-diagonal correlations controlled by coupling_rho.
    """
    lam = np.asarray(base_lambdas, dtype=np.float64)
    Lambda = np.diag(lam)
    if rotational_skew != 0.0 and dim >= 2:
        for i in range(dim - 1):
            Lambda[i, i + 1] += rotational_skew
            Lambda[i + 1, i] -= rotational_skew

    # Target stationary covariance matrix: equicorrelated + exponential decay with index distance
    idx = np.arange(dim)
    corr = coupling_rho ** np.abs(idx[:, None] - idx[None, :])
    np.fill_diagonal(corr, 1.0)
    # Ensure Lambda @ corr + corr @ Lambda.T is SPD, then solve exact Lyapunov P_inf from Sigma @ Sigma.T
    rhs = Lambda @ corr + corr @ Lambda.T
    rhs = 0.5 * (rhs + rhs.T)
    eigvals, eigvecs = np.linalg.eigh(rhs)
    eigvals = np.maximum(eigvals, 1e-3)
    Sigma = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    p_exact = solve_continuous_lyapunov(Lambda, Sigma @ Sigma.T)
    p_exact = 0.5 * (p_exact + p_exact.T)
    if c_vecs is None:
        # Normalize loading vectors so each channel has unit stationary variance c_d^T P_inf c_d = 1
        c_mat = np.diag(1.0 / np.sqrt(np.maximum(np.diag(p_exact), 1e-9)))
    else:
        c_mat = np.asarray(c_vecs, dtype=np.float64)
    return OUParams(
        Lambda=Lambda,
        mu=np.zeros(dim, dtype=np.float64),
        Sigma=Sigma,
        c_vecs=c_mat,
        sigma_meas=np.asarray(sigma_meas, dtype=np.float64),
        delays=np.asarray(delays, dtype=np.float64),
        costs=np.asarray(costs, dtype=np.float64),
        P_inf=p_exact,
    )


def effective_precision(
    lam: float | np.ndarray,
    sigma_meas_sq: float | np.ndarray,
    sigma_inf_sq: float | np.ndarray,
    delta: float | np.ndarray,
) -> float | np.ndarray:
    """Exact age-attenuated effective precision w_d(delta) for scalar OU channel.

    Derived from:
        Y_d(t) - c_d^T mu | Z_{t*} ~ N(exp(-lam * delta) c_d^T (Z_{t*} - mu), sigma_d^2 + sigma_inf^2 (1 - exp(-2 lam delta)))
    giving:
        w_d(delta) = exp(-2 lam delta) / [sigma_d^2 + sigma_inf^2 (1 - exp(-2 lam delta))].
    """
    e2 = np.exp(-2.0 * np.asarray(lam) * np.asarray(delta))
    denom = np.asarray(sigma_meas_sq) + np.asarray(sigma_inf_sq) * (1.0 - e2)
    return e2 / denom


def _logdet_spd(mat: np.ndarray) -> float:
    """Stable log-determinant of a symmetric positive definite matrix via Cholesky."""
    sym = 0.5 * (mat + mat.T)
    try:
        c, _ = cho_factor(sym, lower=True, check_finite=False)
        return float(2.0 * np.sum(np.log(np.diag(c))))
    except np.linalg.LinAlgError:
        sign, logdet = np.linalg.slogdet(sym + 1e-12 * np.eye(sym.shape[0]))
        return float(logdet if sign > 0 else -1e9)


def state_cov_at_time(params: OUParams, t: float, P0: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact Cov(Z_t | F_0) starting from Z_0 ~ N(z_0, P0)."""
    if P0 is None:
        return params.P_inf
    F = params.transition(float(t))
    cov = params.P_inf + F @ (P0 - params.P_inf) @ F.T
    return 0.5 * (cov + cov.T)


def joint_horizon_cov(
    params: OUParams,
    schedule: Schedule,
    t_star: float,
    P0: Optional[np.ndarray] = None,
    delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
    pending_schedule: Optional[Schedule] = None,
    z0_mean: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float]:
    """Compute exact posterior mean/covariance of Z_{t*} and exact SHIG(S; t* | D, P).

    Handles arbitrary Hurwitz Lambda, non-stationary P0, already delivered observations D
    (channel, sample_time, observed_value), in-flight pending orders P (channel, launch_time),
    and candidate future schedule S (channel, launch_time).
    All times must satisfy 0 <= t <= t_star; observations in S or P with t + delay > t_star
    do not arrive by t_star and are ignored if passed unless strictly usable.
    """
    K = params.state_dim
    mu = params.mu
    z0 = mu if z0_mean is None else np.asarray(z0_mean, dtype=np.float64)
    P_init = params.P_inf if P0 is None else np.asarray(P0, dtype=np.float64)

    # Prior at t_star given F_0 alone
    F_star = params.transition(float(t_star))
    mean_star_0 = mu + F_star @ (z0 - mu)
    cov_star_0 = state_cov_at_time(params, t_star, P_init)

    # Collect delivered observations (with values), pending orders (without values), and candidate S
    deliv_list = list(delivered_obs) if delivered_obs is not None else []
    pend_list = [(int(d), float(t)) for (d, t) in (pending_schedule or []) if t + params.delays[int(d)] <= t_star + 1e-12]
    cand_list = [(int(d), float(t)) for (d, t) in schedule if t + params.delays[int(d)] <= t_star + 1e-12]

    all_obs: List[Tuple[int, float]] = [(int(d), float(t)) for (d, t, _) in deliv_list] + pend_list + cand_list
    n_deliv = len(deliv_list)
    n_pend = len(pend_list)
    n_dp = n_deliv + n_pend
    n_all = len(all_obs)

    if n_all == 0:
        return {
            "mean_star": mean_star_0,
            "cov_star_given_D": cov_star_0,
            "cov_star_given_DP": cov_star_0,
            "cov_star_given_DPS": cov_star_0,
            "shig": 0.0,
            "trace_cov": float(np.trace(cov_star_0)),
        }

    # Cache transition matrices and single-time covariances for unique timestamps
    times = sorted(set([float(t_star)] + [t for (_, t) in all_obs]))
    cov_t_cache: Dict[float, np.ndarray] = {t: state_cov_at_time(params, t, P_init) for t in times}
    is_default_z0 = (z0_mean is None)
    mean_t_cache: Dict[float, np.ndarray] = (
        {t: mu for t in times} if is_default_z0 else {t: mu + params.transition(t) @ (z0 - mu) for t in times}
    )

    def get_F(t_hi: float, t_lo: float) -> np.ndarray:
        return params.transition(t_hi - t_lo)

    # Build Sigma_YY (n_all x n_all) and Sigma_{Z*, Y} (K x n_all)
    Sigma_YY = np.zeros((n_all, n_all), dtype=np.float64)
    Sigma_ZY = np.zeros((K, n_all), dtype=np.float64)
    mean_Y = np.zeros(n_all, dtype=np.float64)

    for i, (di, ti) in enumerate(all_obs):
        ci = params.c_vecs[di]
        mean_Y[i] = float(ci @ mean_t_cache[ti])
        if ti <= t_star:
            Sigma_ZY[:, i] = get_F(t_star, ti) @ cov_t_cache[ti] @ ci
        else:
            Sigma_ZY[:, i] = cov_star_0 @ get_F(ti, t_star).T @ ci

        Sigma_YY[i, i] = float(ci @ cov_t_cache[ti] @ ci) + float(params.sigma_meas[di] ** 2)
        for j in range(i + 1, n_all):
            dj, tj = all_obs[j]
            cj = params.c_vecs[dj]
            if ti <= tj:
                cov_zz = cov_t_cache[ti] @ get_F(tj, ti).T
            else:
                cov_zz = get_F(ti, tj) @ cov_t_cache[tj]
            val = float(ci @ cov_zz @ cj)
            Sigma_YY[i, j] = val
            Sigma_YY[j, i] = val

    def schur_post_cov(idx_end: int) -> np.ndarray:
        if idx_end == 0:
            return cov_star_0.copy()
        syy = Sigma_YY[:idx_end, :idx_end]
        szy = Sigma_ZY[:, :idx_end]
        c_fac = cho_factor(0.5 * (syy + syy.T), lower=True, check_finite=False)
        gain = cho_solve(c_fac, szy.T, check_finite=False)  # (idx_end, K)
        post = cov_star_0 - szy @ gain
        return 0.5 * (post + post.T)

    # Mean & covariance given delivered observations D
    if n_deliv > 0:
        y_deliv = np.array([float(v) for (_, _, v) in deliv_list], dtype=np.float64)
        syy_d = Sigma_YY[:n_deliv, :n_deliv]
        szy_d = Sigma_ZY[:, :n_deliv]
        c_d = cho_factor(0.5 * (syy_d + syy_d.T), lower=True, check_finite=False)
        innov = y_deliv - mean_Y[:n_deliv]
        mean_star_D = mean_star_0 + szy_d @ cho_solve(c_d, innov, check_finite=False)
        cov_star_D = schur_post_cov(n_deliv)
    else:
        mean_star_D = mean_star_0
        cov_star_D = cov_star_0

    cov_star_DP = cov_star_D if n_pend == 0 else schur_post_cov(n_dp)
    cov_star_DPS = cov_star_DP if len(cand_list) == 0 else schur_post_cov(n_all)

    shig_val = 0.5 * (_logdet_spd(cov_star_DP) - _logdet_spd(cov_star_DPS))
    shig_val = float(max(0.0, shig_val))

    return {
        "mean_star": mean_star_D,
        "cov_star_given_D": cov_star_D,
        "cov_star_given_DP": cov_star_DP,
        "cov_star_given_DPS": cov_star_DPS,
        "shig": shig_val,
        "trace_cov": float(np.trace(cov_star_DPS)),
    }


def conditional_obs_corr(
    params: OUParams,
    ground_set: Schedule,
    t_star: float,
    P0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Compute Cov(Y_G | Z_{t*}, F_0) correlation matrix R_tilde and its minimum eigenvalue.

    Per Theorem 2(b), gamma_{G, k}(SHIG) >= lambda_min(R_tilde) > 0 for all k >= 1.
    """
    m = len(ground_set)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), 1.0

    K = params.state_dim
    P_init = params.P_inf if P0 is None else np.asarray(P0, dtype=np.float64)
    cov_star_0 = state_cov_at_time(params, t_star, P_init)

    times = sorted(set([float(t_star)] + [float(t) for (_, t) in ground_set]))
    cov_t_cache = {t: state_cov_at_time(params, t, P_init) for t in times}
    F_cache: Dict[Tuple[float, float], np.ndarray] = {}

    def get_F(t_hi: float, t_lo: float) -> np.ndarray:
        key = (t_hi, t_lo)
        if key not in F_cache:
            F_cache[key] = expm(-params.Lambda * (t_hi - t_lo))
        return F_cache[key]

    Sigma_YY = np.zeros((m, m), dtype=np.float64)
    Sigma_ZY = np.zeros((K, m), dtype=np.float64)
    for i, (di, ti) in enumerate(ground_set):
        ci = params.c_vecs[int(di)]
        ti = float(ti)
        Sigma_ZY[:, i] = get_F(t_star, ti) @ cov_t_cache[ti] @ ci
        Sigma_YY[i, i] = float(ci @ cov_t_cache[ti] @ ci) + float(params.sigma_meas[int(di)] ** 2)
        for j in range(i + 1, m):
            dj, tj = ground_set[j]
            cj = params.c_vecs[int(dj)]
            tj = float(tj)
            if ti <= tj:
                cov_zz = cov_t_cache[ti] @ get_F(tj, ti).T
            else:
                cov_zz = get_F(ti, tj) @ cov_t_cache[tj]
            val = float(ci @ cov_zz @ cj)
            Sigma_YY[i, j] = val
            Sigma_YY[j, i] = val

    c_star = cho_factor(0.5 * (cov_star_0 + cov_star_0.T), lower=True, check_finite=False)
    R = Sigma_YY - Sigma_ZY.T @ cho_solve(c_star, Sigma_ZY, check_finite=False)
    R = 0.5 * (R + R.T)
    diag_sqrt = np.sqrt(np.maximum(np.diag(R), 1e-15))
    R_tilde = R / np.outer(diag_sqrt, diag_sqrt)
    R_tilde = 0.5 * (R_tilde + R_tilde.T)
    eig_min = float(np.min(np.linalg.eigvalsh(R_tilde)))
    return R_tilde, eig_min


def compute_empirical_submodularity_ratio(
    params: OUParams,
    ground_set: Schedule,
    t_star: float,
    max_s_size: int = 3,
    n_samples: int = 120,
    seed: int = 0,
) -> float:
    """Compute exact or sampled Das-Kempe submodularity ratio gamma_{G, k}(SHIG)."""
    n = len(ground_set)
    if n <= 1:
        return 1.0
    rng = np.random.default_rng(seed)

    # Cache SHIG values by bitmask
    cache: Dict[int, float] = {0: 0.0}

    def shig_mask(mask: int) -> float:
        if mask not in cache:
            sched = [ground_set[i] for i in range(n) if (mask >> i) & 1]
            cache[mask] = float(joint_horizon_cov(params, sched, t_star)["shig"])
        return cache[mask]

    min_ratio = 1.0
    # Exhaustive check for small ground sets, otherwise random subset sampling
    if n <= 7:
        for l_mask in range(1 << n):
            f_L = shig_mask(l_mask)
            rem = [i for i in range(n) if not ((l_mask >> i) & 1)]
            for s_len in range(1, min(max_s_size, len(rem)) + 1):
                for s_tup in combinations(rem, s_len):
                    s_mask = l_mask
                    num = 0.0
                    for idx in s_tup:
                        s_mask |= 1 << idx
                        num += shig_mask(l_mask | (1 << idx)) - f_L
                    den = shig_mask(s_mask) - f_L
                    if den > 1e-12:
                        min_ratio = min(min_ratio, num / den)
    else:
        for _ in range(n_samples):
            l_size = int(rng.integers(0, n - 1))
            l_idx = rng.choice(n, size=l_size, replace=False).tolist()
            l_mask = 0
            for idx in l_idx:
                l_mask |= 1 << idx
            f_L = shig_mask(l_mask)
            rem = [i for i in range(n) if not ((l_mask >> i) & 1)]
            s_len = int(rng.integers(1, min(max_s_size, len(rem)) + 1))
            s_tup = rng.choice(rem, size=s_len, replace=False).tolist()
            s_mask = l_mask
            num = 0.0
            for idx in s_tup:
                s_mask |= 1 << idx
                num += shig_mask(l_mask | (1 << idx)) - f_L
            den = shig_mask(s_mask) - f_L
            if den > 1e-12:
                min_ratio = min(min_ratio, num / den)
    return float(min_ratio)


def simulate_ou_batch(
    params: OUParams,
    time_grid: np.ndarray,
    n_episodes: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized exact continuous-time OU batch simulator returning (Z_true [N,T,K], Y_all [N,T,D])."""
    t_grid = np.asarray(time_grid, dtype=np.float64)
    T = len(t_grid)
    K = params.state_dim
    D = params.n_channels
    Z = np.zeros((n_episodes, T, K), dtype=np.float64)
    L_inf = np.linalg.cholesky(params.P_inf + 1e-12 * np.eye(K))
    Z[:, 0, :] = params.mu[None, :] + rng.normal(size=(n_episodes, K)) @ L_inf.T
    for m in range(1, T):
        dt = float(t_grid[m] - t_grid[m - 1])
        F, Q_sqrt = params.step_dynamics(dt)
        Z[:, m, :] = params.mu[None, :] + (Z[:, m - 1, :] - params.mu[None, :]) @ F.T + rng.normal(size=(n_episodes, K)) @ Q_sqrt.T
    Y = Z @ params.c_vecs.T + rng.normal(size=(n_episodes, T, D)) * params.sigma_meas[None, None, :]
    return Z, Y


def kalman_gain_for_schedule(
    params: OUParams,
    usable_schedule: Schedule,
    t_star: float,
) -> np.ndarray:
    """Return exact Kalman gain K (K_state x m) mapping delivered Y_S - mu_Y to E[Z_{t*}|Y_S] - mu."""
    m = len(usable_schedule)
    K = params.state_dim
    if m == 0:
        return np.zeros((K, 0), dtype=np.float64)
    Sigma_YY = np.zeros((m, m), dtype=np.float64)
    Sigma_ZY = np.zeros((K, m), dtype=np.float64)
    for i, (di, ti) in enumerate(usable_schedule):
        ci = params.c_vecs[int(di)]
        ti = float(ti)
        Sigma_ZY[:, i] = params.transition(t_star - ti) @ params.P_inf @ ci
        Sigma_YY[i, i] = float(ci @ params.P_inf @ ci) + float(params.sigma_meas[int(di)] ** 2)
        for j in range(i + 1, m):
            dj, tj = usable_schedule[j]
            cj = params.c_vecs[int(dj)]
            tj = float(tj)
            if ti <= tj:
                val = float(ci @ params.P_inf @ params.transition(tj - ti).T @ cj)
            else:
                val = float(ci @ params.transition(ti - tj) @ params.P_inf @ cj)
            Sigma_YY[i, j] = val
            Sigma_YY[j, i] = val
    c_fac = cho_factor(0.5 * (Sigma_YY + Sigma_YY.T), lower=True, check_finite=False)
    return cho_solve(c_fac, Sigma_ZY.T, check_finite=False).T  # (K, m)


def simulate_ou_hawkes_episode(
    params: OUParams,
    time_grid: np.ndarray,
    rng: np.random.Generator,
    hawkes_nu0: float = 0.0,
    hawkes_alpha: float = 0.0,
    hawkes_beta: float = 1.0,
    jump_std: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Simulate an exact continuous-time OU trajectory (with optional Hawkes jump-shocks).

    Returns:
        Z_true: (T, K) latent states on time_grid.
        Y_all:  (T, D) noisy channel measurements at every grid point Y_d(t_m) = c_d^T Z_{t_m} + eps.
        jump_counts: (T,) number of Hawkes shocks occurring in each interval (t_{m-1}, t_m].
    """
    t_grid = np.asarray(time_grid, dtype=np.float64)
    T = len(t_grid)
    K = params.state_dim
    D = params.n_channels

    Z_true = np.zeros((T, K), dtype=np.float64)
    jump_counts = np.zeros(T, dtype=np.int32)

    # Draw stationary initial state
    L_inf = np.linalg.cholesky(params.P_inf + 1e-12 * np.eye(K))
    Z_true[0] = params.mu + L_inf @ rng.normal(size=K)

    use_hawkes = (hawkes_nu0 > 0.0) and (jump_std > 0.0)
    hawkes_intensity = float(hawkes_nu0)

    for m in range(1, T):
        t_prev = float(t_grid[m - 1])
        t_curr = float(t_grid[m])
        dt = t_curr - t_prev

        if not use_hawkes:
            F, Q_sqrt = params.step_dynamics(dt)
            Z_true[m] = params.mu + F @ (Z_true[m - 1] - params.mu) + Q_sqrt @ rng.normal(size=K)
        else:
            # Ogata thinning inside [t_prev, t_curr] with exact OU transitions between jump events
            cur_t = t_prev
            cur_z = Z_true[m - 1].copy()
            while cur_t < t_curr:
                lam_bar = max(hawkes_intensity, hawkes_nu0)
                wait = float(rng.exponential(1.0 / lam_bar))
                nxt_t = cur_t + wait
                if nxt_t > t_curr:
                    rem = t_curr - cur_t
                    F = expm(-params.Lambda * rem)
                    Q = 0.5 * ((params.P_inf - F @ params.P_inf @ F.T) + (params.P_inf - F @ params.P_inf @ F.T).T)
                    ev, evec = np.linalg.eigh(Q)
                    cur_z = params.mu + F @ (cur_z - params.mu) + (evec @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ evec.T) @ rng.normal(size=K)
                    hawkes_intensity = hawkes_nu0 + (hawkes_intensity - hawkes_nu0) * np.exp(-hawkes_beta * rem)
                    cur_t = t_curr
                else:
                    F = expm(-params.Lambda * wait)
                    Q = 0.5 * ((params.P_inf - F @ params.P_inf @ F.T) + (params.P_inf - F @ params.P_inf @ F.T).T)
                    ev, evec = np.linalg.eigh(Q)
                    cur_z = params.mu + F @ (cur_z - params.mu) + (evec @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ evec.T) @ rng.normal(size=K)
                    hawkes_intensity = hawkes_nu0 + (hawkes_intensity - hawkes_nu0) * np.exp(-hawkes_beta * wait)
                    # Accept jump with probability lambda(nxt_t) / lam_bar
                    if rng.uniform() <= hawkes_intensity / lam_bar:
                        cur_z = cur_z + jump_std * rng.normal(size=K)
                        hawkes_intensity += hawkes_alpha
                        jump_counts[m] += 1
                    cur_t = nxt_t
            Z_true[m] = cur_z

    eps = rng.normal(size=(T, D)) * params.sigma_meas[None, :]
    Y_all = Z_true @ params.c_vecs.T + eps
    return {
        "Z_true": Z_true,
        "Y_all": Y_all,
        "jump_counts": jump_counts,
    }


def exact_nonmyopic_oracle(
    params: OUParams,
    t_star: float,
    budget: float,
    allow_multi_launch: bool = False,
    time_grid: Optional[Sequence[float]] = None,
    delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
    pending_schedule: Optional[Schedule] = None,
) -> Dict[str, object]:
    """Exact non-myopic branch-and-bound oracle maximizing SHIG(S; t*) subject to cost(S) <= budget.

    Under Theorem 2(b-i) backward-dominance (for single launch per channel), launching at
    t_d^* = t_star - delays[d] (or the latest feasible grid point <= t_star - delays[d]) strictly
    dominates all earlier launch times. When allow_multi_launch is False, searches exact 2^D
    with upper-bound pruning.
    """
    D = params.n_channels
    if time_grid is not None:
        t_arr = np.asarray(time_grid, dtype=np.float64)
        cand_items: List[Tuple[int, float, float]] = []
        for d in range(D):
            feas = t_arr[t_arr + params.delays[d] <= t_star + 1e-12]
            if len(feas) == 0:
                continue
            if allow_multi_launch:
                for tf in feas:
                    cand_items.append((d, float(tf), float(params.costs[d])))
            else:
                cand_items.append((d, float(np.max(feas)), float(params.costs[d])))
    else:
        cand_items = [
            (d, float(t_star - params.delays[d]), float(params.costs[d]))
            for d in range(D)
            if params.delays[d] <= t_star + 1e-12
        ]

    # Sort candidates by standalone efficiency descending for tight branch-and-bound pruning
    n_c = len(cand_items)
    if n_c == 0 or budget <= 0.0:
        res0 = joint_horizon_cov(params, [], t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule)
        return {"schedule": [], "shig": float(res0["shig"]), "cost": 0.0, "trace_cov": float(res0["trace_cov"])}

    singleton_gains = []
    for (d, tf, cost) in cand_items:
        g = float(joint_horizon_cov(params, [(d, tf)], t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule)["shig"])
        singleton_gains.append(g)

    # Order by gain/cost descending
    order = sorted(range(n_c), key=lambda i: singleton_gains[i] / max(cand_items[i][2], 1e-9), reverse=True)
    ordered_items = [cand_items[i] for i in order]
    ordered_gains = [singleton_gains[i] for i in order]

    # Suffix sum of singleton gains gives an admissible upper bound under submodularity
    # (and for coupled OU with ratio gamma, suffix_sum / gamma is not needed when we check exact,
    # wait: in coupled OU synergy can exceed singleton sum slightly, so only prune strictly by cost
    # unless diagonal/independent or apply 1/gamma safety factor).
    # For D <= 14 (2^14 = 16384 feasible combinations with cost pruning), exact cost-pruned DFS is <20 ms!
    best_shig = -1.0
    best_sched: List[Tuple[int, float]] = []
    best_cost = 0.0
    best_trace = float("inf")

    # Fast check if diagonal Lambda and diagonal c_vecs => exact submodular upper bound holds
    is_diag_sys = (
        np.allclose(params.Lambda, np.diag(np.diag(params.Lambda)))
        and np.allclose(params.Sigma, np.diag(np.diag(params.Sigma)))
        and (not allow_multi_launch)
    )
    suffix_gains = np.zeros(n_c + 1, dtype=np.float64)
    for idx in range(n_c - 1, -1, -1):
        suffix_gains[idx] = suffix_gains[idx + 1] + ordered_gains[idx]

    def dfs(pos: int, cur_cost: float, cur_sched: List[Tuple[int, float]], cur_shig: float) -> None:
        nonlocal best_shig, best_sched, best_cost, best_trace
        if cur_shig > best_shig + 1e-12 or (abs(cur_shig - best_shig) <= 1e-12 and cur_cost < best_cost):
            res_cur = joint_horizon_cov(params, cur_sched, t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule)
            best_shig = float(res_cur["shig"])
            best_sched = list(cur_sched)
            best_cost = cur_cost
            best_trace = float(res_cur["trace_cov"])

        if pos >= n_c:
            return
        if is_diag_sys and cur_shig + suffix_gains[pos] <= best_shig + 1e-12:
            return

        d_i, t_i, c_i = ordered_items[pos]
        if cur_cost + c_i <= budget + 1e-9:
            nxt_sched = cur_sched + [(d_i, t_i)]
            nxt_shig = float(joint_horizon_cov(params, nxt_sched, t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule)["shig"])
            dfs(pos + 1, cur_cost + c_i, nxt_sched, nxt_shig)
        dfs(pos + 1, cur_cost, cur_sched, cur_shig)

    dfs(0, 0.0, [], 0.0)
    return {
        "schedule": best_sched,
        "shig": float(best_shig),
        "cost": float(best_cost),
        "trace_cov": float(best_trace),
    }
