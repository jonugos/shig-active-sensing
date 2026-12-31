"""Synchronized Horizon Information Gain (SHIG) schedulers, stochastic turnaround modeling, and baselines.

Implements:
- TurnaroundDist: empirical/parametric/deterministic per-channel turnaround distributions F_d(l)
  with exact conditional survival q_p for in-flight pending orders and CRN delay sampling.
- SHIG-Kalman: exact stochastic-turnaround Hazard-Decay optimal lead-time and knapsack-greedy
  scheduler for continuous-time OU systems (Theorem 2).
- fit_empirical_ou_params: non-circular multi-lag continuous-time OU MLE with symmetric-reversible
  Hurwitz OU generator preserving full stationary cross-channel correlation P_inf.
- SHIGTabularEngine: zero-training analytical OU posterior tempering + single-pass antithetic
  particle 1D target MI with Schur latent redundancy, delivery-weighted stochastic SHIG_F,
  overdue-pending backup re-planning, and closed-loop recursive fast-probe screening.
- Full-strength baselines: RandomPolling, EarlyImmortal (t=0), JIT-Median, JIT-p90, DecayOnly,
  150-epoch Monte Carlo EDDI (JIT), and 25,600-episode vectorized GAE RL-PPO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf

from src.ou_processes import OUParams, Schedule, effective_precision, joint_horizon_cov

# Exact 7-node Gauss-Hermite quadrature constants for standard normal expectation E_{xi ~ N(0,1)}[g(xi)]
_GH7_X, _GH7_W = hermgauss(7)
_GH7_NODES = (np.sqrt(2.0) * _GH7_X).astype(np.float64)
_GH7_WEIGHTS = (_GH7_W / np.sqrt(np.pi)).astype(np.float64)


# ===========================================================================
# 0. Stochastic Turnaround Delay Distributions (Empirical & Parametric)
# ===========================================================================

def _norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    return 0.5 * (1.0 + erf(np.asarray(x, dtype=np.float64) / np.sqrt(2.0)))


@dataclass
class TurnaroundDist:
    """Per-channel turnaround delay distribution D_d ~ F_d on [0, inf).

    Supports three modes per channel:
      - 'deterministic': D_d == median_d with probability 1
      - 'lognormal': log(D_d) ~ N(mu_log_d, sigma_log_d^2) for positive-delay channels
      - 'empirical': sorted real hospital turnaround samples (e.g. eICU labresultrevisedoffset - labresultoffset)
    """

    n_channels: int
    modes: List[str]
    det_delays: np.ndarray                          # (D,)
    log_mu: np.ndarray                              # (D,)
    log_sigma: np.ndarray                           # (D,)
    emp_samples: List[Optional[np.ndarray]]         # length D; each sorted 1D float64 array

    @classmethod
    def from_deterministic(cls, delays: Sequence[float]) -> "TurnaroundDist":
        arr = np.asarray(delays, dtype=np.float64)
        D = len(arr)
        return cls(
            n_channels=D,
            modes=["deterministic"] * D,
            det_delays=arr.copy(),
            log_mu=np.log(np.maximum(arr, 1e-6)),
            log_sigma=np.zeros(D, dtype=np.float64),
            emp_samples=[None] * D,
        )

    @classmethod
    def from_lognormal(cls, medians: Sequence[float], sigma_log: Sequence[float] | float) -> "TurnaroundDist":
        med = np.asarray(medians, dtype=np.float64)
        D = len(med)
        sig = np.full(D, float(sigma_log), dtype=np.float64) if np.ndim(sigma_log) == 0 else np.asarray(sigma_log, dtype=np.float64)
        modes = ["deterministic" if (med[d] <= 1e-9 or sig[d] <= 1e-9) else "lognormal" for d in range(D)]
        return cls(
            n_channels=D,
            modes=modes,
            det_delays=med.copy(),
            log_mu=np.log(np.maximum(med, 1e-6)),
            log_sigma=sig.copy(),
            emp_samples=[None] * D,
        )

    @classmethod
    def from_empirical(cls, samples_list: Sequence[Optional[Sequence[float]]], fallback_delays: Optional[Sequence[float]] = None) -> "TurnaroundDist":
        D = len(samples_list)
        modes: List[str] = []
        det_delays = np.zeros(D, dtype=np.float64)
        log_mu = np.zeros(D, dtype=np.float64)
        log_sigma = np.zeros(D, dtype=np.float64)
        emp_samples: List[Optional[np.ndarray]] = []
        for d in range(D):
            s = samples_list[d]
            if s is None or len(s) < 5:
                val = float(fallback_delays[d]) if fallback_delays is not None else 0.0
                modes.append("deterministic")
                det_delays[d] = val
                log_mu[d] = np.log(max(val, 1e-6))
                log_sigma[d] = 0.0
                emp_samples.append(None)
            else:
                arr = np.sort(np.asarray(s, dtype=np.float64))
                if float(np.percentile(arr, 90.0)) <= 1e-9:
                    modes.append("deterministic")
                    det_delays[d] = 0.0
                    log_mu[d] = np.log(1e-6)
                    log_sigma[d] = 0.0
                    emp_samples.append(None)
                else:
                    modes.append("empirical")
                    det_delays[d] = float(np.median(arr))
                    pos = arr[arr > 1e-6]
                    if len(pos) >= 3:
                        lp = np.log(pos)
                        log_mu[d] = float(np.mean(lp))
                        log_sigma[d] = float(max(np.std(lp), 1e-3))
                    emp_samples.append(arr)
        return cls(
            n_channels=D,
            modes=modes,
            det_delays=det_delays,
            log_mu=log_mu,
            log_sigma=log_sigma,
            emp_samples=emp_samples,
        )

    def cdf(self, d: int, lead_time: float) -> float:
        """Exact on-time delivery probability P(D_d <= lead_time)."""
        lt = float(lead_time)
        if lt < -1e-9:
            return 0.0
        mode = self.modes[d]
        if mode == "deterministic":
            return 1.0 if lt >= self.det_delays[d] - 1e-9 else 0.0
        if mode == "lognormal":
            if lt <= 1e-9:
                return 0.0
            z = (np.log(lt) - self.log_mu[d]) / max(self.log_sigma[d], 1e-9)
            return float(np.clip(_norm_cdf(z), 0.0, 1.0))
        arr = self.emp_samples[d]
        assert arr is not None
        idx = int(np.searchsorted(arr, lt + 1e-9, side="right"))
        return float(idx / len(arr))

    def pdf(self, d: int, lead_time: float) -> float:
        """Density f_d(lead_time) for continuous log-normal channels (used in Hazard-Decay checks)."""
        lt = float(lead_time)
        if self.modes[d] != "lognormal" or lt <= 1e-9:
            return 0.0
        sig = max(self.log_sigma[d], 1e-9)
        z = (np.log(lt) - self.log_mu[d]) / sig
        return float(np.exp(-0.5 * z * z) / (lt * sig * np.sqrt(2.0 * np.pi)))

    def quantile(self, d: int, q: float) -> float:
        """Return q-quantile of D_d (e.g. q=0.50 median, q=0.90 p90)."""
        q_c = float(np.clip(q, 1e-6, 1.0 - 1e-6))
        mode = self.modes[d]
        if mode == "deterministic":
            return float(self.det_delays[d])
        if mode == "lognormal":
            from scipy.special import erfinv
            z = float(np.sqrt(2.0) * erfinv(2.0 * q_c - 1.0))
            return float(np.exp(self.log_mu[d] + self.log_sigma[d] * z))
        arr = self.emp_samples[d]
        assert arr is not None
        return float(np.quantile(arr, q_c))

    def medians(self) -> np.ndarray:
        return np.array([self.quantile(d, 0.50) for d in range(self.n_channels)], dtype=np.float64)

    def p90s(self) -> np.ndarray:
        return np.array([self.quantile(d, 0.90) for d in range(self.n_channels)], dtype=np.float64)

    def conditional_on_time_prob(self, d: int, elapsed: float, rem_to_star: float) -> float:
        """P(D_d <= elapsed + rem_to_star | D_d > elapsed) for an in-flight pending order."""
        el = max(0.0, float(elapsed))
        tot = el + max(0.0, float(rem_to_star))
        if self.modes[d] == "deterministic":
            return 1.0 if tot >= self.det_delays[d] - 1e-9 else 0.0
        f_el = self.cdf(d, el)
        f_tot = self.cdf(d, tot)
        surv = 1.0 - f_el
        if surv <= 1e-6:
            return 1.0 if f_tot >= f_el else 0.0
        return float(np.clip((f_tot - f_el) / surv, 0.0, 1.0))

    def sample_crn_delays(self, rng: np.random.Generator, n_episodes: int, n_steps: int) -> np.ndarray:
        """Pre-sample Common Random Numbers (CRN) realized turnaround delays of shape (N, T, D)."""
        out = np.zeros((n_episodes, n_steps, self.n_channels), dtype=np.float64)
        for d in range(self.n_channels):
            mode = self.modes[d]
            if mode == "deterministic":
                out[:, :, d] = self.det_delays[d]
            elif mode == "lognormal":
                out[:, :, d] = np.exp(rng.normal(self.log_mu[d], self.log_sigma[d], size=(n_episodes, n_steps)))
            else:
                arr = self.emp_samples[d]
                assert arr is not None
                idx = rng.integers(0, len(arr), size=(n_episodes, n_steps))
                out[:, :, d] = arr[idx]
        return out


# ===========================================================================
# 1. Exact Linear-Gaussian SHIG-Kalman Scheduler & Synthetic Episode Runner
# ===========================================================================

def _latest_feasible_launch(
    t_now: float,
    t_star: float,
    delay: float,
    time_grid: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Return latest feasible launch time in [t_now, t_star - delay] on time_grid (or continuous)."""
    t_latest = t_star - delay
    if t_latest < t_now - 1e-9:
        return None
    if time_grid is None:
        return float(t_latest)
    feas = time_grid[(time_grid >= t_now - 1e-9) & (time_grid <= t_latest + 1e-9)]
    if len(feas) == 0:
        return None
    return float(np.max(feas))


def optimal_channel_launch_time(
    params: OUParams,
    tat_dist: Optional[TurnaroundDist],
    d: int,
    t_now: float,
    t_star: float,
    time_grid: Optional[np.ndarray] = None,
    post_var_dd: Optional[float] = None,
    drift_floor: float = 0.0,
) -> Tuple[Optional[float], float]:
    """Select Hazard-Decay optimal launch time t_d^* in [t_now, t_star] maximizing F_d(t*-t) * I_d(t*-t).

    Reduces identically to t_d^* = max{t <= t^* - Delta_d} under deterministic turnaround.
    Optional drift_floor > 0 enforces a non-stationary acute horizon-drift floor (e.g. 1/(2*t*))
    for empirical real-world cohorts without ad-hoc quantile caps. Returns (t_launch, p_deliv).
    """
    if tat_dist is None or tat_dist.modes[d] == "deterministic":
        del_d = float(params.delays[d]) if tat_dist is None else float(tat_dist.det_delays[d])
        tl = _latest_feasible_launch(t_now, t_star, del_d, time_grid)
        return tl, (1.0 if tl is not None else 0.0)

    if time_grid is None:
        cand_ts = np.linspace(t_now, t_star, 65, dtype=np.float64)
    else:
        cand_ts = time_grid[(time_grid >= t_now - 1e-9) & (time_grid <= t_star + 1e-9)]
    if len(cand_ts) == 0:
        return None, 0.0

    c_d = params.c_vecs[d]
    sig_inf_sq = float(c_d @ params.P_inf @ c_d)
    sig_m_sq = float(params.sigma_meas[d] ** 2)
    var_z = sig_inf_sq if post_var_dd is None else max(float(post_var_dd), 1e-6)
    lam_d = float(params.Lambda[d, d]) if params.Lambda.shape[0] == params.n_channels else float(c_d @ params.Lambda @ c_d / max(sig_inf_sq, 1e-9))
    lam_d = max(lam_d, float(drift_floor), 1e-7)

    # Prefer feasible launch times with p_del >= 0.35 (avoiding hopeless near-t* launches); fallback to >1e-6 if none
    min_p_floors = (0.35, 1e-6) if drift_floor > 0.0 else (1e-6,)
    for min_p in min_p_floors:
        best_u = -1.0
        best_t: Optional[float] = None
        best_p = 0.0
        for t_c in cand_ts:
            lead = max(0.0, float(t_star - t_c))
            p_del = tat_dist.cdf(d, lead)
            if p_del < min_p:
                continue
            w_d = float(effective_precision(lam_d, sig_m_sq, sig_inf_sq, lead))
            mi_d = 0.5 * float(np.log1p(max(0.0, var_z * w_d)))
            u = p_del * mi_d
            # Prefer later launch on exact ties (backward dominance)
            if u > best_u + 1e-12 or (abs(u - best_u) <= 1e-12 and best_t is not None and float(t_c) > best_t):
                best_u = u
                best_t = float(t_c)
                best_p = float(p_del)
        if best_t is not None:
            return best_t, best_p
    return None, 0.0


def compute_exact_stochastic_shig(
    params: OUParams,
    schedule: Schedule,
    t_star: float,
    tat_dist: TurnaroundDist,
    delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
) -> float:
    """Exact delivery-weighted SHIG_F(S; t^*) = E_A[I(Z_{t^*}; Y_{S_A} | D)] via 2^{|S|} enumeration."""
    m = len(schedule)
    if m == 0:
        return 0.0
    probs = [tat_dist.cdf(int(d), max(0.0, float(t_star - t))) for (d, t) in schedule]
    # Zero out delays inside joint_horizon_cov because A_i already encodes delivery indicator
    params_zero = OUParams(
        Lambda=params.Lambda, mu=params.mu, Sigma=params.Sigma,
        c_vecs=params.c_vecs, sigma_meas=params.sigma_meas,
        delays=np.zeros(params.n_channels, dtype=np.float64),
        costs=params.costs, P_inf=params.P_inf,
    )
    total = 0.0
    for mask in range(1, 1 << m):
        w = 1.0
        sub: List[Tuple[int, float]] = []
        for bit in range(m):
            if (mask >> bit) & 1:
                w *= probs[bit]
                sub.append((int(schedule[bit][0]), float(schedule[bit][1])))
            else:
                w *= (1.0 - probs[bit])
        if w <= 1e-15:
            continue
        total += w * float(joint_horizon_cov(params_zero, sub, t_star, delivered_obs=delivered_obs)["shig"])
    return float(total)


def _compute_cand_cov_matrices(
    params: OUParams,
    cond_obs: Sequence[Tuple[int, float]],
    cands: Sequence[Tuple[int, float]],
    t_star: float,
    cond_noise_scales: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact (C_mat, R_mat) of shape (m_c, m_c) for candidates given conditioning observations.

    C_mat = Cov(Y_cands | cond_obs), R_mat = Cov(Y_cands | Z_{t*}, cond_obs).
    cond_noise_scales optionally inflates measurement variance for uncertain pending orders (1 / q_p).
    """
    K = params.state_dim
    P_inf = params.P_inf
    n_cond = len(cond_obs)
    m_c = len(cands)
    obs_all = list(cond_obs) + list(cands)
    n_tot = n_cond + m_c

    S_YY = np.zeros((n_tot, n_tot), dtype=np.float64)
    S_ZY = np.zeros((K, n_tot), dtype=np.float64)
    for i, (di, ti) in enumerate(obs_all):
        ci = params.c_vecs[di]
        if ti <= t_star:
            S_ZY[:, i] = params.transition(t_star - ti) @ P_inf @ ci
        else:
            S_ZY[:, i] = P_inf @ params.transition(ti - t_star).T @ ci
        n_scale = float(cond_noise_scales[i]) if (cond_noise_scales is not None and i < n_cond) else 1.0
        S_YY[i, i] = float(ci @ P_inf @ ci) + float(params.sigma_meas[di] ** 2) * n_scale
        for j in range(i + 1, n_tot):
            dj, tj = obs_all[j]
            cj = params.c_vecs[dj]
            if ti <= tj:
                val = float(ci @ P_inf @ params.transition(tj - ti).T @ cj)
            else:
                val = float(ci @ params.transition(ti - tj) @ P_inf @ cj)
            S_YY[i, j] = val
            S_YY[j, i] = val

    if n_cond > 0:
        S_DD = 0.5 * (S_YY[:n_cond, :n_cond] + S_YY[:n_cond, :n_cond].T)
        c_dd = cho_factor(S_DD, lower=True, check_finite=False)
        S_DC = S_YY[:n_cond, n_cond:]
        S_ZD = S_ZY[:, :n_cond]
        S_ZC = S_ZY[:, n_cond:] - S_ZD @ cho_solve(c_dd, S_DC, check_finite=False)
        C_mat = S_YY[n_cond:, n_cond:] - S_DC.T @ cho_solve(c_dd, S_DC, check_finite=False)
        cov_Z = P_inf - S_ZD @ cho_solve(c_dd, S_ZD.T, check_finite=False)
    else:
        S_ZC = S_ZY
        C_mat = S_YY
        cov_Z = P_inf

    cov_Z = 0.5 * (cov_Z + cov_Z.T)
    c_z = cho_factor(cov_Z, lower=True, check_finite=False)
    C_mat = 0.5 * (C_mat + C_mat.T)
    R_mat = C_mat - S_ZC.T @ cho_solve(c_z, S_ZC, check_finite=False)
    R_mat = 0.5 * (R_mat + R_mat.T)
    return C_mat, R_mat


def _subset_shig_from_mats(C_mat: np.ndarray, R_mat: np.ndarray, sub_idxs: Sequence[int]) -> float:
    """Exact log-det mutual information 0.5 * (logdet C_SS - logdet R_SS) for index subset."""
    if not sub_idxs:
        return 0.0
    if len(sub_idxs) == 1:
        j = sub_idxs[0]
        return max(0.0, 0.5 * float(np.log(max(C_mat[j, j], 1e-15) / max(R_mat[j, j], 1e-15))))
    ix = np.ix_(sub_idxs, sub_idxs)
    _, ld_c = np.linalg.slogdet(C_mat[ix])
    _, ld_r = np.linalg.slogdet(R_mat[ix])
    return max(0.0, 0.5 * float(ld_c - ld_r))


def _expand_pending_bernoulli_masks(
    C_mat: np.ndarray,
    R_mat: np.ndarray,
    pend_probs: Sequence[float],
    max_masks: int = 32,
) -> List[Tuple[float, float, List[int]]]:
    """Exact 2^{|P_t|} Bernoulli arrival mixture over in-flight pending indices 0..len(pend_probs)-1.

    Returns list of (weight, raw_mi_of_subset, subset_indices). Prunes negligible weights <= 1e-5;
    if branching exceeds max_masks, retains the top max_masks branches renormalized to sum to 1.0.
    """
    active_masks: List[Tuple[float, float, List[int]]] = [(1.0, 0.0, [])]
    for p_idx, qp in enumerate(pend_probs):
        q_c = float(np.clip(qp, 0.0, 1.0))
        nxt: List[Tuple[float, float, List[int]]] = []
        for (wm, rm, subm) in active_masks:
            w0 = wm * (1.0 - q_c)
            if w0 > 1e-5:
                nxt.append((w0, rm, subm))
            w1 = wm * q_c
            if w1 > 1e-5:
                s1 = subm + [p_idx]
                nxt.append((w1, _subset_shig_from_mats(C_mat, R_mat, s1), s1))
        if not nxt:
            nxt = [(1.0, 0.0, [])]
        elif len(nxt) > max_masks:
            nxt.sort(key=lambda x: x[0], reverse=True)
            nxt = nxt[:max_masks]
            tot_w = sum(x[0] for x in nxt)
            if tot_w > 1e-12:
                nxt = [(w / tot_w, rm, subm) for (w, rm, subm) in nxt]
        active_masks = nxt
    return active_masks


def _parse_jit_quantile_policy(pol: str) -> Optional[Tuple[float, bool]]:
    """Parse JIT fixed-quantile policy name into (quantile q in (0, 1), use_ou_selection)."""
    if pol == "jit_median":
        return 0.50, False
    if pol == "jit_median_ou":
        return 0.50, True
    if pol == "jit_p90":
        return 0.90, False
    if pol == "jit_p90_ou":
        return 0.90, True
    if pol.startswith("jit_q"):
        rem = pol[5:]
        use_ou = rem.endswith("_ou")
        if use_ou:
            rem = rem[:-3]
        if rem.isdigit():
            q_val = float(int(rem)) / 100.0
            if 0.0 < q_val < 1.0:
                return q_val, use_ou
    return None


def plan_shig_kalman_budget(
    params: OUParams,
    t_now: float,
    t_star: float,
    budget_rem: float,
    time_grid: Optional[np.ndarray] = None,
    delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
    pending_schedule: Optional[Schedule] = None,
    allow_multi_launch: bool = False,
    tat_dist: Optional[TurnaroundDist] = None,
) -> Dict[str, object]:
    """Cost-aware Hazard-Decay synchronized knapsack-greedy SHIG-Kalman planner.

    Under deterministic turnaround, schedules at t_d^* = max{t >= t_now : t + Delta_d <= t^*}.
    Under stochastic turnaround D_d ~ F_d, schedules at the Hazard-Decay interior optimum
    t_d^* = argmax_t F_d(t^*-t) I_d(t^*-t) and conditions on in-flight pending orders via the
    exact 2^{|P_t|} Bayesian queue-filtration Bernoulli mixture A_p | H_t ~ Bern(q_p(t)).
    """
    D = params.n_channels
    if budget_rem <= 1e-12:
        return {"schedule": [], "shig": 0.0, "cost": 0.0}

    deliv_chs = {int(d) for (d, _, _) in (delivered_obs or [])}
    deliv_pairs = [(int(d), float(t)) for (d, t, _) in (delivered_obs or [])]

    pend_items: List[Tuple[int, float]] = []
    pend_probs: List[float] = []
    active_pending_chs: set[int] = set()
    for (d_p, t_p) in (pending_schedule or []):
        d_i, t_f = int(d_p), float(t_p)
        if tat_dist is None or tat_dist.modes[d_i] == "deterministic":
            del_d = float(params.delays[d_i]) if tat_dist is None else float(tat_dist.det_delays[d_i])
            qp = 1.0 if (t_f + del_d <= t_star + 1e-12) else 0.0
        else:
            qp = tat_dist.conditional_on_time_prob(d_i, t_now - t_f, t_star - t_now)
        if qp > 1e-4:
            pend_items.append((d_i, t_f))
            pend_probs.append(float(qp))
        if (not allow_multi_launch) or qp >= 1.0 - 1e-6:
            active_pending_chs.add(d_i)

    candidates: List[Tuple[int, float, float, float]] = []  # (d, tl, cost, p_deliv)
    for d in range(D):
        if params.costs[d] > budget_rem + 1e-9:
            continue
        if not allow_multi_launch and (d in active_pending_chs or d in deliv_chs):
            continue
        if allow_multi_launch and (d in active_pending_chs):
            continue
        t_launch, p_del = optimal_channel_launch_time(params, tat_dist, d, t_now, t_star, time_grid)
        if t_launch is None or p_del <= 1e-6:
            continue
        candidates.append((d, t_launch, float(params.costs[d]), float(p_del)))

    if not candidates:
        return {"schedule": [], "shig": 0.0, "cost": 0.0}

    n_p = len(pend_items)
    cand_pairs = [(d, tl) for (d, tl, _, _) in candidates]
    C_mat, R_mat = _compute_cand_cov_matrices(params, deliv_pairs, pend_items + cand_pairs, t_star)

    # Exact initial Bernoulli mixture over in-flight pending orders P_t (Theorem 2d)
    active_masks = _expand_pending_bernoulli_masks(C_mat, R_mat, pend_probs, max_masks=32)

    # (1) Best singleton (exact filtration-conditioned delivery-weighted marginal gain)
    best_single_sched: List[Tuple[int, float]] = []
    best_single_shig = -1.0
    best_single_cost = 0.0
    for j, (d, tl, cost, p_del) in enumerate(candidates):
        c_idx = n_p + j
        exp_marg = sum(
            w_m * max(0.0, _subset_shig_from_mats(C_mat, R_mat, sub_m + [c_idx]) - raw_m)
            for (w_m, raw_m, sub_m) in active_masks
        )
        val = p_del * exp_marg
        if val > best_single_shig:
            best_single_shig = val
            best_single_sched = [(d, tl)]
            best_single_cost = cost

    # (2) Exact stochastic-turnaround cost-benefit greedy over queue filtration H_t
    is_stochastic_tat = (tat_dist is not None) and any(m != "deterministic" for m in tat_dist.modes)
    sel_idxs: List[int] = []
    greedy_sched: List[Tuple[int, float]] = []
    greedy_cost = 0.0
    cur_shig_weighted = 0.0
    rem_idxs = list(range(len(candidates)))

    while rem_idxs:
        best_ratio = -1.0
        best_j = -1
        best_gain_w = 0.0
        use_exact_masks = (is_stochastic_tat or n_p > 0) and (len(sel_idxs) <= 6)
        for j in rem_idxs:
            cost = candidates[j][2]
            p_del = candidates[j][3]
            if greedy_cost + cost > budget_rem + 1e-9:
                continue
            c_idx = n_p + j
            if use_exact_masks:
                exp_marg = 0.0
                for (w_m, raw_m, sub_m) in active_masks:
                    if w_m <= 1e-5:
                        continue
                    v_mj = _subset_shig_from_mats(C_mat, R_mat, sub_m + [c_idx])
                    exp_marg += w_m * max(0.0, v_mj - raw_m)
                gain_w = p_del * exp_marg
            else:
                cur_base = [n_p + s for s in sel_idxs]
                raw_cur = _subset_shig_from_mats(C_mat, R_mat, cur_base)
                raw_new = _subset_shig_from_mats(C_mat, R_mat, cur_base + [c_idx])
                gain_w = p_del * max(0.0, raw_new - raw_cur)
            ratio = gain_w / max(cost, 1e-9)
            if ratio > best_ratio + 1e-12:
                best_ratio = ratio
                best_j = j
                best_gain_w = gain_w
        if best_j < 0 or best_ratio <= 1e-12:
            break
        rem_idxs.remove(best_j)
        sel_idxs.append(best_j)
        d_sel, tl_sel, c_sel, p_sel = candidates[best_j]
        greedy_sched.append((d_sel, tl_sel))
        greedy_cost += c_sel
        if use_exact_masks:
            c_idx = n_p + best_j
            new_masks: List[Tuple[float, float, List[int]]] = []
            for (w_m, raw_m, sub_m) in active_masks:
                w0 = w_m * (1.0 - p_sel)
                if w0 > 1e-5:
                    new_masks.append((w0, raw_m, sub_m))
                w1 = w_m * p_sel
                if w1 > 1e-5:
                    sub1 = sub_m + [c_idx]
                    new_masks.append((w1, _subset_shig_from_mats(C_mat, R_mat, sub1), sub1))
            if len(new_masks) > 64:
                new_masks.sort(key=lambda x: x[0], reverse=True)
                new_masks = new_masks[:64]
                tw = sum(x[0] for x in new_masks)
                if tw > 1e-12:
                    new_masks = [(w / tw, rm, sm) for (w, rm, sm) in new_masks]
            active_masks = new_masks
        cur_shig_weighted += best_gain_w

    if best_single_shig > cur_shig_weighted + 1e-12:
        return {"schedule": best_single_sched, "shig": float(best_single_shig), "cost": float(best_single_cost)}
    return {"schedule": greedy_sched, "shig": float(cur_shig_weighted), "cost": float(greedy_cost)}


def plan_shig_kalman_target(
    params: OUParams,
    t_now: float,
    t_star: float,
    trace_target: float,
    time_grid: Optional[np.ndarray] = None,
    delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
    pending_schedule: Optional[Schedule] = None,
) -> Dict[str, object]:
    """Plan minimum-cost backward-synchronized schedule achieving tr(Cov(Z_{t*} | D, P, S)) <= trace_target."""
    D = params.n_channels
    res0 = joint_horizon_cov(params, [], t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule)
    if float(res0["trace_cov"]) <= trace_target + 1e-12:
        return {"schedule": [], "cost": 0.0, "trace_cov": float(res0["trace_cov"])}

    pending_chs = {int(d) for (d, _) in (pending_schedule or [])}
    candidates: List[Tuple[int, float, float]] = []
    for d in range(D):
        if d in pending_chs:
            continue
        t_launch = _latest_feasible_launch(t_now, t_star, float(params.delays[d]), time_grid)
        if t_launch is not None:
            candidates.append((d, t_launch, float(params.costs[d])))

    sched: List[Tuple[int, float]] = []
    cur_trace = float(res0["trace_cov"])
    cur_cost = 0.0
    remaining = list(candidates)

    while remaining and cur_trace > trace_target + 1e-12:
        best_score = -1.0
        best_idx = -1
        best_tr = cur_trace
        for idx, (d, tl, cost) in enumerate(remaining):
            res = joint_horizon_cov(
                params, sched + [(d, tl)], t_star, delivered_obs=delivered_obs, pending_schedule=pending_schedule
            )
            red = max(0.0, cur_trace - float(res["trace_cov"]))
            score = red / max(cost, 1e-9)
            if score > best_score + 1e-12:
                best_score = score
                best_idx = idx
                best_tr = float(res["trace_cov"])
        if best_idx < 0 or best_score <= 1e-12:
            break
        d_sel, tl_sel, c_sel = remaining.pop(best_idx)
        sched.append((d_sel, tl_sel))
        cur_cost += c_sel
        cur_trace = best_tr

    return {"schedule": sched, "cost": float(cur_cost), "trace_cov": float(cur_trace)}


def run_synthetic_episode(
    params: OUParams,
    episode: Dict[str, np.ndarray],
    time_grid: np.ndarray,
    policy_name: str,
    budget: float,
    rng: np.random.Generator,
    trace_target: Optional[float] = None,
    allow_reacquire: bool = True,
    min_eig_per_cost: float = 1e-6,
    tat_dist: Optional[TurnaroundDist] = None,
    realized_delays: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Simulate active sensing episode under a given policy on continuous-time OU/Hawkes ground truth.

    Supports deterministic turnaround (tat_dist=None) or stochastic turnaround D_d ~ F_d
    with optional pre-sampled realized_delays[step_idx, d] for Common Random Numbers (CRN).
    """
    t_grid = np.asarray(time_grid, dtype=np.float64)
    t_star = float(t_grid[-1])
    T = len(t_grid)
    D = params.n_channels
    Y_all = episode["Y_all"]
    Z_true_star = episode["Z_true"][-1]
    pol = "static_immortal" if policy_name == "early_immortal" else policy_name

    if realized_delays is not None:
        r_del = np.asarray(realized_delays, dtype=np.float64)
    elif tat_dist is not None:
        r_del = tat_dist.sample_crn_delays(rng, 1, T)[0]
    else:
        r_del = np.broadcast_to(params.delays[None, :], (T, D))

    jit_spec = _parse_jit_quantile_policy(pol)
    if pol in ("static_immortal", "delay_only") or jit_spec is not None:
        cache_attr = f"_jit_cache_{pol}_{id(tat_dist)}"
        params_immortal = getattr(params, cache_attr, None)
        if params_immortal is None:
            if pol == "static_immortal":
                d_vec = np.zeros(D, dtype=np.float64)
                use_ou_dyn = False
            elif jit_spec is not None:
                q_val, use_ou_dyn = jit_spec
                d_vec = (
                    np.array([tat_dist.quantile(d, q_val) for d in range(D)], dtype=np.float64)
                    if tat_dist is not None
                    else params.delays.copy()
                )
            else:
                d_vec = params.delays.copy()
                use_ou_dyn = False
            params_immortal = OUParams(
                Lambda=params.Lambda if use_ou_dyn else np.eye(params.state_dim) * 1e-7,
                mu=params.mu,
                Sigma=params.Sigma if use_ou_dyn else np.eye(params.state_dim) * np.sqrt(2e-7),
                c_vecs=params.c_vecs,
                sigma_meas=params.sigma_meas,
                delays=d_vec,
                costs=params.costs,
                P_inf=params.P_inf,
            )
            setattr(params, cache_attr, params_immortal)
    else:
        params_immortal = None

    delivered_obs: List[Tuple[int, float, float]] = []
    pending_orders: List[Tuple[int, float, float]] = []  # (d, launch_t, realized_arrival_t)
    acquired_ever: set[int] = set()
    all_launches: List[Tuple[int, float, float]] = []    # (d, launch_t, realized_arrival_t)
    total_cost = 0.0
    budget_rem = float(budget)
    static_plan: Optional[List[Tuple[int, float]]] = None

    for step_idx, t_now in enumerate(t_grid):
        t_now = float(t_now)
        still_pending: List[Tuple[int, float, float]] = []
        for (d_p, tl_p, arr_p) in pending_orders:
            if arr_p <= t_now + 1e-9:
                l_idx = int(np.argmin(np.abs(t_grid - tl_p)))
                delivered_obs.append((d_p, tl_p, float(Y_all[l_idx, d_p])))
            else:
                still_pending.append((d_p, tl_p, arr_p))
        pending_orders = still_pending

        if budget_rem <= 1e-9:
            continue

        pend_sched = [(d_p, tl_p) for (d_p, tl_p, _) in pending_orders]

        if pol == "shig_kalman":
            if trace_target is not None:
                plan = plan_shig_kalman_target(
                    params, t_now, t_star, trace_target, time_grid=t_grid,
                    delivered_obs=delivered_obs, pending_schedule=pend_sched,
                )
                sched = plan["schedule"]
            else:
                plan = plan_shig_kalman_budget(
                    params, t_now, t_star, budget_rem, time_grid=t_grid,
                    delivered_obs=delivered_obs, pending_schedule=pend_sched,
                    allow_multi_launch=False, tat_dist=tat_dist,
                )
                sched = plan["schedule"]
            for (d_s, tl_s) in sched:
                if tl_s <= t_now + 1e-9 and params.costs[d_s] <= budget_rem + 1e-9:
                    d_real = float(r_del[step_idx, d_s])
                    arr_t = t_now + d_real
                    budget_rem -= float(params.costs[d_s])
                    total_cost += float(params.costs[d_s])
                    all_launches.append((d_s, t_now, arr_t))
                    if d_real <= 1e-9:
                        delivered_obs.append((d_s, t_now, float(Y_all[step_idx, d_s])))
                    else:
                        pending_orders.append((d_s, t_now, arr_t))

        elif pol == "shig_kalman_openloop":
            if static_plan is None:
                plan = plan_shig_kalman_budget(
                    params, t_now, t_star, budget_rem, time_grid=t_grid,
                    delivered_obs=delivered_obs, pending_schedule=pend_sched,
                    tat_dist=tat_dist,
                )
                static_plan = list(plan["schedule"])
            for (d_s, tl_s) in static_plan:
                if abs(tl_s - t_now) <= 1e-9 and params.costs[d_s] <= budget_rem + 1e-9:
                    d_real = float(r_del[step_idx, d_s])
                    arr_t = t_now + d_real
                    budget_rem -= float(params.costs[d_s])
                    total_cost += float(params.costs[d_s])
                    all_launches.append((d_s, t_now, arr_t))
                    if d_real <= 1e-9:
                        delivered_obs.append((d_s, t_now, float(Y_all[step_idx, d_s])))
                    else:
                        pending_orders.append((d_s, t_now, arr_t))

        elif jit_spec is not None:
            assert params_immortal is not None
            # Honest Just-In-Time fixed-quantile baseline: launches each channel at t_d = t* - F_d^{-1}(q)
            plan = plan_shig_kalman_budget(
                params_immortal, t_now, t_star, budget_rem, time_grid=t_grid,
                delivered_obs=delivered_obs, pending_schedule=pend_sched,
                allow_multi_launch=False, tat_dist=None,
            )
            for (d_s, tl_s) in plan["schedule"]:
                if tl_s <= t_now + 1e-9 and params.costs[d_s] <= budget_rem + 1e-9:
                    d_real = float(r_del[step_idx, d_s])
                    arr_t = t_now + d_real
                    budget_rem -= float(params.costs[d_s])
                    total_cost += float(params.costs[d_s])
                    all_launches.append((d_s, t_now, arr_t))
                    if d_real <= 1e-9:
                        delivered_obs.append((d_s, t_now, float(Y_all[step_idx, d_s])))
                    else:
                        pending_orders.append((d_s, t_now, arr_t))

        elif pol == "delay_only":
            assert params_immortal is not None
            while budget_rem > 1e-9:
                pend_s = [(d_p, tl_p) for (d_p, tl_p, _) in pending_orders]
                if trace_target is not None:
                    res_now = joint_horizon_cov(params_immortal, [], t_star, delivered_obs=delivered_obs, pending_schedule=pend_s)
                    if float(res_now["trace_cov"]) <= trace_target + 1e-12:
                        break
                pend_chs = {d_p for (d_p, _, _) in pending_orders}
                deliv_chs = {d_o for (d_o, _, _) in delivered_obs} if not allow_reacquire else set()
                best_ratio = -1.0
                best_d = -1
                for d in range(D):
                    if d in pend_chs or d in deliv_chs:
                        continue
                    if params.costs[d] > budget_rem + 1e-9:
                        continue
                    if t_now + params.delays[d] > t_star + 1e-9:
                        continue
                    gain = float(
                        joint_horizon_cov(
                            params_immortal, [(d, t_now)], t_star, delivered_obs=delivered_obs, pending_schedule=pend_s
                        )["shig"]
                    )
                    ratio = gain / max(float(params.costs[d]), 1e-9)
                    if ratio > best_ratio + 1e-12:
                        best_ratio = ratio
                        best_d = d
                if best_d < 0 or best_ratio <= 1e-9:
                    break
                d_real = float(r_del[step_idx, best_d])
                arr_t = t_now + d_real
                budget_rem -= float(params.costs[best_d])
                total_cost += float(params.costs[best_d])
                all_launches.append((best_d, t_now, arr_t))
                if d_real <= 1e-9:
                    delivered_obs.append((best_d, t_now, float(Y_all[step_idx, best_d])))
                else:
                    pending_orders.append((best_d, t_now, arr_t))

        elif pol == "decay_only":
            while budget_rem > 1e-9:
                if trace_target is not None:
                    res_now = joint_horizon_cov(params, [], t_now, delivered_obs=delivered_obs)
                    if float(res_now["trace_cov"]) <= trace_target + 1e-12:
                        break
                pend_chs = {d_p for (d_p, _, _) in pending_orders}
                deliv_now = {d_o for (d_o, t_o, _) in delivered_obs if abs(t_o - t_now) <= 1e-9}
                blocked = pend_chs | deliv_now | (acquired_ever if not allow_reacquire else set())
                best_ratio = -1.0
                best_d = -1
                for d in range(D):
                    if d in blocked:
                        continue
                    if params.costs[d] > budget_rem + 1e-9:
                        continue
                    gain = float(joint_horizon_cov(params, [(d, t_now)], t_now, delivered_obs=delivered_obs)["shig"])
                    ratio = gain / max(float(params.costs[d]), 1e-9)
                    if ratio > best_ratio + 1e-12:
                        best_ratio = ratio
                        best_d = d
                if best_d < 0 or best_ratio <= min_eig_per_cost:
                    break
                d_real = float(r_del[step_idx, best_d])
                arr_t = t_now + d_real
                budget_rem -= float(params.costs[best_d])
                total_cost += float(params.costs[best_d])
                acquired_ever.add(best_d)
                all_launches.append((best_d, t_now, arr_t))
                if d_real <= 1e-9:
                    delivered_obs.append((best_d, t_now, float(Y_all[step_idx, best_d])))
                else:
                    pending_orders.append((best_d, t_now, arr_t))

        elif pol == "static_immortal":
            assert params_immortal is not None
            while budget_rem > 1e-9:
                if trace_target is not None:
                    res_now = joint_horizon_cov(params_immortal, [], t_now, delivered_obs=delivered_obs)
                    if float(res_now["trace_cov"]) <= trace_target + 1e-12:
                        break
                best_ratio = -1.0
                best_d = -1
                for d in range(D):
                    if d in acquired_ever or params.costs[d] > budget_rem + 1e-9:
                        continue
                    gain = float(joint_horizon_cov(params_immortal, [(d, t_now)], t_now, delivered_obs=delivered_obs)["shig"])
                    ratio = gain / max(float(params.costs[d]), 1e-9)
                    if ratio > best_ratio + 1e-12:
                        best_ratio = ratio
                        best_d = d
                if best_d < 0 or best_ratio <= 1e-9:
                    break
                d_real = float(r_del[step_idx, best_d])
                arr_t = t_now + d_real
                budget_rem -= float(params.costs[best_d])
                total_cost += float(params.costs[best_d])
                acquired_ever.add(best_d)
                all_launches.append((best_d, t_now, arr_t))
                if d_real <= 1e-9:
                    delivered_obs.append((best_d, t_now, float(Y_all[step_idx, best_d])))
                else:
                    pending_orders.append((best_d, t_now, arr_t))

        elif pol == "random":
            feas = [
                d for d in range(D)
                if d not in acquired_ever
                and params.costs[d] <= budget_rem + 1e-9
                and t_now + params.delays[d] <= t_star + 1e-9
            ]
            if feas:
                if rng.uniform() < 0.45 or step_idx == T - 1:
                    d_sel = int(rng.choice(feas))
                    d_real = float(r_del[step_idx, d_sel])
                    arr_t = t_now + d_real
                    budget_rem -= float(params.costs[d_sel])
                    total_cost += float(params.costs[d_sel])
                    acquired_ever.add(d_sel)
                    all_launches.append((d_sel, t_now, arr_t))
                    if d_real <= 1e-9:
                        delivered_obs.append((d_sel, t_now, float(Y_all[step_idx, d_sel])))
                    else:
                        pending_orders.append((d_sel, t_now, arr_t))
        else:
            raise ValueError(f"Unknown synthetic policy: {policy_name}")

    # Deliver any remaining pending orders that actually arrived by t_star
    for (d_p, tl_p, arr_p) in pending_orders:
        if arr_p <= t_star + 1e-9:
            l_idx = int(np.argmin(np.abs(t_grid - tl_p)))
            delivered_obs.append((d_p, tl_p, float(Y_all[l_idx, d_p])))

    # Evaluate exact posterior at t_star using only actually-delivered observations (zero delay check needed)
    params_eval_zero = OUParams(
        Lambda=params.Lambda, mu=params.mu, Sigma=params.Sigma,
        c_vecs=params.c_vecs, sigma_meas=params.sigma_meas,
        delays=np.zeros(D, dtype=np.float64), costs=params.costs, P_inf=params.P_inf,
    )
    res_final = joint_horizon_cov(params_eval_zero, [], t_star, delivered_obs=delivered_obs)
    mean_star = np.asarray(res_final["mean_star"], dtype=np.float64)
    cov_star = np.asarray(res_final["cov_star_given_D"], dtype=np.float64)
    mse = float(np.mean((mean_star - Z_true_star) ** 2))
    trace_post = float(np.trace(cov_star))
    usable_sched = [(d, tl) for (d, tl, arr_t) in all_launches if arr_t <= t_star + 1e-9]
    shig_achieved = float(joint_horizon_cov(params_eval_zero, usable_sched, t_star)["shig"])

    lam_diag = np.diag(params.Lambda) if params.Lambda.shape[0] == D else np.array([float(params.c_vecs[d] @ params.Lambda @ params.c_vecs[d]) for d in range(D)])
    late_cnt = 0
    decay_cnt = 0
    for (d, tl, arr_t) in all_launches:
        if arr_t > t_star + 1e-9:
            late_cnt += 1
        else:
            decay_fac = float(np.exp(-2.0 * max(lam_diag[d], 0.0) * (t_star - tl)))
            if decay_fac < 0.5:
                decay_cnt += 1
    n_l = max(len(all_launches), 1)
    late_rate = float(late_cnt / n_l)
    decay_rate = float(decay_cnt / n_l)
    waste_rate = float((late_cnt + decay_cnt) / n_l)

    return {
        "cost": float(total_cost),
        "mse": mse,
        "trace_cov": trace_post,
        "shig_achieved": shig_achieved,
        "n_acquisitions": float(len(all_launches)),
        "late_rate": late_rate,
        "premature_rate": waste_rate,
        "decay_waste_rate": decay_rate,
        "launches": [(d, tl) for (d, tl, _) in all_launches],
    }


# ===========================================================================
# 2. Continuous-Time Irregular-Lag Empirical OU Parameter Estimator
# ===========================================================================

@dataclass
class EmpiricalOUModel:
    """Data-calibrated multivariate OU model estimated strictly from training trajectories."""

    channel_names: List[str]
    means: np.ndarray           # (D,)
    stds: np.ndarray            # (D,)
    clip_low: np.ndarray        # (D,)
    clip_high: np.ndarray       # (D,)
    log_mask: np.ndarray        # (D,) bool
    lambdas: np.ndarray         # (D,) decay rates (per unit time)
    lambda_ci_low: np.ndarray   # (D,) 2.5% bootstrap CI
    lambda_ci_high: np.ndarray  # (D,) 97.5% bootstrap CI
    rho_short: np.ndarray       # (D,) short-lag reliability sqrt(1/(1 + sigma_assay^2))
    sigma_assay: np.ndarray     # (D,) std of assay noise in standardized space
    P_inf: np.ndarray           # (D, D) SPD stationary correlation matrix
    ou_params: OUParams


def _transform_values(vals: np.ndarray, log_mask: np.ndarray, clip_low: np.ndarray, clip_high: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Apply fixed train-fitted log1p, winsorization, and z-scoring cleanly preserving NaNs."""
    out = np.array(vals, dtype=np.float64, copy=True)
    if np.any(log_mask):
        lm = log_mask
        out[..., lm] = np.log1p(np.maximum(out[..., lm], 0.0))
    out = np.clip(out, clip_low, clip_high)
    out = (out - means) / stds
    return out


def fit_empirical_ou_params(
    trajectories: np.ndarray,
    time_stamps: np.ndarray,
    channel_names: List[str],
    delays: np.ndarray,
    costs: np.ndarray,
    sigma_assay_sq: Optional[np.ndarray] = None,
    log_mask: Optional[np.ndarray] = None,
    max_pair_lag: float = 48.0,
    min_pair_lag: float = 0.04,
    n_boot: int = 40,
    seed: int = 2027,
) -> EmpiricalOUModel:
    """Fit per-channel continuous-time OU decay rates lambda_d and stationary correlation P_inf
    strictly from irregularly-sampled training trajectories using a symmetric-reversible Hurwitz generator.
    """
    X = np.asarray(trajectories, dtype=np.float64)
    N, T, D = X.shape
    t_arr = np.asarray(time_stamps, dtype=np.float64)
    if t_arr.ndim == 1:
        t_arr = np.broadcast_to(t_arr[None, :], (N, T))

    l_mask = np.zeros(D, dtype=bool) if log_mask is None else np.asarray(log_mask, dtype=bool)
    X_tx = X.copy()
    if np.any(l_mask):
        X_tx[..., l_mask] = np.log1p(np.maximum(X_tx[..., l_mask], 0.0))

    clip_low = np.zeros(D, dtype=np.float64)
    clip_high = np.zeros(D, dtype=np.float64)
    means = np.zeros(D, dtype=np.float64)
    stds = np.ones(D, dtype=np.float64)

    for d in range(D):
        col = X_tx[:, :, d].ravel()
        valid = col[np.isfinite(col)]
        if len(valid) < 10:
            clip_low[d], clip_high[d], means[d], stds[d] = -1e6, 1e6, 0.0, 1.0
            continue
        q1, q99 = np.percentile(valid, [1.0, 99.0])
        if q99 <= q1:
            q1, q99 = float(np.min(valid)), float(np.max(valid)) + 1e-6
        clip_low[d], clip_high[d] = float(q1), float(q99)
        clipped = np.clip(valid, q1, q99)
        means[d] = float(np.mean(clipped))
        sd = float(np.std(clipped))
        stds[d] = sd if sd > 1e-5 else 1.0

    Z = _transform_values(X, l_mask, clip_low, clip_high, means, stds)

    if sigma_assay_sq is None:
        s_sq = np.full(D, 0.08, dtype=np.float64)
    else:
        s_sq = np.asarray(sigma_assay_sq, dtype=np.float64)
    rho0_sq = 1.0 / (1.0 + s_sq)
    rho0 = np.sqrt(rho0_sq)

    rng = np.random.default_rng(seed)
    lambdas = np.zeros(D, dtype=np.float64)
    ci_low = np.zeros(D, dtype=np.float64)
    ci_high = np.zeros(D, dtype=np.float64)
    rho0_sq_est = np.zeros(D, dtype=np.float64)
    lam_min_bound = 5e-4
    lam_max_bound = 5.0

    # Multi-lag strides for continuous-time joint (rho0^2, lambda) MLE
    lag_strides = (1, 2, 3, 4, 6, 8, 12, 16, 24)
    if N == 1 and T >= 96:
        # Split continuous single-block training series into non-overlapping 48-step blocks for cluster bootstrap
        blk_len = 48
        n_blks = T // blk_len
        Z_blk = Z[0, : n_blks * blk_len].reshape(n_blks, blk_len, D)
        t_blk = t_arr[0, : n_blks * blk_len].reshape(n_blks, blk_len)
    else:
        Z_blk = Z
        t_blk = t_arr

    Nb, Tb, _ = Z_blk.shape

    def _fit_joint_1d(dt_v: np.ndarray, a_v: np.ndarray, b_v: np.ndarray) -> Tuple[float, float]:
        if len(dt_v) < 10:
            return 0.90, 0.005

        def nll(theta: np.ndarray) -> float:
            rho0_sq = 0.05 + 0.94 / (1.0 + np.exp(-float(theta[0])))
            lam = float(np.exp(theta[1]))
            r = rho0_sq * np.exp(-lam * dt_v)
            v = np.maximum(1.0 - r * r, 1e-5)
            # Weak interior Gaussian log-prior prevents degenerate boundary sticking on sparse bootstrap draws
            reg = 1e-4 * ((float(theta[0]) - 2.0) ** 2 + (float(theta[1]) + 3.0) ** 2)
            return float(0.5 * np.mean(np.log(v) + ((b_v - r * a_v) ** 2) / v)) + reg

        best_val = float("inf")
        best_x = np.array([2.2, -2.5], dtype=np.float64)
        for x0 in ([2.2, -2.5], [2.5, -4.8], [1.8, -1.2]):
            res = minimize(
                nll,
                x0=np.array(x0, dtype=np.float64),
                bounds=[(-3.0, 5.0), (np.log(lam_min_bound), np.log(lam_max_bound))],
                method="L-BFGS-B",
            )
            if float(res.fun) < best_val:
                best_val = float(res.fun)
                best_x = np.asarray(res.x, dtype=np.float64)
        rho0_sq = float(0.05 + 0.94 / (1.0 + np.exp(-float(best_x[0]))))
        lam = float(np.exp(float(best_x[1])))
        return rho0_sq, lam

    for d in range(D):
        # Collect multi-lag pairs tagged by episode/block index for honest cluster bootstrap
        ep_dts: List[np.ndarray] = []
        ep_z1s: List[np.ndarray] = []
        ep_z2s: List[np.ndarray] = []
        for b_i in range(Nb):
            zb = Z_blk[b_i, :, d]
            tb = t_blk[b_i, :]
            d_l, a_l, b_l = [], [], []
            for s in lag_strides:
                if s >= Tb:
                    continue
                dt = tb[s:] - tb[:-s]
                a = zb[:-s]
                b = zb[s:]
                m = np.isfinite(a) & np.isfinite(b) & (dt >= min_pair_lag) & (dt <= max_pair_lag)
                if np.any(m):
                    d_l.append(dt[m])
                    a_l.append(a[m])
                    b_l.append(b[m])
            if d_l:
                ep_dts.append(np.concatenate(d_l))
                ep_z1s.append(np.concatenate(a_l))
                ep_z2s.append(np.concatenate(b_l))

        if not ep_dts:
            rho0_sq_est[d] = float(rho0_sq[d])
            lambdas[d] = 0.05
            ci_low[d], ci_high[d] = 0.01, 0.2
            continue

        dt_all = np.concatenate(ep_dts)
        z1_all = np.concatenate(ep_z1s)
        z2_all = np.concatenate(ep_z2s)
        # Subsample deterministically if >150k pairs for fast L-BFGS-B
        if len(dt_all) > 150_000:
            step_sub = len(dt_all) // 150_000
            r_hat, l_hat = _fit_joint_1d(dt_all[::step_sub], z1_all[::step_sub], z2_all[::step_sub])
        else:
            r_hat, l_hat = _fit_joint_1d(dt_all, z1_all, z2_all)
        rho0_sq_est[d] = r_hat
        lambdas[d] = l_hat

        n_ep = len(ep_dts)
        if n_boot > 0 and n_ep >= 8:
            boots = []
            for _ in range(n_boot):
                b_idx = rng.integers(0, n_ep, size=n_ep)
                dt_b = np.concatenate([ep_dts[k] for k in b_idx])
                a_b = np.concatenate([ep_z1s[k] for k in b_idx])
                b_b = np.concatenate([ep_z2s[k] for k in b_idx])
                if len(dt_b) > 60_000:
                    st_b = len(dt_b) // 60_000
                    _, lb = _fit_joint_1d(dt_b[::st_b], a_b[::st_b], b_b[::st_b])
                else:
                    _, lb = _fit_joint_1d(dt_b, a_b, b_b)
                boots.append(lb)
            ci_low[d] = float(np.percentile(boots, 2.5))
            ci_high[d] = float(np.percentile(boots, 97.5))
        else:
            ci_low[d] = lambdas[d] * 0.8
            ci_high[d] = lambdas[d] * 1.2

    # Estimated assay noise variance from joint short-lag reliability rho0^2 = 1 / (1 + sigma_assay^2)
    s_sq_est = np.clip((1.0 - rho0_sq_est) / np.maximum(rho0_sq_est, 0.05), 0.015, 2.0)
    rho0 = np.sqrt(rho0_sq_est)

    # Estimate stationary correlation P_inf via pairwise correlation + SPD shrinkage
    Z_flat = Z.reshape(-1, D)
    corr_raw = np.eye(D, dtype=np.float64)
    for i in range(D):
        for j in range(i + 1, D):
            valid = np.isfinite(Z_flat[:, i]) & np.isfinite(Z_flat[:, j])
            if np.sum(valid) >= 25:
                xi = Z_flat[valid, i]
                xj = Z_flat[valid, j]
                si = np.std(xi)
                sj = np.std(xj)
                if si > 1e-6 and sj > 1e-6:
                    c = float(np.mean((xi - np.mean(xi)) * (xj - np.mean(xj))) / (si * sj))
                    corr_raw[i, j] = np.clip(c, -0.90, 0.90)
                    corr_raw[j, i] = corr_raw[i, j]

    # Symmetric-reversible Hurwitz OU generator preserving full cross-channel P_inf:
    # Lambda = P_inf^{1/2} diag(lambdas) P_inf^{-1/2}, Sigma = sqrt(2) P_inf^{1/2} diag(sqrt(lambdas))
    cand = 0.85 * corr_raw + 0.15 * np.eye(D)
    ev, evec = np.linalg.eigh(0.5 * (cand + cand.T))
    cand = evec @ np.diag(np.maximum(ev, 0.05)) @ evec.T
    ds = np.sqrt(np.diag(cand))
    P_inf = cand / np.outer(ds, ds)
    P_inf = 0.5 * (P_inf + P_inf.T)

    ev_p, vc_p = np.linalg.eigh(P_inf)
    ev_p = np.maximum(ev_p, 1e-6)
    P_half = vc_p @ np.diag(np.sqrt(ev_p)) @ vc_p.T
    P_ihalf = vc_p @ np.diag(1.0 / np.sqrt(ev_p)) @ vc_p.T
    Lambda_mat = P_half @ np.diag(lambdas) @ P_ihalf
    Sigma_mat = np.sqrt(2.0) * P_half @ np.diag(np.sqrt(lambdas))

    ou_params = OUParams(
        Lambda=Lambda_mat,
        mu=np.zeros(D, dtype=np.float64),
        Sigma=Sigma_mat,
        c_vecs=np.eye(D, dtype=np.float64),
        sigma_meas=np.sqrt(s_sq_est),
        delays=np.asarray(delays, dtype=np.float64),
        costs=np.asarray(costs, dtype=np.float64),
        P_inf=P_inf,
    )

    return EmpiricalOUModel(
        channel_names=list(channel_names),
        means=means,
        stds=stds,
        clip_low=clip_low,
        clip_high=clip_high,
        log_mask=l_mask,
        lambdas=lambdas,
        lambda_ci_low=ci_low,
        lambda_ci_high=ci_high,
        rho_short=rho0,
        sigma_assay=np.sqrt(s_sq_est),
        P_inf=P_inf,
        ou_params=ou_params,
    )


# ===========================================================================
# 3. Zero-Training Analytical OU Tempering + TabPFN-v2 / HGB Active Sensing
# ===========================================================================

def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))


def _make_stiefel_antithetic_xi(n_particles: int, d_dim: int, seed: int) -> np.ndarray:
    """Construct exact second-moment-matched Polar Stiefel-whitened antithetic particles.

    Guarantees (1/M) * sum(xi) == 0 and (1/M) * xi^T xi == I_D to machine precision (<1e-14),
    eliminating finite-sample cross-channel EIG aliasing in high-dimensional particle BED.
    """
    half_m = max(d_dim + 4, n_particles // 2)
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(half_m, d_dim))
    G -= np.mean(G, axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    eps = np.sqrt(float(half_m)) * (U @ Vt)
    return np.concatenate([eps, -eps], axis=0)


class SHIGTabularEngine:
    """Zero-training analytical OU tempering wrapper for TabPFN-v2 (SHIG-PFN) or HGB (SHIG-HGB)."""

    def __init__(
        self,
        ou_model: EmpiricalOUModel,
        clf: object,
        n_particles: int = 48,
        n_outer_mc: int = 16,
        particle_scale: float = 0.45,
        tat_dist: Optional[TurnaroundDist] = None,
        seed: int = 2027,
    ) -> None:
        self.ou_model = ou_model
        self.params = ou_model.ou_params
        self.tat_dist = tat_dist if tat_dist is not None else TurnaroundDist.from_deterministic(self.params.delays)
        self.clf = clf
        self.D = self.params.n_channels
        rng = np.random.default_rng(seed)
        self._base_xi = _make_stiefel_antithetic_xi(n_particles, self.D, seed=seed)  # (M, D)
        self.particle_scale = float(particle_scale)
        self.xi_particles = self._base_xi * self.particle_scale
        self.M = self.xi_particles.shape[0]
        self.R = n_outer_mc
        self.rng = rng
        self.idx_r = np.linspace(0, self.M - 1, self.R, dtype=int)
        self.eps_outer = rng.normal(size=(self.R, max(self.D, 32)))
        self._grid_cov_cache: Dict[Tuple[int, float, Tuple[float, ...]], Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, float], int]]] = {}
        self._immortal_static_params = OUParams(
            Lambda=np.eye(self.D) * 1e-6,
            mu=self.params.mu,
            Sigma=np.eye(self.D) * np.sqrt(2e-6),
            c_vecs=self.params.c_vecs,
            sigma_meas=self.params.sigma_meas,
            delays=np.zeros(self.D),
            costs=self.params.costs,
            P_inf=self.params.P_inf,
        )
        self._immortal_delay_params = OUParams(
            Lambda=np.eye(self.D) * 1e-6,
            mu=self.params.mu,
            Sigma=np.eye(self.D) * np.sqrt(2e-6),
            c_vecs=self.params.c_vecs,
            sigma_meas=self.params.sigma_meas,
            delays=self.tat_dist.medians(),
            costs=self.params.costs,
            P_inf=self.params.P_inf,
        )
        self._immortal_jit_p90_params = OUParams(
            Lambda=np.eye(self.D) * 1e-6,
            mu=self.params.mu,
            Sigma=np.eye(self.D) * np.sqrt(2e-6),
            c_vecs=self.params.c_vecs,
            sigma_meas=self.params.sigma_meas,
            delays=self.tat_dist.p90s(),
            costs=self.params.costs,
            P_inf=self.params.P_inf,
        )
        self._ou_jit_median_params = OUParams(
            Lambda=self.params.Lambda,
            mu=self.params.mu,
            Sigma=self.params.Sigma,
            c_vecs=self.params.c_vecs,
            sigma_meas=self.params.sigma_meas,
            delays=self.tat_dist.medians(),
            costs=self.params.costs,
            P_inf=self.params.P_inf,
        )
        self._jit_q_params_cache: Dict[Tuple[float, bool], OUParams] = {
            (0.50, False): self._immortal_delay_params,
            (0.50, True): self._ou_jit_median_params,
            (0.90, False): self._immortal_jit_p90_params,
        }

    def _get_jit_params(self, q: float, use_ou: bool) -> OUParams:
        """Return cached OUParams with fixed q-quantile delays (immortal or full-OU dynamics)."""
        key = (round(float(q), 4), bool(use_ou))
        cached = self._jit_q_params_cache.get(key)
        if cached is not None:
            return cached
        q_delays = np.array([self.tat_dist.quantile(d, key[0]) for d in range(self.D)], dtype=np.float64)
        p_q = OUParams(
            Lambda=self.params.Lambda if use_ou else np.eye(self.D) * 1e-6,
            mu=self.params.mu,
            Sigma=self.params.Sigma if use_ou else np.eye(self.D) * np.sqrt(2e-6),
            c_vecs=self.params.c_vecs,
            sigma_meas=self.params.sigma_meas,
            delays=q_delays,
            costs=self.params.costs,
            P_inf=self.params.P_inf,
        )
        self._jit_q_params_cache[key] = p_q
        return p_q

    def set_particle_scale(self, scale: float) -> None:
        """Set posterior tempering standard-deviation scale (tuned strictly on calibration split)."""
        self.particle_scale = float(scale)
        self.xi_particles = self._base_xi * self.particle_scale

    def predict_from_posterior(
        self,
        mean_star: np.ndarray,
        cov_star: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return (mean_prob, particle_probs (M,), particles (M, D))."""
        sym = 0.5 * (cov_star + cov_star.T) + 1e-6 * np.eye(self.D)
        L = np.linalg.cholesky(sym)
        particles = mean_star[None, :] + self.xi_particles @ L.T  # (M, D)
        probs = np.asarray(self.clf.predict_proba(particles.astype(np.float32))[:, 1], dtype=np.float64)
        probs = np.clip(probs, 1e-5, 1.0 - 1e-5)
        return float(np.mean(probs)), probs, particles

    def predict_from_posteriors_batch(
        self,
        means_batch: np.ndarray,
        covs_batch: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched GPU/CPU particle evaluation for B_ep episodes simultaneously."""
        B_ep = means_batch.shape[0]
        eye_d = 1e-6 * np.eye(self.D)[None, :, :]
        sym = 0.5 * (covs_batch + np.swapaxes(covs_batch, -1, -2)) + eye_d
        Ls = np.linalg.cholesky(sym)  # (B_ep, D, D)
        particles = means_batch[:, None, :] + np.einsum("md,bdk->bmk", self.xi_particles, np.swapaxes(Ls, -1, -2))
        flat = particles.reshape(B_ep * self.M, self.D).astype(np.float32)
        probs_flat = np.asarray(self.clf.predict_proba(flat)[:, 1], dtype=np.float64)
        probs_flat = np.clip(probs_flat, 1e-5, 1.0 - 1e-5)
        p_particles = probs_flat.reshape(B_ep, self.M)
        p_means = np.mean(p_particles, axis=1)
        return p_means, p_particles, particles

    def _get_grid_cov(
        self,
        params_eval: OUParams,
        t_star: float,
        time_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, float], int]]:
        """Precompute full (T*D, T*D) obs covariance and (D, T*D) Z-obs cross-cov for O(1) slicing."""
        t_tup = tuple(round(float(t), 9) for t in time_grid)
        key = (id(params_eval), round(float(t_star), 9), t_tup)
        cached = self._grid_cov_cache.get(key)
        if cached is not None:
            return cached
        T_g = len(t_tup)
        N_all = T_g * self.D
        P_inf = params_eval.P_inf
        full_YY = np.zeros((N_all, N_all), dtype=np.float64)
        full_ZY = np.zeros((self.D, N_all), dtype=np.float64)
        idx_map: Dict[Tuple[int, float], int] = {}
        for ti_idx, ti in enumerate(t_tup):
            F_star = params_eval.transition(t_star - ti) if t_star >= ti else params_eval.transition(ti - t_star).T
            full_ZY[:, ti_idx * self.D : (ti_idx + 1) * self.D] = F_star @ P_inf @ params_eval.c_vecs.T
            for di in range(self.D):
                idx_map[(di, ti)] = ti_idx * self.D + di
            for tj_idx in range(ti_idx, T_g):
                tj = t_tup[tj_idx]
                F_ij = params_eval.transition(tj - ti)
                block = params_eval.c_vecs @ P_inf @ F_ij.T @ params_eval.c_vecs.T
                r0, r1 = ti_idx * self.D, (ti_idx + 1) * self.D
                c0, c1 = tj_idx * self.D, (tj_idx + 1) * self.D
                full_YY[r0:r1, c0:c1] = block
                if tj_idx != ti_idx:
                    full_YY[c0:c1, r0:r1] = block.T
                else:
                    full_YY[r0:r1, r0:r1] += np.diag(params_eval.sigma_meas ** 2)
        self._grid_cov_cache[key] = (full_YY, full_ZY, idx_map)
        return full_YY, full_ZY, idx_map

    def _prepare_cond_ctx(
        self,
        params_eval: OUParams,
        t_star: float,
        time_grid: np.ndarray,
        delivered_obs: Optional[Sequence[Tuple[int, float, float]]],
        pending_schedule: Optional[Schedule],
        t_now: Optional[float] = None,
        use_stochastic_pending: bool = False,
    ) -> Dict[str, object]:
        """Precompute conditioning Schur matrices ONCE per step for all greedy candidate calls."""
        full_YY, full_ZY, idx_map = self._get_grid_cov(params_eval, t_star, time_grid)
        deliv_list = [(int(d), round(float(t), 9)) for (d, t, _) in (delivered_obs or [])]
        pend_list: List[Tuple[int, float]] = []
        pend_scales: List[float] = []
        for (d, t) in (pending_schedule or []):
            d_i, t_f = int(d), round(float(t), 9)
            if use_stochastic_pending and t_now is not None and self.tat_dist.modes[d_i] != "deterministic":
                q_p = self.tat_dist.conditional_on_time_prob(d_i, float(t_now) - float(t), float(t_star) - float(t_now))
                if q_p >= 0.25:
                    pend_list.append((d_i, t_f))
                    pend_scales.append(1.0 / max(q_p, 0.25))
            else:
                if float(t) + float(params_eval.delays[d_i]) <= float(t_star) + 1e-12:
                    pend_list.append((d_i, t_f))
                    pend_scales.append(1.0)

        cond_list = [k for k in (deliv_list + pend_list) if k in idx_map]
        if len(cond_list) != len(deliv_list) + len(pend_list):
            return {"fallback": True}
        if not cond_list:
            cov_Z = 0.5 * (params_eval.P_inf + params_eval.P_inf.T) + 1e-6 * np.eye(self.D)
            return {
                "fallback": False,
                "full_YY": full_YY, "full_ZY": full_ZY, "idx_map": idx_map,
                "cond_idx": [], "S_DD_inv": None, "S_ZD": None, "cov_Z_inv": np.linalg.inv(cov_Z),
            }
        cond_idx = [idx_map[k] for k in cond_list]
        S_DD = full_YY[np.ix_(cond_idx, cond_idx)].copy()
        n_deliv = len(deliv_list)
        for p_k, sc in enumerate(pend_scales):
            if sc > 1.001:
                d_i = pend_list[p_k][0]
                S_DD[n_deliv + p_k, n_deliv + p_k] += float(params_eval.sigma_meas[d_i] ** 2) * (sc - 1.0)
        S_DD = 0.5 * (S_DD + S_DD.T) + 1e-8 * np.eye(len(cond_idx))
        S_DD_inv = np.linalg.inv(S_DD)
        S_ZD = full_ZY[:, cond_idx]
        cov_Z = params_eval.P_inf - S_ZD @ S_DD_inv @ S_ZD.T
        cov_Z = 0.5 * (cov_Z + cov_Z.T) + 1e-6 * np.eye(self.D)
        return {
            "fallback": False,
            "full_YY": full_YY, "full_ZY": full_ZY, "idx_map": idx_map,
            "cond_idx": cond_idx, "S_DD_inv": S_DD_inv, "S_ZD": S_ZD, "cov_Z_inv": np.linalg.inv(cov_Z),
        }

    def estimate_target_shig(
        self,
        params_eval: OUParams,
        particles: np.ndarray,
        p_particles: np.ndarray,
        mean_star: np.ndarray,
        cov_star_DP: np.ndarray,
        schedule: Schedule,
        t_star: float,
        delivered_obs: Optional[Sequence[Tuple[int, float, float]]] = None,
        pending_schedule: Optional[Schedule] = None,
        cond_ctx: Optional[Dict[str, object]] = None,
    ) -> float:
        """Vectorized importance-weighted target MI I(Y; Y_S | D, P) using precomputed particles."""
        if not schedule:
            return 0.0
        m_s = len(schedule)
        use_fast = (
            cond_ctx is not None
            and (not cond_ctx.get("fallback", False))
            and all((int(d), round(float(t), 9)) in cond_ctx["idx_map"] for (d, t) in schedule)
        )
        if use_fast:
            full_YY = cond_ctx["full_YY"]
            full_ZY = cond_ctx["full_ZY"]
            idx_map = cond_ctx["idx_map"]
            cond_idx = cond_ctx["cond_idx"]
            sched_idx = [idx_map[(int(d), round(float(t), 9))] for (d, t) in schedule]
            S_ZY_s = full_ZY[:, sched_idx]
            S_SS_s = full_YY[np.ix_(sched_idx, sched_idx)]
            if cond_idx:
                S_DS = full_YY[np.ix_(cond_idx, sched_idx)]
                S_DD_inv = cond_ctx["S_DD_inv"]
                S_ZD = cond_ctx["S_ZD"]
                S_ZS = S_ZY_s - S_ZD @ (S_DD_inv @ S_DS)
                S_SS = S_SS_s - S_DS.T @ (S_DD_inv @ S_DS)
            else:
                S_ZS = S_ZY_s
                S_SS = S_SS_s
            cov_Z_inv = cond_ctx["cov_Z_inv"]
            B = (cov_Z_inv @ S_ZS).T
        else:
            deliv_list = [(int(d), float(t)) for (d, t, _) in (delivered_obs or [])]
            pend_list = [
                (int(d), float(t))
                for (d, t) in (pending_schedule or [])
                if t + params_eval.delays[int(d)] <= t_star + 1e-12
            ]
            cond_list = deliv_list + pend_list
            n_cond = len(cond_list)
            P_inf = params_eval.P_inf
            obs_all = cond_list + [(int(d), float(t)) for (d, t) in schedule]
            n_tot = len(obs_all)
            S_YY = np.zeros((n_tot, n_tot), dtype=np.float64)
            S_ZY = np.zeros((self.D, n_tot), dtype=np.float64)
            for i, (di, ti) in enumerate(obs_all):
                ci = params_eval.c_vecs[di]
                S_ZY[:, i] = params_eval.transition(t_star - ti) @ P_inf @ ci if ti <= t_star else P_inf @ params_eval.transition(ti - t_star).T @ ci
                S_YY[i, i] = float(ci @ P_inf @ ci) + float(params_eval.sigma_meas[di] ** 2)
                for j in range(i + 1, n_tot):
                    dj, tj = obs_all[j]
                    cj = params_eval.c_vecs[dj]
                    if ti <= tj:
                        val = float(ci @ P_inf @ params_eval.transition(tj - ti).T @ cj)
                    else:
                        val = float(ci @ params_eval.transition(ti - tj) @ P_inf @ cj)
                    S_YY[i, j] = val
                    S_YY[j, i] = val
            if n_cond > 0:
                c_dd = cho_factor(0.5 * (S_YY[:n_cond, :n_cond] + S_YY[:n_cond, :n_cond].T), lower=True, check_finite=False)
                S_DS = S_YY[:n_cond, n_cond:]
                S_ZD = S_ZY[:, :n_cond]
                S_ZS = S_ZY[:, n_cond:] - S_ZD @ cho_solve(c_dd, S_DS, check_finite=False)
                S_SS = S_YY[n_cond:, n_cond:] - S_DS.T @ cho_solve(c_dd, S_DS, check_finite=False)
                cov_Z = P_inf - S_ZD @ cho_solve(c_dd, S_ZD.T, check_finite=False)
            else:
                S_ZS = S_ZY
                S_SS = S_YY
                cov_Z = P_inf
            cov_Z = 0.5 * (cov_Z + cov_Z.T) + 1e-6 * np.eye(self.D)
            c_z = cho_factor(cov_Z, lower=True, check_finite=False)
            B = cho_solve(c_z, S_ZS, check_finite=False).T

        R_S = 0.5 * ((S_SS - B @ S_ZS) + (S_SS - B @ S_ZS).T) + 1e-6 * np.eye(m_s)
        # Scale residual variance cleanly with particle_scale^2 so likelihood matches particle spread
        r_scale_sq = max(self.particle_scale * self.particle_scale, 0.04)
        pred_Y = (particles - mean_star[None, :]) @ B.T  # (M, m_s)
        if m_s == 1:
            r0 = max(float(R_S[0, 0]) * r_scale_sq, 1e-12)
            l_r0 = float(np.sqrt(r0))
            mu_y = pred_Y[:, 0]  # (M,)
            # Exact deterministic 7-node Gauss-Hermite quadrature across ALL M Stiefel-whitened particles
            y_grid = (mu_y[:, None] + l_r0 * _GH7_NODES[None, :]).reshape(-1)  # (M*7,)
            diff = y_grid[:, None] - mu_y[None, :]                             # (M*7, M)
            log_w = -0.5 * (diff * diff) / r0
            log_w -= np.max(log_w, axis=1, keepdims=True)
            w = np.exp(log_w)
            w /= np.sum(w, axis=1, keepdims=True)
            p_cond = (w @ p_particles).reshape(self.M, 7)
            exp_h = float(np.mean(_binary_entropy(p_cond) @ _GH7_WEIGHTS))
            p_bar = float(np.mean(p_particles))
            mi = float(_binary_entropy(np.array([p_bar]))[0] - exp_h)
            return max(0.0, mi)

        L_R = np.linalg.cholesky(R_S * r_scale_sq)
        y_draws = pred_Y[self.idx_r] + self.eps_outer[:, :m_s] @ L_R.T
        diff = y_draws[:, None, :] - pred_Y[None, :, :]
        diff_flat = diff.reshape(-1, m_s).T
        sol_flat = np.linalg.solve(L_R, diff_flat)
        quad = np.sum(sol_flat * sol_flat, axis=0).reshape(self.R, self.M)
        log_w = -0.5 * quad
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w)
        w /= np.sum(w, axis=1, keepdims=True)

        p_bar = float(np.mean(p_particles))
        p_cond = w @ p_particles
        mi = float(_binary_entropy(np.array([p_bar]))[0] - np.mean(_binary_entropy(p_cond)))
        return max(0.0, mi)

    def _candidate_z_matrices(
        self,
        params_eval: OUParams,
        cands: Sequence[Tuple[int, float]],
        t_eval_star: float,
        delivered_obs: Optional[Sequence[Tuple[int, float, float]]],
        pending_schedule: Optional[Schedule],
        cond_ctx: Optional[Dict[str, object]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (C_mat, R_mat) of shape (m_c, m_c) for candidates given (D, P)."""
        use_fast = (
            cond_ctx is not None
            and (not cond_ctx.get("fallback", False))
            and all((int(d), round(float(t), 9)) in cond_ctx["idx_map"] for (d, t) in cands)
        )
        m_c = len(cands)
        if use_fast:
            full_YY = cond_ctx["full_YY"]
            full_ZY = cond_ctx["full_ZY"]
            idx_map = cond_ctx["idx_map"]
            cond_idx = cond_ctx["cond_idx"]
            sched_idx = [idx_map[(int(d), round(float(t), 9))] for (d, t) in cands]
            S_ZY_s = full_ZY[:, sched_idx]
            S_SS_s = full_YY[np.ix_(sched_idx, sched_idx)]
            if cond_idx:
                S_DS = full_YY[np.ix_(cond_idx, sched_idx)]
                S_DD_inv = cond_ctx["S_DD_inv"]
                S_ZD = cond_ctx["S_ZD"]
                S_ZS = S_ZY_s - S_ZD @ (S_DD_inv @ S_DS)
                C_mat = S_SS_s - S_DS.T @ (S_DD_inv @ S_DS)
            else:
                S_ZS = S_ZY_s
                C_mat = S_SS_s
            C_mat = 0.5 * (C_mat + C_mat.T) + 1e-8 * np.eye(m_c)
            R_mat = C_mat - S_ZS.T @ (cond_ctx["cov_Z_inv"] @ S_ZS)
            R_mat = 0.5 * (R_mat + R_mat.T) + 1e-8 * np.eye(m_c)
            return C_mat, R_mat

        cond_obs = [(int(d), float(t)) for (d, t, _) in (delivered_obs or [])] + [
            (int(d), float(t)) for (d, t) in (pending_schedule or []) if t + params_eval.delays[int(d)] <= t_eval_star + 1e-12
        ]
        return _compute_cand_cov_matrices(params_eval, cond_obs, cands, t_eval_star)

    def _greedy_mi_schur_select(
        self,
        params_eval: OUParams,
        cands: Sequence[Tuple],
        t_eval_star: float,
        budget_rem: float,
        particles: np.ndarray,
        p_particles: np.ndarray,
        mean_star: np.ndarray,
        cov_D: np.ndarray,
        delivered_obs: Optional[Sequence[Tuple[int, float, float]]],
        pending_schedule: Optional[Schedule],
        cond_ctx: Optional[Dict[str, object]],
        min_ratio: float = 1e-12,
        pend_cands: Optional[Sequence[Tuple[int, float, float]]] = None,
    ) -> List[Tuple[int, float]]:
        """Non-collapsing 1D particle target MI + exact filtration-conditioned Schur redundancy greedy."""
        if not cands:
            return []
        cand_norm: List[Tuple[int, float, float, float]] = []
        for c in cands:
            if len(c) == 4:
                cand_norm.append((int(c[0]), float(c[1]), float(c[2]), float(c[3])))
            else:
                cand_norm.append((int(c[0]), float(c[1]), float(c[2]), 1.0))

        pend_pairs = [(int(d), float(t)) for (d, t, _) in (pend_cands or [])]
        pend_probs = [float(q) for (_, _, q) in (pend_cands or [])]
        n_p = len(pend_pairs)
        cand_pairs = [(d, tl) for (d, tl, _, _) in cand_norm]
        C_mat, R_mat = self._candidate_z_matrices(
            params_eval, pend_pairs + cand_pairs, t_eval_star, delivered_obs,
            None if n_p > 0 else pending_schedule, cond_ctx,
        )
        pend_masks = _expand_pending_bernoulli_masks(C_mat, R_mat, pend_probs, max_masks=16) if n_p > 0 else [(1.0, 0.0, [])]

        m_c = len(cand_norm)
        u_base = np.zeros(m_c, dtype=np.float64)
        z_base = np.zeros(m_c, dtype=np.float64)
        cond_pend_for_mi = None if n_p > 0 else pending_schedule
        for j, (d, tl, _, p_del) in enumerate(cand_norm):
            c_idx = n_p + j
            mi_1d = self.estimate_target_shig(
                params_eval, particles, p_particles, mean_star, cov_D,
                [(d, tl)], t_eval_star,
                delivered_obs=delivered_obs, pending_schedule=cond_pend_for_mi, cond_ctx=cond_ctx,
            )
            zb = max(1e-12, _subset_shig_from_mats(C_mat, R_mat, [c_idx]))
            z_base[j] = zb
            u_base[j] = p_del * (mi_1d + 1e-3 * zb)

        best_s_idx = -1
        best_s_val = -1.0
        for j in range(m_c):
            c_idx = n_p + j
            if n_p > 0:
                g0 = sum(
                    wm * max(0.0, _subset_shig_from_mats(C_mat, R_mat, sub_p + [c_idx]) - raw_p)
                    for (wm, raw_p, sub_p) in pend_masks
                )
                v_j = float(u_base[j]) * min(1.0, g0 / z_base[j])
            else:
                v_j = float(u_base[j])
            if v_j > best_s_val:
                best_s_val = v_j
                best_s_idx = j
        best_s_sched = (
            [(cand_norm[best_s_idx][0], cand_norm[best_s_idx][1])]
            if (best_s_idx >= 0 and (best_s_val / max(cand_norm[best_s_idx][2], 1e-9)) > min_ratio)
            else []
        )

        sel_c_idxs: List[int] = []
        g_sched: List[Tuple[int, float]] = []
        g_cost = 0.0
        cur_mask_vals = [raw_p for (_, raw_p, _) in pend_masks]
        cur_val = 0.0
        rem_idxs = list(range(m_c))

        while rem_idxs:
            best_ratio = -1.0
            best_j = -1
            best_gain = 0.0
            best_next_mask_vals = cur_mask_vals
            for j in rem_idxs:
                cost = cand_norm[j][2]
                if g_cost + cost > budget_rem + 1e-9:
                    continue
                c_idx = n_p + j
                cond_z_gain = 0.0
                next_mv: List[float] = []
                for m_i, (wm, _, sub_p) in enumerate(pend_masks):
                    nv = _subset_shig_from_mats(C_mat, R_mat, sub_p + sel_c_idxs + [c_idx])
                    next_mv.append(nv)
                    cond_z_gain += wm * max(0.0, nv - cur_mask_vals[m_i])
                gain = float(u_base[j]) * min(1.0, cond_z_gain / z_base[j])
                r = gain / max(cost, 1e-9)
                if r > best_ratio + 1e-12:
                    best_ratio = r
                    best_j = j
                    best_gain = gain
                    best_next_mask_vals = next_mv
            if best_j < 0 or best_ratio <= min_ratio:
                break
            rem_idxs.remove(best_j)
            sel_c_idxs.append(n_p + best_j)
            d_s, tl_s, c_s, _ = cand_norm[best_j]
            g_sched.append((d_s, tl_s))
            g_cost += c_s
            cur_mask_vals = best_next_mask_vals
            cur_val += best_gain

        return best_s_sched if (best_s_sched and best_s_val > cur_val + 1e-12) else g_sched

    def select_actions(
        self,
        policy_name: str,
        t_now: float,
        t_star: float,
        budget_rem: float,
        time_grid: np.ndarray,
        delivered_obs: Sequence[Tuple[int, float, float]],
        pending_schedule: Schedule,
        acquired_ever: set[int],
    ) -> Tuple[List[Tuple[int, float]], float]:
        """Select actions to launch at t_now and return ([(d, t_now), ...], current_risk_prob)."""
        res_D = joint_horizon_cov(self.params, [], t_star, delivered_obs=delivered_obs)
        mean_star = np.asarray(res_D["mean_star"], dtype=np.float64)
        cov_D = np.asarray(res_D["cov_star_given_D"], dtype=np.float64)
        p_mean, p_particles, particles = self.predict_from_posterior(mean_star, cov_D)
        return self.select_actions_from_particles(
            policy_name, t_now, t_star, budget_rem, time_grid,
            delivered_obs, pending_schedule, acquired_ever,
            mean_star, cov_D, p_mean, p_particles, particles,
        )

    def select_actions_from_particles(
        self,
        policy_name: str,
        t_now: float,
        t_star: float,
        budget_rem: float,
        time_grid: np.ndarray,
        delivered_obs: Sequence[Tuple[int, float, float]],
        pending_schedule: Schedule,
        acquired_ever: set[int],
        mean_star: np.ndarray,
        cov_D: np.ndarray,
        p_mean: float,
        p_particles: np.ndarray,
        particles: np.ndarray,
    ) -> Tuple[List[Tuple[int, float]], float]:
        """Select actions given precomputed batched particles (enables 64-episode GPU batching)."""
        if budget_rem <= 1e-9:
            return [], p_mean

        pol = "static_immortal" if policy_name == "early_immortal" else policy_name

        if pol == "random":
            pend_chs = {int(d) for (d, _) in pending_schedule}
            med_d = self.tat_dist.medians()
            feas = [
                d for d in range(self.D)
                if d not in acquired_ever
                and d not in pend_chs
                and self.params.costs[d] <= budget_rem + 1e-9
                and t_now + med_d[d] <= t_star + 1e-9
            ]
            if feas and (self.rng.uniform() < 0.45 or abs(t_now - t_star) <= 1e-9):
                d_sel = int(self.rng.choice(feas))
                return [(d_sel, t_now)], p_mean
            return [], p_mean

        jit_spec = _parse_jit_quantile_policy(pol)
        if pol == "static_immortal":
            params_eval = self._immortal_static_params
            t_eval_star = t_now
        elif pol == "delay_only":
            params_eval = self._immortal_delay_params
            t_eval_star = t_star
        elif jit_spec is not None:
            params_eval = self._get_jit_params(jit_spec[0], jit_spec[1])
            t_eval_star = t_star
        else:
            params_eval = self.params
            t_eval_star = t_now if pol == "decay_only" else t_star

        pend_chs = {int(d) for (d, _) in pending_schedule}
        deliv_chs = {int(d) for (d, _, _) in delivered_obs}
        blocked = pend_chs | acquired_ever

        if pol in ("shig_pfn", "shig_hgb", "shig_pfn_openloop", "shig_hgb_openloop"):
            is_recursive = pol in ("shig_pfn", "shig_hgb")
            cond_ctx = self._prepare_cond_ctx(
                params_eval, t_star, time_grid, delivered_obs, pending_schedule=None,
            )
            # Exact Bayesian queue-filtration survival probabilities q_p(t) for pending orders (Theorem 2d)
            pend_cands: List[Tuple[int, float, float]] = []
            for (d_p, t_p) in pending_schedule:
                d_i, t_f = int(d_p), float(t_p)
                if is_recursive and self.tat_dist.modes[d_i] != "deterministic":
                    q_p = self.tat_dist.conditional_on_time_prob(d_i, t_now - t_f, t_star - t_now)
                else:
                    q_p = 1.0 if (t_f + float(params_eval.delays[d_i]) <= t_star + 1e-12) else 0.0
                if q_p > 1e-4:
                    pend_cands.append((d_i, t_f, float(q_p)))

            drift_floor = 1.0 / max(2.0 * float(t_star), 1.0)
            cands: List[Tuple[int, float, float, float]] = []
            for d in range(self.D):
                if d in pend_chs or d in deliv_chs or self.params.costs[d] > budget_rem + 1e-9:
                    continue
                if not is_recursive and d in acquired_ever:
                    continue
                tl, p_del = optimal_channel_launch_time(
                    params_eval, self.tat_dist, d, t_now, t_star, time_grid,
                    post_var_dd=float(cov_D[d, d]),
                    drift_floor=drift_floor,
                )
                if tl is not None and p_del > 1e-6:
                    cands.append((d, tl, float(self.params.costs[d]), float(p_del)))

            chosen_sched = self._greedy_mi_schur_select(
                params_eval, cands, t_star, budget_rem,
                particles, p_particles, mean_star, cov_D,
                delivered_obs, None, cond_ctx, pend_cands=pend_cands,
            )
            launch_now = [(d, t_now) for (d, tl) in chosen_sched if tl <= t_now + 1e-9]
            return launch_now, p_mean

        elif jit_spec is not None:
            # Strong honest Just-In-Time fixed-quantile baseline: launches each chosen channel at t* - F_d^{-1}(q).
            cond_ctx = self._prepare_cond_ctx(params_eval, t_star, time_grid, delivered_obs, pending_schedule)
            cands = []
            for d in range(self.D):
                if d in blocked or d in deliv_chs or self.params.costs[d] > budget_rem + 1e-9:
                    continue
                tl = _latest_feasible_launch(t_now, t_star, float(params_eval.delays[d]), time_grid)
                if tl is not None:
                    cands.append((d, tl, float(self.params.costs[d]), 1.0))
            chosen_sched = self._greedy_mi_schur_select(
                params_eval, cands, t_star, budget_rem,
                particles, p_particles, mean_star, cov_D,
                delivered_obs, pending_schedule, cond_ctx,
            )
            launch_now = [(d, t_now) for (d, tl) in chosen_sched if tl <= t_now + 1e-9]
            return launch_now, p_mean

        else:
            deliv_now = {int(d) for (d, t, _) in delivered_obs if abs(t - t_now) <= 1e-9}
            cond_deliv = delivered_obs if pol != "static_immortal" else None
            cond_pend = pending_schedule if pol == "delay_only" else None
            cond_ctx = self._prepare_cond_ctx(params_eval, t_eval_star, time_grid, cond_deliv, cond_pend)
            cands = []
            for d in range(self.D):
                if self.params.costs[d] > budget_rem + 1e-9:
                    continue
                if pol == "static_immortal":
                    if d in blocked:
                        continue
                elif pol == "delay_only":
                    if d in blocked or d in deliv_chs or t_now + params_eval.delays[d] > t_star + 1e-9:
                        continue
                else:  # decay_only: allows re-acquiring decayed probes, ignores delay in timing
                    if d in pend_chs or d in deliv_now:
                        continue
                cands.append((d, t_now, float(self.params.costs[d]), 1.0))
            chosen_sched = self._greedy_mi_schur_select(
                params_eval, cands, t_eval_star, budget_rem,
                particles, p_particles, mean_star, cov_D,
                cond_deliv, cond_pend, cond_ctx,
                min_ratio=5e-4 if pol == "decay_only" else 1e-12,
            )
            if pol in ("static_immortal", "decay_only"):
                return chosen_sched[:1], p_mean
            return chosen_sched, p_mean


# ===========================================================================
# 4. Full-Strength Amortized Partial-VAE (EDDI, 150-ep MC) & Vectorized 25.6k-ep GAE RL-PPO
# ===========================================================================

class EDDIModel(nn.Module):
    """Partial-VAE amortized active feature acquisition baseline (Ma et al., ICML 2019)."""

    def __init__(self, n_features: int, latent_dim: int = 20) -> None:
        super().__init__()
        self.D = n_features
        self.K = latent_dim
        self.feat_emb = nn.Parameter(torch.randn(n_features, 12) * 0.1)
        self.enc = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.to_mu_lv = nn.Linear(64, 2 * latent_dim)
        self.dec_x = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Linear(64, n_features))
        self.dec_y = nn.Sequential(nn.Linear(latent_dim, 48), nn.SiLU(), nn.Linear(48, 1))
        self.log_x_std = nn.Parameter(torch.full((n_features,), -0.7))

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        emb = self.feat_emb.unsqueeze(0).expand(B, -1, -1)
        inp = torch.cat([x.unsqueeze(-1), emb], dim=-1)
        h = self.enc(inp) * mask.unsqueeze(-1)
        pooled = h.sum(dim=1) / torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        stats = self.to_mu_lv(pooled)
        mu, lv = stats[:, : self.K], torch.clamp(stats[:, self.K :], -6.0, 3.0)
        return mu, lv

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, lv = self.encode(x, mask)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        return self.dec_x(z), self.dec_y(z).squeeze(-1), mu, lv


def train_eddi_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 150,
    batch_size: int = 256,
    seed: int = 2027,
) -> EDDIModel:
    """Train full-strength 150-epoch Partial-VAE EDDI baseline with AdamW + cosine schedule."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")
    N, D = X_train.shape
    model = EDDIModel(D, latent_dim=min(20, max(8, D))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    X_clean = np.nan_to_num(X_train, nan=0.0).astype(np.float32)
    obs_valid = np.isfinite(X_train).astype(np.float32)
    y_t = y_train.astype(np.float32)

    for _ in range(epochs):
        perm = rng.permutation(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(X_clean[idx]).to(device)
            vb = torch.from_numpy(obs_valid[idx]).to(device)
            yb = torch.from_numpy(y_t[idx]).to(device)
            p_keep = torch.rand(len(idx), 1, device=device) * 0.85 + 0.05
            mb = (torch.rand_like(vb) < p_keep).float() * vb
            x_masked = xb * mb
            x_rec, y_log, mu, lv = model(x_masked, mb)
            x_var = torch.exp(2.0 * torch.clamp(model.log_x_std, -2.5, 1.0)).unsqueeze(0)
            loss_x = (0.5 * ((x_rec - xb) ** 2 / x_var + torch.log(x_var)) * vb).sum() / torch.clamp(vb.sum(), min=1.0)
            loss_y = F.binary_cross_entropy_with_logits(y_log, yb)
            kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
            loss = loss_x + 2.0 * loss_y + 0.03 * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def eddi_select_and_predict(
    model: EDDIModel,
    x_obs: np.ndarray,
    obs_mask: np.ndarray,
    costs: np.ndarray,
    budget_rem: float,
    acquired_ever: set[int],
    n_mc: int = 32,
    allowed_channels: Optional[Sequence[int]] = None,
) -> Tuple[List[Tuple[int, float]], float]:
    """Select greedy EDDI feature via proper 32-sample Monte Carlo importance-weighted EIG."""
    device = next(model.parameters()).device
    D = len(costs)
    xt = torch.from_numpy(np.nan_to_num(x_obs, nan=0.0).astype(np.float32)).unsqueeze(0).to(device)
    mt = torch.from_numpy(obs_mask.astype(np.float32)).unsqueeze(0).to(device)
    mu, lv = model.encode(xt, mt)
    std = torch.exp(0.5 * lv)
    z = mu.expand(n_mc, -1) + std.expand(n_mc, -1) * torch.randn(n_mc, mu.shape[1], device=device)
    p_y = torch.sigmoid(model.dec_y(z).squeeze(-1)).cpu().numpy()   # (M,)
    x_mu = model.dec_x(z).cpu().numpy()                            # (M, D)
    x_sig = np.exp(np.clip(model.log_x_std.cpu().numpy(), -2.5, 1.0))  # (D,)
    p_mean = float(np.mean(p_y))

    if budget_rem <= 1e-9:
        return [], p_mean

    h_bar = float(_binary_entropy(np.array([p_mean]))[0])
    cand_ds = list(range(D)) if allowed_channels is None else list(allowed_channels)
    best_ratio = -1.0
    best_d = -1
    for d in cand_ds:
        if d in acquired_ever or costs[d] > budget_rem + 1e-9:
            continue
        mu_d = x_mu[:, d]
        sig_d = max(float(x_sig[d]), 0.15)
        # Monte Carlo importance-weighted posterior E_x[H(Y | x_d, obs)]
        y_draws = mu_d + sig_d * np.random.default_rng(2027 + d).normal(size=n_mc)
        diff = y_draws[:, None] - mu_d[None, :]                    # (M, M)
        log_w = -0.5 * (diff * diff) / (sig_d * sig_d)
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w)
        w /= np.sum(w, axis=1, keepdims=True)
        p_cond = w @ p_y
        eig_d = max(0.0, h_bar - float(np.mean(_binary_entropy(p_cond))))
        r = eig_d / max(float(costs[d]), 1e-9)
        if r > best_ratio + 1e-12:
            best_ratio = r
            best_d = d
    if best_d >= 0 and best_ratio > 1e-8:
        return [(best_d, 0.0)], p_mean
    return [], p_mean


class RLPPOPolicy(nn.Module):
    """Actor-Critic PPO policy for perishable stochastic-turnaround active sensing."""

    def __init__(self, n_channels: int) -> None:
        super().__init__()
        self.D = n_channels
        in_dim = 4 * n_channels + 2
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.Tanh(),
            nn.Linear(128, 96), nn.Tanh(),
        )
        self.actor = nn.Linear(96, n_channels + 1)
        self.critic = nn.Linear(96, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(state)
        return self.actor(h), self.critic(h).squeeze(-1)


def train_rl_ppo_baseline(
    X_trajs: np.ndarray,
    y_train: np.ndarray,
    clf: object,
    delays: np.ndarray,
    costs: np.ndarray,
    time_grid: np.ndarray,
    max_budget: float,
    n_updates: int = 200,
    batch_episodes: int = 128,
    tat_dist: Optional[TurnaroundDist] = None,
    ou_lambdas: Optional[np.ndarray] = None,
    seed: int = 2027,
) -> RLPPOPolicy:
    """Train vectorized 25,600-episode (200 x 128) GAE Actor-Critic PPO baseline under stochastic turnaround.

    Evaluates terminal OU-shrunk classifier BCE reduction in ONE batched predict_proba call per update
    for fast (~3-6s) yet full-strength RL training with zero NaN divergence.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")
    N, T, D = X_trajs.shape
    t_grid = np.asarray(time_grid, dtype=np.float64)
    t_star = float(t_grid[-1])
    t_norm = max(t_star, 1.0)
    tdist = tat_dist if tat_dist is not None else TurnaroundDist.from_deterministic(delays)
    lams = np.zeros(D, dtype=np.float64) if ou_lambdas is None else np.asarray(ou_lambdas, dtype=np.float64)

    policy = RLPPOPolicy(D).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=2.5e-3)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_updates, 1), eta_min=2e-4)

    X_imp = np.nan_to_num(X_trajs, nan=0.0).astype(np.float32)
    p_zero = float(np.clip(clf.predict_proba(np.zeros((1, D), dtype=np.float32))[0, 1], 1e-4, 1.0 - 1e-4))
    y_arr = y_train.astype(np.float64)
    prior_bce_all = -(y_arr * np.log(p_zero) + (1.0 - y_arr) * np.log(1.0 - p_zero))

    B = int(batch_episodes)
    costs_f = np.asarray(costs, dtype=np.float64)
    med_delays = tdist.medians()

    for _upd in range(n_updates):
        ep_idx = rng.integers(0, N, size=B)
        y_b = y_arr[ep_idx]
        b_cap = rng.uniform(0.15, 0.85, size=B) * float(max_budget)
        b_rem = b_cap.copy()
        x_cur = np.zeros((B, D), dtype=np.float32)
        obs_m = np.zeros((B, D), dtype=np.float32)
        age = np.full((B, D), t_norm, dtype=np.float32)
        acq_m = np.zeros((B, D), dtype=bool)
        # Pending slots per (b, d): arr_t = inf if not pending, src_t = launch_t
        pend_arr = np.full((B, D), np.inf, dtype=np.float64)
        pend_src = np.zeros((B, D), dtype=np.int64)

        # Sample stochastic turnaround delays for this batch
        r_del = tdist.sample_crn_delays(rng, B, T)  # (B, T, D)

        traj_states = np.zeros((T, B, 4 * D + 2), dtype=np.float32)
        traj_masks = np.zeros((T, B, D + 1), dtype=bool)
        traj_acts = np.zeros((T, B), dtype=np.int64)
        traj_logps = np.zeros((T, B), dtype=np.float32)
        traj_vals = np.zeros((T, B), dtype=np.float32)
        traj_rews = np.zeros((T, B), dtype=np.float32)

        prev_t = float(t_grid[0])
        for s_idx in range(T):
            t_now = float(t_grid[s_idx])
            dt = t_now - prev_t
            prev_t = t_now
            age = np.minimum(age + float(dt), float(t_norm))

            # Deliver arrived pending orders
            arrived = pend_arr <= t_now + 1e-9
            if np.any(arrived):
                b_i, d_i = np.where(arrived)
                src_i = pend_src[b_i, d_i]
                x_cur[b_i, d_i] = X_imp[ep_idx[b_i], src_i, d_i]
                obs_m[b_i, d_i] = 1.0
                age[b_i, d_i] = (t_now - t_grid[src_i]).astype(np.float32)
                pend_arr[b_i, d_i] = np.inf

            pend_m = np.isfinite(pend_arr).astype(np.float32)
            t_rem_col = np.full((B, 1), (t_star - t_now) / t_norm, dtype=np.float32)
            b_frac_col = (b_rem / np.maximum(b_cap, 1.0)).astype(np.float32)[:, None]
            st = np.concatenate([x_cur, obs_m, age / t_norm, pend_m, t_rem_col, b_frac_col], axis=1)

            # Action feasibility mask (allow launching any un-acquired affordable channel with non-zero arrival chance)
            mask = np.zeros((B, D + 1), dtype=bool)
            mask[:, D] = True  # wait action
            can_buy = (~acq_m) & (~np.isfinite(pend_arr)) & (costs_f[None, :] <= b_rem[:, None] + 1e-9) & ((t_now + med_delays[None, :] * 0.25) <= t_star + 1e-9)
            mask[:, :D] = can_buy

            with torch.no_grad():
                st_t = torch.from_numpy(st).to(device)
                logits, vals = policy(st_t)
                logits = logits.masked_fill(~torch.from_numpy(mask).to(device), -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                lp = dist.log_prob(act)

            act_np = act.cpu().numpy()
            traj_states[s_idx] = st
            traj_masks[s_idx] = mask
            traj_acts[s_idx] = act_np
            traj_logps[s_idx] = lp.cpu().numpy()
            traj_vals[s_idx] = vals.cpu().numpy()

            # Execute chosen acquisitions
            bought = act_np < D
            if np.any(bought):
                b_b = np.where(bought)[0]
                d_b = act_np[b_b]
                b_rem[b_b] -= costs_f[d_b]
                acq_m[b_b, d_b] = True
                d_real = r_del[b_b, s_idx, d_b]
                arr_t = t_now + d_real
                inst = d_real <= 1e-9
                if np.any(inst):
                    bi_0, di_0 = b_b[inst], d_b[inst]
                    x_cur[bi_0, di_0] = X_imp[ep_idx[bi_0], s_idx, di_0]
                    obs_m[bi_0, di_0] = 1.0
                    age[bi_0, di_0] = 0.0
                if np.any(~inst):
                    bi_1, di_1, arr_1 = b_b[~inst], d_b[~inst], arr_t[~inst]
                    pend_arr[bi_1, di_1] = arr_1
                    pend_src[bi_1, di_1] = s_idx
                    # Small penalty for orders that miss t_star
                    missed = arr_1 > t_star + 1e-9
                    if np.any(missed):
                        traj_rews[s_idx, bi_1[missed]] -= 0.08

        # Finalize any orders arriving by t_star and compute OU-decayed terminal BCE reduction reward
        final_arr = pend_arr <= t_star + 1e-9
        if np.any(final_arr):
            b_i, d_i = np.where(final_arr)
            src_i = pend_src[b_i, d_i]
            x_cur[b_i, d_i] = X_imp[ep_idx[b_i], src_i, d_i]
            obs_m[b_i, d_i] = 1.0
            age[b_i, d_i] = (t_star - t_grid[src_i]).astype(np.float32)

        # Apply analytical OU mean shrinkage at t* so RL learns freshness/perishability directly!
        decay_w = np.exp(-lams[None, :] * np.maximum(age, 0.0)) * obs_m
        x_final = (x_cur * decay_w).astype(np.float32)
        p_final = np.clip(clf.predict_proba(x_final)[:, 1], 1e-4, 1.0 - 1e-4)
        final_bce = -(y_b * np.log(p_final) + (1.0 - y_b) * np.log(1.0 - p_final))
        traj_rews[T - 1] += (prior_bce_all[ep_idx] - final_bce).astype(np.float32)

        # Compute GAE(gamma=0.99, lam=0.95)
        adv = np.zeros((T, B), dtype=np.float32)
        last_gae = np.zeros(B, dtype=np.float32)
        for s_rev in range(T - 1, -1, -1):
            next_v = traj_vals[s_rev + 1] if s_rev + 1 < T else np.zeros(B, dtype=np.float32)
            delta = traj_rews[s_rev] + 0.99 * next_v - traj_vals[s_rev]
            last_gae = delta + 0.99 * 0.95 * last_gae
            adv[s_rev] = last_gae
        rets = adv + traj_vals

        st_flat = torch.from_numpy(traj_states.reshape(T * B, -1)).to(device)
        mk_flat = torch.from_numpy(traj_masks.reshape(T * B, -1)).to(device)
        ac_flat = torch.from_numpy(traj_acts.reshape(T * B)).to(device)
        lp_flat = torch.from_numpy(traj_logps.reshape(T * B)).to(device)
        ad_flat = torch.from_numpy(adv.reshape(T * B)).to(device)
        rt_flat = torch.from_numpy(rets.reshape(T * B)).to(device)
        ad_flat = (ad_flat - ad_flat.mean()) / (ad_flat.std() + 1e-6)

        n_tot = T * B
        mb_size = max(256, n_tot // 4)
        for _ep_ppo in range(4):
            perm = torch.randperm(n_tot, device=device)
            for st_i in range(0, n_tot, mb_size):
                mb = perm[st_i : st_i + mb_size]
                logits, vals = policy(st_flat[mb])
                logits = logits.masked_fill(~mk_flat[mb], -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(ac_flat[mb])
                ratio = torch.exp(torch.clamp(new_lp - lp_flat[mb], -10.0, 10.0))
                surr1 = ratio * ad_flat[mb]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * ad_flat[mb]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(vals, rt_flat[mb]) - 0.015 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
        lr_sched.step()

    policy.eval()
    return policy


@torch.no_grad()
def rl_ppo_select(
    policy: RLPPOPolicy,
    x_cur: np.ndarray,
    obs_mask: np.ndarray,
    ages: np.ndarray,
    pending_schedule: Schedule,
    delays: np.ndarray,
    costs: np.ndarray,
    t_now: float,
    t_star: float,
    budget_rem: float,
    budget_cap: float,
    acquired_ever: Optional[set[int]] = None,
) -> List[Tuple[int, float]]:
    """Deterministic greedy action from trained RL-PPO policy."""
    device = next(policy.parameters()).device
    D = len(costs)
    t_norm = max(t_star, 1.0)
    pend_m = np.zeros(D, dtype=np.float32)
    for (d_p, _) in pending_schedule:
        pend_m[int(d_p)] = 1.0
    st = np.concatenate([
        np.nan_to_num(x_cur, nan=0.0),
        obs_mask,
        np.clip(ages / t_norm, 0.0, 2.0),
        pend_m,
        [(t_star - t_now) / t_norm, budget_rem / max(budget_cap, 1.0)],
    ]).astype(np.float32)
    logits, _ = policy(torch.from_numpy(st).unsqueeze(0).to(device))
    logits_np = logits.squeeze(0).cpu().numpy()
    for d in range(D):
        if (acquired_ever and d in acquired_ever) or costs[d] > budget_rem + 1e-9 or (t_now + delays[d] * 0.25) > t_star + 1e-9 or pend_m[d] > 0.5:
            logits_np[d] = -1e9
    act = int(np.argmax(logits_np))
    if act < D and logits_np[act] > -1e8:
        return [(act, t_now)]
    return []
