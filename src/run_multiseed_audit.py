"""5-Seed Multi-Seed OOD & Pure-Schedule (Full-OU JIT-Median) Audit (ICML 2027).

Evaluates 5 independent stochastic turnaround & particle seeds (2027..2031) across all 3
real-turnaround clinical OOD cohorts (eICU South Hospitals OOD, Challenge 2012 Surg. OOD 1h,
Sepsis 2019 Unit 2 OOD 1h) at the 35% mid-budget tier, comparing:
- JIT-Median (Imm+OU, PFN): immortal selection + analytical OU terminal inference
- JIT-Median (Full-OU, PFN): exact OU posterior during BOTH selection and terminal inference,
  differing from SHIG-PFN solely in deterministic median deadlines (p_del=1) vs Hazard-Decay
- SHIG-PFN (Ours): stochastic Hazard-Decay timing + pending survival + OU tempering
- JIT-Median (Full-OU, HGB) vs SHIG-HGB (Ours)
- Full-panel (100% all-channel at t*) unconstrained oracle AUROC ceilings for HGB and TabPFN-v2.

Saves results/multiseed_ood_audit.json.
"""

from __future__ import annotations

import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore", message=".*iprint.*")

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier

from src.real_data import (
    load_challenge2012_active,
    load_eicu_multihospital,
    load_sepsis2019_active,
)
from src.run_experiments import (
    PlattCalibratedClf,
    _build_causal_episode_views,
    _ou_impute_horizon_matrix,
    _stratified_subsample_indices,
    _tune_particle_scale,
    evaluate_policy_on_cohort,
)
from src.shig import SHIGTabularEngine, fit_empirical_ou_params


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
SEEDS = (2027, 2028, 2029, 2030, 2031)


def run_cohort_multiseed(loader_fn, base_seed: int = 2027, max_test_eval: int = 450) -> Dict[str, object]:
    t0 = time.time()
    splits, meta, _ = loader_fn(seed=base_seed)
    name = meta["name"]
    time_grid = meta["time_grid"]
    t_star = float(meta["t_star"])
    tat_train = meta["tat_dist"]
    tat_ood = meta.get("tat_dist_ood", tat_train)

    X_mle = meta.get("X_mle_train", splits["train"]["X_traj"])
    t_mle = meta.get("time_grid_mle", time_grid)
    ou_model = fit_empirical_ou_params(
        X_mle, t_mle, meta["channel_names"],
        delays=meta["delays"], costs=meta["costs"],
        sigma_assay_sq=meta["sigma_assay_sq"], log_mask=meta["log_mask"],
        max_pair_lag=float(meta["max_pair_lag"]), min_pair_lag=float(meta["min_pair_lag"]),
        n_boot=0, seed=base_seed,
    )

    Z_raw_tr, _ = _build_causal_episode_views(splits["train"]["X_traj"], ou_model, time_grid, is_dense=False)
    Z_raw_cal, Z_query_cal = _build_causal_episode_views(splits["cal"]["X_traj"], ou_model, time_grid, is_dense=False)
    y_tr = splits["train"]["y"]
    y_cal = splits["cal"]["y"]
    X_tr_imp = _ou_impute_horizon_matrix(Z_raw_tr, ou_model, time_grid, t_star)
    X_cal_imp = _ou_impute_horizon_matrix(Z_raw_cal, ou_model, time_grid, t_star)

    full_cost = float(np.sum(meta["costs"]))
    b_mid = round(0.35 * full_cost, 2)
    crn_cal = tat_train.sample_crn_delays(np.random.default_rng(base_seed + 99), len(y_cal), len(time_grid))

    hgb_base = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=25, l2_regularization=1.0, random_state=base_seed
    ).fit(X_tr_imp, y_tr)
    hgb_clf = PlattCalibratedClf(hgb_base).fit_cal(X_cal_imp, y_cal)
    eng_hgb_cal = SHIGTabularEngine(ou_model, hgb_clf, n_particles=48, n_outer_mc=16, particle_scale=0.45, tat_dist=tat_train, seed=base_seed)
    sc_hgb = _tune_particle_scale("shig_hgb", eng_hgb_cal, Z_query_cal, y_cal, time_grid, t_star, b_mid, crn_cal, chunk_size=128, seed=base_seed)

    torch.cuda.empty_cache()
    pfn_idx = _stratified_subsample_indices(y_tr, max_n=1024, seed=base_seed)
    pfn_base = TabPFNClassifier(device="cuda", n_estimators=1, fit_mode="fit_with_cache", inference_precision=torch.float32)
    pfn_base.fit(X_tr_imp[pfn_idx], y_tr[pfn_idx])
    pfn_cal_idx = _stratified_subsample_indices(y_cal, max_n=350, seed=base_seed)
    pfn_clf = PlattCalibratedClf(pfn_base).fit_cal(X_cal_imp[pfn_cal_idx], y_cal[pfn_cal_idx])
    eng_pfn_cal = SHIGTabularEngine(ou_model, pfn_clf, n_particles=48, n_outer_mc=16, particle_scale=0.45, tat_dist=tat_train, seed=base_seed)
    sc_pfn = _tune_particle_scale("shig_pfn", eng_pfn_cal, Z_query_cal, y_cal, time_grid, t_star, b_mid, crn_cal, chunk_size=24, seed=base_seed)

    y_ood_full = splits["test_ood"]["y"]
    sub_idx = _stratified_subsample_indices(y_ood_full, max_n=max_test_eval, seed=base_seed)
    _, Z_query_ood = _build_causal_episode_views(splits["test_ood"]["X_traj"][sub_idx], ou_model, time_grid, is_dense=False)
    y_ood = y_ood_full[sub_idx]

    # Full-panel (100% all-channel at t*) unconstrained oracle AUROC ceilings
    X_ood_full = Z_query_ood[:, -1, :].astype(np.float32)
    full_hgb_auroc = float(roc_auc_score(y_ood, hgb_clf.predict_proba(X_ood_full)[:, 1]))
    full_pfn_auroc = float(roc_auc_score(y_ood, pfn_clf.predict_proba(X_ood_full)[:, 1]))

    pol_keys = ("jit_med_imm_pfn", "jit_med_fullou_pfn", "shig_pfn", "jit_med_fullou_hgb", "shig_hgb")
    rec: Dict[str, Dict[str, List[float]]] = {k: {"auroc": [], "brier": [], "late_pct": []} for k in pol_keys}

    for s_k in SEEDS:
        crn = tat_ood.sample_crn_delays(np.random.default_rng(s_k + 1000), len(y_ood), len(time_grid))
        eng_pfn = SHIGTabularEngine(ou_model, pfn_clf, n_particles=48, n_outer_mc=16, particle_scale=sc_pfn, tat_dist=tat_train, seed=s_k)
        eng_hgb = SHIGTabularEngine(ou_model, hgb_clf, n_particles=48, n_outer_mc=16, particle_scale=sc_hgb, tat_dist=tat_train, seed=s_k)

        for key, pol_nm, eng, csz in (
            ("jit_med_imm_pfn", "jit_median", eng_pfn, 24),
            ("jit_med_fullou_pfn", "jit_median_ou", eng_pfn, 24),
            ("shig_pfn", "shig_pfn", eng_pfn, 24),
            ("jit_med_fullou_hgb", "jit_median_ou", eng_hgb, 128),
            ("shig_hgb", "shig_hgb", eng_hgb, 128),
        ):
            ev = evaluate_policy_on_cohort(
                pol_nm, eng, Z_query_ood, y_ood, time_grid, t_star, budget=b_mid,
                realized_delays=crn, chunk_size=csz, seed=s_k,
            )
            rec[key]["auroc"].append(float(ev["auroc"]))
            rec[key]["brier"].append(float(ev["brier"]))
            rec[key]["late_pct"].append(100.0 * float(ev["late_rate_mean"]))

    # Real-Hospital OOD Full-OU JIT(q) Quantile Envelope (seed 2027, q in {0.25, 0.50, 0.75, 0.90, 0.95})
    crn_q = tat_ood.sample_crn_delays(np.random.default_rng(base_seed + 1000), len(y_ood), len(time_grid))
    eng_pfn_q = SHIGTabularEngine(ou_model, pfn_clf, n_particles=48, n_outer_mc=16, particle_scale=sc_pfn, tat_dist=tat_train, seed=base_seed)
    eng_hgb_q = SHIGTabularEngine(ou_model, hgb_clf, n_particles=48, n_outer_mc=16, particle_scale=sc_hgb, tat_dist=tat_train, seed=base_seed)
    q_envelope: Dict[str, Dict[str, Dict[str, float]]] = {"pfn": {}, "hgb": {}}
    for q_v in (0.25, 0.50, 0.75, 0.90, 0.95):
        q_pol = f"jit_q{int(round(100 * q_v)):02d}_ou"
        q_key = f"{q_v:.2f}"
        for bk, eng_b, csz_b in (("pfn", eng_pfn_q, 24), ("hgb", eng_hgb_q, 128)):
            ev_q = evaluate_policy_on_cohort(
                q_pol, eng_b, Z_query_ood, y_ood, time_grid, t_star, budget=b_mid,
                realized_delays=crn_q, chunk_size=csz_b, seed=base_seed,
            )
            q_envelope[bk][q_key] = {
                "auroc": float(ev_q["auroc"]),
                "brier": float(ev_q["brier"]),
                "late_pct": 100.0 * float(ev_q["late_rate_mean"]),
            }

    summary = {
        "cohort": name,
        "n_train": int(len(y_tr)),
        "n_pfn_train": int(len(pfn_idx)),
        "n_eval_ood": int(len(y_ood)),
        "mid_budget": b_mid,
        "seeds": list(SEEDS),
        "full_panel_hgb_auroc": full_hgb_auroc,
        "full_panel_pfn_auroc": full_pfn_auroc,
        "policies": {},
        "quantile_envelope_seed2027": q_envelope,
    }
    for k in pol_keys:
        a = np.asarray(rec[k]["auroc"], dtype=np.float64)
        b = np.asarray(rec[k]["brier"], dtype=np.float64)
        l = np.asarray(rec[k]["late_pct"], dtype=np.float64)
        summary["policies"][k] = {
            "auroc_mean": float(np.mean(a)),
            "auroc_std": float(np.std(a)),
            "brier_mean": float(np.mean(b)),
            "brier_std": float(np.std(b)),
            "late_pct_mean": float(np.mean(l)),
            "auroc_per_seed": [round(float(x), 4) for x in a],
        }
    print(
        f"[5-SEED OOD {name}] ({time.time() - t0:.1f}s) | FullPanel HGB={full_hgb_auroc:.3f} PFN={full_pfn_auroc:.3f} | "
        f"JIT-Imm(PFN)={summary['policies']['jit_med_imm_pfn']['auroc_mean']:.3f}+-{summary['policies']['jit_med_imm_pfn']['auroc_std']:.3f} | "
        f"JIT-FullOU(PFN)={summary['policies']['jit_med_fullou_pfn']['auroc_mean']:.3f}+-{summary['policies']['jit_med_fullou_pfn']['auroc_std']:.3f} (L={summary['policies']['jit_med_fullou_pfn']['late_pct_mean']:.1f}%) | "
        f"SHIG-PFN={summary['policies']['shig_pfn']['auroc_mean']:.3f}+-{summary['policies']['shig_pfn']['auroc_std']:.3f} (L={summary['policies']['shig_pfn']['late_pct_mean']:.1f}%) | "
        f"SHIG-HGB={summary['policies']['shig_hgb']['auroc_mean']:.3f}+-{summary['policies']['shig_hgb']['auroc_std']:.3f}",
        flush=True,
    )
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for loader in (load_eicu_multihospital, load_challenge2012_active, load_sepsis2019_active):
        res = run_cohort_multiseed(loader)
        out[res["cohort"]] = res
    (RESULTS_DIR / "multiseed_ood_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved results/multiseed_ood_audit.json cleanly.", flush=True)


if __name__ == "__main__":
    main()
