"""Zero-leakage, zero-fake-delay data loaders for Suites 2 and 3.

Benchmarks:
- Suite 2 (Physical Sensor Network): UCI Air Quality (#360, 1h grid, 0..6h) - instant ambient sensors,
  on-site MOX chemoresistive microsensors (PT08), and delayed reference chemiluminescence analyzers.
- Suite 3A (Real Multi-Hospital ICU): PhysioNet eICU Demo v2.0.1 (185 US hospitals, 30-min grid 0.5..12h,
  Non-South hospitals ID -> 54 South hospitals OOD) with 100% REAL empirical lab turnaround times
  (labresultrevisedoffset - labresultoffset) measured directly from hospital EHR timestamps.
- Suite 3B (High-Res ICU): PhysioNet Challenge 2012 (12,000 stays, native 1h grid 1..48h from HH:MM
  timestamps, Medical ICU ID -> Surgical ICU OOD) using eICU-measured clinical turnaround distributions.
- Suite 3C (High-Res ICU): PhysioNet Sepsis 2019 (19,365 multi-day pre-onset stays, native 1h grid 1..36h,
  Unit 1 ID -> Unit 2 OOD) using eICU-measured clinical turnaround distributions.

All PhysioNet files are read strictly read-only from ../paper3_joao_lead_clinical_frontier/data/raw_cache/.
"""

from __future__ import annotations

import os
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import collections
import csv
import gzip
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.shig import TurnaroundDist


PAPER1_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE = PAPER1_ROOT / "data" / "raw_cache"
PAPER3_RAW_CACHE = PAPER1_ROOT.parent / "paper3_joao_lead_clinical_frontier" / "data" / "raw_cache"


def _verify_disjoint_ids(splits: Dict[str, np.ndarray], label: str) -> int:
    keys = list(splits.keys())
    overlap = 0
    for i in range(len(keys)):
        si = set(np.asarray(splits[keys[i]]).tolist())
        for j in range(i + 1, len(keys)):
            sj = set(np.asarray(splits[keys[j]]).tolist())
            overlap += len(si & sj)
    if overlap != 0:
        raise AssertionError(f"Data leakage detected in {label}: {overlap} overlapping IDs")
    return overlap


def _stratified_split_indices(y: np.ndarray, fracs: Sequence[float], seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: List[List[int]] = [[] for _ in fracs]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        perm = rng.permutation(idx)
        n = len(perm)
        start = 0
        for b_i, f in enumerate(fracs):
            if b_i == len(fracs) - 1:
                take = perm[start:]
            else:
                end = start + int(round(f * n))
                take = perm[start:end]
                start = end
            buckets[b_i].extend(take.tolist())
    return [np.array(sorted(b), dtype=np.int64) for b in buckets]


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    return dest


# ===========================================================================
# Shared Empirical Hospital Turnaround Extractor (eICU labresultrevisedoffset - labresultoffset)
# ===========================================================================

_EICU_TAT_CACHE: Dict[Tuple[str, ...], Dict[str, np.ndarray]] = {}


def extract_eicu_empirical_tats(
    allowed_stay_ids: Optional[Set[int]] = None,
    min_minutes: float = 0.0,
    max_minutes: float = 480.0,
) -> Dict[str, np.ndarray]:
    """Extract empirical lab turnaround times (in HOURS) from eICU Demo lab.csv.gz.

    Strictly filters to allowed_stay_ids when provided so test hospitals never leak into training TATs.
    """
    cache_key = ("ALL",) if allowed_stay_ids is None else (str(len(allowed_stay_ids)), str(min(allowed_stay_ids)), str(max(allowed_stay_ids)))
    if cache_key in _EICU_TAT_CACHE:
        return _EICU_TAT_CACHE[cache_key]

    lab_path = PAPER3_RAW_CACHE / "eicu_demo" / "lab.csv.gz"
    raw_tats: Dict[str, List[float]] = collections.defaultdict(list)
    with gzip.open(lab_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if allowed_stay_ids is not None:
                try:
                    sid = int(row["patientunitstayid"])
                except ValueError:
                    continue
                if sid not in allowed_stay_ids:
                    continue
            try:
                t_draw = float(row["labresultoffset"])
                t_rev = float(row["labresultrevisedoffset"])
            except (ValueError, KeyError):
                continue
            dt_min = t_rev - t_draw
            if min_minutes <= dt_min <= max_minutes:
                raw_tats[row["labname"]].append(dt_min / 60.0)

    out = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in raw_tats.items() if len(v) >= 10}
    _EICU_TAT_CACHE[cache_key] = out
    return out


def _build_clinical_tat_dist(
    channel_names: Sequence[str],
    eicu_name_map: Dict[str, Optional[str]],
    eicu_tats: Dict[str, np.ndarray],
) -> TurnaroundDist:
    """Construct TurnaroundDist from real empirical eICU turnaround arrays (in hours)."""
    samples_list: List[Optional[np.ndarray]] = []
    fallbacks: List[float] = []
    for ch in channel_names:
        ename = eicu_name_map.get(ch)
        if ename is None:
            samples_list.append(None)
            fallbacks.append(0.0)
        else:
            arr = eicu_tats.get(ename)
            samples_list.append(arr)
            fallbacks.append(float(np.median(arr)) if arr is not None and len(arr) > 0 else 0.5)
    return TurnaroundDist.from_empirical(samples_list, fallback_delays=fallbacks)


# ===========================================================================
# Suite 2: UCI Air Quality (#360, 1h Grid, MOX Microsensors vs. Reference Analyzers)
# ===========================================================================

def load_uci_air_quality(seed: int = 2027) -> Tuple[Dict[str, dict], dict, dict]:
    """Load UCI Air Quality (#360) with held-out C6H6(GT) hazard target and 10 active physical sensors."""
    zip_path = _download_if_missing(
        "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
        RAW_CACHE / "air_quality.zip",
    )
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("AirQualityUCI.csv") as f:
            df = pd.read_csv(f, sep=";", decimal=",", na_values=["-200", "-200,0", -200, -200.0])

    df = df.dropna(how="all", axis=1).dropna(how="all", axis=0).reset_index(drop=True)
    channels = [
        "T", "RH", "AH",
        "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)",
        "NOx(GT)", "NO2(GT)",
    ]
    # Instant ambient thermohygrometers (0h), on-site MOX integration (~0.8h), reference analyzer validation (~2.2h)
    med_delays = np.array([0.0, 0.0, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 2.2, 2.2], dtype=np.float64)
    sig_logs = np.array([0.0, 0.0, 0.0, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35], dtype=np.float64)
    tat_dist = TurnaroundDist.from_lognormal(med_delays, sig_logs)
    costs = np.array([0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 3.5, 3.5], dtype=np.float64)
    log_mask = np.array([False, False, False, False, False, False, False, False, True, True], dtype=bool)
    sigma_assay_sq = np.array([0.04, 0.04, 0.04, 0.06, 0.06, 0.06, 0.06, 0.06, 0.08, 0.08], dtype=np.float64)

    for col in channels + ["C6H6(GT)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= -199.0, col] = np.nan

    n_rows = len(df)
    i_tr_end = int(0.60 * n_rows)
    i_cal_start = i_tr_end + 24
    i_cal_end = int(0.80 * n_rows)
    i_te_start = i_cal_end + 24

    c6_train = df["C6H6(GT)"].iloc[:i_tr_end].dropna().to_numpy(dtype=np.float64)
    thresh = float(np.percentile(c6_train, 75.0))

    raw_vals = df[channels].to_numpy(dtype=np.float32)
    target_series = df["C6H6(GT)"].to_numpy(dtype=np.float64)
    time_grid = np.arange(0, 7, 1, dtype=np.float64)  # 0..6h, t* = 6.0h

    def extract_windows(lo: int, hi: int, stride: int) -> dict:
        trajs, ys, w_ids = [], [], []
        for s in range(lo, hi - 6, stride):
            t_val = target_series[s + 6]
            if not np.isfinite(t_val):
                continue
            win = raw_vals[s : s + 7]
            if np.sum(np.isfinite(win[-1])) < 4 and np.sum(np.isfinite(win)) < 20:
                continue
            trajs.append(win)
            ys.append(1 if t_val > thresh else 0)
            w_ids.append(s)
        return {
            "X_traj": np.stack(trajs, axis=0).astype(np.float32),
            "y": np.array(ys, dtype=np.int64),
            "episode_ids": np.array(w_ids, dtype=np.int64),
        }

    splits = {
        "train": extract_windows(0, i_tr_end, stride=3),
        "cal": extract_windows(i_cal_start, i_cal_end, stride=3),
        "test_id": extract_windows(i_te_start, n_rows, stride=3),
    }
    _verify_disjoint_ids({k: v["episode_ids"] for k, v in splits.items()}, "uci_air_quality")
    assert int(np.max(splits["train"]["episode_ids"])) + 6 < int(np.min(splits["cal"]["episode_ids"]))
    assert int(np.max(splits["cal"]["episode_ids"])) + 6 < int(np.min(splits["test_id"]["episode_ids"]))

    meta = {
        "name": "uci_air_quality",
        "time_unit": "h",
        "time_grid": time_grid,
        "t_star": 6.0,
        "channel_names": channels,
        "delays": tat_dist.medians(),
        "tat_dist": tat_dist,
        "tat_dist_ood": tat_dist,
        "costs": costs,
        "log_mask": log_mask,
        "sigma_assay_sq": sigma_assay_sq,
        "max_pair_lag": 24.0,
        "min_pair_lag": 0.5,
        "is_dense": True,
        "X_mle_train": raw_vals[:i_tr_end][None, :, :],
        "time_grid_mle": np.arange(i_tr_end, dtype=np.float64),
    }
    audit = {
        "source": "UCI ML Repository #360 (Air Quality, De Vito et al. 2008)",
        "split_type": "Chronological 60/20/20 with 24h buffer gaps",
        "leakage_overlap": 0,
        "target_definition": f"Held-out C6H6(GT) at t*=6h > train p75 ({thresh:.2f} ug/m3)",
        "split_sizes": {k: int(len(v["y"])) for k, v in splits.items()},
        "positive_rate": {k: float(np.mean(v["y"])) for k, v in splits.items()},
        "missing_fraction_raw": {k: float(np.mean(~np.isfinite(v["X_traj"]))) for k, v in splits.items()},
    }
    return splits, meta, audit


# ===========================================================================
# Suite 3A: PhysioNet eICU Multi-Hospital Real-Turnaround Cohort (185 Hospitals, 30-min Grid)
# ===========================================================================

EICU_CHANNELS = [
    "HR", "SaO2", "Resp", "Temp", "MAP", "SysBP",
    "BedsideGlucose", "PaO2", "PaCO2", "pH", "HCO3",
    "Lactate", "Platelets", "WBC", "Creatinine", "Bilirubin",
]

EICU_LAB_MAP: Dict[str, Optional[str]] = {
    "HR": None, "SaO2": None, "Resp": None, "Temp": None, "MAP": None, "SysBP": None,
    "BedsideGlucose": "bedside glucose",
    "PaO2": "paO2", "PaCO2": "paCO2", "pH": "pH", "HCO3": "HCO3",
    "Lactate": "lactate", "Platelets": "platelets x 1000", "WBC": "WBC x 1000",
    "Creatinine": "creatinine", "Bilirubin": "total bilirubin",
}


def load_eicu_multihospital(seed: int = 2027) -> Tuple[Dict[str, dict], dict, dict]:
    """Load eICU Demo v2.0.1 (185 US hospitals, 30-min grid 0.5..12h, Non-South ID -> South OOD).

    Uses 100% REAL empirical hospital lab turnaround distributions (labresultrevisedoffset - labresultoffset)
    fit strictly on training hospitals, with held-out South OOD test realizations drawn from South hospitals.
    """
    edir = PAPER3_RAW_CACHE / "eicu_demo"
    with gzip.open(edir / "hospital.csv.gz", "rt", encoding="utf-8") as f:
        hosp_region = {r["hospitalid"]: r.get("region", "") for r in csv.DictReader(f)}
    with gzip.open(edir / "patient.csv.gz", "rt", encoding="utf-8") as f:
        pts_all = {}
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            pts_all[sid] = r

    # Pass 1: count periodic vitals & labs in [0, 720] min and detect strictly post-12h decompensation
    vp_cnt: Dict[int, int] = collections.Counter()
    lab_cnt: Dict[int, int] = collections.Counter()
    post12_decomp: Set[int] = set()

    with gzip.open(edir / "vitalPeriodic.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            off = float(r["observationoffset"])
            if 0.0 <= off <= 720.0:
                vp_cnt[sid] += 1
            elif 720.0 < off <= 1440.0:
                ms = r.get("systemicmean", "")
                if ms:
                    try:
                        mv = float(ms)
                        if 20.0 < mv < 62.0:
                            post12_decomp.add(sid)
                    except ValueError:
                        pass

    with gzip.open(edir / "lab.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            off = float(r["labresultoffset"])
            if -60.0 <= off <= 720.0:
                lab_cnt[sid] += 1
            elif 720.0 < off <= 1440.0 and r.get("labname") == "lactate":
                try:
                    lv = float(r["labresult"])
                    if lv >= 2.2:
                        post12_decomp.add(sid)
                except ValueError:
                    pass

    elig_sids: List[int] = []
    for sid, r in pts_all.items():
        try:
            los_min = float(r["unitdischargeoffset"])
        except ValueError:
            continue
        if los_min > 720.0 and vp_cnt[sid] >= 15 and lab_cnt[sid] >= 4:
            elig_sids.append(sid)
    elig_sids.sort()
    elig_set = set(elig_sids)
    sid_to_idx = {sid: i for i, sid in enumerate(elig_sids)}

    # Strictly post-12h outcome: ICU/hospital death OR post-12h hypotension/hyperlactatemia OR LOS >= 72h
    y_all = np.zeros(len(elig_sids), dtype=np.int64)
    hosp_all = np.array([int(pts_all[s]["hospitalid"]) for s in elig_sids], dtype=np.int64)
    upid_all = np.array([pts_all[s]["uniquepid"] for s in elig_sids])
    reg_all = np.array([hosp_region.get(pts_all[s]["hospitalid"], "") for s in elig_sids])
    for i, sid in enumerate(elig_sids):
        r = pts_all[sid]
        exp = (r.get("hospitaldischargestatus") == "Expired") or (r.get("unitdischargestatus") == "Expired")
        los_long = float(r["unitdischargeoffset"]) >= 4320.0
        y_all[i] = 1 if (exp or los_long or sid in post12_decomp) else 0

    # Hospital-disjoint AND patient-disjoint (uniquepid) geographic OOD split: Non-South -> South
    south_mask = reg_all == "South"
    south_upids = set(upid_all[south_mask].tolist())
    nonsouth_mask = (~south_mask) & (~np.isin(upid_all, list(south_upids)))

    ns_hosps = sorted(set(hosp_all[nonsouth_mask].tolist()))
    rng = np.random.default_rng(seed)
    perm_h = rng.permutation(ns_hosps)
    n_h = len(perm_h)
    n_tr_h = int(round(0.60 * n_h))
    n_cal_h = int(round(0.20 * n_h))
    tr_hosps = set(perm_h[:n_tr_h].tolist())
    cal_hosps = set(perm_h[n_tr_h : n_tr_h + n_cal_h].tolist())
    id_hosps = set(perm_h[n_tr_h + n_cal_h :].tolist())

    tr_idx = np.where(nonsouth_mask & np.isin(hosp_all, list(tr_hosps)))[0]
    cal_idx = np.where(nonsouth_mask & np.isin(hosp_all, list(cal_hosps)))[0]
    id_idx = np.where(nonsouth_mask & np.isin(hosp_all, list(id_hosps)))[0]
    ood_idx = np.where(south_mask)[0]

    # Enforce strict uniquepid disjointness across Non-South splits as well
    tr_up = set(upid_all[tr_idx].tolist())
    cal_idx = np.array([i for i in cal_idx if upid_all[i] not in tr_up], dtype=np.int64)
    cal_up = tr_up | set(upid_all[cal_idx].tolist())
    id_idx = np.array([i for i in id_idx if upid_all[i] not in cal_up], dtype=np.int64)

    idx_map = {"train": tr_idx, "cal": cal_idx, "test_id": id_idx, "test_ood": ood_idx}
    _verify_disjoint_ids({k: hosp_all[v] for k, v in idx_map.items()}, "eicu_hospitalid")
    _verify_disjoint_ids({k: upid_all[v] for k, v in idx_map.items()}, "eicu_uniquepid")
    _verify_disjoint_ids({k: np.array([elig_sids[i] for i in v]) for k, v in idx_map.items()}, "eicu_stayid")

    # Pass 2: build 30-min (0.5h) trajectory tensor (N, 24, 16) + exact physical draw timestamps T_obs (in hours)
    # Also build 48h (96-step) training-hospital-ONLY tensor X_mle_train strictly for non-circular multi-day OU MLE
    time_grid = np.arange(0.5, 12.5, 0.5, dtype=np.float64)       # 24 steps: 0.5..12.0h, t* = 12.0h
    time_grid_mle = np.arange(0.5, 48.5, 0.5, dtype=np.float64)   # 96 steps: 0.5..48.0h (train hospitals only)
    N_e = len(elig_sids)
    T_e = len(time_grid)
    T_mle = len(time_grid_mle)
    D_e = len(EICU_CHANNELS)
    X_arr = np.full((N_e, T_e, D_e), np.nan, dtype=np.float32)
    T_obs = np.full((N_e, T_e, D_e), np.nan, dtype=np.float32)  # exact physical measurement timestamp (hours)
    train_sids_list = sorted({elig_sids[i] for i in tr_idx})
    tr_sid_to_mle = {sid: k for k, sid in enumerate(train_sids_list)}
    X_mle_train = np.full((len(train_sids_list), T_mle, D_e), np.nan, dtype=np.float32)
    T_mle_obs = np.full((len(train_sids_list), T_mle, D_e), np.nan, dtype=np.float32)

    # Periodic vitals (0..5): keep latest valid value in each 30-min bin
    vp_cols = [("heartrate", 0), ("sao2", 1), ("respiration", 2), ("temperature", 3), ("systemicmean", 4), ("systemicsystolic", 5)]
    with gzip.open(edir / "vitalPeriodic.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            if sid not in elig_set:
                continue
            off = float(r["observationoffset"])
            in_12 = 0.0 <= off <= 720.0
            in_mle = (sid in tr_sid_to_mle) and (0.0 <= off <= 2880.0)
            if not (in_12 or in_mle):
                continue
            hr = off / 60.0
            i_e = sid_to_idx[sid]
            b_idx = int(np.clip(np.searchsorted(time_grid, hr, side="left"), 0, T_e - 1)) if in_12 else -1
            b_mle = int(np.clip(np.searchsorted(time_grid_mle, hr, side="left"), 0, T_mle - 1)) if in_mle else -1
            m_i = tr_sid_to_mle.get(sid, -1)
            for col_name, c_i in vp_cols:
                vs = r.get(col_name, "")
                if not vs:
                    continue
                try:
                    val = float(vs)
                except ValueError:
                    continue
                if c_i == 3:  # Temperature F -> C cleanup
                    if val > 45.0:
                        val = (val - 32.0) * 5.0 / 9.0
                    if val < 25.0 or val > 43.0:
                        continue
                elif val <= 0.0:
                    continue
                if in_12:
                    prev_t = T_obs[i_e, b_idx, c_i]
                    if not np.isfinite(prev_t) or hr >= prev_t:
                        X_arr[i_e, b_idx, c_i] = val
                        T_obs[i_e, b_idx, c_i] = hr
                if in_mle:
                    prev_tm = T_mle_obs[m_i, b_mle, c_i]
                    if not np.isfinite(prev_tm) or hr >= prev_tm:
                        X_mle_train[m_i, b_mle, c_i] = val
                        T_mle_obs[m_i, b_mle, c_i] = hr

    # Merge non-invasive cuff BP from vitalAperiodic where arterial line is absent
    with gzip.open(edir / "vitalAperiodic.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            if sid not in elig_set:
                continue
            off = float(r["observationoffset"])
            in_12 = 0.0 <= off <= 720.0
            in_mle = (sid in tr_sid_to_mle) and (0.0 <= off <= 2880.0)
            if not (in_12 or in_mle):
                continue
            hr = off / 60.0
            i_e = sid_to_idx[sid]
            b_idx = int(np.clip(np.searchsorted(time_grid, hr, side="left"), 0, T_e - 1)) if in_12 else -1
            b_mle = int(np.clip(np.searchsorted(time_grid_mle, hr, side="left"), 0, T_mle - 1)) if in_mle else -1
            m_i = tr_sid_to_mle.get(sid, -1)
            for col_name, c_i in (("noninvasivemean", 4), ("noninvasivesystolic", 5)):
                vs = r.get(col_name, "")
                if not vs:
                    continue
                try:
                    val = float(vs)
                except ValueError:
                    continue
                if val > 10.0:
                    if in_12 and not np.isfinite(X_arr[i_e, b_idx, c_i]):
                        X_arr[i_e, b_idx, c_i] = val
                        T_obs[i_e, b_idx, c_i] = hr
                    if in_mle and not np.isfinite(X_mle_train[m_i, b_mle, c_i]):
                        X_mle_train[m_i, b_mle, c_i] = val
                        T_mle_obs[m_i, b_mle, c_i] = hr

    # Real timestamped lab draws (channels 6..15)
    lab_to_ci = {ename: idx for idx, ch in enumerate(EICU_CHANNELS) for ename in [EICU_LAB_MAP[ch]] if ename is not None}
    with gzip.open(edir / "lab.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["patientunitstayid"])
            if sid not in elig_set:
                continue
            lname = r.get("labname", "")
            if lname not in lab_to_ci:
                continue
            off = float(r["labresultoffset"])
            in_12 = -60.0 <= off <= 720.0
            in_mle = (sid in tr_sid_to_mle) and (-60.0 <= off <= 2880.0)
            if not (in_12 or in_mle):
                continue
            try:
                val = float(r["labresult"])
            except ValueError:
                continue
            hr = max(0.0, off / 60.0)
            i_e = sid_to_idx[sid]
            c_i = lab_to_ci[lname]
            if in_12:
                b_idx = int(np.clip(np.searchsorted(time_grid, hr, side="left"), 0, T_e - 1))
                prev_t = T_obs[i_e, b_idx, c_i]
                if not np.isfinite(prev_t) or hr >= prev_t:
                    X_arr[i_e, b_idx, c_i] = val
                    T_obs[i_e, b_idx, c_i] = hr
            if in_mle:
                m_i = tr_sid_to_mle[sid]
                b_mle = int(np.clip(np.searchsorted(time_grid_mle, hr, side="left"), 0, T_mle - 1))
                prev_tm = T_mle_obs[m_i, b_mle, c_i]
                if not np.isfinite(prev_tm) or hr >= prev_tm:
                    X_mle_train[m_i, b_mle, c_i] = val
                    T_mle_obs[m_i, b_mle, c_i] = hr

    # Extract 100% REAL empirical turnaround distributions strictly on train, test_id, and South OOD hospitals
    train_sids = {elig_sids[i] for i in tr_idx}
    id_sids = {elig_sids[i] for i in id_idx}
    ood_sids = {elig_sids[i] for i in ood_idx}
    eicu_tats_train = extract_eicu_empirical_tats(allowed_stay_ids=train_sids)
    eicu_tats_id = extract_eicu_empirical_tats(allowed_stay_ids=id_sids)
    eicu_tats_ood = extract_eicu_empirical_tats(allowed_stay_ids=ood_sids)
    tat_dist_train = _build_clinical_tat_dist(EICU_CHANNELS, EICU_LAB_MAP, eicu_tats_train)
    tat_dist_id = _build_clinical_tat_dist(EICU_CHANNELS, EICU_LAB_MAP, eicu_tats_id)
    tat_dist_ood = _build_clinical_tat_dist(EICU_CHANNELS, EICU_LAB_MAP, eicu_tats_ood)

    # CMS Clinical Laboratory Fee Schedule CPT costs (USD)
    costs = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 12.0, 12.0, 12.0, 12.0, 14.0, 11.0, 11.0, 12.0, 14.0],
        dtype=np.float64,
    )
    log_mask = np.array(
        [False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True],
        dtype=bool,
    )
    sigma_assay_sq = np.full(D_e, 0.08, dtype=np.float64)

    splits = {
        k: {
            "X_traj": X_arr[idxs],
            "T_obs": T_obs[idxs],
            "y": y_all[idxs],
            "stay_id": np.array([elig_sids[i] for i in idxs], dtype=np.int64),
            "hospital_id": hosp_all[idxs],
            "unique_pid": upid_all[idxs],
        }
        for k, idxs in idx_map.items()
    }
    meta = {
        "name": "eicu_multihospital",
        "time_unit": "h",
        "time_grid": time_grid,
        "t_star": 12.0,
        "channel_names": list(EICU_CHANNELS),
        "delays": tat_dist_train.medians(),
        "tat_dist": tat_dist_train,
        "tat_dist_id": tat_dist_id,
        "tat_dist_ood": tat_dist_ood,
        "costs": costs,
        "log_mask": log_mask,
        "sigma_assay_sq": sigma_assay_sq,
        "max_pair_lag": 48.0,
        "min_pair_lag": 0.4,
        "is_dense": False,
        "X_mle_train": X_mle_train,
        "time_grid_mle": time_grid_mle,
    }
    n_h_tot = int(len(set(hosp_all.tolist())))
    n_h_ood = int(len(set(hosp_all[ood_idx].tolist())))
    audit = {
        "source": "PhysioNet eICU Collaborative Research Database Demo v2.0.1 (read-only)",
        "split_type": f"Hospital-disjoint + patient-disjoint: {n_h_tot - n_h_ood} Non-South US hospitals (ID) -> {n_h_ood} South US hospitals (OOD)",
        "leakage_overlap": 0,
        "n_hospitals_total": n_h_tot,
        "n_hospitals_ood": n_h_ood,
        "target_definition": "Post-12h ICU/hospital mortality, acute hypotension/hyperlactatemia, or >=72h ICU stay",
        "split_sizes": {k: int(len(v["y"])) for k, v in splits.items()},
        "positive_rate": {k: float(np.mean(v["y"])) for k, v in splits.items()},
        "missing_fraction_raw": {k: float(np.mean(~np.isfinite(v["X_traj"]))) for k, v in splits.items()},
    }
    return splits, meta, audit


# ===========================================================================
# Suite 3B: PhysioNet Challenge 2012 (12,000 Stays, Native 1-Hour Grid, eICU Real TATs)
# ===========================================================================

C12_CHANNELS = [
    "HR", "RespRate", "SaO2", "Temp", "MAP", "SysABP", "GCS",
    "Glucose", "Lactate", "HCO3", "PaCO2", "PaO2",
    "BUN", "Creatinine", "K", "Na", "WBC", "HCT", "Platelets", "Bilirubin",
]

C12_EICU_MAP: Dict[str, Optional[str]] = {
    "HR": None, "RespRate": None, "SaO2": None, "Temp": None, "MAP": None, "SysABP": None, "GCS": None,
    "Glucose": "bedside glucose", "Lactate": "lactate", "HCO3": "HCO3", "PaCO2": "paCO2", "PaO2": "paO2",
    "BUN": "BUN", "Creatinine": "creatinine", "K": "potassium", "Na": "sodium",
    "WBC": "WBC x 1000", "HCT": "Hct", "Platelets": "platelets x 1000", "Bilirubin": "total bilirubin",
}


def _parse_c12_1h(raw_bytes: bytes, channels: List[str], ch_idx: Dict[str, int], landmarks: np.ndarray) -> Tuple[int, int, np.ndarray, np.ndarray]:
    n_t = len(landmarks)
    n_ch = len(channels)
    vals = np.full((n_t, n_ch), np.nan, dtype=np.float32)
    t_obs = np.full((n_t, n_ch), np.nan, dtype=np.float32)
    ni_map_v = np.full(n_t, np.nan, dtype=np.float32)
    ni_map_t = np.full(n_t, np.nan, dtype=np.float32)
    ni_sys_v = np.full(n_t, np.nan, dtype=np.float32)
    ni_sys_t = np.full(n_t, np.nan, dtype=np.float32)
    rec_id = -1
    icu_type = 3

    for ln in raw_bytes.decode("utf-8", errors="ignore").splitlines()[1:]:
        parts = ln.split(",")
        if len(parts) < 3:
            continue
        t_str, param, val_s = parts[0].strip(), parts[1].strip(), parts[2].strip()
        try:
            val = float(val_s)
        except ValueError:
            continue
        if param == "RecordID" and val > 0:
            rec_id = int(val)
            continue
        if param == "ICUType" and val > 0:
            icu_type = int(val) if int(val) in (1, 2, 3, 4) else 3
            continue
        try:
            hh, mm = t_str.split(":")
            hr = float(hh) + float(mm) / 60.0
        except Exception:
            continue
        b_idx = int(np.clip(np.searchsorted(landmarks, hr, side="left"), 0, n_t - 1))
        if param == "NIMAP" and val > 0:
            if not np.isfinite(ni_map_t[b_idx]) or hr >= ni_map_t[b_idx]:
                ni_map_v[b_idx] = val
                ni_map_t[b_idx] = hr
            continue
        if param == "NISysABP" and val > 0:
            if not np.isfinite(ni_sys_t[b_idx]) or hr >= ni_sys_t[b_idx]:
                ni_sys_v[b_idx] = val
                ni_sys_t[b_idx] = hr
            continue
        if param not in ch_idx:
            continue
        c_i = ch_idx[param]
        if not np.isfinite(t_obs[b_idx, c_i]) or hr >= t_obs[b_idx, c_i]:
            vals[b_idx, c_i] = val
            t_obs[b_idx, c_i] = hr

    map_i = ch_idx["MAP"]
    sys_i = ch_idx["SysABP"]
    for b in range(n_t):
        if not np.isfinite(vals[b, map_i]) and np.isfinite(ni_map_v[b]):
            vals[b, map_i] = ni_map_v[b]
            t_obs[b, map_i] = ni_map_t[b]
        if not np.isfinite(vals[b, sys_i]) and np.isfinite(ni_sys_v[b]):
            vals[b, sys_i] = ni_sys_v[b]
            t_obs[b, sys_i] = ni_sys_t[b]
    return rec_id, icu_type, vals, t_obs


def load_challenge2012_active(seed: int = 2027) -> Tuple[Dict[str, dict], dict, dict]:
    """Load all 12,000 Challenge 2012 stays (Medical ID -> Surgical OOD) on native 1h grid with eICU real TATs."""
    cdir = PAPER3_RAW_CACHE / "challenge2012"
    channels = list(C12_CHANNELS)
    ch_idx = {nm: i for i, nm in enumerate(channels)}
    time_grid = np.arange(1.0, 49.0, 1.0, dtype=np.float64)  # 48 hourly steps: 1..48h

    # Real empirical turnaround distributions from eICU (zero fake 8h creatinine or 4h HCO3!)
    eicu_tats = extract_eicu_empirical_tats(allowed_stay_ids=None)
    tat_dist = _build_clinical_tat_dist(channels, C12_EICU_MAP, eicu_tats)

    costs = np.array([1.0] * 7 + [4.0, 14.0, 12.0, 12.0, 12.0] + [12.0, 12.0, 11.0, 11.0, 11.0, 11.0, 11.0, 14.0], dtype=np.float64)
    log_mask = np.array([False] * 7 + [False, True, False, False, False] + [True, True, False, False, True, False, True, True], dtype=bool)
    sigma_assay_sq = np.full(len(channels), 0.08, dtype=np.float64)

    out_dfs = []
    parsed: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}
    for subset in ("a", "b", "c"):
        out_dfs.append(pd.read_csv(cdir / f"Outcomes-{subset}.txt"))
        with tarfile.open(cdir / f"set-{subset}.tar.gz", "r:gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".txt"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                rid, icu, vals, tobs = _parse_c12_1h(f.read(), channels, ch_idx, time_grid)
                if rid < 0:
                    try:
                        rid = int(Path(member.name).stem)
                    except ValueError:
                        continue
                parsed[rid] = (icu, vals, tobs)

    outcomes = pd.concat(out_dfs, ignore_index=True)
    rec_ids, icu_types, trajs, tobs_l, ys = [], [], [], [], []
    for _, r in outcomes.iterrows():
        rid = int(r["RecordID"])
        if rid not in parsed:
            continue
        icu, vals, tobs = parsed[rid]
        death = int(r["In-hospital_death"])
        surv = float(r["Survival"])
        los = float(r["Length_of_stay"])
        y_crit = 1 if (death == 1 or (0 < surv <= 30) or los >= 14) else 0
        rec_ids.append(rid)
        icu_types.append(icu)
        trajs.append(vals)
        tobs_l.append(tobs)
        ys.append(y_crit)

    rec_arr = np.array(rec_ids, dtype=np.int64)
    icu_arr = np.array(icu_types, dtype=np.int64)
    X_arr = np.stack(trajs, axis=0).astype(np.float32)
    T_arr = np.stack(tobs_l, axis=0).astype(np.float32)
    y_arr = np.array(ys, dtype=np.int64)

    med_idx = np.where(np.isin(icu_arr, [1, 3]))[0]
    surg_idx = np.where(np.isin(icu_arr, [2, 4]))[0]
    tr_rel, cal_rel, id_rel = _stratified_split_indices(y_arr[med_idx], (0.60, 0.20, 0.20), seed=seed)
    idx_map = {
        "train": med_idx[tr_rel],
        "cal": med_idx[cal_rel],
        "test_id": med_idx[id_rel],
        "test_ood": surg_idx,
    }
    _verify_disjoint_ids({k: rec_arr[v] for k, v in idx_map.items()}, "challenge2012")

    splits = {
        k: {"X_traj": X_arr[idxs], "T_obs": T_arr[idxs], "y": y_arr[idxs], "record_id": rec_arr[idxs]}
        for k, idxs in idx_map.items()
    }
    meta = {
        "name": "challenge2012",
        "time_unit": "h",
        "time_grid": time_grid,
        "t_star": 48.0,
        "channel_names": channels,
        "delays": tat_dist.medians(),
        "tat_dist": tat_dist,
        "tat_dist_ood": tat_dist,
        "costs": costs,
        "log_mask": log_mask,
        "sigma_assay_sq": sigma_assay_sq,
        "max_pair_lag": 48.0,
        "min_pair_lag": 0.9,
        "is_dense": False,
    }
    audit = {
        "source": "PhysioNet Challenge 2012 (read-only, native 1h HH:MM grid + eICU empirical TATs)",
        "split_type": "Medical ICU (CCU/MICU) ID -> Surgical ICU (CSRU/SICU) OOD (NIBP merged)",
        "leakage_overlap": 0,
        "target_definition": "Post-48h in-hospital/30d mortality or >=14d ICU stay",
        "split_sizes": {k: int(len(v["y"])) for k, v in splits.items()},
        "positive_rate": {k: float(np.mean(v["y"])) for k, v in splits.items()},
        "missing_fraction_raw": {k: float(np.mean(~np.isfinite(v["X_traj"]))) for k, v in splits.items()},
    }
    return splits, meta, audit


# ===========================================================================
# Suite 3C: PhysioNet Sepsis 2019 (19,365 Stays, Native 1-Hour Grid, eICU Real TATs)
# ===========================================================================

SEP_CHANNELS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Glucose", "pH", "PaCO2", "Lactate",
    "BUN", "Creatinine", "Potassium", "WBC", "Hct", "Platelets",
    "Bilirubin_total", "PTT",
]

SEP_EICU_MAP: Dict[str, Optional[str]] = {
    "HR": None, "O2Sat": None, "Temp": None, "SBP": None, "MAP": None, "Resp": None,
    "Glucose": "bedside glucose", "pH": "pH", "PaCO2": "paCO2", "Lactate": "lactate",
    "BUN": "BUN", "Creatinine": "creatinine", "Potassium": "potassium",
    "WBC": "WBC x 1000", "Hct": "Hct", "Platelets": "platelets x 1000",
    "Bilirubin_total": "total bilirubin", "PTT": "PTT",
}


def load_sepsis2019_active(seed: int = 2027) -> Tuple[Dict[str, dict], dict, dict]:
    """Load strictly prospective multi-day pre-onset Sepsis 2019 stays on native 1h grid (1..36h)."""
    csv_path = PAPER3_RAW_CACHE / "sepsis2019" / "Dataset.csv"
    df = pd.read_csv(csv_path)
    df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)

    early = df[df["ICULOS"] <= 36].groupby("Patient_ID").agg(
        max_s36=("SepsisLabel", "max"), min_i=("ICULOS", "min"), u1=("Unit1", "first"), u2=("Unit2", "first")
    )
    full = df.groupby("Patient_ID").agg(max_s=("SepsisLabel", "max"), max_los=("ICULOS", "max"))
    elig = early.join(full)
    elig = elig[(elig["min_i"] <= 4) & (elig["max_s36"] == 0) & (elig["max_los"] >= 40)]

    u1_pids = np.array(sorted(elig[elig["u1"] == 1].index.tolist()), dtype=np.int64)
    u2_pids = np.array(sorted(elig[elig["u2"] == 1].index.tolist()), dtype=np.int64)
    u1_ybin = elig.loc[u1_pids, "max_s"].to_numpy(dtype=np.int64)
    tr_rel, cal_rel, id_rel = _stratified_split_indices(u1_ybin, (0.55, 0.25, 0.20), seed=seed)

    tr_pids = set(u1_pids[tr_rel].tolist())
    cal_pids = set(u1_pids[cal_rel].tolist())
    id_pids = set(u1_pids[id_rel].tolist())
    ood_pids = set(u2_pids.tolist()) - tr_pids - cal_pids - id_pids
    keep_pids = tr_pids | cal_pids | id_pids | ood_pids

    _verify_disjoint_ids(
        {"train": np.array(sorted(tr_pids)), "cal": np.array(sorted(cal_pids)), "test_id": np.array(sorted(id_pids)), "test_ood": np.array(sorted(ood_pids))},
        "sepsis2019",
    )

    channels = list(SEP_CHANNELS)
    eicu_tats = extract_eicu_empirical_tats(allowed_stay_ids=None)
    tat_dist = _build_clinical_tat_dist(channels, SEP_EICU_MAP, eicu_tats)

    costs = np.array(
        [1.0] * 6 + [4.0, 12.0, 12.0, 14.0] + [12.0, 12.0, 11.0, 11.0, 11.0, 11.0] + [14.0, 13.0],
        dtype=np.float64,
    )
    log_mask = np.array(
        [False] * 6 + [False, False, False, True] + [True, True, False, True, False, True] + [True, True],
        dtype=bool,
    )
    sigma_assay_sq = np.full(len(channels), 0.08, dtype=np.float64)
    time_grid = np.arange(1.0, 37.0, 1.0, dtype=np.float64)  # 36 hourly steps: 1..36h

    sub_df = df[df["Patient_ID"].isin(keep_pids)].copy()
    col_vals = [sub_df.columns.get_loc(c) for c in channels]
    col_los = sub_df.columns.get_loc("ICULOS")
    col_sep = sub_df.columns.get_loc("SepsisLabel")
    col_post_idx = {c: sub_df.columns.get_loc(c) for c in ("MAP", "Lactate", "Creatinine", "Platelets", "Bilirubin_total")}

    buckets: Dict[str, Tuple[List[np.ndarray], List[np.ndarray], List[int], List[int]]] = {
        "train": ([], [], [], []), "cal": ([], [], [], []), "test_id": ([], [], [], []), "test_ood": ([], [], [], []),
    }

    for pid, grp in sub_df.groupby("Patient_ID", sort=False):
        sname = "train" if pid in tr_pids else ("cal" if pid in cal_pids else ("test_id" if pid in id_pids else "test_ood"))
        arr = grp.to_numpy(dtype=np.float64)
        iculos = arr[:, col_los]
        sep_seq = arr[:, col_sep]

        post_mask = iculos > 36.0
        has_future_sep = bool(np.any(sep_seq > 0))
        shock_or_organ = False
        if np.any(post_mask):
            mp = arr[post_mask, col_post_idx["MAP"]]
            lc = arr[post_mask, col_post_idx["Lactate"]]
            cr = arr[post_mask, col_post_idx["Creatinine"]]
            pl = arr[post_mask, col_post_idx["Platelets"]]
            bl = arr[post_mask, col_post_idx["Bilirubin_total"]]
            shock = (not np.all(np.isnan(mp)) and np.nanmin(mp) < 60.0) and (not np.all(np.isnan(lc)) and np.nanmax(lc) >= 2.5)
            organ = (
                (not np.all(np.isnan(cr)) and np.nanmax(cr) >= 2.5)
                or (not np.all(np.isnan(pl)) and np.nanmin(pl) < 80.0)
                or (not np.all(np.isnan(bl)) and np.nanmax(bl) >= 2.5)
            )
            shock_or_organ = shock or organ
        y_crit = 1 if (has_future_sep or shock_or_organ) else 0

        vals = arr[:, col_vals]
        traj = np.full((len(time_grid), len(channels)), np.nan, dtype=np.float32)
        tobs = np.full((len(time_grid), len(channels)), np.nan, dtype=np.float32)
        for row_i in range(len(iculos)):
            hr = float(iculos[row_i])
            if hr < 1.0 or hr > 36.0:
                continue
            t_i = int(round(hr)) - 1
            if 0 <= t_i < len(time_grid):
                row_v = vals[row_i]
                fin = np.isfinite(row_v)
                traj[t_i, fin] = row_v[fin].astype(np.float32)
                tobs[t_i, fin] = float(hr)

        buckets[sname][0].append(traj)
        buckets[sname][1].append(tobs)
        buckets[sname][2].append(y_crit)
        buckets[sname][3].append(int(pid))

    splits = {
        k: {
            "X_traj": np.stack(v[0], axis=0),
            "T_obs": np.stack(v[1], axis=0),
            "y": np.array(v[2], dtype=np.int64),
            "patient_id": np.array(v[3], dtype=np.int64),
        }
        for k, v in buckets.items()
    }
    meta = {
        "name": "sepsis2019",
        "time_unit": "h",
        "time_grid": time_grid,
        "t_star": 36.0,
        "channel_names": channels,
        "delays": tat_dist.medians(),
        "tat_dist": tat_dist,
        "tat_dist_ood": tat_dist,
        "costs": costs,
        "log_mask": log_mask,
        "sigma_assay_sq": sigma_assay_sq,
        "max_pair_lag": 36.0,
        "min_pair_lag": 0.9,
        "is_dense": False,
    }
    audit = {
        "source": "PhysioNet Sepsis 2019 (read-only, native 1h ICULOS grid + eICU empirical TATs)",
        "split_type": "Unit 1 ID -> Unit 2 OOD, multi-day pre-onset stays (LOS >= 40h, t* = 36h)",
        "leakage_overlap": 0,
        "target_definition": "Post-36h Sepsis-3 onset / septic shock / acute organ failure",
        "split_sizes": {k: int(len(v["y"])) for k, v in splits.items()},
        "positive_rate": {k: float(np.mean(v["y"])) for k, v in splits.items()},
        "missing_fraction_raw": {k: float(np.mean(~np.isfinite(v["X_traj"]))) for k, v in splits.items()},
    }
    return splits, meta, audit
