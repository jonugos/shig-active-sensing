"""Generate 5 publication-grade vector PDF figures from results/*.json (ICML 2027)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_SHIG = "#0072B2"
C_PFN = "#009E73"
C_JIT = "#E69F00"
C_P90 = "#CC79A7"
C_EARLY = "#D55E00"
C_RL = "#56B4E9"
C_EDDI = "#8C564B"
C_RND = "#7F7F7F"


def make_fig1(s1: dict) -> None:
    """Fig 1: (a) Premature Trap schematic, (b) Theorem 1 linear cost trap, (c) Cor 1 quantile-envelope impossibility."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.42), constrained_layout=True)

    # (a) Schematic: Early vs JIT-Median vs Hazard-Decay SHIG under stochastic turnaround
    ax = axes[0]
    ax.set_xlim(0, 4.35)
    ax.set_ylim(-0.4, 2.65)
    ax.axvline(4.0, color="#222222", ls="--", lw=1.1)
    ax.text(4.03, 2.45, "$t^*$", fontsize=8.5, fontweight="bold")

    # Row 0: Myopic / Early
    ax.barh(0.15, 3.0, left=0.0, height=0.22, color="#F4A582", edgecolor=C_EARLY, lw=0.8)
    ax.text(1.5, 0.15, "Slow B ordered at $t=0$", ha="center", va="center", fontsize=6.5)
    for tx in np.linspace(0.2, 3.4, 7):
        ax.plot(tx, -0.12, marker="x", color=C_EARLY, ms=4.5, mew=1.2)
    ax.text(1.8, -0.33, "Premature fast A re-polls ($\\Omega(\\lambda_A \\Delta_B)$)", ha="center", fontsize=6.2, color=C_EARLY)

    # Row 1: Naive JIT-Median
    ax.barh(1.10, 1.5, left=2.5, height=0.22, color="#FEE090", edgecolor=C_JIT, lw=0.8)
    ax.barh(1.10, 0.7, left=4.0, height=0.22, color="#FFCCCC", edgecolor="#CC0000", lw=0.8, hatch="///")
    ax.text(3.25, 1.10, "B at $t^*-\\mathrm{med}(D_B)$", ha="center", va="center", fontsize=6.2)
    ax.text(3.35, 0.78, "Misses $t^*$ 50% of the time!", ha="center", fontsize=6.2, color="#B2182B")

    # Row 2: Hazard-Decay SHIG
    ax.barh(2.05, 1.9, left=1.6, height=0.22, color="#A6CEE3", edgecolor=C_SHIG, lw=0.8)
    ax.text(2.55, 2.05, "B at $t^*-\\ell_B^*$ (arrives early)", ha="center", va="center", fontsize=6.2, color="#003B5C")
    ax.scatter([3.95], [2.05], color=C_PFN, s=26, zorder=5)
    ax.text(3.65, 2.34, "Fresh A at $t^*$", ha="center", fontsize=6.3, color=C_PFN, fontweight="bold")

    ax.set_yticks([0.1, 1.1, 2.05])
    ax.set_yticklabels(["Myopic\n(Trap)", "JIT-Median\n(Late Risk)", "SHIG (Ours)\n(Hazard-Decay)"], fontsize=7.0)
    ax.set_xlabel("Time ($t / \\Delta_B$)")
    ax.set_title("(a) Synchronization Under Stochastic Delay")

    # (b) Theorem 1 linear cost trap
    ax = axes[1]
    sw1 = s1["exp1a_theorem1"]["sweep"]
    xs = [r["product_delta_lambda"] for r in sw1]
    dec_c = [r["policies"]["decay_only"]["cost"]["mean"] for r in sw1]
    shig_c = [r["policies"]["shig_kalman"]["cost"]["mean"] for r in sw1]
    del_tr = [r["policies"]["delay_only"]["trace_cov"]["mean"] for r in sw1]
    ax.plot(xs, dec_c, "-o", color=C_EARLY, lw=1.6, ms=3.5, label="Decay-Only (re-polls)")
    ax.plot(xs, shig_c, "-s", color=C_SHIG, lw=1.8, ms=3.8, label="SHIG-Kalman (ours)")
    ax.set_xscale("log")
    ax.set_xlabel("$\\Delta_B \\lambda_A$ (log scale)")
    ax.set_ylabel("Total Acquisition Cost")
    ax.set_title("(b) Theorem 1: Linear Cost Trap")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xs, del_tr, "--^", color=C_JIT, lw=1.3, ms=3.5, label="Delay-Only Trace")
    ax2.set_ylabel("Delay-Only Trace", color=C_JIT)
    ax2.tick_params(axis="y", labelcolor=C_JIT)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left", frameon=False, fontsize=6.3)

    # (c) Exp 1D: Corollary 1 Full-OU JIT(q) Quantile-Envelope Impossibility vs. SHIG-Kalman
    ax = axes[2]
    het = s1["exp1d_quantile_and_recourse"]["heterogeneous_quantile_envelope"]
    qs_c = [r["q"] for r in het["curve"]]
    ys_c = [r["shig"] for r in het["curve"]]
    sh_m = float(het["shig_kalman"]["mean"])
    sh_lo = float(het["shig_kalman"]["ci_low"])
    sh_hi = float(het["shig_kalman"]["ci_high"])
    ax.axhspan(sh_lo, sh_hi, color=C_SHIG, alpha=0.14)
    ax.axhline(sh_m, color=C_SHIG, lw=1.9, ls="-", label=f"SHIG-Kalman ({sh_m:.2f})")
    ax.plot(qs_c, ys_c, "-o", color=C_JIT, lw=1.6, ms=3.5, label="Full-OU JIT($q$)")
    bq = float(het["best_q_fullou"])
    bv = float(het["best_q_fullou_shig"])
    ax.scatter([bq], [bv], color=C_EARLY, s=36, zorder=5, label=f"Oracle $q^*={bq:.2f}$ ({bv:.2f})")
    ax.text(0.18, min(ys_c) + 0.10, "Missed\ndeadlines", fontsize=6.0, color="#7A3E00", ha="center")
    ax.text(0.84, ys_c[-1] - 0.36, "Premature\ndecay", fontsize=6.0, color=C_EARLY, ha="center")
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Global Buffer Quantile $q \\in (0, 1)$")
    ax.set_ylabel("Horizon SHIG (nats)")
    ax.set_title("(c) Cor. 1: Fixed-Quantile Impossibility")
    ax.legend(loc="lower center", frameon=False, fontsize=6.1)

    fig.savefig(FIG_DIR / "fig1_trap_and_oracle.pdf")
    plt.close(fig)


def make_fig2(s3: dict) -> None:
    """Fig 2: Empirical biomarker half-lives t_1/2 AND real measured eICU hospital turnaround (p50 / p90)."""
    eicu_hl = s3["eicu_multihospital"]["empirical_ou"]
    c12_hl = s3["challenge2012"]["empirical_ou"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.55), constrained_layout=True)

    # (a) Challenge 2012 1h empirical half-lives
    ax = axes[0]
    pick_c12 = sorted(
        [r for r in c12_hl if r["channel"] in ("PaO2", "Glucose", "Temp", "SaO2", "Lactate", "MAP", "HR", "GCS", "PaCO2", "WBC", "Platelets", "BUN", "Creatinine", "Bilirubin")],
        key=lambda x: x["half_life"],
    )
    y_pos = np.arange(len(pick_c12))
    hls = [r["half_life"] for r in pick_c12]
    lo = [max(0.0, r["half_life"] - r["half_life_ci"][0]) for r in pick_c12]
    hi = [max(0.0, r["half_life_ci"][1] - r["half_life"]) for r in pick_c12]
    cols = [C_PFN if r["delay"] < 0.25 else (C_SHIG if r["delay"] < 0.6 else C_EARLY) for r in pick_c12]
    ax.barh(y_pos, hls, xerr=[lo, hi], color=cols, alpha=0.88, height=0.68, ecolor="#333333", capsize=2.0, lw=0.7)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['channel']}" for r in pick_c12], fontsize=7.0)
    ax.set_xlabel("Empirical Half-Life $t_{1/2}$ (hours, log scale)")
    ax.set_title("(a) Challenge 2012 (1h) Biomarker Half-Lives")

    # (b) REAL measured eICU hospital turnaround p50 & p90 (minutes)
    ax = axes[1]
    pick_eicu = sorted(
        [r for r in eicu_hl if r["delay_p90"] > 0.0],
        key=lambda x: x["delay_p90"],
    )
    y_p2 = np.arange(len(pick_eicu))
    p50_m = [60.0 * r["delay"] for r in pick_eicu]
    p90_m = [60.0 * r["delay_p90"] for r in pick_eicu]
    ax.barh(y_p2, p90_m, color="#A6CEE3", height=0.68, label="90th percentile TAT (p90)")
    ax.barh(y_p2, p50_m, color=C_SHIG, height=0.68, label="Median TAT (p50)")
    ax.set_yticks(y_p2)
    ax.set_yticklabels([r["channel"] for r in pick_eicu], fontsize=7.0)
    ax.set_xlabel("Measured Hospital Turnaround Time (minutes)")
    ax.set_title("(b) Real eICU Hospital Lab Turnaround (185 Hospitals)")
    ax.legend(loc="lower right", frameon=False, fontsize=6.8)

    fig.savefig(FIG_DIR / "fig2_empirical_halflives.pdf")
    plt.close(fig)


def make_fig3(s2: dict, s3: dict) -> None:
    """Fig 3: Cost-vs-AUROC Pareto frontiers across all 4 zero-fake-delay flagship cohorts."""
    cohorts = [
        ("UCI Air Quality (Test)", s2["uci_air_quality"]["splits"]["test_id"], "Budget (cost units)"),
        ("eICU South Hospitals OOD", s3["eicu_multihospital"]["splits"]["test_ood"], "Budget (USD)"),
        ("Challenge 2012 Surg. OOD (1h)", s3["challenge2012"]["splits"]["test_ood"], "Budget (USD)"),
        ("Sepsis 2019 Unit 2 OOD (1h)", s3["sepsis2019"]["splits"]["test_ood"], "Budget (USD)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.22), constrained_layout=True)

    pol_styles = [
        ("shig_pfn", "SHIG-PFN (ours)", C_PFN, "o", "-", 1.9),
        ("shig_hgb", "SHIG-HGB (ours)", C_SHIG, "s", "-", 1.7),
        ("jit_median_pfn", "JIT-Med (+OU, PFN)", C_JIT, "^", "--", 1.4),
        ("jit_p90", "JIT-p90 (+OU, HGB)", C_P90, "v", "-.", 1.3),
        ("eddi_jit", "EDDI-JIT (150-ep MC)", C_EDDI, "d", ":", 1.3),
        ("rl_ppo", "RL-PPO (25.6k eps)", C_RL, "P", "--", 1.2),
        ("early_immortal", "Early Immortal (t=0)", C_EARLY, "x", ":", 1.2),
    ]

    handles_all, labels_all = [], []
    for idx, (title, sp_obj, xlab) in enumerate(cohorts):
        ax = axes[idx]
        b_rows = sp_obj["budgets"]
        xs = [r["budget"] for r in b_rows]
        for pk, lbl, col, mk, ls, lw in pol_styles:
            if all(pk in r["policies"] for r in b_rows):
                ys = [r["policies"][pk]["auroc"] for r in b_rows]
                ln, = ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=lw, ms=3.8, label=lbl)
                if idx == 0:
                    handles_all.append(ln)
                    labels_all.append(lbl)
        ax.set_title(title, fontsize=8.3)
        ax.set_xlabel(xlab, fontsize=7.5)
        if idx == 0:
            ax.set_ylabel("Horizon AUROC", fontsize=8.0)
        ax.grid(alpha=0.22, lw=0.5)

    fig.legend(handles_all, labels_all, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=7, frameon=False, fontsize=6.8)
    fig.savefig(FIG_DIR / "fig3_pareto_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4(s2: dict, s3: dict, sr: dict, ms: dict) -> None:
    """Fig 4 (One-Spine): (a) Analytical OU Tempering Gain, (b) Real-Hospital OOD JIT(q) Quantile Cliff,
    (c) Missed-Deadline Lab Reduction, (d) Strict Real-Charted-Only Zero-Imputation Audit."""
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.30), constrained_layout=True)

    # (a) Analytical OU Tempering Gain across 4 real benchmarks (mid-budget)
    ax = axes[0]
    p_air = s2["uci_air_quality"]["splits"]["test_id"]["budgets"][1]["policies"]
    p_eicu = s3["eicu_multihospital"]["splits"]["test_ood"]["budgets"][1]["policies"]
    p_c12 = s3["challenge2012"]["splits"]["test_ood"]["budgets"][1]["policies"]
    p_sep = s3["sepsis2019"]["splits"]["test_ood"]["budgets"][1]["policies"]
    x0 = np.arange(4)
    w0 = 0.25
    early_p = [
        p_air["early_immortal"]["naive_plugin_auroc"],
        p_eicu["early_immortal"]["naive_plugin_auroc"],
        p_c12["early_immortal"]["naive_plugin_auroc"],
        p_sep["early_immortal"]["naive_plugin_auroc"],
    ]
    jit_p = [
        p_air["jit_median"]["naive_plugin_auroc"],
        p_eicu["jit_median"]["naive_plugin_auroc"],
        p_c12["jit_median"]["naive_plugin_auroc"],
        p_sep["jit_median"]["naive_plugin_auroc"],
    ]
    shig_best = [
        p_air["shig_hgb"]["auroc"],
        p_eicu["shig_pfn"]["auroc"],
        p_c12["shig_hgb"]["auroc"],
        p_sep["shig_hgb"]["auroc"],
    ]
    ax.bar(x0 - w0, early_p, width=w0, color=C_EARLY, label="Early (Plug-In)")
    ax.bar(x0, jit_p, width=w0, color=C_JIT, label="JIT-Med (Plug-In)")
    ax.bar(x0 + w0, shig_best, width=w0, color=C_SHIG, label="SHIG + OU (Ours)")
    ax.set_xticks(x0)
    ax.set_xticklabels(["Air", "eICU\nOOD", "C12\nOOD", "Sep\nOOD"], fontsize=6.9)
    ax.set_ylim(0.50, 0.98)
    ax.set_ylabel("Mid-Budget AUROC ($\\uparrow$)")
    ax.set_title("(a) OU Tempering Gain")
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")

    # (b) Real-Hospital OOD Full-OU JIT(q) Quantile Cliff (seed 2027)
    ax = axes[1]
    q_keys = ["0.25", "0.50", "0.75", "0.90", "0.95"]
    x1 = np.arange(len(q_keys))
    e_env = [ms["eicu_multihospital"]["quantile_envelope_seed2027"]["pfn"][q]["auroc"] for q in q_keys]
    s_env = [ms["sepsis2019"]["quantile_envelope_seed2027"]["hgb"][q]["auroc"] for q in q_keys]
    e_shig = p_eicu["shig_pfn"]["auroc"]
    s_shig = p_sep["shig_hgb"]["auroc"]
    ax.plot(x1, e_env, "-o", color=C_PFN, lw=1.5, ms=3.5, label="eICU JIT($q$) PFN")
    ax.axhline(e_shig, color=C_PFN, ls="--", lw=1.2, alpha=0.85, label=f"eICU SHIG ({e_shig:.3f})")
    ax.plot(x1, s_env, "-s", color=C_SHIG, lw=1.5, ms=3.5, label="Sepsis JIT($q$) HGB")
    ax.axhline(s_shig, color=C_SHIG, ls="--", lw=1.2, alpha=0.85, label=f"Sepsis SHIG ({s_shig:.3f})")
    ax.set_xticks(x1)
    ax.set_xticklabels(q_keys, fontsize=6.6)
    ax.set_ylim(0.55, 0.84)
    ax.set_xlabel("Global Buffer Quantile $q$")
    ax.set_ylabel("OOD Horizon AUROC ($\\uparrow$)")
    ax.set_title("(b) Real OOD JIT($q$) Cliff")
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(frameon=False, fontsize=5.3, loc="lower left", ncol=2, columnspacing=0.6, handlelength=1.4)

    # (c) Missed-deadline late% across 3 clinical OOD cohorts
    ax = axes[2]
    lbls = ["eICU\nOOD", "C12\nOOD", "Sep\nOOD"]
    sps = [p_eicu, p_c12, p_sep]
    x2 = np.arange(3)
    w2 = 0.26
    jm_l = [100.0 * p["jit_median"]["late_rate_mean"] for p in sps]
    sh_h = [100.0 * p["shig_hgb"]["late_rate_mean"] for p in sps]
    sh_p = [100.0 * p["shig_pfn"]["late_rate_mean"] for p in sps]
    ax.bar(x2 - w2, jm_l, width=w2, color=C_JIT, label="JIT-Median")
    ax.bar(x2, sh_h, width=w2, color=C_SHIG, label="SHIG-HGB")
    ax.bar(x2 + w2, sh_p, width=w2, color=C_PFN, label="SHIG-PFN")
    ax.set_xticks(x2)
    ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylim(0.0, 15.5)
    ax.set_ylabel("Missed-Deadline Labs (%)")
    ax.set_title("(c) Late-Lab Reduction")
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")

    # (d) Strict Real-Charted-Only Zero-Imputation Audit (4 apples-to-apples bars)
    ax = axes[3]
    sr_keys = ["eicu_multihospital_test_ood", "challenge2012_test_ood", "sepsis2019_test_ood"]
    x3 = np.arange(3)
    w3 = 0.19
    ax.bar(x3 - 1.5 * w3, [sr[k]["mask_only_auroc"] for k in sr_keys], width=w3, color=C_RND, label="Mask-Only")
    ax.bar(x3 - 0.5 * w3, [sr[k]["policies"]["jit_median"]["naive_plugin_auroc"] for k in sr_keys], width=w3, color=C_EARLY, label="JIT-Med (Plug)")
    ax.bar(x3 + 0.5 * w3, [sr[k]["policies"]["jit_median_pfn"]["auroc"] for k in sr_keys], width=w3, color=C_JIT, label="JIT-Med (PFN)")
    ax.bar(x3 + 1.5 * w3, [sr[k]["policies"]["shig_pfn"]["auroc"] for k in sr_keys], width=w3, color=C_PFN, label="SHIG-PFN (ours)")
    ax.set_xticks(x3)
    ax.set_xticklabels(["eICU\nOOD", "C12\nOOD", "Sep\nOOD"], fontsize=7.0)
    ax.set_ylim(0.50, 0.90)
    ax.set_ylabel("Strict Real-Chart AUROC ($\\uparrow$)")
    ax.set_title("(d) Zero-Imputation EHR Audit")
    ax.legend(frameon=False, fontsize=5.4, loc="upper left", ncol=2, columnspacing=0.6)

    fig.savefig(FIG_DIR / "fig4_tempering_and_latency.pdf")
    plt.close(fig)


def make_fig5_stopping(s4: dict) -> None:
    """Fig 5 (Appendix): Unknown-Onset Extension (Theorem 3 synthetic dual-regret + real OOD delay saved)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.35), constrained_layout=True)

    # (a) Theorem 3 Synthetic Stopping
    ax = axes[0]
    sw4 = s4["exp4a_synthetic_theorem3"]["sweep"]
    xs4 = [r["delta_b_lambda_a"] for r in sw4]
    for pk, lbl, col, ls in [
        ("shig_stop", "SHIG-Stop (ours)", C_SHIG, "-"),
        ("fixed_shig", "Fixed-SHIG", C_RND, "--"),
        ("delay_only_stop", "Delay-Only-Stop", C_JIT, "-."),
        ("myopic_stop", "Myopic-Stop", C_EARLY, ":"),
    ]:
        ys4 = [r["policies"][pk]["total_joint_cost"] for r in sw4]
        ax.plot(xs4, ys4, ls=ls, color=col, lw=1.6, marker="o", ms=3.2, label=lbl)
    ax.set_xlabel("$\\Delta_B \\lambda_A$")
    ax.set_ylabel("Total Joint Cost $\\mathcal{J}$ ($\\downarrow$)")
    ax.set_title("(a) Thm. 3 Dual-Regret Escape")
    ax.legend(frameon=False, fontsize=6.4, loc="upper left")

    # (b) Real OOD Rolling Early Stopping Post-Onset Delay
    ax = axes[1]
    b_eicu = s4["exp4b_eicu_ood_stopping"]["policies"]
    b_sep = s4["exp4c_sepsis_ood_stopping"]["policies"]
    x2 = np.arange(2)
    w2 = 0.26
    ax.bar(x2 - w2, [b_eicu["fixed_shig"]["post_onset_delay_h"], b_sep["fixed_shig"]["post_onset_delay_h"]], width=w2, color=C_RND, label="Fixed-SHIG")
    ax.bar(x2, [b_eicu["myopic_stop"]["post_onset_delay_h"], b_sep["myopic_stop"]["post_onset_delay_h"]], width=w2, color=C_JIT, label="Myopic-Stop")
    ax.bar(x2 + w2, [b_eicu["shig_stop"]["post_onset_delay_h"], b_sep["shig_stop"]["post_onset_delay_h"]], width=w2, color=C_PFN, label="SHIG-Stop (0% waste)")
    ax.set_xticks(x2)
    ax.set_xticklabels(["eICU South (12h OOD)", "Sepsis U2 (36h OOD)"], fontsize=7.4)
    ax.set_ylabel("Post-Onset Delay (h, $\\downarrow$)")
    ax.set_title("(b) Real OOD Rolling Early Stopping")
    ax.legend(frameon=False, fontsize=6.4, loc="upper left")

    fig.savefig(FIG_DIR / "fig5_stopping_appendix.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((RESULTS_DIR / "suite1_synthetic.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS_DIR / "suite2_telemetry.json").read_text(encoding="utf-8"))
    s3 = json.loads((RESULTS_DIR / "suite3_icu.json").read_text(encoding="utf-8"))
    s4 = json.loads((RESULTS_DIR / "suite4_stopping.json").read_text(encoding="utf-8"))
    sr = json.loads((RESULTS_DIR / "strict_real_chart_audit.json").read_text(encoding="utf-8"))
    ms = json.loads((RESULTS_DIR / "multiseed_ood_audit.json").read_text(encoding="utf-8"))

    make_fig1(s1)
    make_fig2(s3)
    make_fig3(s2, s3)
    make_fig4(s2, s3, sr, ms)
    make_fig5_stopping(s4)
    print("Generated all 5 vector figures in paper/figures/.")


if __name__ == "__main__":
    main()
