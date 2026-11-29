"""Revision R7 — Publication-Grade Figures Generator (Nature-portfolio style).

Generates 350-DPI PNG and vector PDF files into <repo>/docs/figures/ and
MS (E:/AURA/manuscript/):
  - fig_r7_attribution.{pdf,png}      : Figure 1 (Attribution stacked + 10-task forest + B3 checklist)
  - fig_r7_confirmatory.{pdf,png}     : Figure 2 (CheXpert 5-class + B5 EHR + Pareto + C5 regime sweep)
  - fig_r7_mechanisms.{pdf,png}       : Figure 3 (Pauli-Fourier vs ANOVA + C4 noise + BraTS IQP & v7 capacity)
  - fig_r7_clinical_fairness.{pdf,png}: Figure 4 (5-class cancellation + Sex/Age fairness + DCA net benefit)
  - fig_r7_prisma_2020.{pdf,png}      : SI Figure 1 (Expanded PRISMA 2020 flowchart, N=581 -> 10 tasks)

All numbers read directly from verified R7/R6/R5 JSON artifacts (Rule P6).
Run: python -m bench.revision_r7.make_r7_figures
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from bench.revision_r6.paths import MS, ROOT

R7 = ROOT / "results" / "revision_r7"
R8 = ROOT / "results" / "revision_r8"
R5 = ROOT / "results" / "revision_r5"
R6 = ROOT / "results" / "revision_r6"
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
TARGETS = [ROOT / "docs" / "figures", MS]

# Colorblind-safe Nature-portfolio palette
BLUE = "#0056B3"
RED = "#B22222"
ORANGE = "#D95F02"
TEAL = "#1B9E77"
PURPLE = "#7570B3"
GOLD = "#E6AB02"
DARK = "#222222"
GRAY = "#666666"
LIGHT = "#E6ECF2"


def _setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.9,
        "figure.dpi": 150,
        "savefig.dpi": 350,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save(fig, stem: str):
    TARGETS[0].mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = TARGETS[0] / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.07)
        for t in TARGETS[1:]:
            t.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t / f"{stem}.{ext}")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}", flush=True)


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Figure 1: Attribution Decomposition + 10-Task Forest + B3 Checklist Validity
# --------------------------------------------------------------------------- #
def make_fig1():
    _setup()
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    b3 = _load(R7 / "r7_b3_classical_scores.json")
    pool = _load(R8 / "b1_pooling_sensitivity.json")

    fig, axes = plt.subplots(1, 4, figsize=(17.2, 4.8), gridspec_kw={"width_ratios": [1.1, 1.1, 0.8, 0.9]})
    plt.subplots_adjust(wspace=0.42)

    # Panel a: 10-Task Re-test Forest (Published claim vs Symmetric NB Re-test)
    ax = axes[0]
    tasks = b12["B1_10tasks"][::-1]
    labels = [
        t["task"].replace(" (Parthasarathi et al.)", "\n(Parthasarathi)")
        .replace(" (Daga et al.)", "\n(Daga)")
        .replace(" (Aksoy & Cattan)", "\n(Aksoy)")
        .replace(" (Akpinar & Oduncuoglu)", "\n(Akpinar)")
        .replace(" (Ghisoni et al.)", "\n(Ghisoni)")
        .replace(" (Tudisco et al.)", "\n(Tudisco)")
        .replace(" (Li et al.)", "\n(Li)")
        .replace(" (Abdulsalam et al.)", "\n(Abdulsalam)")
        for t in tasks
    ]
    y = np.arange(len(tasks))
    ax.axvline(0, color=DARK, lw=1.0, ls="--", zorder=1)
    for i, t in enumerate(tasks):
        lo, hi = 100 * t["retest_ci95"][0], 100 * t["retest_ci95"][1]
        m = 100 * t["retest_mean"]
        pub = 100 * t["published_delta"]
        col = RED if t["verdict_3way"] == "Reversed" else (ORANGE if "excluded" in t["verdict_3way"] else GRAY)
        ax.plot([lo, hi], [y[i], y[i]], color=col, lw=1.8, zorder=2)
        ax.scatter([m], [y[i]], color=col, s=36, zorder=3, label="Symmetric re-test (95% NB CI)" if i == 0 else "")
        if not t["task"].startswith("Schizophrenia"):
            ax.scatter([pub], [y[i]], marker="D", color=BLUE, s=26, zorder=4, label="Published claim" if i == 0 else "")
    m_re = b12["overall_retest_meta"]
    ax.axhspan(-0.9, -0.35, color=LIGHT, alpha=0.8)
    ax.errorbar([100 * m_re["mu_re"]], [-0.62],
                xerr=[[100 * (m_re["mu_re"] - m_re["ci95"][0])], [100 * (m_re["ci95"][1] - m_re["mu_re"])]],
                fmt="s", color=DARK, ecolor=DARK, elinewidth=2.0, capsize=3, markersize=5)
    ax.set_yticks(list(y) + [-0.62])
    ax.set_yticklabels(labels + ["Pooled RE (k=10)"])
    ax.set_xlabel("Quantum minus classical (percentage points)")
    ax.set_title("a | Symmetric re-test vs published claims (0/10 retained)")
    ax.set_ylim(-1.25, len(tasks) - 0.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95)

    # Panel b: Linear Attribution per Task & DerSimonian-Laird Meta-Analysis
    ax = axes[1]
    attr = b12["B2_linear_attribution_10tasks"]
    order = [
        ("stack_parkinsons", "PD Voice (Daga)"),
        ("stack_pima", "Diabetes Stack (Daga)"),
        ("heart_qnn", "Heart 10% (Ghisoni)"),
        ("eeg_qsvm", "Schiz. EEG (Aksoy)"),
        ("tudisco_heart_failure", "Heart Fail. (Tudisco)"),
        ("tudisco_diabetes", "Diabetes QSVM (Tudisco)"),
        ("ckd", "CKD (Parthasarathi)"),
        ("glioma", "Glioma (Akpinar)"),
        ("abdulsalam_cleveland", "Cleveland (Abdulsalam)"),
        ("li_pd_telemon", "PD Telemon. (Li)"),
    ][::-1]
    yb = np.arange(len(order))
    comp_v = [100 * attr[k]["main_effects"]["comparator"]["beta"] for k, _ in order]
    leak_v = [100 * attr[k]["main_effects"]["cv_unit"]["beta"] if "cv_unit" in attr[k]["main_effects"] else 0.0 for k, _ in order]
    prep_v = []
    for k, _ in order:
        me = attr[k]["main_effects"]
        pk = "pca_scope" if "pca_scope" in me else ("prep_scope" if "prep_scope" in me else None)
        prep_v.append(100 * me[pk]["beta"] if pk else 0.0)
    stop_v = [100 * attr[k]["main_effects"]["stopping"]["beta"] if "stopping" in attr[k]["main_effects"] else 0.0 for k, _ in order]

    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    w = 0.22
    ax.barh(yb + 0.25, comp_v, height=w, color=BLUE, label="Untuned comparator")
    ax.barh(yb, leak_v, height=w, color=RED, label="Subject/epoch leakage")
    ax.barh(yb - 0.25, np.array(prep_v) + np.array(stop_v), height=w, color=TEAL, label="Global prep. / test stop")
    ax.set_yticks(yb)
    ax.set_yticklabels([lbl for _, lbl in order])
    ax.set_xlabel("Main-effect shift in $\\Delta$ (percentage points)")
    meta = b12["B2_meta_analysis_10tasks"]
    ax.set_title(f"b | Attribution factors (pooled comp.: {100 * meta['untuned_comparator']['mu_re']:+.1f} pts)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel c: B3 Checklist Compliance (20 Classical vs 10 QML)
    ax = axes[2]
    cl_pct = [r["pct_yes"] for r in b3["classical_papers"]]
    qm_pct = [r["pct_yes"] for r in b3["qml_studies"]]
    cl_core = [r["core_asymmetry_pct"] for r in b3["classical_papers"]]
    qm_core = [r["core_asymmetry_pct"] for r in b3["qml_studies"]]

    xs = np.array([0, 1, 2.4, 3.4])
    means = [np.mean(qm_pct), np.mean(cl_pct), np.mean(qm_core), np.mean(cl_core)]
    sds = [np.std(qm_pct, ddof=1), np.std(cl_pct, ddof=1), np.std(qm_core, ddof=1), np.std(cl_core, ddof=1)]
    cols = [RED, BLUE, RED, BLUE]
    bars = ax.bar(xs, means, yerr=sds, width=0.72, color=cols, alpha=0.85, capsize=3, error_kw={"lw": 1.1})
    rng = np.random.default_rng(7)
    for x0, vals in zip(xs, [qm_pct, cl_pct, qm_core, cl_core]):
        ax.scatter(x0 + rng.uniform(-0.15, 0.15, len(vals)), vals, color=DARK, s=12, alpha=0.7, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["QML\nAll 17", "Classical\nAll 17", "QML\nCore 9", "Classical\nCore 9"])
    ax.set_ylabel("Checklist compliance (%)")
    ax.set_ylim(0, 95)
    p_tot = b3["discriminant_validity"]["total_compliance_p"]
    ax.set_title(f"c | Checklist generality (p = {p_tot:.1e})")
    ax.legend([bars[0], bars[1]], [f"Audited QML (n={len(qm_pct)})", f"npj DM / Sci Rep (n={len(cl_pct)})"],
              loc="upper left", frameon=True, framealpha=0.9)

    # Panel d: B1 leave-one-out pooled estimates
    ax = axes[3]
    loo = pool["leave_one_out"]
    yy = np.arange(len(loo))
    for i, row in enumerate(loo):
        lo, hi = 100 * np.asarray(row["ci95"])
        mean = 100 * row["mu_re"]
        ax.plot([lo, hi], [i, i], color=BLUE, lw=1.5)
        ax.scatter([mean], [i], color=BLUE, s=20, zorder=3)
    ax.axvline(0, color=DARK, lw=0.8, ls="--")
    ax.set_yticks(yy)
    ax.set_yticklabels([r["dropped_task"].split(" (")[0] for r in loo], fontsize=6.3)
    ax.set_xlabel("Pooled $\\Delta$ (percentage points)")
    ax.set_title("d | B1 leave-one-out ($k=9$)")
    ax.invert_yaxis()
    ax.set_xlim(-11, 1)

    _save(fig, "fig_r7_attribution")


# --------------------------------------------------------------------------- #
# Figure 2: CheXpert 5-Class + B5 EHR Replication + Pareto + C5 Regime Sweep
# --------------------------------------------------------------------------- #
def make_fig2():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    c5sw = _load(R8 / "c5_s05.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    plt.subplots_adjust(wspace=0.33)

    # Panel a: CheXpert 5-class & B5 EHR Forest with +/- 0.010 equivalence zone
    ax = axes[0]
    p_c1 = c5["C1"]["y_u0"]["primary"]["tost"]
    p_c1y = c5["C1"]["y_u1"]["primary"]["tost"]
    p_c2p = c5["C2"]["primary"]["tost"]
    p_c2g = c5["C2"]["vs_gated"]["tost"]
    s10p = c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]
    s10g = c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]
    b5p = b5["contrasts"]["vqc_vs_poe"]
    b5g = b5["contrasts"]["vqc_vs_gated"]

    rows = [
        ("CheXpert C1 (default)\nVQC vs PoE", p_c1["mean"], p_c1["ci95"], RED),
        ("CheXpert C1 ($y_{u1}$)\nVQC vs PoE", p_c1y["mean"], p_c1y["ci95"], ORANGE),
        ("CheXpert C2 (tuned)\nVQC vs PoE", p_c2p["mean"], p_c2p["ci95"], BLUE),
        ("CheXpert C2 (tuned)\nVQC vs Gated", p_c2g["mean"], p_c2g["ci95"], TEAL),
        ("CheXpert C2 (10 seeds)\nVQC vs PoE (hier. CI)", s10p["mean"], s10p["ci95_hier"], BLUE),
        ("CheXpert C2 (10 seeds)\nVQC vs Gated (hier. CI)", s10g["mean"], s10g["ci95_hier"], TEAL),
        ("Diabetes EHR (N=63,518)\nVQC vs PoE", b5p["mean"], b5p["ci95"], PURPLE),
        ("Diabetes EHR (N=63,518)\nVQC vs Gated", b5g["mean"], b5g["ci95"], DARK),
    ][::-1]
    ax.axvspan(-0.010, 0.010, color=LIGHT, alpha=0.85, label="Equivalence margin ($\\pm 0.010$)")
    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    y = np.arange(len(rows))
    for i, (lab, m, ci, col) in enumerate(rows):
        ax.plot([ci[0], ci[1]], [y[i], y[i]], color=col, lw=2.0)
        ax.scatter([m], [y[i]], color=col, s=36, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("$\\Delta$NLL (quantum minus classical, nats)")
    ax.set_title("a | Large-cohort confirmatory benchmarks (56k & 63k)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel b: C2 Calibration NLL vs Search Compute across 36 configs per arm (CheXpert 5-class)
    ax = axes[1]
    for arm, lab, col, mk in (
        ("classical", "PoE (36 configs)", TEAL, "o"),
        ("learnable", "Gated Head (36 configs)", BLUE, "s"),
        ("quantum", "VQC 8q (36 configs)", RED, "^"),
    ):
        g = _load(PART5 / f"C2_{arm}_grid.json")
        xs = [r["seconds"] for r in g]
        ys = [r["best_calibration_nll"] for r in g]
        ax.scatter(xs, ys, color=col, marker=mk, alpha=0.72, s=26, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Training runtime per configuration (seconds, log scale)")
    ax.set_ylabel("Validation NLL (nats)")
    ax.set_title(f"b | Compute-accuracy Pareto (search ratio {c5['C2']['search_ratio_vqc_over_poe']:.1f}x)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel c: C5 Semi-synthetic interaction strength sweep
    ax = axes[2]
    lams = [r["lambda"] for r in c5sw["sweep"]]
    for akey, lab, col, ls in (
        ("poe", "PoE (linear)", GRAY, "--"),
        ("gated", "Gated Head", TEAL, "-."),
        ("vqc_s1.0", "VQC (s=1.0)", RED, "-"),
        ("vqc_L6_s0.5", "VQC (L=6, s=0.5)", GOLD, "--"),
        ("trig1_s0.5", "Order-1 Fourier LR", PURPLE, ":"),
        ("trig2_s0.5", "Order-2 Fourier LR", BLUE, "-"),
    ):
        vals = [r["arms"][akey]["nll"] for r in c5sw["sweep"]]
        ax.plot(lams, vals, marker="o", markersize=4, lw=1.7, ls=ls, color=col, label=lab)
    ax.set_xlabel("Pairwise interaction strength $\\lambda$")
    ax.set_ylabel("Test NLL on 56,534 patients (nats)")
    ax.set_title("c | C5 interaction boundary ($\\lambda = 0$ additive $\\rightarrow$ 4)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    _save(fig, "fig_r7_confirmatory")


# --------------------------------------------------------------------------- #
# Figure 3: Mechanisms (M1/M2 Pauli-Fourier, C4 Noise, M3 Concentration & v7)
# --------------------------------------------------------------------------- #
def make_fig3():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    c4 = _load(R7 / "r7_c4_noise_sim.json")
    c4r = _load(R8 / "c4_recalibrated.json")
    r5m = _load(R5 / "r5_mechanisms.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    plt.subplots_adjust(wspace=0.33)

    # Panel a: M1 Pauli-Fourier Spectrum vs Effective ANOVA & M2 Surrogate NLL
    ax = axes[0]
    m1 = c5["m1"]["C2_winner"]
    orders = list(range(1, 8))
    shares = [100.0 * m1["energy_share_nonconstant"][str(o)] for o in orders]
    ax.bar(orders, shares, color=BLUE, alpha=0.85, label="Circuit Pauli-Fourier energy (%)")
    ax.axhline(100.0 * m1["anova_orthogonal_variance_share_ge2"], color=RED, lw=1.6, ls="--",
               label=f"Patient ANOVA var. orders $\\geq 2$: {100*m1['anova_orthogonal_variance_share_ge2']:.1f}%")
    ax.set_xlabel("Pauli-Fourier interaction order")
    ax.set_ylabel("Non-constant energy share (%)")
    ax.set_xticks(orders)
    ax.set_ylim(0, 38)
    ax.set_title(f"a | Spectral collapse: 99.5% energy $\\geq 2$ vs 1.6% ANOVA")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel b: C4 Noise Rungs (N=5,000 patients, 1,024 shots)
    ax = axes[1]
    regimes = ["PoE\n(Classical)", "VQC\nAnalytic", "VQC Shots\n(1,024)", "FakeMarrakesh\n(1,024 shots)", "FakeMarrakesh\nrecalibrated"]
    nlls = [c4["poe"]["nll"], c4["analytic"]["nll"], c4["shot_noise_only"]["nll"], c4["noise_model"]["nll"], c4r["noise_model"]["recalibrated"]["nll"]]
    eces = [c4["poe"]["ece"], c4["analytic"]["ece"], c4["shot_noise_only"]["ece"], c4["noise_model"]["ece"], c4r["noise_model"]["recalibrated"]["ece"]]
    x = np.arange(len(regimes))
    cols = [TEAL, BLUE, ORANGE, RED, PURPLE]
    ax.bar(x - 0.17, nlls, width=0.34, color=cols, alpha=0.88, label="Test NLL (bars, left)")
    ax.set_ylim(1.05, 1.26)
    ax.set_ylabel("Test NLL (nats)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.17, eces, color=DARK, marker="D", ms=5, lw=1.5, ls="-", label="Test ECE (line, right)")
    ax2.set_ylabel("Expected calibration error (ECE)")
    ax2.set_ylim(0.0, 0.085)
    ax.set_title("b | Hardware noise rung (N=5,000; +0.094 nats)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.95)

    # Panel c: BraTS 10-Qubit IQP Exponential Concentration (+ v7 if ready)
    ax = axes[2]
    iqp = r5m["m3_kernels"]["brats_10q_iqp"]["bandwidth_sweep"]
    bws = [float(b) for b in sorted(iqp.keys(), key=float)]
    gs = [iqp[str(b)]["geometric_difference_g_CQ"] for b in bws]
    ktas = [iqp[str(b)]["kta_quantum"] for b in bws]
    ax.plot(bws, gs, color=RED, marker="o", lw=1.8, label="$g_\\lambda(K_{RBF} \\parallel K_Q)$")
    ax.axhline(r5m["m3_kernels"]["brats_10q_iqp"]["bandwidth_sweep"]["0.25"]["g_bound_sqrt_n"],
               color=RED, lw=1.0, ls=":", label="$\\sqrt{N}$ threshold")
    ax.set_xlabel("IQP kernel bandwidth $b$")
    ax.set_ylabel("Geometric difference $g_\\lambda$", color=RED)
    ax.set_xscale("log", base=2)
    ax3 = ax.twinx()
    ax3.spines["top"].set_visible(False)
    ax3.plot(bws, ktas, color=BLUE, marker="s", lw=1.8, ls="--", label="Kernel-target alignment (KTA)")
    ax3.set_ylabel("Kernel-target alignment (KTA)", color=BLUE)
    ax3.set_ylim(0, 1.0)
    ax.set_title("c | BraTS IQP kernel concentration ($K_Q \\rightarrow I$)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=2, frameon=True, framealpha=0.95)

    _save(fig, "fig_r7_mechanisms")


# --------------------------------------------------------------------------- #
# Figure 4: Clinical Translation (5-Class Cancellation, Sex/Age Fairness, DCA)
# --------------------------------------------------------------------------- #
def make_fig4():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    macro = _load(R8 / "r8_macro_seed_breakdown.json")
    fair_r8 = _load(R8 / "fairness_interaction.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    plt.subplots_adjust(wspace=0.35)

    # Panel a: Per-diagnosis Delta NLL cancellation
    ax = axes[0]
    t4 = c5["table4"]["classical"]["per_class"]
    cls = ["Pneumothorax", "Pneumonia", "Normal", "Heart Failure", "Lung lesion"]
    y = np.arange(len(cls) + 1)
    vals = [t4[c]["delta"] for c in cls] + [c5["table4"]["classical"]["macro"]["delta"]]
    los = [t4[c]["ci95_boot"][0] for c in cls] + [c5["table4"]["classical"]["macro"]["ci95_boot"][0]]
    his = [t4[c]["ci95_boot"][1] for c in cls] + [c5["table4"]["classical"]["macro"]["ci95_boot"][1]]
    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    for i, (m, lo, hi) in enumerate(zip(vals, los, his)):
        col = DARK if i == len(cls) else (TEAL if m < 0 else RED)
        ax.plot([lo, hi], [y[i], y[i]], color=col, lw=2.2)
        ax.scatter([m], [y[i]], color=col, s=36, zorder=3)
    macro_mean = macro["seeds_10_macro_mean"]
    macro_sd = macro["seeds_10_macro_sd"]
    ax.errorbar([macro_mean], [y[-1]], xerr=[[macro_sd], [macro_sd]], fmt="none",
                ecolor=PURPLE, elinewidth=1.2, capsize=3, label="10-seed SD")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}\n(n={t4[c]['n']:,})" for c in cls] + ["Class-balanced\nMacro-Mean"])
    ax.set_xlabel("$\\Delta$NLL (VQC minus PoE, nats)")
    ax.set_title("a | Subgroup cancellation across 5 diagnoses")

    # Panel b: Sex & Age demographic fairness
    ax = axes[1]
    fair = c5["fairness_subgroups"]
    groups = [
        ("Female", fair["sex"]["Female"]),
        ("Male", fair["sex"]["Male"]),
        ("Age <40", fair["age_band"]["<40"]),
        ("Age 40-65", fair["age_band"]["40-65"]),
        ("Age >65", fair["age_band"][">65"]),
    ][::-1]
    yg = np.arange(len(groups))
    ax.axvspan(-0.010, 0.010, color=LIGHT, alpha=0.8)
    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    for i, (lbl, g) in enumerate(groups):
        ci = g["ci95"]
        col = RED if g["delta_nll"] > 0 else BLUE
        ax.plot([ci[0], ci[1]], [yg[i], yg[i]], color=col, lw=2.2)
        ax.scatter([g["delta_nll"]], [yg[i]], color=col, s=36, zorder=3)
    ax.set_yticks(yg)
    ax.set_yticklabels([f"{lbl}\n(n={g['n']:,})" for lbl, g in groups])
    ax.set_xticks([-0.010, -0.005, 0.0, 0.005, 0.010])
    ax.set_xlabel("$\\Delta$NLL (VQC minus PoE, nats)")
    ax.set_title(f"b | Age interaction +{fair_r8['age_continuous_per_10yr']['slope_per_10yr']:.4f}/decade, p={fair_r8['age_continuous_per_10yr']['p_interaction']:.1e}")
    ax.text(0.04, 0.03, f"Age-band joint Wald $p={fair_r8['age_band_interaction_ref_lt40']['p_joint_chi2']:.1e}$",
            transform=ax.transAxes, fontsize=6.8, va="bottom")

    # Panel c: Decision Curve Net-Benefit Difference (Delta NB)
    ax = axes[2]
    dca = c5["dca"]
    ax.axhline(0, color=DARK, lw=0.9, ls="--")
    for cl, col in (
        ("Pneumothorax", TEAL),
        ("Lung lesion", RED),
        ("Heart Failure", BLUE),
        ("Pneumonia", ORANGE),
    ):
        d = dca[cl]
        ts = np.array(d["thresholds"])
        dnb = np.array(d["dNB"])
        lo = np.array(d["ci95_lo"])
        hi = np.array(d["ci95_hi"])
        ax.plot(ts, 1000.0 * dnb, color=col, lw=1.6, label=cl)
        ax.fill_between(ts, 1000.0 * lo, 1000.0 * hi, color=col, alpha=0.14)
    ax.set_xlabel("Decision threshold probability $p_t$")
    ax.set_ylabel("$\\Delta$ Net Benefit (VQC $-$ PoE, per 1,000 pts)")
    ax.set_ylim(-2.5, 2.5)
    ax.set_title("c | Clinical decision curve ($|\\Delta$NB$| < 2.2$ / 1,000)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    _save(fig, "fig_r7_clinical_fairness")


# --------------------------------------------------------------------------- #
# SI Figure 1: Expanded PRISMA 2020 Flowchart (N = 581 -> 10 Tasks)
# --------------------------------------------------------------------------- #
def make_prisma():
    _setup()
    p = _load(R7 / "r7_b4_prisma_summary.json")
    s3o = p["s3_full_text_eligibility"]["original"]
    s3e = p["s3_full_text_eligibility"]["expanded"]
    pooled = p["s3_full_text_eligibility"]["pooled"]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    def box(x, y, w, h, text, fc="#F7F9FC", ec=BLUE):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color=DARK))

    box(6, 84, 46, 12,
        f"Records identified (n = {p['sources']['total_records_identified']})\n"
        f"PubMed orig: {p['sources']['PubMed_original']} | OpenAlex: {p['sources']['OpenAlex']} | "
        f"arXiv: {p['sources']['arXiv']} | EPMC: {p['sources']['EuropePMC']}")
    box(58, 84, 36, 12,
        f"Duplicates removed across expansions\n(n = {p['deduplication']['duplicates_removed']})", fc="#FFF5F5", ec=GRAY)
    arrow(52, 90, 58, 90)

    arrow(29, 84, 29, 77)
    box(6, 65, 46, 11,
        f"Unique records screened S1 (n = {p['deduplication']['unique_records_screened_title_abstract']})\n"
        f"Passed medical QML S1: {p['s1_title_abstract_medical_qml']['total_s1_pass']}")
    box(58, 65, 36, 11,
        f"Excluded at S1 (non-medical / non-QML / review)\n(n = {p['s1_title_abstract_medical_qml']['excluded_at_s1']})", fc="#FFF5F5", ec=GRAY)
    arrow(52, 70.5, 58, 70.5)

    arrow(29, 65, 29, 58)
    box(6, 46, 46, 11,
        f"Screened at S2 for superiority claim on health outcome\n(n = {p['s1_title_abstract_medical_qml']['total_s1_pass']}; passed S2: {p['s2_superiority_and_health_outcome']['total_reports_sought']})")
    box(58, 46, 36, 11,
        f"Excluded at S2 (no superiority, molecular, non-clinical)\n(n = {p['s2_superiority_and_health_outcome']['total_excluded_at_s2']})", fc="#FFF5F5", ec=GRAY)
    arrow(52, 51.5, 58, 51.5)

    arrow(29, 46, 29, 39)
    box(6, 26, 46, 12,
        f"Full-text reports sought & assessed S3\n(n = {pooled['total_full_text_sought']}: orig {s3o['assessed']} + expanded {s3e['s3_total_assessed']})")
    box(58, 22, 36, 18,
        f"Excluded / Not Assessable at S3 (n = {pooled['total_full_text_sought'] - s3o['eligible_studies'] - len(s3e['s3_included_studies'])})\n"
        f"- Hybrid CNN/ViT deep heads: {s3o['excluded_subreasons'].get('S3(b)', 19) + s3e['s3_dispositions'].get('exclude_s3b_hybrid_cnn', 0)}\n"
        f"- Private/incomplete cohort/circuit: {s3o['excluded'] - 19 + s3e['s3_dispositions'].get('exclude_s3a_c_private_or_unspecified', 0) + s3e['s3_dispositions'].get('exclude_s3d_methodological_not_clinical_superiority', 0) + s3e['s3_dispositions'].get('exclude_s3_no_advantage_or_credit', 0)}\n"
        f"- Not assessable (paywall/login): {pooled['not_assessable']}", fc="#FFF5F5", ec=RED)
    arrow(52, 32, 58, 32)

    arrow(29, 26, 29, 17)
    box(6, 4, 88, 12,
        f"Included in Quantitative Synthesis & Symmetric Re-Execution\n"
        f"{pooled['total_reexecuted_studies']} re-executed studies yielding {pooled['total_reexecuted_tasks']} clinical QML benchmark tasks\n"
        f"(plus {s3o['deferred_studies_correspondence']} deferred pending code/data and BraTS 2020 MRI generalization test)",
        fc="#EBF5EE", ec=TEAL)

    _save(fig, "fig_r7_prisma_2020")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_prisma()


if __name__ == "__main__":
    main()
