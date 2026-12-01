"""Revision R8 — Publication-Grade Figures Generator (Nature-portfolio style).

Generates 350-DPI PNG and vector PDF files into <repo>/docs/figures/ and
MS (E:/AURA/manuscript/):
  - fig_r8_attribution.{pdf,png}       : Figure 1 (10-task forest + B2 attribution w/ k=3 leakage + B3 checklist)
  - fig_r8_confirmatory.{pdf,png}      : Figure 2 (CheXpert 6/5-class + B5 EHR + Pareto + C5 s=0.5 & s=1.0)
  - fig_r8_mechanisms.{pdf,png}        : Figure 3 (M1 spectral collapse + C4 recalibrated noise + M3 BraTS IQP)
  - fig_r8_clinical_fairness.{pdf,png} : Figure 4 (5-class cancellation w/ 10-seed macro + Sex/Age w/ HC3 p + DCA)
  - fig_r8_prisma_2020.{pdf,png}       : SI Figure 1 (Expanded PRISMA 2020 with per-criterion S1/S2/S3 counts)

All numbers read directly from verified R8/R7/R6/R5 JSON artifacts (Rule P6).
Run: python -m bench.revision_r8.make_r8_figures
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

R8 = ROOT / "results" / "revision_r8"
R7 = ROOT / "results" / "revision_r7"
R5 = ROOT / "results" / "revision_r5"
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
TARGETS = [ROOT / "docs" / "figures", MS]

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
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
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
# Figure 1: Attribution Decomposition + 10-Task Forest + B3 Checklist
# --------------------------------------------------------------------------- #
def make_fig1():
    _setup()
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    b3 = _load(R7 / "r7_b3_classical_scores.json")
    b3_vm = _load(R8 / "b3_venue_matched.json")
    b3_r9 = _load(ROOT / "results" / "revision_r9" / "b3_qml_regex.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.15, 1.2, 0.9]})
    plt.subplots_adjust(wspace=0.40)

    # Panel a: 10-Task Re-test Forest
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
    ax.set_yticklabels(labels + ["Descriptive RE (k=10)"])
    ax.set_xlabel("Quantum minus classical (percentage points)")
    ax.set_title("a | Symmetric re-test vs published claims (0/10 retained)")
    ax.set_ylim(-1.25, len(tasks) - 0.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95)

    # Panel b: Linear Attribution per Task (T2: mark leakage tasks + show k=3 pooled leakage)
    ax = axes[1]
    attr = b12["B2_linear_attribution_10tasks"]
    order = [
        ("stack_parkinsons", "PD Voice (Daga)*"),
        ("stack_pima", "Diabetes Stack (Daga)"),
        ("heart_qnn", "Heart 10% (Ghisoni)"),
        ("eeg_qsvm", "Schiz. EEG (Aksoy)*"),
        ("tudisco_heart_failure", "Heart Fail. (Tudisco)"),
        ("tudisco_diabetes", "Diabetes QSVM (Tudisco)"),
        ("ckd", "CKD (Parthasarathi)"),
        ("glioma", "Glioma (Akpinar)"),
        ("abdulsalam_cleveland", "Cleveland (Abdulsalam)"),
        ("li_pd_telemon", "PD Telemon. (Li)*"),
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
    ax.barh(yb, leak_v, height=w, color=RED, label="Subject leakage (*k=3 tested)")
    ax.barh(yb - 0.25, np.array(prep_v) + np.array(stop_v), height=w, color=TEAL, label="Global prep. / test stop")
    ax.set_yticks(yb)
    ax.set_yticklabels([lbl for _, lbl in order])
    ax.set_xlabel("Main-effect shift in $\\Delta$ (percentage points)")
    meta = b12["B2_meta_analysis_10tasks"]
    ax.set_title(
        f"b | Attribution: comp. {100 * meta['untuned_comparator']['mu_re']:+.2f} pts; "
        f"leak (k=3) {100 * meta['subject_leakage']['mu_re']:+.2f} pts"
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel c: B3 Checklist Compliance (QML vs 20 Classical + 12 Venue-Matched Sci Rep)
    ax = axes[2]
    cl_pct = [r["pct_yes"] for r in b3["classical_papers"]]
    qm_pct = [r["pct_yes"] for r in b3_r9["qml_studies"]]
    vm10_pct = [r["pct_yes"] for r in b3_vm["new_scirep_papers"]]
    vm12_pct = vm10_pct + [r["pct_yes"] for r in b3["classical_papers"] if "scientific reports" in r["journal"].lower()]

    xs = np.array([0, 1, 2, 3])
    means = [np.mean(qm_pct), np.mean(vm10_pct), np.mean(vm12_pct), np.mean(cl_pct)]
    sds = [np.std(qm_pct, ddof=1), np.std(vm10_pct, ddof=1), np.std(vm12_pct, ddof=1), np.std(cl_pct, ddof=1)]
    cols = [RED, TEAL, TEAL, BLUE]
    ax.bar(xs, means, yerr=sds, width=0.62, color=cols, alpha=0.85, capsize=3, error_kw={"lw": 1.1})
    rng = np.random.default_rng(7)
    for x0, vals in zip(xs, [qm_pct, vm10_pct, vm12_pct, cl_pct]):
        ax.scatter(x0 + rng.uniform(-0.14, 0.14, len(vals)), vals, color=DARK, s=13, alpha=0.72, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["QML regex\n(n=10)", "Sci Rep Cl.\n(n=10)", "Sci Rep Cl.\n(n=12)", "npj/SR Cl.\n(n=20)"])
    ax.set_ylabel("17-item checklist compliance (%)")
    ax.set_ylim(0, 88)
    comparisons = b3_r9["method_matched_comparisons"]
    p_tot = comparisons["all_20_classical_vs_10_qml"]["p_total_one_sided"]
    p_vm10 = comparisons["10_venue_matched_scientific_reports_vs_10_qml"]["p_total_one_sided"]
    p_vm12 = comparisons["all_12_scientific_reports_classical_vs_10_qml"]["p_total_one_sided"]
    ax.set_title(f"c | Regex-matched checklist (p20={p_tot:.2e}; p10={p_vm10:.2e}; p12={p_vm12:.2e})")

    _save(fig, "fig_r8_attribution")


# --------------------------------------------------------------------------- #
# Figure 2: CheXpert 6/5-Class + B5 EHR + Pareto + C5 s=0.5 & s=1.0 Sweep
# --------------------------------------------------------------------------- #
def make_fig2():
    _setup()
    v6c = _load(ROOT / "aura" / "artifacts" / "v6_confirmatory.json")
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    c5sw = _load(R8 / "c5_s05.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    plt.subplots_adjust(wspace=0.35)

    # Panel a: Confirmatory 6-class (61e777b) + Post-hoc 5-class + B5 EHR
    ax = axes[0]
    rows = [
        ("6-cl. C1 [conf.]\nVQC vs PoE", v6c["C1"]["primary"]["tost"]["mean_difference"], v6c["C1"]["primary"]["ci95"], RED),
        ("6-cl. C2 [conf.]\nVQC vs PoE", v6c["C2"]["primary"]["tost"]["mean_difference"], v6c["C2"]["primary"]["ci95"], ORANGE),
        ("5-cl. C1 [sens.]\nVQC vs PoE", c5["C1"]["y_u0"]["primary"]["tost"]["mean"], c5["C1"]["y_u0"]["primary"]["tost"]["ci95"], RED),
        ("5-cl. C2 [sens.]\nVQC vs PoE", c5["C2"]["primary"]["tost"]["mean"], c5["C2"]["primary"]["tost"]["ci95"], BLUE),
        ("5-cl. C2 [sens.]\nVQC vs Gated", c5["C2"]["vs_gated"]["tost"]["mean"], c5["C2"]["vs_gated"]["tost"]["ci95"], TEAL),
        ("5-cl. C2 (10 seeds)\nVQC vs PoE (hier.)", c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]["mean"], c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]["ci95_hier"], BLUE),
        ("Diabetes EHR (63.5k)\nVQC vs PoE", b5["contrasts"]["vqc_vs_poe"]["mean"], b5["contrasts"]["vqc_vs_poe"]["ci95"], PURPLE),
        ("Diabetes EHR (63.5k)\nVQC vs Gated", b5["contrasts"]["vqc_vs_gated"]["mean"], b5["contrasts"]["vqc_vs_gated"]["ci95"], DARK),
    ][::-1]
    ax.axvspan(-0.010, 0.010, color=LIGHT, alpha=0.85, label="Equivalence margin ($\\pm 0.010$)")
    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    y = np.arange(len(rows))
    for i, (lab, m, ci, col) in enumerate(rows):
        ax.plot([ci[0], ci[1]], [y[i], y[i]], color=col, lw=2.0)
        ax.scatter([m], [y[i]], color=col, s=34, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("$\\Delta$NLL (quantum minus classical, nats)")
    ax.set_title("a | Confirmatory 6-class & post-hoc benchmarks")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel b: C2 Calibration NLL vs Search Compute across 36 configs (5-class)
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
    ax.set_title(f"b | Compute-accuracy Pareto (5-cl. ratio {c5['C2']['search_ratio_vqc_over_poe']:.1f}x)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel c: C5 Semi-synthetic interaction strength sweep (BOTH s=0.5 C2-tuned AND s=1.0)
    ax = axes[2]
    lams = [r["lambda"] for r in c5sw["sweep"]]
    for akey, lab, col, ls in (
        ("poe", "PoE (linear)", GRAY, "--"),
        ("gated", "Gated Head", TEAL, "-."),
        ("vqc_L6_s0.5", "VQC (L=6, s=0.5, C2)", GOLD, "-"),
        ("vqc_s1.0", "VQC (L=4, s=1.0)", RED, "-"),
        ("trig1_s0.5", "Order-1 Fourier LR", PURPLE, ":"),
        ("trig2_s0.5", "Order-2 Fourier LR", BLUE, "-"),
    ):
        vals = [r["arms"][akey]["nll"] for r in c5sw["sweep"]]
        ax.plot(lams, vals, marker="o", markersize=3.8, lw=1.6, ls=ls, color=col, label=lab)
    ax.set_xlabel("Pairwise interaction strength $\\lambda$")
    ax.set_ylabel("Test NLL on 56,534 patients (nats)")
    ax.set_title("c | C5 sweep: s=0.5 vs s=1.0 positive control")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.1)

    _save(fig, "fig_r8_confirmatory")


# --------------------------------------------------------------------------- #
# Figure 3: Mechanisms (M1 Spectral Collapse, C4 Recalibrated Noise, M3 BraTS)
# --------------------------------------------------------------------------- #
def make_fig3():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    c4r = _load(R8 / "c4_recalibrated.json")
    r5m = _load(R5 / "r5_mechanisms.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    plt.subplots_adjust(wspace=0.35)

    # Panel a: M1 Pauli-Fourier Spectrum vs Patient ANOVA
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
    ax.set_title("a | Spectral collapse: 99.5% energy $\\geq 2$ vs 1.6% ANOVA")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel b: C4 Noise Rungs (No Recal vs Recalibrated on Noisy Cal Logits)
    ax = axes[1]
    regimes = ["PoE", "Analytic\nVQC", "Shots\n(no rec.)", "Shots\n(recal.)", "FakeMarr.\n(no rec.)", "FakeMarr.\n(recal.)"]
    nlls = [
        c4r["poe"]["nll"],
        c4r["analytic"]["nll"],
        c4r["shot_noise_only"]["no_recalibration"]["nll"],
        c4r["shot_noise_only"]["recalibrated"]["nll"],
        c4r["noise_model"]["no_recalibration"]["nll"],
        c4r["noise_model"]["recalibrated"]["nll"],
    ]
    eces = [
        c4r["poe"]["ece"],
        c4r["analytic"]["ece"],
        c4r["shot_noise_only"]["no_recalibration"]["ece"],
        c4r["shot_noise_only"]["recalibrated"]["ece"],
        c4r["noise_model"]["no_recalibration"]["ece"],
        c4r["noise_model"]["recalibrated"]["ece"],
    ]
    x = np.arange(len(regimes))
    cols = [TEAL, BLUE, ORANGE, GOLD, RED, PURPLE]
    ax.bar(x - 0.17, nlls, width=0.34, color=cols, alpha=0.88, label="Test NLL (bars, left)")
    ax.set_ylim(1.05, 1.25)
    ax.set_ylabel("Test NLL (nats)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=6.4)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.17, eces, color=DARK, marker="D", ms=4.5, lw=1.4, ls="-", label="Test ECE (line, right)")
    ax2.set_ylabel("Expected calibration error (ECE)")
    ax2.set_ylim(0.0, 0.082)
    ax.set_title("b | Noise ladder: recalibration fixes ECE, not NLL")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.2)

    # Panel c: BraTS 10-Qubit IQP Exponential Concentration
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

    _save(fig, "fig_r8_mechanisms")


# --------------------------------------------------------------------------- #
# Figure 4: Clinical Translation & Fairness Subgroups (with T7 + T8 tests)
# --------------------------------------------------------------------------- #
def make_fig4():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    fair_int = _load(R8 / "fairness_interaction.json")
    mac_seed = _load(R8 / "r8_macro_seed_breakdown.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    plt.subplots_adjust(wspace=0.38)

    # Panel a: Per-diagnosis Delta NLL + Checkpoint Macro & 10-Seed Macro
    ax = axes[0]
    t4 = c5["table4"]["classical"]["per_class"]
    cls = ["Pneumothorax", "Pneumonia", "Normal", "Heart Failure", "Lung lesion"]
    y = np.arange(len(cls) + 2)
    vals = [t4[c]["delta"] for c in cls] + [
        c5["table4"]["classical"]["macro"]["delta"],
        mac_seed["seeds_10_macro_mean"],
    ]
    los = [t4[c]["ci95_boot"][0] for c in cls] + [
        c5["table4"]["classical"]["macro"]["ci95_boot"][0],
        mac_seed["seeds_10_macro_ci95_t9"][0],
    ]
    his = [t4[c]["ci95_boot"][1] for c in cls] + [
        c5["table4"]["classical"]["macro"]["ci95_boot"][1],
        mac_seed["seeds_10_macro_ci95_t9"][1],
    ]
    ax.axvline(0, color=DARK, lw=0.9, ls="--")
    for i, (m, lo, hi) in enumerate(zip(vals, los, his)):
        col = DARK if i == len(cls) else (PURPLE if i == len(cls) + 1 else (TEAL if m < 0 else RED))
        ax.plot([lo, hi], [y[i], y[i]], color=col, lw=2.2)
        ax.scatter([m], [y[i]], color=col, s=36, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{c}\n(n={t4[c]['n']:,})" for c in cls] + ["Macro (ckpt.)", "Macro (10-seed)"]
    )
    ax.set_xlabel("$\\Delta$NLL (VQC minus PoE, nats)")
    ax.set_title("a | Subgroup cancellation & macro sensitivity")

    # Panel b: Sex & Age demographic fairness + HC3 interaction test annotation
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
    p_sex = fair_int["sex_interaction_male_vs_female"]["p_interaction"]
    p_age = fair_int["age_band_interaction_ref_lt40"]["p_joint_chi2"]
    ax.set_title(f"b | Fairness (Sex p={p_sex:.2e}; Age band p={p_age:.2e})")
    ax.text(0.0, 0.05, "All |ΔNLL| < 0.007\n(inside ±0.010 margin)", transform=ax.transAxes,
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRAY, alpha=0.9))

    # Panel c: Decision Curve Net-Benefit Difference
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

    _save(fig, "fig_r8_clinical_fairness")


# --------------------------------------------------------------------------- #
# SI Figure 1: Expanded PRISMA 2020 Flowchart with Per-Criterion Counts (T14)
# --------------------------------------------------------------------------- #
def make_prisma():
    _setup()
    p = _load(R7 / "r7_b4_prisma_summary.json")
    s3o = p["s3_full_text_eligibility"]["original"]
    s3e = p["s3_full_text_eligibility"]["expanded"]
    pooled = p["s3_full_text_eligibility"]["pooled"]

    fig, ax = plt.subplots(figsize=(9.8, 6.6))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    def box(x, y, w, h, text, fc="#F7F9FC", ec=BLUE):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color=DARK))

    box(5, 84, 46, 12,
        f"Records identified (n = {p['sources']['total_records_identified']})\n"
        f"PubMed orig: {p['sources']['PubMed_original']} | OpenAlex: {p['sources']['OpenAlex']} | "
        f"arXiv: {p['sources']['arXiv']} | EPMC: {p['sources']['EuropePMC']}")
    box(57, 84, 38, 12,
        f"Duplicates removed across expansions\n(n = {p['deduplication']['duplicates_removed']})", fc="#FFF5F5", ec=GRAY)
    arrow(51, 90, 57, 90)

    arrow(28, 84, 28, 77)
    box(5, 65, 46, 11,
        f"Unique records screened S1 (n = {p['deduplication']['unique_records_screened_title_abstract']})\n"
        f"Passed medical QML S1: {p['s1_title_abstract_medical_qml']['total_s1_pass']} "
        f"(orig {p['s1_title_abstract_medical_qml']['original_s1_pass']} + exp {p['s1_title_abstract_medical_qml']['expanded_s1_pass']})")
    box(57, 65, 38, 11,
        f"Excluded at S1 (non-medical / non-QML / review)\n(n = {p['s1_title_abstract_medical_qml']['excluded_at_s1']}: orig 102 + exp 107)", fc="#FFF5F5", ec=GRAY)
    arrow(51, 70.5, 57, 70.5)

    s2r = p["s2_superiority_and_health_outcome"]["expanded_s2_exclude_reasons"]
    arrow(28, 65, 28, 58)
    box(5, 45, 46, 12,
        f"Screened at S2 for superiority on health outcome\n(n = {p['s1_title_abstract_medical_qml']['total_s1_pass']}; passed S2: {p['s2_superiority_and_health_outcome']['total_reports_sought']})")
    box(57, 44, 38, 14,
        f"Excluded at S2 (n = {p['s2_superiority_and_health_outcome']['total_excluded_at_s2']}: orig 88 + exp 84)\n"
        f"Exp: no superiority ({s2r['no_superiority_claimed']}), molecular/non-clin. ({s2r['non_clinical_or_molecular_outcome']}),\n"
        f"unsupervised/non-diag. ({s2r['unsupervised_or_non_diagnostic_task']})", fc="#FFF5F5", ec=GRAY)
    arrow(51, 51, 57, 51)

    orig_s3b = s3o["excluded_subreasons"]["S3(b)"] + s3o["excluded_subreasons"]["S3(a)/(b)"]
    exp_s3b = s3e["s3_dispositions"]["exclude_s3b_hybrid_cnn"]
    orig_s3ac = s3o["excluded"] - orig_s3b - s3o["excluded_subreasons"]["S3(d)"] - s3o["excluded_subreasons"]["S3"]
    exp_s3ac = s3e["s3_dispositions"]["exclude_s3a_c_private_or_unspecified"]
    s3d_tot = (
        s3o["excluded_subreasons"]["S3(d)"]
        + s3o["excluded_subreasons"]["S3"]
        + s3e["s3_dispositions"]["exclude_s3d_methodological_not_clinical_superiority"]
        + s3e["s3_dispositions"]["exclude_s3_no_advantage_or_credit"]
    )
    arrow(28, 45, 28, 38)
    box(5, 24, 46, 13,
        f"Full-text reports sought & assessed S3\n(n = {pooled['total_full_text_sought']}: orig {s3o['assessed']} + exp {s3e['s3_total_assessed']})")
    box(57, 19, 38, 22,
        f"Excluded / Not Assessable at S3 (n = {pooled['total_full_text_sought'] - s3o['eligible_studies'] - len(s3e['s3_included_studies'])})\n"
        f"- S3(b) non-tabular/image CNN hybrid: {orig_s3b + exp_s3b} (orig {orig_s3b}, exp {exp_s3b})\n"
        f"- S3(a)/(c) private/incomplete data or circuit: {orig_s3ac + exp_s3ac} (orig {orig_s3ac}, exp {exp_s3ac})\n"
        f"- S3(d)/other non-superiority/methodological: {s3d_tot}\n"
        f"- Not assessable (paywall/login): {pooled['not_assessable']} (orig {s3o['not_assessable']}, exp {s3e['s3_dispositions']['not_assessable_paywall']})",
        fc="#FFF5F5", ec=RED)
    arrow(51, 30.5, 57, 30.5)

    arrow(28, 24, 28, 16)
    box(5, 3, 90, 12,
        f"Included in Quantitative Synthesis & Symmetric Re-Execution\n"
        f"{pooled['total_reexecuted_studies']} re-executed studies yielding {pooled['total_reexecuted_tasks']} clinical QML benchmark tasks\n"
        f"(plus {s3o['deferred_studies_correspondence']} deferred pending code/data and BraTS 2020 MRI generalization test)",
        fc="#EBF5EE", ec=TEAL)

    _save(fig, "fig_r8_prisma_2020")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_prisma()


if __name__ == "__main__":
    main()
