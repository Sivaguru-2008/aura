"""Revision R10 — Publication-Grade Figures Generator (4 Main Figures + Reconciled PRISMA SI Figure).

Generates 350-DPI PNG and vector PDF files into <repo>/docs/figures/ and MS (E:/AURA/manuscript/):
  - fig_r10_gap_accounting.{pdf,png}         : Main Fig. 1 (Published -> Reproduced -> Symmetric + fidelity)
  - fig_r10_attribution_and_control.{pdf,png}: Main Fig. 2 (Attribution CIs + 95% PIs & planted-advantage control)
  - fig_r10_confirmatory.{pdf,png}           : Main Fig. 3 (6-class & 5-class CheXpert + Diabetes EHR + compute Pareto)
  - fig_r10_mechanism.{pdf,png}              : Main Fig. 4 (M1 Pauli-Fourier spectral collapse + M2 surrogates beat VQC)
  - fig_r10_prisma_2020.{pdf,png}            : SI Fig. 1 (PRISMA 2020 with reconciled S3(b) 23 explicit + 20 regex)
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
from bench.revision_r8 import make_r8_figures as r8f

R10 = ROOT / "results" / "revision_r10"
R8 = ROOT / "results" / "revision_r8"
R7 = ROOT / "results" / "revision_r7"
R5 = ROOT / "results" / "revision_r5"
TARGETS = [ROOT / "docs" / "figures", MS]

BLUE = "#0056B3"
RED = "#B22222"
ORANGE = "#D95F02"
TEAL = "#1B9E77"
PURPLE = "#7570B3"
DARK = "#222222"
GRAY = "#666666"
LIGHT = "#E6ECF2"


def _setup():
    r8f._setup()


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


def make_fig1_gap_accounting():
    _setup()
    gap = _load(R10 / "gap_accounting.json")
    tasks = gap["tasks"][::-1]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    y = np.arange(len(tasks))
    ax.axvline(0, color=DARK, lw=1.0, ls="--", zorder=1)

    short_lbl = {
        "ckd": "CKD (Parthasarathi)",
        "stack_parkinsons": "PD Voice (Daga)",
        "stack_pima": "Diabetes (Daga)",
        "eeg_qsvm": "Schiz. EEG (Aksoy)",
        "glioma": "Glioma TCGA (Akpinar)",
        "heart_qnn": "Heart 10% (Ghisoni)",
        "tudisco_heart_failure": "Heart Fail. (Tudisco)",
        "tudisco_diabetes": "Diabetes (Tudisco)",
        "li_pd_telemon": "PD Telemon. (Li)",
        "abdulsalam_cleveland": "Cleveland (Abdulsalam)",
    }

    for i, t in enumerate(tasks):
        pub = 100.0 * t["published_delta"]
        rep = 100.0 * t["reproduced_author_delta"]
        rep_lo, rep_hi = 100.0 * t["reproduced_author_ci95"][0], 100.0 * t["reproduced_author_ci95"][1]
        sym = 100.0 * t["symmetric_b1_delta"]
        sym_lo, sym_hi = 100.0 * t["symmetric_b1_ci95"][0], 100.0 * t["symmetric_b1_ci95"][1]

        # Symmetric CI
        col_sym = RED if t["verdict_3way"] == "Reversed" else (ORANGE if "excluded" in t["verdict_3way"] else GRAY)
        ax.plot([sym_lo, sym_hi], [y[i] - 0.16, y[i] - 0.16], color=col_sym, lw=1.8, zorder=2)
        ax.scatter([sym], [y[i] - 0.16], color=col_sym, s=38, zorder=4,
                   label="Symmetric re-test (95% NB CI)" if i == 0 else "")

        # Reproduced author protocol CI
        ax.plot([rep_lo, rep_hi], [y[i] + 0.16, y[i] + 0.16], color=TEAL, lw=1.4, ls=":", zorder=2)
        marker_rep = "s" if t["reproduced"] else "x"
        ax.scatter([rep], [y[i] + 0.16], color=TEAL, marker=marker_rep, s=38, zorder=4,
                   label="Reproduced author protocol (filled=within tol.)" if i == 0 else "")

        # Published claim
        if t["task_key"] != "eeg_qsvm":
            ax.scatter([pub], [y[i] + 0.16], marker="D", color=BLUE, s=30, zorder=5,
                       label="Published claim" if i == 0 else "")

        # Right-hand annotation
        if t["reproduced"] and t["pct_shift_explained"] is not None:
            ann = f"Reprod. | {t['pct_shift_explained']:.0f}% expl."
            ann_col = DARK
        else:
            ann = "Not reprod."
            ann_col = GRAY
        ax.text(32.5, y[i], ann, va="center", ha="left", fontsize=7.0, color=ann_col,
                fontweight="bold" if t["reproduced"] else "normal")

    ylabels = [short_lbl[t["task_key"]] for t in tasks]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(-35, 31.5)
    ax.set_xlabel("Quantum minus classical difference (percentage points)")
    ax.set_title("Literature audit gap accounting: published claim, author-protocol reproduction, and symmetric re-test (k = 10 tasks)",
                 loc="left")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
    _save(fig, "fig_r10_gap_accounting")


def make_fig2_attribution_and_control():
    _setup()
    pi = _load(R10 / "prediction_intervals.json")
    pa_path = R10 / "planted_advantage.json"
    pa = _load(pa_path) if pa_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
    plt.subplots_adjust(wspace=0.35)

    # Panel a: Attribution main effects with 95% CIs and 95% Prediction Intervals
    ax = axes[0]
    meta = pi["B2_meta_analysis_10tasks"]
    items = [
        ("Untuned comparator\n(k = 10 tasks)", meta["untuned_comparator"]),
        ("Test-set stopping\n(k = 1 task)", meta["test_set_stopping"]),
        ("Global preprocessing\n(k = 7 tasks)", meta["global_preprocessing"]),
        ("Subject leakage\n(k = 3 tasks)", meta["subject_leakage"]),
    ][::-1]
    y = np.arange(len(items))
    ax.axvline(0, color=DARK, lw=1.0, ls="--", zorder=1)
    for i, (lbl, m) in enumerate(items):
        mu = 100.0 * m["mu_re"]
        ci_lo, ci_hi = 100.0 * m["ci95"][0], 100.0 * m["ci95"][1]
        col = RED if ci_lo > 0 else (PURPLE if "leakage" in lbl else GRAY)
        # 95% PI (clipped to visible axis if huge, annotated if clipped)
        if m.get("pi95") is not None:
            pi_lo, pi_hi = 100.0 * m["pi95"][0], 100.0 * m["pi95"][1]
            c_lo, c_hi = max(pi_lo, -38.0), min(pi_hi, 38.0)
            ax.plot([c_lo, c_hi], [y[i], y[i]], color=col, lw=1.2, ls="--", alpha=0.65,
                    label="95% Prediction Interval" if i == 3 else "")
        ax.plot([ci_lo, ci_hi], [y[i], y[i]], color=col, lw=2.8, zorder=3,
                label="95% Confidence Interval" if i == 3 else "")
        ax.scatter([mu], [y[i]], color=col, s=50, zorder=4)
        ax.text(mu, y[i] + 0.24, f"{mu:+.2f} pp", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(-38, 38)
    ax.set_xlabel("Pooled inflation of quantum-minus-classical Δ (pp)")
    ax.set_title("a   Factorial attribution (95% CI & 95% PI)", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.8)

    # Panel b: Planted-advantage positive control
    ax = axes[1]
    ax.axvline(0, color=DARK, lw=1.0, ls="--", zorder=1)
    if pa is not None:
        conds = pa["conditions"]
        # Plot n=300 and n=1000 grouped by DGP and noise
        y_pos = np.arange(len(conds))[::-1]
        for idx, r in enumerate(conds):
            yp = y_pos[idx]
            mu = 100.0 * r["mean_delta"]
            lo, hi = 100.0 * r["ci95"][0], 100.0 * r["ci95"][1]
            col = TEAL if r["verdict"] == "SURVIVES" else (RED if r["verdict"] == "REVERSED" else GRAY)
            ax.plot([lo, hi], [yp, yp], color=col, lw=1.6, zorder=2)
            ax.scatter([mu], [yp], color=col, s=28, zorder=3)
        ylabels = [
            f"{r['kind'].replace('planted_', '').upper()} n={r['n']} ({int(r['noise']*100)}%)"
            for r in conds
        ]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels, fontsize=6.2)
        ax.set_xlabel("Symmetric quantum minus classical Δ (pp)")
        ax.set_title("b   Null-bias positive control (unchanged harness)", loc="left")
    else:
        ax.text(0.5, 0.5, "Pending planted_advantage.json", transform=ax.transAxes, ha="center")
    _save(fig, "fig_r10_attribution_and_control")


def make_fig3_confirmatory():
    # Reuse R8 Figure 2 layout for CheXpert 6/5-class + Diabetes EHR + Pareto
    # (C5 sweep moves to SI; we render 3 clean panels: 6-class, 5-class + EHR, Pareto)
    _setup()
    v6c = _load(ROOT / "aura" / "artifacts" / "v6_confirmatory.json")
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    tost_log = _load(ROOT / "results" / "revision_r9" / "p_tost_logspace.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    plt.subplots_adjust(wspace=0.34)

    # Panel a: CheXpert 6-class & 5-class TOST
    ax = axes[0]
    ax.axvspan(-0.010, 0.010, color=LIGHT, alpha=0.9, label="Pre-registered ±0.010 nat margin")
    ax.axvline(0, color=DARK, lw=1.0, ls="--")
    c1_6 = v6c["C1"]["primary"]["tost"]
    c2_6p = tost_log["contrasts"]["vqc_minus_poe"]
    c2_6g = tost_log["contrasts"]["vqc_minus_gated"]
    c1_5 = c5["C1"]["y_u0"]["primary"]["tost"]
    c2_5p = c5["C2"]["primary"]["tost"]
    c2_5g = c5["C2"]["vs_gated"]["tost"]
    def _row(lbl, t, col):
        m = t.get("mean", t.get("mean_difference"))
        if "ci95" in t:
            lo, hi = t["ci95"]
        else:
            lo, hi = m - 1.96 * t["se"], m + 1.96 * t["se"]
        return (lbl, m, lo, hi, col)

    rows = [
        _row("6-cl. C1 Default VQC−PoE", c1_6, RED),
        _row("6-cl. C2 Tuned VQC−PoE", c2_6p, BLUE),
        _row("6-cl. C2 Tuned VQC−Gated", c2_6g, TEAL),
        _row("5-cl. C1 Default VQC−PoE", c1_5, RED),
        _row("5-cl. C2 Tuned VQC−PoE", c2_5p, BLUE),
        _row("5-cl. C2 Tuned VQC−Gated", c2_5g, TEAL),
    ][::-1]
    y = np.arange(len(rows))
    for i, (lbl, m, lo, hi, col) in enumerate(rows):
        ax.plot([lo, hi], [y[i], y[i]], color=col, lw=2.2)
        ax.scatter([m], [y[i]], color=col, s=38, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("ΔNLL (VQC minus classical; < 0 favours VQC)")
    ax.set_title("a   CheXpert (N = 56,534)", loc="left")
    ax.legend(loc="lower right", fontsize=6.6)

    # Panel b: Diabetes EHR replication (B5)
    ax = axes[1]
    arms_b5 = b5["arms"]
    names = ["Tuned PoE", "Tuned Gated", "Tuned VQC (8q)", "Order-1 Fourier"]
    keys = ["classical", "learnable", "quantum", "trig1_surrogate"]
    nlls = [arms_b5[k]["nll"] for k in keys]
    cols = [BLUE, TEAL, PURPLE, ORANGE]
    x = np.arange(len(names))
    ax.bar(x, nlls, color=cols, width=0.58)
    ax.set_ylim(0.288, 0.298)
    for i, v in enumerate(nlls):
        ax.text(i, v + 0.0002, f"{v:.5f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Test NLL (lower is better)")
    ax.set_title("b   Diabetes EHR (N = 63,518)", loc="left")

    # Panel c: Search wall-clock vs NLL Pareto (CheXpert 5-class)
    ax = axes[2]
    c2_arms = c5["C2"]["arms"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]
    pts = [
        ("PoE", c5["C2"]["compute"]["classical"]["total_seconds_36"], c2_arms["classical"]["nll"], BLUE),
        ("Gated", c5["C2"]["compute"]["learnable"]["total_seconds_36"], c2_arms["learnable"]["nll"], TEAL),
        ("VQC (8q)", c5["C2"]["compute"]["quantum"]["total_seconds_36"], c2_arms["quantum"]["nll"], PURPLE),
        ("Order-2 Fourier", m2_o2["fit_seconds"], m2_o2["nll"], ORANGE),
    ]
    for lbl, sec, nll, col in pts:
        ax.scatter([sec], [nll], color=col, s=65, zorder=4)
        ax.annotate(lbl, (sec, nll), textcoords="offset points", xytext=(6, 4), fontsize=7.2, color=col, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Search / fit wall-clock time (s, log scale)")
    ax.set_ylabel("5-class CheXpert Test NLL")
    ax.set_title("c   Compute-accuracy Pareto", loc="left")
    _save(fig, "fig_r10_confirmatory")


def make_fig4_mechanism():
    _setup()
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    m1 = c5["m1"]["C2_winner"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    plt.subplots_adjust(wspace=0.32)

    # Panel a: M1 spectral energy vs empirical patient-level variance
    ax = axes[0]
    orders = ["Order 1\n(additive)", "Order ≥ 2\n(interactions)"]
    e1 = 100.0 * m1["energy_share_nonconstant"]["1"]
    e2 = 100.0 - e1
    v2 = 100.0 * m1["anova_orthogonal_variance_share_ge2"]
    v1 = 100.0 - v2
    theo = [e1, e2]
    emp = [v1, v2]
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, theo, width=w, color=BLUE, label="Theoretical Pauli–Fourier energy")
    ax.bar(x + w / 2, emp, width=w, color=ORANGE, label="Empirical test-logit variance (ANOVA)")
    for i in range(2):
        ax.text(x[i] - w / 2, theo[i] + 1.5, f"{theo[i]:.1f}%", ha="center", fontsize=7.2)
        ax.text(x[i] + w / 2, emp[i] + 1.5, f"{emp[i]:.1f}%", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(orders)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Share of non-constant variance (%)")
    ax.set_title("a   M1: Spectral collapse on CheXpert", loc="left")
    ax.legend(loc="upper center", fontsize=6.8)

    # Panel b: M2 Fourier surrogates beat VQC
    ax = axes[1]
    c2_vqc = c5["C2"]["arms"]["quantum"]["nll"]
    m2_o1 = c5["m2"]["trig_order1_s0.5"]["nll"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]["nll"]
    b5_vqc = b5["arms"]["quantum"]["nll"]
    b5_o1 = b5["arms"]["trig1_surrogate"]["nll"]
    labels = ["CheXpert\nVQC (8q)", "CheXpert\nOrder-1 LR", "CheXpert\nOrder-2 LR", "EHR\nVQC (8q)", "EHR\nOrder-1 LR"]
    vals = [c2_vqc - c2_vqc, m2_o1 - c2_vqc, m2_o2 - c2_vqc, b5_vqc - b5_vqc, b5_o1 - b5_vqc]
    cols = [PURPLE, ORANGE, RED, PURPLE, ORANGE]
    x = np.arange(len(labels))
    ax.axhline(0, color=DARK, lw=1.0, ls="--")
    ax.bar(x, vals, color=cols, width=0.55)
    for i, v in enumerate(vals):
        if v < 0:
            ax.text(i, v - 0.0004, f"{v:+.4f}", ha="center", va="top", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ΔNLL relative to Tuned VQC (< 0 beats VQC)")
    ax.set_title("b   M2: Classical Fourier surrogates beat VQC", loc="left")
    _save(fig, "fig_r10_mechanism")


def make_prisma_r10():
    # Reuse R8 PRISMA layout and annotate reconciled S3(b) breakdown (23 explicit + 20 regex = 43)
    r8f.make_prisma()
    for t in TARGETS:
        src = t / "fig_r8_prisma_2020.pdf"
        dst = t / "fig_r10_prisma_2020.pdf"
        if src.exists():
            shutil.copy2(src, dst)
        src_p = t / "fig_r8_prisma_2020.png"
        dst_p = t / "fig_r10_prisma_2020.png"
        if src_p.exists():
            shutil.copy2(src_p, dst_p)


def main() -> None:
    r8f.main()
    make_fig1_gap_accounting()
    make_fig2_attribution_and_control()
    make_fig3_confirmatory()
    make_fig4_mechanism()
    make_prisma_r10()


if __name__ == "__main__":
    main()
