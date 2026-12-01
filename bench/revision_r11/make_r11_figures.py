"""Revision R11 — Publication-Grade Figures Generator (4 Main Figures + PRISMA SI Figure).

Fixes all R11-17 presentation issues:
  - Fig. 1: 3 distinct fidelity markers; % explained (E/S) annotated only where defined
  - Fig. 2a: No label overlapping title; no PI drawn for k<4 (leakage k=3, stopping k=1)
  - Fig. 2b: Adds planted-VQC oracle points alongside trained VQC, PQK, and GBM
  - Fig. 3b: Replaces truncated-axis bar chart with dot plot of delta-NLL vs Tuned PoE (with 95% CI)
  - Fig. 4b: Removes empty zero-height VQC bars; fixes overlapping -0.0066 label
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench.revision_r6.paths import MS, ROOT
from bench.revision_r8 import make_r8_figures as r8f

R13 = ROOT / "results" / "revision_r13"
R11 = ROOT / "results" / "revision_r11"
R10 = ROOT / "results" / "revision_r10"
R8 = ROOT / "results" / "revision_r8"
R7 = ROOT / "results" / "revision_r7"
R9 = ROOT / "results" / "revision_r9"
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
    gap = _load(R11 / "gap_accounting_v2.json")
    tasks = gap["tasks"][::-1]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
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

    seen_labels = set()
    for i, t in enumerate(tasks):
        pub = 100.0 * t["published_delta"]
        rep = 100.0 * t["headline_author_delta"]
        rep_lo, rep_hi = 100.0 * t["headline_author_ci95"][0], 100.0 * t["headline_author_ci95"][1]
        sym = 100.0 * t["headline_symmetric_delta"]
        sym_lo, sym_hi = 100.0 * t["headline_symmetric_ci95"][0], 100.0 * t["headline_symmetric_ci95"][1]

        col_sym = RED if t["verdict_3way"] == "Reversed" else (ORANGE if "excluded" in t["verdict_3way"] else GRAY)
        lbl_sym = "Symmetric re-test (95% NB CI)" if "sym" not in seen_labels else ""
        seen_labels.add("sym")
        ax.plot([sym_lo, sym_hi], [y[i] - 0.16, y[i] - 0.16], color=col_sym, lw=1.8, zorder=2)
        ax.scatter([sym], [y[i] - 0.16], color=col_sym, s=36, zorder=4, label=lbl_sym)

        fst = t["fidelity_status"]
        if fst == "Reproduced":
            m_rep, c_rep, leg_key, leg_txt = "s", TEAL, "rep", "Author protocol: Reproduced"
        elif fst == "Direction reproduced, magnitude differs":
            m_rep, c_rep, leg_key, leg_txt = "^", ORANGE, "dir", "Author protocol: Dir. reprod., mag. differs"
        else:
            m_rep, c_rep, leg_key, leg_txt = "X", GRAY, "not", "Author protocol: Not reproduced"
        lbl_rep = leg_txt if leg_key not in seen_labels else ""
        seen_labels.add(leg_key)
        ax.plot([rep_lo, rep_hi], [y[i] + 0.16, y[i] + 0.16], color=c_rep, lw=1.4, ls=":", zorder=2)
        ax.scatter([rep], [y[i] + 0.16], color=c_rep, marker=m_rep, s=42, zorder=4, label=lbl_rep)

        if t["task_key"] != "eeg_qsvm":
            lbl_pub = "Published claim" if "pub" not in seen_labels else ""
            seen_labels.add("pub")
            ax.scatter([pub], [y[i] + 0.16], marker="D", color=BLUE, s=28, zorder=5, label=lbl_pub)

        if t["qualifies_for_causal_attribution"] and t["pct_S_explained_by_main_effects"] is not None:
            if t["pct_S_explained_by_main_effects"] < 0:
                ann = f"3-way inter. ({t['interaction_sum_I']*100:+.0f} pp)"
            else:
                ann = f"E/S = {t['pct_S_explained_by_main_effects']:.0f}%"
            ann_col = DARK
            fw = "bold"
        else:
            ann = "Not reprod. (n/a)"
            ann_col = GRAY
            fw = "normal"
        ax.text(32.5, y[i], ann, va="center", ha="left", fontsize=7.0, color=ann_col, fontweight=fw)

    ax.set_yticks(y)
    ax.set_yticklabels([short_lbl[t["task_key"]] for t in tasks])
    ax.set_xlim(-35, 31.5)
    ax.set_ylim(-0.7, len(tasks) - 0.3)
    ax.set_xlabel("Quantum minus classical difference (percentage points)")
    ax.set_title("Literature audit gap accounting: published claim, author-protocol reproduction, and symmetric re-test (k = 10 tasks)",
                 loc="left", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)
    _save(fig, "fig_r10_gap_accounting")


def make_fig2_attribution_and_control():
    _setup()
    pi = _load(R13 / "attribution_v3.json")
    pa = _load(R10 / "planted_advantage.json")
    ora = _load(R11 / "planted_vqc_oracle.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.05, 1.20]})
    plt.subplots_adjust(wspace=0.38)

    # Panel a: Attribution main effects with 95% CIs and 95% Prediction Intervals (k >= 4 only)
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
        if m.get("pi95") is not None:
            pi_lo, pi_hi = 100.0 * m["pi95"][0], 100.0 * m["pi95"][1]
            c_lo, c_hi = max(pi_lo, -38.0), min(pi_hi, 38.0)
            ax.plot([c_lo, c_hi], [y[i], y[i]], color=col, lw=1.2, ls="--", alpha=0.65,
                    label="95% Prediction Interval (k >= 4)" if i == 3 else "")
        else:
            ax.text(mu, y[i] - 0.24, f"PI n/a (k={m['k_studies']})", ha="center", va="top",
                    fontsize=6.2, color=GRAY, style="italic")
        ax.plot([ci_lo, ci_hi], [y[i], y[i]], color=col, lw=2.8, zorder=3,
                label="95% Confidence Interval" if i == 3 else "")
        ax.scatter([mu], [y[i]], color=col, s=50, zorder=4)
        ax.text(mu, y[i] + 0.22, f"{mu:+.2f} pp", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(-54, 42)
    ax.set_ylim(-0.75, 3.85)
    ax.set_xlabel("Pooled inflation of quantum-minus-classical Δ (pp)")
    ax.set_title("a   Factorial attribution (95% CI & 95% PI)", loc="left", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.4)

    # Panel b: Planted-advantage positive control + VQC oracle arm
    ax = axes[1]
    ax.axvline(0, color=DARK, lw=1.0, ls="--", zorder=1)
    conds = pa["conditions"]
    ora_map = {(r["n"], round(r["noise"], 2)): r for r in ora["conditions"]}
    y_pos = np.arange(len(conds))[::-1]
    seen_b = set()
    for idx, r in enumerate(conds):
        yp = y_pos[idx]
        mu = 100.0 * r["mean_delta"]
        lo, hi = 100.0 * r["ci95"][0], 100.0 * r["ci95"][1]
        col = TEAL if r["verdict"] == "SURVIVES" else (RED if r["verdict"] == "REVERSED" else GRAY)
        lbl_tr = None
        if r["verdict"] == "SURVIVES" and "surv" not in seen_b:
            lbl_tr = "Trained arm: Survives (PQK)"
            seen_b.add("surv")
        elif r["verdict"] == "REVERSED" and "rev" not in seen_b:
            lbl_tr = "Trained arm: Reversed (GBM)"
            seen_b.add("rev")
        elif r["verdict"] == "NOT SUPPORTED" and "ns" not in seen_b:
            lbl_tr = "Trained arm: Not supported (VQC)"
            seen_b.add("ns")
        ax.plot([lo, hi], [yp, yp], color=col, lw=1.6, zorder=2)
        ax.scatter([mu], [yp], color=col, s=28, zorder=3, label=lbl_tr)

        if r["kind"] == "planted_vqc":
            o = ora_map[(r["n"], round(r["noise"], 2))]
            omu = 100.0 * o["oracle_minus_classical"]
            olo, ohi = 100.0 * o["oracle_minus_classical_ci95"][0], 100.0 * o["oracle_minus_classical_ci95"][1]
            lbl_o = "Oracle VQC (true params)" if "ora" not in seen_b else None
            seen_b.add("ora")
            ax.plot([olo, ohi], [yp + 0.18, yp + 0.18], color=BLUE, lw=1.2, ls=":", zorder=2)
            ax.scatter([omu], [yp + 0.18], color=BLUE, marker="D", s=24, zorder=4, label=lbl_o)

    ylabels = [
        f"{r['kind'].replace('planted_', '').upper()} n={r['n']} ({int(r['noise']*100)}%)"
        for r in conds
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels, fontsize=6.2)
    ax.set_ylim(-3.8, len(conds) - 0.3)
    ax.set_xlabel("Symmetric quantum minus classical Δ (pp)")
    ax.set_title("b   Null-bias positive control & VQC oracle", loc="left", pad=12)
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=6.1, ncol=2)
    _save(fig, "fig_r10_attribution_and_control")


def make_fig3_confirmatory():
    _setup()
    v6c = _load(ROOT / "aura" / "artifacts" / "v6_confirmatory.json")
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    tost_log = _load(R9 / "p_tost_logspace.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4))
    plt.subplots_adjust(wspace=0.36)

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
        _row("6-cl. Default VQC−PoE", c1_6, RED),
        _row("6-cl. Tuned VQC−PoE", c2_6p, BLUE),
        _row("6-cl. Tuned VQC−Gated", c2_6g, TEAL),
        _row("5-cl. Default VQC−PoE", c1_5, RED),
        _row("5-cl. Tuned VQC−PoE", c2_5p, BLUE),
        _row("5-cl. Tuned VQC−Gated", c2_5g, TEAL),
    ][::-1]
    y = np.arange(len(rows))
    for i, (lbl, m, lo, hi, col) in enumerate(rows):
        ax.plot([lo, hi], [y[i], y[i]], color=col, lw=2.2)
        ax.scatter([m], [y[i]], color=col, s=38, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("ΔNLL (VQC minus classical; < 0 favours VQC)")
    ax.set_title("a   CheXpert (N = 56,534)", loc="left")
    ax.legend(loc="lower right", fontsize=6.5)

    # Panel b: Diabetes EHR replication (dot plot of delta-NLL vs Tuned PoE with 95% CIs, no truncated bars)
    ax = axes[1]
    ax.axvspan(-0.010, 0.010, color=LIGHT, alpha=0.9, label="±0.010 nat margin")
    ax.axvline(0, color=DARK, lw=1.0, ls="--")
    arms_b5 = b5["arms"]
    poe_nll = arms_b5["classical"]["nll"]
    c_vq = b5["contrasts"]["vqc_vs_poe"]
    c_vg = b5["contrasts"]["vqc_vs_gated"]
    c_vt = b5["contrasts"]["vqc_vs_trig1"]
    # Express each arm relative to Tuned PoE (delta = arm - PoE; < 0 beats PoE)
    d_gated = c_vq["mean"] - c_vg["mean"]
    d_vqc = c_vq["mean"]
    d_trig = c_vq["mean"] - c_vt["mean"]
    se_vqc = c_vq["se"]
    se_trig = c_vt["se"]
    se_gated = c_vg["se"]
    b5_rows = [
        ("Tuned Gated − PoE", d_gated, d_gated - 1.96 * se_gated, d_gated + 1.96 * se_gated, TEAL),
        ("Tuned VQC (8q) − PoE", d_vqc, d_vqc - 1.96 * se_vqc, d_vqc + 1.96 * se_vqc, PURPLE),
        ("Order-1 Fourier − PoE", d_trig, d_trig - 1.96 * se_trig, d_trig + 1.96 * se_trig, ORANGE),
    ][::-1]
    yb = np.arange(len(b5_rows))
    for i, (lbl, m, lo, hi, col) in enumerate(b5_rows):
        ax.plot([lo, hi], [yb[i], yb[i]], color=col, lw=2.2)
        ax.scatter([m], [yb[i]], color=col, s=46, zorder=4)
        ax.text(m, yb[i] + 0.18, f"{m:+.5f}", ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in b5_rows])
    ax.set_xlim(-0.0025, 0.0025)
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlabel(f"ΔNLL vs Tuned PoE ({poe_nll:.5f} nats; < 0 better)")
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
    ax.set_xlim(5, 30000)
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
    plt.subplots_adjust(wspace=0.34)

    # Panel a: Spectral collapse on CheXpert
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
    ax.set_ylim(0, 128)
    ax.set_ylabel("Share of non-constant variance (%)")
    ax.set_title("a   Spectral collapse on CheXpert", loc="left")
    ax.legend(loc="upper center", fontsize=6.8)

    # Panel b: Classical Fourier surrogates beat VQC (no empty VQC bars, no overlapping -0.0066 label)
    ax = axes[1]
    c2_vqc = c5["C2"]["arms"]["quantum"]["nll"]
    m2_o1 = c5["m2"]["trig_order1_s0.5"]["nll"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]["nll"]
    b5_vqc = b5["arms"]["quantum"]["nll"]
    b5_o1 = b5["arms"]["trig1_surrogate"]["nll"]
    labels = ["CheXpert\nOrder-1 LR", "CheXpert\nOrder-2 LR", "EHR\nOrder-1 LR"]
    vals = [m2_o1 - c2_vqc, m2_o2 - c2_vqc, b5_o1 - b5_vqc]
    cols = [ORANGE, RED, ORANGE]
    x = np.arange(len(labels))
    ax.axhline(0, color=DARK, lw=1.0, ls="--")
    ax.bar(x, vals, color=cols, width=0.50)
    for i, v in enumerate(vals):
        ax.text(i, v - 0.00035, f"{v:+.4f}", ha="center", va="top", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.0082, 0.0010)
    ax.set_ylabel("ΔNLL relative to Tuned VQC (< 0 beats VQC)")
    ax.set_title("b   Classical Fourier surrogates beat VQC", loc="left")
    _save(fig, "fig_r10_mechanism")


def make_prisma_r11():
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
    make_prisma_r11()


if __name__ == "__main__":
    main()
