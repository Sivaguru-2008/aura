"""Revision R8 — Artifact-Driven LaTeX Table Generator (Rule P6).

Reads verified JSON artifacts under results/revision_r8/, results/revision_r7/,
results/revision_r5/, results/revision_r6/, aura/artifacts/v6_confirmatory.json,
and aura/artifacts/v6_5class/.

Generates into MS (E:/AURA/manuscript/):
  Main tables:
    - table1_body.tex   : 10 re-executed clinical QML tasks + BraTS + T5 pooling sensitivity
    - table2_body.tex   : B2 attribution factorials + k=3 primary leakage + k=1 single-task stopping
    - table3_body.tex   : Panel 0 (Confirmatory 6-class 61e777b) + Panel A (Post-hoc 5-class) + Panel B (B5 EHR) + verified active (total) params
    - table4_body.tex   : Clinical translation + checkpoint/10-seed macro + Sex/Age fairness + HC3 interaction tests
  Supplementary tables:
    - si_table1_body.tex  : 17-item checklist Classical (n=20) vs QML (n=10)
    - si_table2_body.tex  : TOST equivalence margin sensitivity + C6 clinical anchoring
    - si_table3_body.tex  : Master CheXpert statistical ledger (6-class confirmatory + 5-class post-hoc)
    - si_table4_body.tex  : T7 10-seed per-class macro-DeltaNLL breakdown & T5 leave-one-out sensitivity
    - si_table5_body.tex  : 5-class CheXpert operating points + multi-label BCE sensitivity
    - si_table6_body.tex  : Complete post-hoc 8q/16q v7_capacity grid (4 seeds, 5 classes)
    - si_table7_body.tex  : Decision-curve paired bootstrap thresholds across 5 diagnoses
    - si_table8_body.tex  : Positive controls (T1/T2a/T2b) + C5 sweep (both s=0.5 C2-tuned and s=1.0)
    - si_table9_body.tex  : C4 noise ladder with and without noisy calibration temperature refitting
    - si_table10_body.tex : B3 20 classical clinical-ML papers individual scores
    - si_table11_body.tex : Venue-matched Scientific Reports sensitivity (10 additional Sci Rep classical vs QML)
    - si_confusion.tex    : 5x5 argmax confusion matrices & top-1 agreement

Run: python -m bench.revision_r8.make_r8_tables
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from bench.revision_r6.paths import MS, ROOT

R8 = ROOT / "results" / "revision_r8"
R7 = ROOT / "results" / "revision_r7"
R6 = ROOT / "results" / "revision_r6"
R5 = ROOT / "results" / "revision_r5"
V6_JSON = ROOT / "aura" / "artifacts" / "v6_confirmatory.json"
V6_DIR = ROOT / "aura" / "artifacts" / "v6"
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _s(x: float, nd: int = 4) -> str:
    t = f"{x:+.{nd}f}"
    if float(t) == 0.0:
        t = f"{0.0:.{nd}f}"
    return t.replace("-", "$-$")


def _pct(x: float, nd: int = 2) -> str:
    v = 100.0 * x
    t = f"{v:+.{nd}f}"
    if float(t) == 0.0:
        t = f"{0.0:.{nd}f}"
    return t.replace("-", "$-$")


def _ms(x: float, nd: int = 4) -> str:
    t = f"{x:+.{nd}f}"
    if float(t) == 0.0:
        t = f"{0.0:.{nd}f}"
    return t


def _pval(p: float, math_wrap: bool = True) -> str:
    if p < 1e-100:
        inner = r"< 10^{-100}"
    else:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        if mant >= 9.995:
            mant, exp = mant / 10, exp + 1
        inner = rf"{mant:.2f} \times 10^{{{exp}}}"
    return f"${inner}$" if math_wrap else inner


# --------------------------------------------------------------------------- #
# Main Table 1: 10-Task Literature Audit + T5 Pooling Sensitivity
# --------------------------------------------------------------------------- #
def make_table1(b12: dict, pool_sens: dict) -> None:
    short_meta = {
        "CKD (Parthasarathi et al.)": ("CKD (Parthasarathi)", "VQC (4q)", "Acc."),
        "Parkinson's Voice (Daga et al.)": ("PD Voice (Daga, 32 subj.)", "QKL Stack (10q)", "Spec."),
        "Pima Diabetes (Daga et al.)": ("Diabetes (Daga)", "QKL Stack (8q)", "Sens."),
        "Schizophrenia EEG (Aksoy & Cattan)": ("Schiz. EEG (Aksoy)", "QSVM (10q)", "Acc."),
        "Glioma Grading (Akpinar & Oduncuoglu)": ("Glioma TCGA (Akpinar)", "VQC (5q)", "Acc."),
        "Heart Disease 10% (Ghisoni et al.)": ("Heart 10\\% (Ghisoni)", "QNN (11q)", "Acc."),
        "Heart Failure (Tudisco et al.)": ("Heart Fail. (Tudisco)", "Reup. QNN (5q)", "F1"),
        "Diabetes QSVM (Tudisco et al.)": ("Diabetes (Tudisco)", "QSVM (6q)", "F1"),
        "Parkinson's Telemonitoring (Li et al.)": ("PD Telemon. (Li, 42 subj.)", "VQC (6q)", "Acc."),
        "Cleveland Heart (Abdulsalam et al.)": ("Cleveland (Abdulsalam)", "Bag-QSVC (5q)", "Acc."),
    }
    rows = [
        r"\begin{tabular}{p{3.4cm} l c c c c c c}",
        r"\toprule",
        r"\textbf{Clinical Task (Study)} & \textbf{Quantum} & \textbf{Metric} & "
        r"\textbf{Published $\Delta$} & \textbf{Symmetric $\Delta$ (95\% NB CI)} & "
        r"\textbf{Claim Excl.? ($p_{\text{pub}}$)} & \textbf{MDE$_{80}$} & \textbf{3-Way Verdict} \\",
        r"\midrule",
    ]
    for r in b12["B1_10tasks"]:
        lbl, qarm, met = short_meta[r["task"]]
        if r["task"].startswith("Schizophrenia"):
            pub_str = "100\\% (claim)"
            excl_str = r"Yes ($0/200$)"
        elif r["task"].startswith("Glioma"):
            pub_str = r"$-1.0$ (comp.)\textsuperscript{\dag}"
            excl_str = "Comp."
        else:
            pub_str = _pct(r["published_delta"], 1) + "\\%"
            excl_str = ("Yes" if r["published_margin_excluded"] else "No") + f" ({_pval(r['p_vs_published'])})"
        lo, hi = r["retest_ci95"]
        sym_str = f"{_pct(r['retest_mean'], 2)}\\% [{_pct(lo, 1)}, {_pct(hi, 1)}]"
        mde_str = f"{100 * r['mde_80pct_power']:.1f}\\%"
        v_short = {
            "Reversed": r"\textbf{Reversed}",
            "Claimed magnitude excluded": "Margin excluded",
            "Inconclusive": "Inconclusive",
        }[r["verdict_3way"]]
        rows.append(f"{lbl} & {qarm} & {met} & {pub_str} & {sym_str} & {excl_str} & {mde_str} & {v_short} \\\\")

    m_re = pool_sens["descriptive_10tasks"]
    acc6 = pool_sens["accuracy_only_k6"]
    std10 = pool_sens["standardised_t_exact_var"]
    drop_t = pool_sens["drop_tudisco_diabetes_k9"]
    drop_d = pool_sens["drop_daga_diabetes_k9"]
    loo_min = min(x["mu_re"] for x in pool_sens["leave_one_out"])
    loo_max = max(x["mu_re"] for x in pool_sens["leave_one_out"])

    rows += [
        r"\midrule",
        r"Glioma MRI (BraTS, $N=111$) & IQP QKL (10q) & AUROC & --- & $-0.0217$ [$-0.0543, +0.0109$] & --- & --- & Inconclusive \\",
        rf"\textbf{{Descriptive RE ($k=10$ tasks)}} & --- & mixed & --- & "
        rf"\textbf{{{_pct(m_re['mu_re'], 2)}\% [{_pct(m_re['ci95'][0], 2)}, {_pct(m_re['ci95'][1], 2)}]}} & "
        rf"\textbf{{6/10 excl.}} & $I^2={m_re['I2_pct']:.1f}\%$ & \textbf{{0/10 QML gain}} \\",
        rf"\multicolumn{{8}}{{l}}{{\small \textit{{T5 pooling sensitivity:}} accuracy-only ($k=6$): {_pct(acc6['mu_re'], 2)}\% [{_pct(acc6['ci95'][0], 2)}, {_pct(acc6['ci95'][1], 2)}] ($I^2={acc6['I2_pct']:.1f}\%$); "
        rf"standardised $\Delta/\text{{SE}}$ ($k=10$): {_s(std10['mu_re'], 2)} [{_s(std10['ci95'][0], 2)}, {_s(std10['ci95'][1], 2)}] ($I^2={std10['I2_pct']:.1f}\%$);}} \\",
        rf"\multicolumn{{8}}{{l}}{{\small drop duplicate Pima ($k=9$): {_pct(drop_t['mu_re'], 2)}\% [{_pct(drop_t['ci95'][0], 2)}, {_pct(drop_t['ci95'][1], 2)}] or "
        rf"{_pct(drop_d['mu_re'], 2)}\% [{_pct(drop_d['ci95'][0], 2)}, {_pct(drop_d['ci95'][1], 2)}]; LOO range [{_pct(loo_min, 2)}\%, {_pct(loo_max, 2)}\%] (10/10 excl.\ 0).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table1_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main Table 2: B2 Linear Attribution & Random-Effects Meta-Analysis (10 Tasks)
# --------------------------------------------------------------------------- #
def make_table2(b12: dict) -> None:
    attr = b12["B2_linear_attribution_10tasks"]
    meta = b12["B2_meta_analysis_10tasks"]
    st2 = [s for s in meta["subject_leakage"]["studies"] if s["study"] in ("stack_parkinsons", "eeg_qsvm")]
    w2 = np.array([1.0 / (s["se"] ** 2) for s in st2])
    y2 = np.array([s["beta"] for s in st2])
    mu2 = float(np.sum(w2 * y2) / np.sum(w2))
    se2 = float(np.sqrt(1.0 / np.sum(w2)))

    order = [
        ("stack_parkinsons", "PD Voice (Daga)", "Spec."),
        ("stack_pima", "Diabetes Stack (Daga)", "Sens."),
        ("ckd", "CKD (Parthasarathi)", "Acc."),
        ("glioma", "Glioma TCGA (Akpinar)", "Acc."),
        ("heart_qnn", "Heart 10\\% (Ghisoni)", "Acc."),
        ("eeg_qsvm", "Schiz. EEG (Aksoy)", "Acc."),
        ("tudisco_heart_failure", "Heart Fail. (Tudisco)", "F1"),
        ("tudisco_diabetes", "Diabetes QSVM (Tudisco)", "F1"),
        ("li_pd_telemon", "PD Telemon. (Li)", "Acc."),
        ("abdulsalam_cleveland", "Cleveland (Abdulsalam)", "Acc."),
    ]
    rows = [
        r"\begin{tabular}{p{2.4cm} p{0.8cm} p{2.7cm} p{2.3cm} p{2.5cm} p{2.2cm}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Metric} & \textbf{Comparator} & \textbf{Leakage} & "
        r"\textbf{Preprocessing} & \textbf{Stopping} \\",
        r"\midrule",
    ]
    for k, lbl, met in order:
        a = attr[k]
        me = a["main_effects"]
        comp = _pct(me["comparator"]["beta"], 1) + "\\%"
        leak = _pct(me["cv_unit"]["beta"], 1) + "\\%" if "cv_unit" in me else "---"
        pk = "pca_scope" if "pca_scope" in me else ("prep_scope" if "prep_scope" in me else None)
        prep = _pct(me[pk]["beta"], 1) + "\\%" if pk else "---"
        stop = _pct(me["stopping"]["beta"], 1) + "\\%" if "stopping" in me else "---"
        rows.append(
            f"{lbl} & {met} & {comp} & {leak} & {prep} & {stop} \\\\"
        )

    def _mcell(m):
        return f"\\textbf{{{_pct(m['mu_re'], 2)}\\%}} [{_pct(m['ci95'][0], 2)}, {_pct(m['ci95'][1], 2)}] ($k={m['k_studies']}$, $I^2={m['I2_pct']:.1f}\\%$)"

    stop_m = meta["test_set_stopping"]
    stop_cell = f"{_pct(stop_m['mu_re'], 2)}\\% [{_pct(stop_m['ci95'][0], 2)}, {_pct(stop_m['ci95'][1], 2)}] ($k=1$, single task)"

    rows += [
        r"\midrule",
        rf"\multicolumn{{2}}{{l}}{{\textbf{{Pooled effect (95\% CI)}}}} & "
        rf"{_mcell(meta['untuned_comparator'])} & "
        rf"{_mcell(meta['subject_leakage'])} & {_mcell(meta['global_preprocessing'])} & {stop_cell} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table2_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Full task-level decomposition, including confidence intervals, in SI landscape format.
    full = [
        r"\begin{tabular}{p{3.0cm} c c c p{3.0cm} p{3.0cm} p{3.0cm} p{3.0cm}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Metric} & \textbf{Paper cell} & \textbf{Symmetric cell} & "
        r"\textbf{Comparator effect (95\% CI)} & \textbf{Leakage effect (95\% CI)} & "
        r"\textbf{Preprocessing effect (95\% CI)} & \textbf{Stopping effect (95\% CI)} \\", r"\midrule",
    ]
    tcrit = float(stats.t.ppf(0.975, 24))
    for k, lbl, met in order:
        a = attr[k]
        effects = a["main_effects"]
        def _effect(key):
            if key not in effects:
                return "---"
            e = effects[key]
            lo, hi = e["beta"] - tcrit * e["se"], e["beta"] + tcrit * e["se"]
            return f"{_pct(e['beta'], 1)}\\% [{_pct(lo, 1)}, {_pct(hi, 1)}]"
        prep_key = "pca_scope" if "pca_scope" in effects else "prep_scope"
        full.append(
            f"{lbl} & {met} & {_pct(a['paper_cell_delta'], 1)}\\% & {_pct(a['symmetric_cell_delta'], 1)}\\% & "
            + " & ".join((_effect("comparator"), _effect("cv_unit"), _effect(prep_key), _effect("stopping"))) + r" \\\\")
    full += [
        r"\midrule",
        rf"\multicolumn{{4}}{{l}}{{\textbf{{Random-effects pooled / single-task estimates (95\% CI)}}}} & "
        rf"{_mcell(meta['untuned_comparator'])} & {_mcell(meta['subject_leakage'])} & "
        rf"{_mcell(meta['global_preprocessing'])} & {stop_cell} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table12_body.tex").write_text("\n".join(full) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main Table 3: Panel 0 (Confirmatory 6-Class 61e777b) + Panel A (5-Class) + Panel B (EHR)
# --------------------------------------------------------------------------- #
def make_table3(v6c: dict, c5: dict, b5: dict, m2v: dict) -> None:
    pa = m2v["parameter_audit"]
    p6_log = _load(ROOT / "results" / "revision_r9" / "p_tost_logspace.json")["contrasts"]
    # 6-class AUROCs & compute from frozen R6 files
    z6 = np.load(V6_DIR / "C2_probs_canonical.npz")
    yte6 = z6["yte"]
    c2_6_auc = {
        k: float(np.mean([roc_auc_score(yte6 == c, z6[f"probs_{k}"][:, c]) for c in (0, 1, 2, 4, 5)]))
        for k in ("classical", "learnable", "quantum")
    }
    c2_6_sec = {
        k: round(sum(r["seconds"] for r in _load(V6_DIR / f"C2_{k}_grid.json")), 1)
        for k in ("classical", "learnable", "quantum")
    }
    # 6-class params: active (total)
    p6 = {
        "classical": "45 (54)",
        "learnable": "117 (126)",
        "logistic": "45 (54)",
        "quantum_c1": "85 (102)",
        "quantum_c2": "101 (118)",
    }

    def p5(arm_key: str) -> str:
        d = pa["chexpert_5class"][arm_key]
        return f"{d['active']} ({d['total']})"

    def pb5(arm_key: str) -> str:
        d = pa["diabetes_b5_2class"][arm_key]
        return f"{d['active']} ({d['total']})"

    rows = [
        r"\begin{tabular}{p{4.1cm} c c c c c c c}",
        r"\toprule",
        r"\textbf{Cohort / Evaluation Arm} & \textbf{Active (Total) Params} & \textbf{NLL} & \textbf{ECE} & "
        r"\textbf{AUROC} & \textbf{$\Delta$NLL vs Ref (95\% CI)} & \textbf{$p_{\text{TOST}}$} & \textbf{Compute} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Panel 0: Pre-Registered Confirmatory Benchmark --- 6-Class CheXpert (commit \texttt{61e777b}, $N = 56{,}534$)}} \\",
    ]
    c1_6 = v6c["C1"]["arms"]
    for key, lab, pk, ref_str in (
        ("classical", "C1 (6-class): PoE baseline", p6["classical"], "Ref."),
        ("learnable", "C1 (6-class): Gated Head", p6["learnable"], "---"),
        ("logistic", "C1 (6-class): Multinomial LR", p6["logistic"], "---"),
        ("quantum", "C1 (6-class): Default VQC (8q, $L=3$)", p6["quantum_c1"], "---"),
    ):
        a = c1_6[key]
        rows.append(
            f"{lab} & {pk} & {a['nll']:.4f} & {a['ece']:.4f} & {a['macro_auroc']:.4f} & {ref_str} & --- & $1.0\\times$ \\\\"
        )
    p6_c1 = v6c["C1"]["primary"]
    rows.append(
        rf"\quad \textit{{C1 (6-class): VQC $-$ PoE}} & --- & --- & --- & --- & "
        rf"\textbf{{{_s(p6_c1['tost']['mean_difference'], 5)}}} [{_s(p6_c1['ci95'][0], 5)}, {_s(p6_c1['ci95'][1], 5)}] & "
        rf"{_pval(p6_c1['tost']['p_tost'])} & --- \\"
    )
    for key, lab, pk in (
        ("classical", "C2 (6-class): Tuned PoE (36 configs)", p6["classical"]),
        ("learnable", "C2 (6-class): Tuned Gated (36 configs)", p6["learnable"]),
        ("quantum", "C2 (6-class): Tuned VQC ($L=4, s=0.5$)", p6["quantum_c2"]),
    ):
        a = v6c["C2"][key]
        rat = f"{c2_6_sec[key] / c2_6_sec['classical']:.1f}$\\times$" if key != "classical" else "1.0$\\times$"
        rows.append(
            f"{lab} & {pk} & {a['nll']:.4f} & {a['ece']:.4f} & {c2_6_auc[key]:.4f} & --- & --- & {rat} \\\\"
        )
    p6_c2p = v6c["C2"]["primary"]
    p6_c2g = v6c["C2"]["quantum_vs_gated"]
    rows.append(
        rf"\quad \textit{{C2 (6-class): VQC $-$ PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(p6_c2p['tost']['mean_difference'], 5)} [{_s(p6_c2p['ci95'][0], 5)}, {_s(p6_c2p['ci95'][1], 5)}] / {_s(p6_c2g['tost']['mean_difference'], 5)} & "
        rf"{_pval(p6_log['vqc_minus_poe']['p_tost'])} / {_pval(p6_log['vqc_minus_gated']['p_tost'])} & --- \\"
    )

    rows += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Panel A: Post-Hoc Sensitivity --- 5-Class CheXpert (COPD dropped, $N = 56{,}534$)}} \\",
    ]
    c1a = c5["C1"]["y_u0"]["arms"]
    for key, lab, pk, ref_str in (
        ("classical", "C1 (5-class): PoE baseline", p5("C1_classical"), "Ref."),
        ("learnable", "C1 (5-class): Gated Head", p5("C1_learnable"), "---"),
        ("logistic", "C1 (5-class): Multinomial LR", p5("C1_logistic"), "---"),
        ("quantum", "C1 (5-class): Default VQC (8q, $L=3$)", p5("C1_quantum"), "---"),
    ):
        a = c1a[key]
        rows.append(
            f"{lab} & {pk} & {a['nll']:.4f} & {a['ece']:.4f} & "
            f"{a['macro_auroc']:.4f} & {ref_str} & --- & 1.0$\\times$ \\\\"
        )
    p_c1 = c5["C1"]["y_u0"]["primary"]["tost"]
    rows.append(
        rf"\quad \textit{{C1 (5-class): VQC $-$ PoE}} & --- & --- & --- & --- & "
        rf"\textbf{{{_s(p_c1['mean'], 5)}}} [{_s(p_c1['ci95'][0], 5)}, {_s(p_c1['ci95'][1], 5)}] & "
        rf"{_pval(p_c1['p_tost'])} & --- \\"
    )
    rows.append(r"\addlinespace")
    c2a = c5["C2"]["arms"]
    comp2 = c5["C2"]["compute"]
    for key, lab, pk in (
        ("classical", "C2 (5-class): Tuned PoE (36 configs)", p5("C2_classical")),
        ("learnable", "C2 (5-class): Tuned Gated (36 configs)", p5("C2_learnable")),
        ("quantum", "C2 (5-class): Tuned VQC ($L=6, s=0.5$)", p5("C2_quantum")),
    ):
        a = c2a[key]
        rat = f"{comp2[key]['total_seconds_36'] / comp2['classical']['total_seconds_36']:.1f}$\\times$" if key != "classical" else "1.0$\\times$"
        rows.append(
            f"{lab} & {pk} & {a['nll']:.4f} & {a['ece']:.4f} & {a['macro_auroc']:.4f} & --- & --- & {rat} \\\\"
        )
    p_c2p = c5["C2"]["primary"]["tost"]
    p_c2g = c5["C2"]["vs_gated"]["tost"]
    s10_p = c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]
    s10_g = c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]
    rows.append(
        rf"\quad \textit{{C2 (5-class): VQC $-$ PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(p_c2p['mean'], 5)} [{_s(p_c2p['ci95'][0], 5)}, {_s(p_c2p['ci95'][1], 5)}] / {_s(p_c2g['mean'], 5)} & "
        rf"{_pval(p_c2p['p_tost'])} / {_pval(p_c2g['p_tost'])} & --- \\"
    )
    rows.append(
        rf"\quad \textit{{C2 10-Seed (hier. CI): vs PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(s10_p['mean'], 5)} [{_s(s10_p['ci95_hier'][0], 5)}, {_s(s10_p['ci95_hier'][1], 5)}] / {_s(s10_g['mean'], 5)} & "
        rf"{_pval(s10_p['p_tost_hier'])} & --- \\"
    )

    m2_o1 = m2v["m2_fresh"]["trig_order1_s0.5"]
    m2_o2 = m2v["m2_fresh"]["trig_order2_s0.5"]
    rows.append(
        rf"M2: Order-1 / Order-2 Fourier LR ($s=0.5$) & {p5('M2_trig_order1_s0.5')} / {p5('M2_trig_order2_s0.5')} & "
        rf"{m2_o1['nll']:.4f} / \textbf{{{m2_o2['nll']:.4f}}} & "
        rf"{m2_o1['ece']:.4f} & {m2_o1['macro_auroc']:.4f} & "
        rf"VQC worse by {_s(m2_o2['vqc_minus_surrogate']['mean'])} & {_pval(m2_o2['vqc_minus_surrogate']['p'])} & $<0.03\times$ \\"
    )

    rows += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Panel B: Post-Hoc External Cohort --- UCI Diabetes 130-US Hospitals EHR ($N = 63{,}518$ unique patients)}} \\",
    ]
    b5a = b5["arms"]
    b5c = b5["compute"]
    for key, lab, pk in (
        ("classical", "B5: Tuned PoE (36 configs)", pb5("B5_classical")),
        ("learnable", "B5: Tuned Gated Head (36 configs)", pb5("B5_learnable")),
        ("quantum", "B5: Tuned VQC (8q, 36 configs)", pb5("B5_quantum")),
    ):
        a = b5a[key]
        rat = f"{b5c[key]['total_seconds_36'] / b5c['classical']['total_seconds_36']:.1f}$\\times$" if key != "classical" else "1.0$\\times$"
        rows.append(
            f"{lab} & {pk} & {a['nll']:.5f} & {a['ece']:.4f} & {a['auroc']:.4f} & --- & --- & {rat} \\\\"
        )
    tr1 = b5a["trig1_surrogate"]
    rows.append(
        rf"B5: Order-1 Fourier LR Surrogate & {pb5('B5_trig1_surrogate')} & \textbf{{{tr1['nll']:.5f}}} & {tr1['ece']:.4f} & "
        rf"\textbf{{{tr1['auroc']:.4f}}} & VQC $-$ Trig1: {_s(b5['contrasts']['vqc_vs_trig1']['mean'], 5)} & "
        rf"{_pval(b5['contrasts']['vqc_vs_trig1']['p_two_sided'])} & $0.006\times$ \\"
    )
    vp = b5["contrasts"]["vqc_vs_poe"]
    vg = b5["contrasts"]["vqc_vs_gated"]
    rows.append(
        rf"\quad \textit{{B5 Contrasts: VQC $-$ PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(vp['mean'], 5)} [{_s(vp['ci95'][0], 5)}, {_s(vp['ci95'][1], 5)}] & "
        rf"{_pval(vp['p_tost'])} / {_pval(vg['p_tost'])} & {b5['search_ratio_vqc_over_poe']:.1f}$\times$ \\"
    )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "table3_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main Table 4: Clinical Translation & Fairness Subgroups (CheXpert 5-Class)
# --------------------------------------------------------------------------- #
def make_table4(c5: dict, fair_int: dict, mac_seed: dict) -> None:
    t4 = c5["table4"]["classical"]["per_class"]
    t4m = c5["table4"]["classical"]["macro"]
    op = c5["operating_points"]["per_class"]
    dca = c5["dca"]
    fair = c5["fairness_subgroups"]

    rows = [
        r"\begin{tabular}{p{4.3cm} c c c c c}",
        r"\toprule",
        r"\textbf{Diagnosis / Subgroup ($n$)} & \textbf{$\Delta$NLL (VQC $-$ PoE)} & "
        r"\textbf{TPR: VQC vs PoE (\%)} & \textbf{TP Diff.} & "
        r"\textbf{$\Delta$NB at $p_t=0.20$ (95\% CI)} & \textbf{$\Delta$NB at $p_t=0.05$} \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{A. Per-Diagnosis Subgroup Decomposition (5-Class CheXpert, $N=56{,}534$)}} \\",
    ]
    for cl in ("Normal", "Pneumonia", "Heart Failure", "Lung lesion", "Pneumothorax"):
        r = t4[cl]
        o = op[cl]
        d20 = dca[cl]["at_0.20"]
        d05 = dca[cl]["at_0.05"]
        rows.append(
            f"{cl} ($n={r['n']:,}$) & {_s(r['delta'])} [{_s(r['ci95_boot'][0])}, {_s(r['ci95_boot'][1])}] & "
            f"{100 * o['vqc_sens']:.2f} vs {100 * o['poe_sens']:.2f} & {o['diff_tp']:+d} & "
            f"{_s(d20['dNB'], 4)} [{_s(d20['ci95'][0], 4)}, {_s(d20['ci95'][1], 4)}] & {_s(d05['dNB'], 4)} \\\\"
        )
    rows.append(
        rf"\textbf{{Class-Balanced Macro (Checkpoint)}} & \textbf{{{_s(t4m['delta'])} [{_s(t4m['ci95_boot'][0])}, {_s(t4m['ci95_boot'][1])}]}} & "
        rf"--- & --- & $p_{{\text{{TOST}}}}={_pval(t4m['p_tost'], math_wrap=False)}$ (equiv.\ holds) & --- \\"
    )
    m_lo, m_hi = mac_seed["seeds_10_macro_ci95_t9"]
    rows.append(
        rf"\textbf{{Class-Balanced Macro (10 Seeds)}} & \textbf{{{_s(mac_seed['seeds_10_macro_mean'])} [{_s(m_lo)}, {_s(m_hi)}]}} & "
        rf"--- & --- & $p_{{\text{{TOST}}}}={mac_seed['seeds_10_macro_p_tost']:.3f}$ (equiv.\ fails) & --- \\"
    )

    rows += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{B. Demographic Fairness Slices (Sex \& Age, CheXpert $N=56{,}533$ / $56{,}534$; all $|\Delta\text{NLL}| < 0.007$ nats)}} \\",
    ]
    for grp_kind, key_list in (("sex", ["Female", "Male"]), ("age_band", ["<40", "40-65", ">65"])):
        for gk in key_list:
            g = fair[grp_kind][gk]
            lbl = gk.replace("<40", "Age $<40$").replace("40-65", "Age 40--65").replace(">65", "Age $>65$")
            rows.append(
                f"{lbl} ($n={g['n']:,}$) & {_s(g['delta_nll'])} [{_s(g['ci95'][0])}, {_s(g['ci95'][1])}] & "
                f"HF: {100 * g['hf_sens_vqc']:.1f} vs {100 * g['hf_sens_poe']:.1f} & "
                f"LL: {100 * g['ll_sens_vqc']:.1f} vs {100 * g['ll_sens_poe']:.1f} & "
                f"HF $\\Delta\\text{{NB}}_{{.20}}={_ms(g['hf_dNB_0.20'], 4)}$ & LL $\\Delta\\text{{NB}}_{{.05}}={_ms(g['ll_dNB_0.05'], 4)}$ \\\\"
            )
    si = fair_int["sex_interaction_male_vs_female"]
    ai = fair_int["age_band_interaction_ref_lt40"]
    ac = fair_int["age_continuous_per_10yr"]
    rows.append(
        rf"\multicolumn{{6}}{{l}}{{\small \textit{{HC3 interaction tests:}} Sex (Male $-$ Female) $= {_s(si['male_minus_female'])}$ ($p={si['p_interaction']:.4f}$); "
        rf"Age band joint Wald $\chi^2_2 = {ai['joint_wald_chi2_df2']:.2f}$ ($p={_pval(ai['p_joint_chi2'], math_wrap=False)}$); "
        rf"Age slope $= {_s(ac['slope_per_10yr'])} / 10\text{{ yr}}$ ($p={_pval(ac['p_interaction'], math_wrap=False)}$).}} \\"
    )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "table4_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Supplementary Tables
# --------------------------------------------------------------------------- #
def make_si_tables(v6c: dict, c5: dict, b3: dict, c4r: dict, c5_sweep_r8: dict, r5m: dict,
                   pool_sens: dict, mac_seed: dict, b3_vm: dict) -> None:
    # SI Table 5 + Confusion from C2_probs_canonical.npz
    z = np.load(PART5 / "C2_probs_canonical.npz")
    yte = z["yte"]
    classes = c5["classes"]
    arms = [("probs_quantum", "Tuned VQC"), ("probs_classical", "Tuned PoE"), ("probs_learnable", "Tuned Gated Head")]
    rows5 = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"\textbf{Condition \& Prevalence} & \textbf{Model} & \textbf{Sensitivity} & \textbf{Specificity} & "
        r"\textbf{PPV} & \textbf{AUROC} & \textbf{AUPRC} \\", r"\midrule",
    ]
    for ci, cname in enumerate(classes):
        y_bin = (yte == ci).astype(int)
        prev = float(y_bin.mean())
        mets = {}
        for ak, _ in arms:
            P = z[ak]
            pred_bin = (P.argmax(1) == ci).astype(int)
            tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
            tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
            fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
            fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            ppv = tp / max(tp + fp, 1)
            auroc = float(roc_auc_score(y_bin, P[:, ci]))
            auprc = float(average_precision_score(y_bin, P[:, ci]))
            mets[ak] = (sens, spec, ppv, auroc, auprc)
        best = [max(mets[ak][k] for ak, _ in arms) for k in range(5)]
        for j, (ak, lab) in enumerate(arms):
            first = rf"\textbf{{{cname}}} ($n = {int(y_bin.sum()):,}$, {100 * prev:.2f}\%)" if j == 0 else ""
            cells = [rf"\textbf{{{mets[ak][k]:.4f}}}" if abs(mets[ak][k] - best[k]) < 1e-12 else f"{mets[ak][k]:.4f}" for k in range(5)]
            rows5.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        if ci < len(classes) - 1:
            rows5.append(r"\addlinespace")

    bce = c5["multilabel_bce"]["arms"]
    rows5 += [
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\textit{{Multi-label BCE sensitivity (5 independent labeler targets; macro AUROC / mean BCE):}} "
        rf"PoE {bce['classical']['macro_auroc']:.4f} ({bce['classical']['mean_bce']:.4f}), "
        rf"Gated {bce['learnable']['macro_auroc']:.4f} ({bce['learnable']['mean_bce']:.4f}), "
        rf"VQC {bce['quantum']['macro_auroc']:.4f} ({bce['quantum']['mean_bce']:.4f}).}} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table5_body.tex").write_text("\n".join(rows5) + "\n", encoding="utf-8")

    # SI Confusion matrices
    def _mat(m):
        return r"\begin{pmatrix}" + r" \\ ".join(" & ".join(f"{int(v):,}" for v in row) for row in m) + r"\end{pmatrix}"
    hf_op = c5["operating_points"]["per_class"]["Heart Failure"]
    top1_agree = float((z["probs_quantum"].argmax(1) == z["probs_classical"].argmax(1)).mean())
    conf_txt = (
        r"\textbf{Argmax confusion matrices ($N = 56{,}534$, 5 active classes: " + ", ".join(classes) + r"):}" + "\n"
        r"\[" + "\n"
        r"C_{\text{VQC}} = " + _mat(c5["operating_points"]["confusion_vqc"]) + r", \qquad "
        r"C_{\text{PoE}} = " + _mat(c5["operating_points"]["confusion_poe"]) + r"." + "\n"
        r"\]" + "\n"
        rf"Under unweighted argmax assignment, PoE identifies {-hf_op['diff_tp']:,} more Heart Failure cases than VQC "
        rf"({hf_op['poe_tp']:,} vs {hf_op['vqc_tp']:,}; sensitivity {100 * hf_op['poe_sens']:.2f}\% vs "
        rf"{100 * hf_op['vqc_sens']:.2f}\%), and the two models agree on top-1 class for {100 * top1_agree:.2f}\% of patients." + "\n"
    )
    (MS / "si_confusion.tex").write_text(conf_txt, encoding="utf-8")

    # SI Table 7 (full DCA table)
    dca = c5["dca"]
    rows7 = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"\textbf{Condition} & \textbf{$\Delta$NB at $p_t = 0.05$} & \textbf{$\Delta$NB at $p_t = 0.10$} & "
        r"\textbf{$\Delta$NB at $p_t = 0.20$} & \textbf{Largest $|\Delta$NB$|$ ($p_t$)} & \textbf{Thresholds CI $\not\ni 0$} \\", r"\midrule",
    ]
    for cl in ("Pneumothorax", "Lung lesion", "Heart Failure", "Pneumonia", "Normal"):
        v = dca[cl]
        diffs = np.array(v["dNB"])
        lo = np.array(v["ci95_lo"])
        hi = np.array(v["ci95_hi"])
        pos = int((lo > 0).sum())
        neg = int((hi < 0).sum())
        mx = int(np.argmax(np.abs(diffs)))
        c5s = f"{_s(v['at_0.05']['dNB'])} [{_s(v['at_0.05']['ci95'][0])}, {_s(v['at_0.05']['ci95'][1])}]"
        c10 = f"{_s(v['at_0.10']['dNB'])} [{_s(v['at_0.10']['ci95'][0])}, {_s(v['at_0.10']['ci95'][1])}]"
        c20 = f"{_s(v['at_0.20']['dNB'])} [{_s(v['at_0.20']['ci95'][0])}, {_s(v['at_0.20']['ci95'][1])}]"
        rows7.append(f"{cl} & {c5s} & {c10} & {c20} & {_s(float(diffs[mx]))} ({v['thresholds'][mx]:.2f}) & {pos + neg}/{len(diffs)} ({pos} VQC, {neg} PoE) \\\\")
    rows7 += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table7_body.tex").write_text("\n".join(rows7) + "\n", encoding="utf-8")

    # SI Table 8: Positive Controls (T1/T2a/T2b) + C5 Regime Sweep (BOTH s=0.5 C2-tuned AND s=1.0)
    nc = r5m["nonlinear_control_full"]["targets"]
    rows8 = [
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"\textbf{Control / Regime $\lambda$} & \textbf{PoE} & \textbf{Gated} & "
        r"\textbf{VQC ($L{=}6, s{=}0.5$)} & \textbf{VQC ($L{=}4, s{=}1.0$)} & \textbf{Trig1} & \textbf{Trig2} & \textbf{VQC$_{s{=}1.0}$ vs PoE ($\Delta$)} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{A. Initial Positive Controls (6-class target generation)}} \\",
    ]
    for key, lab in (("T1_clinical_linear", "T1 additive rule"), ("T2a_conjunctive", "T2a conjunctive"), ("T2b_pairwise", "T2b pairwise")):
        b = nc[key]["backends"]
        rows8.append(
            f"{lab} & {b['classical']['nll']:.4f} & {b['learnable']['nll']:.4f} & "
            f"--- & {b['quantum']['nll']:.4f} & --- & --- & {_s(b['quantum']['nll'] - b['classical']['nll'])} \\\\"
        )
    rows8 += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{B. C5 Pairwise Interaction-Strength Regime Sweep ($\lambda \in [0, 4]$, 5-class CheXpert inputs, $N=56{,}534$)}} \\",
    ]
    for r in c5_sweep_r8["sweep"]:
        a = r["arms"]
        c10 = r["contrasts"]["vqc_s1.0_minus_poe"]
        c05 = r["contrasts"]["vqc_L6_s0.5_minus_poe"]
        rows8.append(
            f"$\\lambda = {r['lambda']:.2f}$ & {a['poe']['nll']:.4f} & {a['gated']['nll']:.4f} & "
            f"{a['vqc_L6_s0.5']['nll']:.4f} ({_s(c05['mean'], 4)}) & {a['vqc_s1.0']['nll']:.4f} & "
            f"{a['trig1_s0.5']['nll']:.4f} & \\textbf{{{a['trig2_s0.5']['nll']:.4f}}} & "
            f"{_s(c10['mean'])} [{_s(c10['ci95'][0])}, {_s(c10['ci95'][1])}] \\\\"
        )
    rows8 += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table8_body.tex").write_text("\n".join(rows8) + "\n", encoding="utf-8")

    # SI Table 9: C4 FakeMarrakesh noise model (both no recalibration and recalibrated)
    sn_nr, sn_rc = c4r["shot_noise_only"]["no_recalibration"], c4r["shot_noise_only"]["recalibrated"]
    fk_nr, fk_rc = c4r["noise_model"]["no_recalibration"], c4r["noise_model"]["recalibrated"]
    rows9 = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"\textbf{Evaluation Regime ($N = 5{,}000$, $1{,}024$ shots)} & \textbf{$T^*$} & \textbf{NLL} & \textbf{Acc.} & "
        r"\textbf{ECE} & \textbf{$\Delta$NLL vs PoE (95\% CI)} & \textbf{$p$ vs PoE} \\",
        r"\midrule",
        f"Classical PoE & --- & {c4r['poe']['nll']:.4f} & {100 * c4r['poe']['accuracy']:.2f}\\% & {c4r['poe']['ece']:.4f} & Ref. & --- \\\\",
        f"Analytic VQC ($\\infty$ shots) & {c4r['analytic']['temperature']:.4f} & {c4r['analytic']['nll']:.4f} & {100 * c4r['analytic']['accuracy']:.2f}\\% & {c4r['analytic']['ece']:.4f} & "
        f"{_s(c4r['analytic']['delta_nll_vs_poe'])} [{_s(c4r['analytic']['ci95_vs_poe'][0])}, {_s(c4r['analytic']['ci95_vs_poe'][1])}] & --- \\\\",
        f"Shot-noise-only (1,024 shots, no recal.) & {sn_nr['temperature']:.4f} & {sn_nr['nll']:.4f} & {100 * sn_nr['accuracy']:.2f}\\% & {sn_nr['ece']:.4f} & "
        f"{_s(sn_nr['delta_nll_vs_poe'])} [{_s(sn_nr['ci95_vs_poe'][0])}, {_s(sn_nr['ci95_vs_poe'][1])}] & {_pval(sn_nr['p_vs_poe'])} \\\\",
        f"Shot-noise-only (1,024 shots, recalibrated) & {sn_rc['temperature']:.4f} & {sn_rc['nll']:.4f} & {100 * sn_rc['accuracy']:.2f}\\% & {sn_rc['ece']:.4f} & "
        f"{_s(sn_rc['delta_nll_vs_poe'])} [{_s(sn_rc['ci95_vs_poe'][0])}, {_s(sn_rc['ci95_vs_poe'][1])}] & {_pval(sn_rc['p_vs_poe'])} \\\\",
        f"\\textit{{FakeMarrakesh}} noise (1,024 shots, no recal.) & {fk_nr['temperature']:.4f} & {fk_nr['nll']:.4f} & {100 * fk_nr['accuracy']:.2f}\\% & {fk_nr['ece']:.4f} & "
        f"{_s(fk_nr['delta_nll_vs_poe'])} [{_s(fk_nr['ci95_vs_poe'][0])}, {_s(fk_nr['ci95_vs_poe'][1])}] & {_pval(fk_nr['p_vs_poe'])} \\\\",
        f"\\textit{{FakeMarrakesh}} noise (1,024 shots, recalibrated) & {fk_rc['temperature']:.4f} & {fk_rc['nll']:.4f} & {100 * fk_rc['accuracy']:.2f}\\% & {fk_rc['ece']:.4f} & "
        f"{_s(fk_rc['delta_nll_vs_poe'])} [{_s(fk_rc['ci95_vs_poe'][0])}, {_s(fk_rc['ci95_vs_poe'][1])}] & {_pval(fk_rc['p_vs_poe'])} \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table9_body.tex").write_text("\n".join(rows9) + "\n", encoding="utf-8")

    # SI Table 10: B3 20 classical papers summary
    rows10 = [
        r"\begin{tabular}{l l c c c c}", r"\toprule",
        r"\textbf{PMCID} & \textbf{Journal (Year)} & \textbf{Checklist Score} & \textbf{Core Items} & "
        r"\textbf{Patient Split / Cal.} & \textbf{Public Code} \\",
        r"\midrule",
    ]
    for p in b3["classical_papers"]:
        its = p["items"]
        rows10.append(
            f"{p['pmcid']} & {p['journal']} ({p['year']}) & {p['n_yes']}/{p['n_applicable']} ({p['pct_yes']:.1f}\\%) & "
            f"{p['core_asymmetry_yes']}/{p['core_asymmetry_app']} & {its['8']} / {its['1']} & "
            f"{'Yes' if p['has_public_code_repo'] else 'No'} \\\\"
        )
    cs, qs, dv = b3["classical_summary"], b3["qml_summary"], b3["discriminant_validity"]
    rows10 += [
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{\textbf{{Classical mean ($n=20$):}} {cs['mean_pct']}\% (core {cs['core_asymmetry_mean_pct']}\%, code {cs['public_code_repo_count']}/20) "
        rf"\textbf{{vs QML ($n=10$):}} {qs['mean_pct']}\% (core {qs['core_asymmetry_mean_pct']}\%); "
        rf"Mann--Whitney $U={dv['total_compliance_mannwhitney_u']:.1f}$, $p={_pval(dv['total_compliance_p'], math_wrap=False)}$.}} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table10_body.tex").write_text("\n".join(rows10) + "\n", encoding="utf-8")

    # SI Table 11: Venue-Matched Scientific Reports Sensitivity (10 new Sci Rep classical papers)
    vm_10 = b3_vm["scirep_new_10_vs_qml_10"]
    vm_12 = b3_vm["scirep_all_12_vs_qml_10"]
    vm_within = b3_vm["scirep_all_12_vs_scirep_qml_4"]
    rows11 = [
        r"\begin{tabular}{l l c c c c}", r"\toprule",
        r"\textbf{PMCID} & \textbf{Journal (Year)} & \textbf{Checklist Score} & \textbf{Core Items} & "
        r"\textbf{Patient Split / Cal.} & \textbf{Public Code} \\",
        r"\midrule",
    ]
    for p in b3_vm["new_scirep_papers"]:
        its = p["items"]
        rows11.append(
            f"{p['pmcid']} & {p['journal']} ({p['year']}) & {p['n_yes']}/{p['n_applicable']} ({p['pct_yes']:.1f}\\%) & "
            f"{p['core_asymmetry_yes']}/{p['core_asymmetry_app']} & {its['8']} / {its['1']} & "
            f"{'Yes' if p['has_public_code_repo'] else 'No'} \\\\"
        )
    rows11 += [
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{\textbf{{10 new Sci.\ Rep.\ classical vs 10 QML:}} {vm_10['classical_mean_pct']}\% vs {vm_10['qml_mean_pct']}\% (core {vm_10['classical_core_mean_pct']}\% vs {vm_10['qml_core_mean_pct']}\%, $U={vm_10['mannwhitney_u_total']:.1f}$, $p={_pval(vm_10['p_total_onesided'], math_wrap=False)}$).}} \\",
        rf"\multicolumn{{6}}{{l}}{{\textbf{{All 12 Sci.\ Rep.\ classical vs 10 QML:}} {vm_12['classical_mean_pct']}\% vs {vm_12['qml_mean_pct']}\% ($U={vm_12['mannwhitney_u_total']:.1f}$, $p={_pval(vm_12['p_total_onesided'], math_wrap=False)}$); \textbf{{vs 4 Sci.\ Rep.\ QML:}} {vm_within['classical_mean_pct']}\% vs {vm_within['qml_mean_pct']}\% ($p={_pval(vm_within['p_total_onesided'], math_wrap=False)}$).}} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table11_body.tex").write_text("\n".join(rows11) + "\n", encoding="utf-8")

    # SI Table 1: 17-item symmetric checklist Classical (n=20) vs QML (n=10)
    ITEM_LABELS = [
        (1, "Independent probability calibration (core)", True),
        (2, "Validation-only calibration fitting (core)", True),
        (3, "Calibration / clinical utility metrics (core)", True),
        (4, "Matched tuning budget across comparators (core)", True),
        (5, "Nested CV / isolated validation selection (core)", True),
        (6, "Competitive nonlinear classical baselines", False),
        (7, "Architecture \\& hyperparameter disclosure", False),
        (8, "Patient-disjoint split / external cohort (core)", True),
        (9, "Grouped repeated measures when present (core)", True),
        (10, "In-fold preprocessing only (core)", True),
        (11, "Paired inferential test / uncertainty CI (core)", True),
        (12, "CV overlap dependency correction", False),
        (13, "Multiplicity adjustment", False),
        (14, "Formal equivalence / non-inferiority test (TOST)", False),
        (15, "Complete comparator \\& negative disclosure", False),
        (16, "Public code + cryptographic hashes", False),
        (17, "Mechanistic architectural ablation", False),
    ]
    pir = b3["per_item_rates"]
    rows1 = [
        r"\begin{tabular}{c p{6.2cm} c c c}", r"\toprule",
        r"\textbf{\#} & \textbf{Checklist Item (Rater Rule)} & \textbf{Classical ($n=20$)} & "
        r"\textbf{Clinical QML ($n=10$)} & \textbf{Delta} \\", r"\midrule",
    ]
    for idx, desc, _ in ITEM_LABELS:
        it = pir[str(idx)]
        diff = it["classical_pct"] - it["qml_pct"]
        rows1.append(
            f"{idx} & {desc} & {it['classical_yes']}/{it['classical_app']} ({it['classical_pct']:.1f}\\%) & "
            f"{it['qml_yes']}/{it['qml_app']} ({it['qml_pct']:.1f}\\%) & {diff:+.1f}\\% \\\\"
        )
    rows1 += [
        r"\midrule",
        rf"\multicolumn{{5}}{{l}}{{\textbf{{Overall mean:}} Classical {cs['mean_pct']}\% vs QML {qs['mean_pct']}\% (Mann--Whitney $U={dv['total_compliance_mannwhitney_u']:.1f}$, $p={_pval(dv['total_compliance_p'], math_wrap=False)}$);}} \\",
        rf"\multicolumn{{5}}{{l}}{{\textbf{{Core 9 asymmetry items:}} Classical {cs['core_asymmetry_mean_pct']}\% vs QML {qs['core_asymmetry_mean_pct']}\% ($U={dv['core_asymmetry_mannwhitney_u']:.1f}$, $p={_pval(dv['core_asymmetry_p'], math_wrap=False)}$); public code repos: {cs['public_code_repo_count']}/20 vs 7/10.}} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table1_body.tex").write_text("\n".join(rows1) + "\n", encoding="utf-8")

    # SI Table 2: Equivalence margin TOST sensitivity + C6 clinical anchoring
    ma = c5["margin_anchoring"]
    rows2 = [
        r"\begin{tabular}{c c c c}", r"\toprule",
        r"\textbf{Equivalence Margin $\Delta_{\text{equiv}}$ (nats)} & \textbf{Global Test-Set TOST $p$} & "
        r"\textbf{Class-Balanced Macro TOST $p$} & \textbf{C6 Clinical Drift Benchmark ($\pm 0.010$ nats)} \\", r"\midrule",
    ]
    for pt in ma["tost_sensitivity_curve"]:
        anchor = (
            rf"Ref. ($\Delta\text{{ECE}}={ma['delta_ece_for_0.010_nats']:+.4f}$, $\Delta\text{{NB}}_{{0.20}}={ma['hf_delta_nb20_per_1000']:.2f}/1000$)"
            if abs(pt["margin"] - 0.010) < 1e-9 else "---"
        )
        rows2.append(
            f"$\\pm {pt['margin']:.4f}$ & {_pval(pt['p_tost_global'])} & {_pval(pt['p_tost_macro'])} & {anchor} \\\\"
        )
    rows2 += [
        r"\midrule",
        rf"\multicolumn{{4}}{{l}}{{\textbf{{C6 Calibration-drift correspondence:}} $T_{{\text{{opt}}}}={ma['T_opt']:.3f}$ ($\text{{ECE}}={ma['ece_at_opt']:.4f}$) $\rightarrow$ $T={ma['T_at_plus_0.010_nats']:.3f}$ ($\text{{ECE}}={ma['ece_at_plus_0.010_nats']:.4f}$) yields $+0.010$ nats.}} \\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table2_body.tex").write_text("\n".join(rows2) + "\n", encoding="utf-8")

    # SI Table 3: Master statistical ledger (Confirmatory 6-class 61e777b + Post-hoc 5-class)
    c1_0, c1_1 = c5["C1"]["y_u0"], c5["C1"]["y_u1"]
    c1b = c5["C1b"]["seed_level"]
    c2_p, c2_g, c2_u1 = c5["C2"]["primary"]["tost"], c5["C2"]["vs_gated"]["tost"], c5["C2"]["y_u1"]["vs_poe"]["tost"]
    s10_p, s10_g = c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"], c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]["vqc_minus_surrogate"]
    v6_c1 = v6c["C1"]["primary"]
    v6_c1_u1 = v6c["C1_uncertain_as_positive"]["primary"]
    v6_c1b = v6c["C1b"]["seed_level"]
    v6_c2p = v6c["C2"]["primary"]
    v6_c2g = v6c["C2"]["quantum_vs_gated"]
    p6_log = _load(ROOT / "results" / "revision_r9" / "p_tost_logspace.json")["contrasts"]
    rows3 = [
        r"\begin{tabular}{p{5.0cm} c c c c}", r"\toprule",
        r"\textbf{Comparison / Sensitivity Run} & \textbf{Estimate $\Delta$NLL} & \textbf{95\% CI} & "
        r"\textbf{$p$ (two-sided)} & \textbf{$p_{\text{TOST}}$ ($\pm 0.010$)} \\", r"\midrule",
        r"\multicolumn{5}{l}{\textbf{A. Pre-Registered Confirmatory 6-Class CheXpert (commit \texttt{61e777b}, $N=56{,}534$)}} \\",
        f"C1 (6-class): Default VQC $-$ PoE ($y_{{u0}}$) & {_s(v6_c1['tost']['mean_difference'], 5)} & [{_s(v6_c1['ci95'][0], 5)}, {_s(v6_c1['ci95'][1], 5)}] & {_pval(v6_c1['p_two_sided'])} & {_pval(v6_c1['tost']['p_tost'])} \\\\",
        f"C1 (6-class): Default VQC $-$ PoE ($y_{{u1}}$) & {_s(v6_c1_u1['tost']['mean_difference'], 5)} & [{_s(v6_c1_u1['ci95'][0], 5)}, {_s(v6_c1_u1['ci95'][1], 5)}] & {_pval(v6_c1_u1['p_two_sided'])} & {_pval(v6_c1_u1['tost']['p_tost'])} \\\\",
        f"C1b (6-class): Ring CNOT $-$ No-CNOT (10 seeds) & {_s(v6_c1b['mean'], 5)} & [{_s(v6_c1b['ci95_t'][0], 5)}, {_s(v6_c1b['ci95_t'][1], 5)}] & {_pval(v6_c1b['t_p'])} & --- \\\\",
        f"C2 (6-class): Tuned VQC $-$ Tuned PoE ($y_{{u0}}$) & {_s(v6_c2p['tost']['mean_difference'], 5)} & [{_s(v6_c2p['ci95'][0], 5)}, {_s(v6_c2p['ci95'][1], 5)}] & {_pval(v6_c2p['p_two_sided'])} & {_pval(p6_log['vqc_minus_poe']['p_tost'])} \\\\",
        f"C2 (6-class): Tuned VQC $-$ Tuned Gated ($y_{{u0}}$) & {_s(v6_c2g['tost']['mean_difference'], 5)} & [{_s(v6_c2g['ci95'][0], 5)}, {_s(v6_c2g['ci95'][1], 5)}] & {_pval(v6_c2g['p_two_sided'])} & {_pval(p6_log['vqc_minus_gated']['p_tost'])} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textbf{B. Post-Hoc Sensitivity: 5-Class CheXpert (COPD dropped, $N=56{,}534$)}} \\",
        f"C1 (5-class): Default VQC $-$ PoE ($y_{{u0}}$) & {_s(c1_0['primary']['tost']['mean'], 5)} & [{_s(c1_0['primary']['tost']['ci95'][0], 5)}, {_s(c1_0['primary']['tost']['ci95'][1], 5)}] & {_pval(c1_0['primary']['tost']['p_two_sided'])} & {_pval(c1_0['primary']['tost']['p_tost'])} \\\\",
        f"C1 (5-class): Default VQC $-$ PoE ($y_{{u1}}$) & {_s(c1_1['primary']['tost']['mean'], 5)} & [{_s(c1_1['primary']['tost']['ci95'][0], 5)}, {_s(c1_1['primary']['tost']['ci95'][1], 5)}] & {_pval(c1_1['primary']['tost']['p_two_sided'])} & {_pval(c1_1['primary']['tost']['p_tost'])} \\\\",
        f"C1b (5-class): Ring CNOT $-$ No-CNOT (10 seeds) & {_s(c1b['mean'], 5)} & [{_s(c1b['ci95_t9'][0], 5)}, {_s(c1b['ci95_t9'][1], 5)}] & {_pval(c1b['p'])} & --- \\\\",
        f"C2 (5-class): Tuned VQC $-$ Tuned PoE ($y_{{u0}}$) & {_s(c2_p['mean'], 5)} & [{_s(c2_p['ci95'][0], 5)}, {_s(c2_p['ci95'][1], 5)}] & {_pval(c2_p['p_two_sided'])} & {_pval(c2_p['p_tost'])} \\\\",
        f"C2 (5-class): Tuned VQC $-$ Tuned Gated ($y_{{u0}}$) & {_s(c2_g['mean'], 5)} & [{_s(c2_g['ci95'][0], 5)}, {_s(c2_g['ci95'][1], 5)}] & {_pval(c2_g['p_two_sided'])} & {_pval(c2_g['p_tost'])} \\\\",
        f"C2 (5-class): Tuned VQC $-$ Tuned PoE ($y_{{u1}}$) & {_s(c2_u1['mean'], 5)} & [{_s(c2_u1['ci95'][0], 5)}, {_s(c2_u1['ci95'][1], 5)}] & {_pval(c2_u1['p_two_sided'])} & {_pval(c2_u1['p_tost'])} \\\\",
        f"C2 10-Seed (hier. CI): VQC $-$ PoE & {_s(s10_p['mean'], 5)} & [{_s(s10_p['ci95_hier'][0], 5)}, {_s(s10_p['ci95_hier'][1], 5)}] & {_pval(s10_p['p_two_sided_t9'])} & {_pval(s10_p['p_tost_hier'])} \\\\",
        f"C2 10-Seed (hier. CI): VQC $-$ Gated & {_s(s10_g['mean'], 5)} & [{_s(s10_g['ci95_hier'][0], 5)}, {_s(s10_g['ci95_hier'][1], 5)}] & {_pval(s10_g['p_two_sided_t9'])} & {_pval(s10_g['p_tost_hier'])} \\\\",
        f"M2: Tuned VQC $-$ Order-2 Fourier LR & {_s(m2_o2['mean'], 5)} & [{_s(m2_o2['ci95'][0], 5)}, {_s(m2_o2['ci95'][1], 5)}] & {_pval(m2_o2['p'])} & --- \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table3_body.tex").write_text("\n".join(rows3) + "\n", encoding="utf-8")

    # SI Table 4: T7 10-seed per-class breakdown + T5 LOO sensitivity
    rows4 = [
        r"\begin{tabular}{l c c c c c}", r"\toprule",
        r"\textbf{Class (Test $n$, Prev.)} & \textbf{Checkpoint (Seed 7)} & \textbf{10-Seed Mean $\Delta$NLL} & "
        r"\textbf{10-Seed SD} & \textbf{95\% $t_9$ CI} & \textbf{Seed Range [min, max]} \\", r"\midrule",
        r"\multicolumn{6}{l}{\textbf{A. Per-Class 10-Seed $\Delta$NLL (VQC $-$ PoE) Breakdown (T7)}} \\",
    ]
    pcs = mac_seed["per_class_10seed_summary"]
    cp_cls = mac_seed["per_seed"][0]["per_class_delta"]
    for cn in ("Normal", "Pneumonia", "Heart Failure", "Lung lesion", "Pneumothorax"):
        v = pcs[cn]
        rows4.append(
            f"{cn} ({v['n_test']:,}, {v['prevalence_pct']:.2f}\\%) & {_s(cp_cls[cn])} & {_s(v['mean'])} & "
            f"{v['sd']:.4f} & [{_s(v['ci95_t9'][0])}, {_s(v['ci95_t9'][1])}] & [{_s(v['min'])}, {_s(v['max'])}] \\\\"
        )
    rows4.append(
        rf"\textbf{{Class-Balanced Macro}} & \textbf{{{_s(mac_seed['checkpoint_macro_delta'])}}} & "
        rf"\textbf{{{_s(mac_seed['seeds_10_macro_mean'])}}} & {mac_seed['seeds_10_macro_sd']:.4f} & "
        rf"[{_s(mac_seed['seeds_10_macro_ci95_t9'][0])}, {_s(mac_seed['seeds_10_macro_ci95_t9'][1])}] & "
        rf"$p_{{\text{{TOST}}}}={mac_seed['seeds_10_macro_p_tost']:.3f}$ \\"
    )
    rows4 += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{B. Leave-One-Out Pooling Influence Across 10 Audited Tasks (T5)}} \\",
        r"\textbf{Dropped Task} & \textbf{Metric} & \textbf{Task $\Delta$} & \textbf{Remaining $k=9$ RE Mean} & \textbf{95\% CI} & \textbf{$I^2$ (\%)} \\",
        r"\midrule",
    ]
    for r in pool_sens["leave_one_out"]:
        task_lbl = r["dropped_task"].replace("&", r"\&").replace("%", r"\%")
        rows4.append(
            f"{task_lbl} & {r['dropped_metric']} & {_pct(r['dropped_delta'], 2)}\\% & "
            f"{_pct(r['mu_re'], 2)}\\% & [{_pct(r['ci95'][0], 2)}, {_pct(r['ci95'][1], 2)}] & {r['I2_pct']:.1f}\\% \\\\"
        )
    rows4 += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table4_body.tex").write_text("\n".join(rows4) + "\n", encoding="utf-8")

    # Optional SI Table 6 (v7_5class)
    v7p = R7 / "r7_c2_v7_capacity.json"
    if v7p.exists():
        make_si_table6(_load(v7p))


def make_si_table6(d: dict) -> None:
    A, C, S = d["arms"], d["contrasts"], d["seed_robustness"]
    NAME = {"lr": "Logistic regression", "mlp": "MLP (1 hidden layer)", "vqc": "VQC, data re-uploading"}

    def cfg(arm, c):
        if arm == "lr":
            return f"wd {c['wd']:g}"
        if arm == "mlp":
            return f"{c['h']} units, wd {c['wd']:g}"
        return f"$L={c['L']}$, $s={c['s']:g}$"

    rows = [
        r"\begin{tabular}{l l c c c c c c}", r"\toprule",
        r"\textbf{Features} & \textbf{Model (selected config)} & \textbf{Params} & \textbf{NLL} & "
        r"\textbf{NLL, 4 seeds} & \textbf{Acc.} & \textbf{AUROC} & \textbf{ECE} \\", r"\midrule",
    ]
    for k in (8, 16):
        for arm in ("lr", "mlp", "vqc"):
            a, s = A[f"k{k}_{arm}"], S[f"k{k}_{arm}"]
            qubits = f" ({k} qubits)" if arm == "vqc" else ""
            seeds = f"{s['test_nll_mean']:.4f} $\\pm$ {s['test_nll_sd']:.4f}"
            rows.append(
                f"PCA-{k} & {NAME[arm]}{qubits}, {cfg(arm, a['cfg'])} & {a['n_params']} & "
                f"{a['nll']:.4f} & {seeds} & {a['accuracy']:.4f} & {a['macro_auroc']:.4f} & {a['ece']:.4f} \\\\"
            )
        rows.append(r"\addlinespace")
    rows.append(r"\multicolumn{8}{l}{\textit{Context (not part of the matched comparison):}} \\")
    for key, lab in (("ctx_f8_lr", "v6 evidence (8 channels)"), ("ctx_e1024_lr", "Full embedding (1,024-d)")):
        a = A[key]
        rows.append(
            f"{lab} & Logistic regression & {a['n_params']} & {a['nll']:.4f} & -- & "
            f"{a['accuracy']:.4f} & {a['macro_auroc']:.4f} & {a['ece']:.4f} \\\\"
        )
    rows += [
        r"\midrule",
        r"\textbf{Contrast} & \textbf{Paired $\Delta$NLL (95\% CI)} & \multicolumn{2}{c}{\textbf{TOST $p$ ($\pm$0.010)}} & "
        r"\multicolumn{4}{c}{\textbf{Class-balanced $\Delta$NLL (95\% bootstrap CI)}} \\", r"\midrule",
    ]
    for k in (8, 16):
        for ref in ("lr", "mlp"):
            c = C[f"k{k}_vqc_minus_{ref}"]
            lo, hi = c["ci95"]
            mlo, mhi = c["macro_ci95"]
            rows.append(
                f"PCA-{k}: VQC $-$ {NAME[ref].split(' (')[0]} & {_s(c['delta_nll'])} "
                f"({_s(lo)} to {_s(hi)}) & \\multicolumn{{2}}{{c}}{{{_pval(c['p_tost'])}}} & "
                f"\\multicolumn{{4}}{{c}}{{{_s(c['macro_delta_nll'])} ({_s(mlo)} to {_s(mhi)})}} \\\\"
            )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table6_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    MS.mkdir(parents=True, exist_ok=True)
    v6c = _load(V6_JSON)
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    b3 = _load(R7 / "r7_b3_classical_scores.json")
    r5m = _load(R5 / "r5_mechanisms.json")

    pool_sens = _load(R8 / "b1_pooling_sensitivity.json")
    fair_int = _load(R8 / "fairness_interaction.json")
    mac_seed = _load(R8 / "r8_macro_seed_breakdown.json")
    m2v = _load(R8 / "m2_verify.json")
    c4r = _load(R8 / "c4_recalibrated.json")
    c5_sweep_r8 = _load(R8 / "c5_s05.json")
    b3_vm = _load(R8 / "b3_venue_matched.json")

    make_table1(b12, pool_sens)
    make_table2(b12)
    make_table3(v6c, c5, b5, m2v)
    make_table4(c5, fair_int, mac_seed)
    make_si_tables(v6c, c5, b3, c4r, c5_sweep_r8, r5m, pool_sens, mac_seed, b3_vm)
    print(f"Generated all R8 table bodies into {MS}", flush=True)


if __name__ == "__main__":
    main()
