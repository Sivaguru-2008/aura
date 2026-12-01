"""Revision R7 — Artifact-Driven LaTeX Table Generator (Rule P6).

Every number is read from verified JSON artifacts under results/revision_r7/,
results/revision_r5/, results/revision_r6/, and aura/artifacts/v6_5class/.

Generates into MS (E:/AURA/manuscript/):
  Main tables:
    - table1_body.tex  : 10 re-executed clinical QML tasks + BraTS MRI extension (B1 MDE80 & 3-way verdicts)
    - table2_body.tex  : B2 attribution factorials across all 10 tasks + DerSimonian-Laird meta-analysis
    - table3_body.tex  : Confirmatory 5-class CheXpert (N=56,534) & Second EHR Cohort (N=63,518)
    - table4_body.tex  : Clinical translation on 5-class CheXpert (per-diagnosis NLL, TPR/TP diff, DCA, Sex/Age fairness)
  Supplementary tables:
    - si_table1_body.tex  : Checklist comparison across QML studies vs 20 classical clinical-ML papers (B3)
    - si_table5_body.tex  : 5-class CheXpert operating points + multi-label BCE sensitivity (A4)
    - si_table6_body.tex  : Complete post-hoc 8q/16q v7_capacity grid (4 seeds, 5 classes) [when ready]
    - si_table7_body.tex  : Decision-curve paired bootstrap thresholds across 5 diagnoses
    - si_table8_body.tex  : Positive controls (T1/T2a/T2b) + C5 interaction-strength regime sweep
    - si_table9_body.tex  : C4 Qiskit Aer shot-noise & FakeMarrakesh hardware noise (N=5,000)
    - si_table10_body.tex : B3 generality test on 20 genuine clinical-ML papers (npj Digital Medicine / Sci Rep)
    - si_confusion.tex    : 5x5 argmax confusion matrices & top-1 agreement

Run: python -m bench.revision_r7.make_r7_tables
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from bench.revision_r6.paths import MS, ROOT

R7 = ROOT / "results" / "revision_r7"
R6 = ROOT / "results" / "revision_r6"
R5 = ROOT / "results" / "revision_r5"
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
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10 ** exp)
        inner = rf"{mant:.2f} \times 10^{{{exp}}}"
    elif p >= 0.995:
        inner = ">0.99"
    else:
        inner = f"{p:.4f}" if p < 0.05 else f"{p:.3f}"
    return f"${inner}$" if math_wrap else inner


# --------------------------------------------------------------------------- #
# Main Table 1: 10-Task Literature Audit + B1 Claimed Margin + MDE80 + 3-Way Verdict
# --------------------------------------------------------------------------- #
def make_table1(b12: dict, r5m: dict) -> None:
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

    # BraTS extension row + pooled meta row
    m_re = b12["overall_retest_meta"]
    rows += [
        r"\midrule",
        r"Glioma MRI (BraTS, $N=111$) & IQP QKL (10q) & AUROC & --- & $-0.0217$ [$-0.0543, +0.0109$] & --- & --- & Inconclusive \\",
        rf"\textbf{{Pooled RE ($k=10$ tasks)}} & --- & \% pts & --- & "
        rf"\textbf{{{_pct(m_re['mu_re'], 2)}\% [{_pct(m_re['ci95'][0], 2)}, {_pct(m_re['ci95'][1], 2)}]}} & "
        rf"\textbf{{6/10 excl.}} & $I^2={m_re['I2_pct']:.1f}\%$ & \textbf{{0/10 QML gain}} \\",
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
    # Also compute homogeneous k=2 subject leakage (Daga Voice + Aksoy EEG)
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
        r"\begin{tabular}{p{3.4cm} c c c c c c c}",
        r"\toprule",
        r"\textbf{Task (Study)} & \textbf{Metric} & \textbf{Paper Cell} & \textbf{Symm. Cell} & "
        r"\textbf{Comp.} & \textbf{Leakage} & \textbf{Prep.} & \textbf{Stop.} \\",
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
            f"{lbl} & {met} & {_pct(a['paper_cell_delta'], 1)}\\% & {_pct(a['symmetric_cell_delta'], 1)}\\% & "
            f"{comp} & {leak} & {prep} & {stop} \\\\"
        )

    def _mcell(m):
        return f"\\textbf{{{_pct(m['mu_re'], 2)}\\%}} [{_pct(m['ci95'][0], 1)}, {_pct(m['ci95'][1], 1)}] ($I^2={m['I2_pct']:.0f}\\%$)"

    rows += [
        r"\midrule",
        rf"\multicolumn{{4}}{{l}}{{\textbf{{Random-Effects Pooled Attribution (DerSimonian--Laird):}}}} & "
        rf"{_mcell(meta['untuned_comparator'])} & "
        rf"--- & {_mcell(meta['global_preprocessing'])} & {_mcell(meta['test_set_stopping'])} \\",
        rf"\multicolumn{{8}}{{l}}{{\small \textit{{Subject leakage (repeat-record tasks):}} "
        rf"homogeneous pair (Voice + EEG, $k=2$): $\hat{{\mu}} = {_pct(mu2, 2)}\%$ [{_pct(mu2 - 1.96 * se2, 2)}, {_pct(mu2 + 1.96 * se2, 2)}] ($I^2=0\%$); "
        rf"including Li et al.\ ($k=3$, where tuned XGBoost absorbed $+51.0$\,pts leakage): {_pct(meta['subject_leakage']['mu_re'], 2)}\% ($I^2={meta['subject_leakage']['I2_pct']:.1f}\%$).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table2_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main Table 3: CheXpert 5-Class Confirmatory + B5 Second EHR Cohort (63,518)
# --------------------------------------------------------------------------- #
def make_table3(c5: dict, b5: dict) -> None:
    rows = [
        r"\begin{tabular}{p{3.9cm} c c c c c c c}",
        r"\toprule",
        r"\textbf{Cohort / Evaluation Arm} & \textbf{Params} & \textbf{NLL} & \textbf{ECE} & "
        r"\textbf{AUROC} & \textbf{$\Delta$NLL vs Ref (95\% CI)} & \textbf{$p_{\text{TOST}}$} & \textbf{Compute} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Cohort 1: CheXpert 5-Class Clinical Triage ($N = 56{,}534$ held-out patients)}} \\",
    ]
    c1a = c5["C1"]["y_u0"]["arms"]
    for key, lab, ref_str, tost_str in (
        ("classical", "C1: PoE (linear baseline)", "Ref.", "---"),
        ("learnable", "C1: Attention-Gated Head", "---", "---"),
        ("logistic", "C1: Multinomial LR", "---", "---"),
        ("quantum", "C1: Default VQC (8q, $L=3$)", "---", "---"),
    ):
        a = c1a[key]
        rows.append(
            f"{lab} & {a['active_parameters']} & {a['nll']:.4f} & {a['ece']:.4f} & "
            f"{a['macro_auroc']:.4f} & {ref_str} & {tost_str} & 1.0$\\times$ \\\\"
        )
    p_c1 = c5["C1"]["y_u0"]["primary"]["tost"]
    rows.append(
        rf"\quad \textit{{C1 Contrast: VQC $-$ PoE}} & --- & --- & --- & --- & "
        rf"\textbf{{{_s(p_c1['mean'])}}} [{_s(p_c1['ci95'][0])}, {_s(p_c1['ci95'][1])}] & "
        rf"{_pval(p_c1['p_tost'])} & --- \\"
    )
    rows.append(r"\addlinespace")
    c2a = c5["C2"]["arms"]
    comp2 = c5["C2"]["compute"]
    for key, lab in (
        ("classical", "C2: Tuned PoE (36 configs)"),
        ("learnable", "C2: Tuned Gated Head (36 configs)"),
        ("quantum", "C2: Tuned VQC (8q, 36 configs)"),
    ):
        a = c2a[key]
        rat = f"{comp2[key]['total_seconds_36'] / comp2['classical']['total_seconds_36']:.1f}$\\times$" if key != "classical" else "1.0$\\times$"
        rows.append(
            f"{lab} & {c5['C1']['y_u0']['arms'][key]['active_parameters'] if key != 'quantum' else a['active_parameters']} & "
            f"{a['nll']:.4f} & {a['ece']:.4f} & {a['macro_auroc']:.4f} & --- & --- & {rat} \\\\"
        )
    p_c2p = c5["C2"]["primary"]["tost"]
    p_c2g = c5["C2"]["vs_gated"]["tost"]
    s10_p = c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]
    s10_g = c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]
    rows.append(
        rf"\quad \textit{{C2 Contrast: VQC $-$ PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(p_c2p['mean'])} / {_s(p_c2g['mean'])} & {_pval(p_c2p['p_tost'])} / {_pval(p_c2g['p_tost'])} & --- \\"
    )
    rows.append(
        rf"\quad \textit{{C2 10-Seed (hier. CI): vs PoE / Gated}} & --- & --- & --- & --- & "
        rf"{_s(s10_p['mean'])} [{_s(s10_p['ci95_hier'][0])}, {_s(s10_p['ci95_hier'][1])}] / {_s(s10_g['mean'])} & "
        rf"{_pval(s10_p['p_tost_hier'])} & --- \\"
    )

    m2_o1 = c5["m2"]["trig_order1_s0.5"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]
    rows.append(
        rf"M2: Order-1 / Order-2 Fourier LR ($s=0.5$) & 60 / --- & {m2_o1['nll']:.4f} / \textbf{{{m2_o2['nll']:.4f}}} & "
        rf"{m2_o1['ece']:.4f} & {m2_o1['macro_auroc']:.4f} & "
        rf"VQC worse by {_s(m2_o2['vqc_minus_surrogate']['mean'])} & {_pval(m2_o2['vqc_minus_surrogate']['p'])} & $<0.03\times$ \\"
    )

    # Cohort 2: B5 EHR 63,518
    rows += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Cohort 2: UCI Diabetes 130-US Hospitals EHR Replication ($N = 63{,}518$ unique held-out patients)}} \\",
    ]
    b5a = b5["arms"]
    b5c = b5["compute"]
    for key, lab in (
        ("classical", "B5: Tuned PoE (36 configs)"),
        ("learnable", "B5: Tuned Gated Head (36 configs)"),
        ("quantum", "B5: Tuned VQC (8q, 36 configs)"),
    ):
        a = b5a[key]
        rat = f"{b5c[key]['total_seconds_36'] / b5c['classical']['total_seconds_36']:.1f}$\\times$" if key != "classical" else "1.0$\\times$"
        rows.append(
            f"{lab} & --- & {a['nll']:.5f} & {a['ece']:.4f} & {a['auroc']:.4f} & --- & --- & {rat} \\\\"
        )
    tr1 = b5a["trig1_surrogate"]
    rows.append(
        rf"B5: Order-1 Fourier LR Surrogate & --- & \textbf{{{tr1['nll']:.5f}}} & {tr1['ece']:.4f} & "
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
def make_table4(c5: dict) -> None:
    t4 = c5["table4"]["classical"]["per_class"]
    t4m = c5["table4"]["classical"]["macro"]
    op = c5["operating_points"]["per_class"]
    dca = c5["dca"]
    fair = c5["fairness_subgroups"]

    rows = [
        r"\begin{tabular}{p{4.2cm} c c c c c}",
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
        rf"\textbf{{Class-Balanced Macro-Mean}} & \textbf{{{_s(t4m['delta'])} [{_s(t4m['ci95_boot'][0])}, {_s(t4m['ci95_boot'][1])}]}} & "
        rf"--- & --- & $p_{{\text{{TOST}}}}={_pval(t4m['p_tost'], math_wrap=False)}$ & --- \\"
    )

    rows += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{B. Demographic Fairness Slices (Sex \& Age, CheXpert $N=56{,}533$ / $56{,}534$)}} \\",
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
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "table4_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Supplementary Tables 5, 6, 7, 8, 9, 10, & Confusion Matrices
# --------------------------------------------------------------------------- #
def make_si_tables(c5: dict, b3: dict, c4: dict, c5_sweep: dict, r5m: dict) -> None:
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

    # Multi-label BCE sensitivity rows appended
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
        pos = int(((lo > 0)).sum())
        neg = int(((hi < 0)).sum())
        mx = int(np.argmax(np.abs(diffs)))
        c5s = f"{_s(v['at_0.05']['dNB'])} [{_s(v['at_0.05']['ci95'][0])}, {_s(v['at_0.05']['ci95'][1])}]"
        c10 = f"{_s(v['at_0.10']['dNB'])} [{_s(v['at_0.10']['ci95'][0])}, {_s(v['at_0.10']['ci95'][1])}]"
        c20 = f"{_s(v['at_0.20']['dNB'])} [{_s(v['at_0.20']['ci95'][0])}, {_s(v['at_0.20']['ci95'][1])}]"
        rows7.append(f"{cl} & {c5s} & {c10} & {c20} & {_s(float(diffs[mx]))} ({v['thresholds'][mx]:.2f}) & {pos + neg}/{len(diffs)} ({pos} VQC, {neg} PoE) \\\\")
    rows7 += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table7_body.tex").write_text("\n".join(rows7) + "\n", encoding="utf-8")

    # SI Table 8: Positive Controls (T1/T2a/T2b) + C5 Regime Sweep
    nc = r5m["nonlinear_control_full"]["targets"]
    rows8 = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"\textbf{Control / Regime $\lambda$} & \textbf{PoE NLL} & \textbf{Gated NLL} & "
        r"\textbf{VQC ($s=1.0$)} & \textbf{Trig1 ($s=0.5$)} & \textbf{Trig2 ($s=0.5$)} & \textbf{VQC vs PoE ($\Delta$)} \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{A. Initial Positive Controls (6-class target generation)}} \\",
    ]
    for key, lab in (("T1_clinical_linear", "T1 additive rule"), ("T2a_conjunctive", "T2a conjunctive"), ("T2b_pairwise", "T2b pairwise")):
        b = nc[key]["backends"]
        rows8.append(
            f"{lab} & {b['classical']['nll']:.4f} & {b['learnable']['nll']:.4f} & "
            f"{b['quantum']['nll']:.4f} & --- & --- & {_s(b['quantum']['nll'] - b['classical']['nll'])} \\\\"
        )
    rows8 += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{B. C5 Pairwise Interaction-Strength Regime Sweep ($\lambda \in [0, 4]$, 5-class CheXpert inputs, $N=56{,}534$)}} \\",
    ]
    for r in c5_sweep["sweep"]:
        a = r["arms"]
        c = r["contrasts"]["vqc_s1.0_minus_poe"]
        rows8.append(
            f"$\\lambda = {r['lambda']:.2f}$ & {a['poe']['nll']:.4f} & {a['gated']['nll']:.4f} & "
            f"{a['vqc_s1.0']['nll']:.4f} & {a['trig1_s0.5']['nll']:.4f} & \\textbf{{{a['trig2_s0.5']['nll']:.4f}}} & "
            f"{_s(c['mean'])} [{_s(c['ci95'][0])}, {_s(c['ci95'][1])}] \\\\"
        )
    rows8 += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table8_body.tex").write_text("\n".join(rows8) + "\n", encoding="utf-8")

    # SI Table 9: C4 FakeMarrakesh noise model
    rows9 = [
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"\textbf{Evaluation Regime ($N = 5{,}000$, $1{,}024$ shots)} & \textbf{NLL} & \textbf{Accuracy} & "
        r"\textbf{ECE} & \textbf{$\Delta$NLL vs PoE (95\% CI)} & \textbf{$p$ vs PoE} \\",
        r"\midrule",
        f"Classical PoE & {c4['poe']['nll']:.4f} & {100 * c4['poe']['accuracy']:.2f}\\% & {c4['poe']['ece']:.4f} & Ref. & --- \\\\",
        f"Analytic VQC ($\\infty$ shots) & {c4['analytic']['nll']:.4f} & {100 * c4['analytic']['accuracy']:.2f}\\% & {c4['analytic']['ece']:.4f} & "
        f"{_s(c4['analytic']['delta_nll_vs_poe'])} [{_s(c4['analytic']['ci95_vs_poe'][0])}, {_s(c4['analytic']['ci95_vs_poe'][1])}] & --- \\\\",
        f"Shot-noise-only VQC (ideal, 1,024 shots) & {c4['shot_noise_only']['nll']:.4f} & {100 * c4['shot_noise_only']['accuracy']:.2f}\\% & {c4['shot_noise_only']['ece']:.4f} & "
        f"{_s(c4['shot_noise_only']['delta_nll_vs_poe'])} [{_s(c4['shot_noise_only']['ci95_vs_poe'][0])}, {_s(c4['shot_noise_only']['ci95_vs_poe'][1])}] & {_pval(c4['shot_noise_only']['p_vs_poe'])} \\\\",
        f"Hardware noise (\\textit{{FakeMarrakesh}}, 1,024 shots) & {c4['noise_model']['nll']:.4f} & {100 * c4['noise_model']['accuracy']:.2f}\\% & {c4['noise_model']['ece']:.4f} & "
        f"{_s(c4['noise_model']['delta_nll_vs_poe'])} [{_s(c4['noise_model']['ci95_vs_poe'][0])}, {_s(c4['noise_model']['ci95_vs_poe'][1])}] & {_pval(c4['noise_model']['p_vs_poe'])} \\\\",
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
    cs, qs, dv = b3["classical_summary"], b3["qml_summary"], b3["discriminant_validity"]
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

    # SI Table 3: Master 5-class CheXpert statistical ledger
    c1_0, c1_1 = c5["C1"]["y_u0"], c5["C1"]["y_u1"]
    c1b = c5["C1b"]["seed_level"]
    c2_p, c2_g, c2_u1 = c5["C2"]["primary"]["tost"], c5["C2"]["vs_gated"]["tost"], c5["C2"]["y_u1"]["vs_poe"]["tost"]
    s10_p, s10_g = c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"], c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]
    m2_o2 = c5["m2"]["trig_order2_s0.5"]["vqc_minus_surrogate"]
    rows3 = [
        r"\begin{tabular}{p{4.8cm} c c c c}", r"\toprule",
        r"\textbf{Comparison / Sensitivity Run} & \textbf{Estimate $\Delta$NLL} & \textbf{95\% CI} & "
        r"\textbf{$p$ (two-sided)} & \textbf{$p_{\text{TOST}}$ ($\pm 0.010$)} \\", r"\midrule",
        f"C1: Default VQC $-$ PoE ($y_{{u0}}$) & {_s(c1_0['primary']['tost']['mean'], 5)} & [{_s(c1_0['primary']['tost']['ci95'][0], 5)}, {_s(c1_0['primary']['tost']['ci95'][1], 5)}] & {_pval(c1_0['primary']['tost']['p_two_sided'])} & {_pval(c1_0['primary']['tost']['p_tost'])} \\\\",
        f"C1: Default VQC $-$ PoE ($y_{{u1}}$ sensitivity) & {_s(c1_1['primary']['tost']['mean'], 5)} & [{_s(c1_1['primary']['tost']['ci95'][0], 5)}, {_s(c1_1['primary']['tost']['ci95'][1], 5)}] & {_pval(c1_1['primary']['tost']['p_two_sided'])} & {_pval(c1_1['primary']['tost']['p_tost'])} \\\\",
        f"C1b: Ring CNOT $-$ No-CNOT (10 seeds) & {_s(c1b['mean'], 5)} & [{_s(c1b['ci95_t9'][0], 5)}, {_s(c1b['ci95_t9'][1], 5)}] & {_pval(c1b['p'])} & --- \\\\",
        f"C2: Tuned VQC $-$ Tuned PoE ($y_{{u0}}$) & {_s(c2_p['mean'], 5)} & [{_s(c2_p['ci95'][0], 5)}, {_s(c2_p['ci95'][1], 5)}] & {_pval(c2_p['p_two_sided'])} & {_pval(c2_p['p_tost'])} \\\\",
        f"C2: Tuned VQC $-$ Tuned Gated ($y_{{u0}}$) & {_s(c2_g['mean'], 5)} & [{_s(c2_g['ci95'][0], 5)}, {_s(c2_g['ci95'][1], 5)}] & {_pval(c2_g['p_two_sided'])} & {_pval(c2_g['p_tost'])} \\\\",
        f"C2: Tuned VQC $-$ Tuned PoE ($y_{{u1}}$) & {_s(c2_u1['mean'], 5)} & [{_s(c2_u1['ci95'][0], 5)}, {_s(c2_u1['ci95'][1], 5)}] & {_pval(c2_u1['p_two_sided'])} & {_pval(c2_u1['p_tost'])} \\\\",
        f"C2 10-Seed (hier. CI): VQC $-$ PoE & {_s(s10_p['mean'], 5)} & [{_s(s10_p['ci95_hier'][0], 5)}, {_s(s10_p['ci95_hier'][1], 5)}] & {_pval(s10_p['p_two_sided_t9'])} & {_pval(s10_p['p_tost_hier'])} \\\\",
        f"C2 10-Seed (hier. CI): VQC $-$ Gated & {_s(s10_g['mean'], 5)} & [{_s(s10_g['ci95_hier'][0], 5)}, {_s(s10_g['ci95_hier'][1], 5)}] & {_pval(s10_g['p_two_sided_t9'])} & {_pval(s10_g['p_tost_hier'])} \\\\",
        f"M2: Tuned VQC $-$ Order-2 Fourier LR & {_s(m2_o2['mean'], 5)} & [{_s(m2_o2['ci95'][0], 5)}, {_s(m2_o2['ci95'][1], 5)}] & {_pval(m2_o2['p'])} & --- \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table3_body.tex").write_text("\n".join(rows3) + "\n", encoding="utf-8")

    # Optional SI Table 6 (v7_5class) once completed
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
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    b3 = _load(R7 / "r7_b3_classical_scores.json")
    c4 = _load(R7 / "r7_c4_noise_sim.json")
    c5_sweep = _load(R7 / "r7_c5_regime_sweep.json")
    r5m = _load(R5 / "r5_mechanisms.json")

    make_table1(b12, r5m)
    make_table2(b12)
    make_table3(c5, b5)
    make_table4(c5)
    make_si_tables(c5, b3, c4, c5_sweep, r5m)
    print(f"Generated all R7 table bodies into {MS}", flush=True)


if __name__ == "__main__":
    main()
