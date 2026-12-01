"""Revision R10 — Artifact-Driven LaTeX Table Generator.

Calls make_r8_tables.main() for existing SI tables (si_table1..11, si_confusion),
then overwrites Main Table 1 & Table 2 with R10 gap-accounting and prediction-interval
tables, moves old Table 1 -> si_table12 and old Table 4 -> si_table13, and writes
new SI tables:
  - si_table14_body.tex : Quantum-arm tuning budgets (R10-8) & budget sensitivity (R10-9)
  - si_table15_body.tex : Representativeness of 10 executed tasks vs 126 non-executed S2 claims (R10-11)
  - si_table16_body.tex : Planted-advantage positive control (R10-5/6) & Post-hoc BH FDR (R10-14)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
from bench.revision_r8 import make_r8_tables as r8t

R10 = ROOT / "results" / "revision_r10"
R8 = ROOT / "results" / "revision_r8"
R7 = ROOT / "results" / "revision_r7"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _pct(x: float, nd: int = 2) -> str:
    v = 100.0 * x
    t = f"{v:+.{nd}f}"
    if float(t) == 0.0:
        t = f"{0.0:.{nd}f}"
    return t.replace("-", "$-$")


def make_r10_table1(gap: dict) -> None:
    short = {
        "ckd": ("CKD (Parthasarathi)", "Acc."),
        "stack_parkinsons": ("PD Voice (Daga)", "Spec."),
        "stack_pima": ("Diabetes (Daga)", "Sens."),
        "eeg_qsvm": ("Schiz. EEG (Aksoy)", "Acc."),
        "glioma": ("Glioma TCGA (Akpinar)", "Acc."),
        "heart_qnn": ("Heart 10\\% (Ghisoni)", "Acc."),
        "tudisco_heart_failure": ("Heart Fail. (Tudisco)", "F1"),
        "tudisco_diabetes": ("Diabetes (Tudisco)", "F1"),
        "li_pd_telemon": ("PD Telemon. (Li)", "Acc."),
        "abdulsalam_cleveland": ("Cleveland (Abdulsalam)", "Acc."),
    }
    factor_lbl = {
        "comparator": "Comparator",
        "cv_unit": "CV unit",
        "prep_scope": "Prep. scope",
        "pca_scope": "PCA scope",
        "stopping": "Stopping",
    }
    rows = [
        r"\begin{tabular}{p{3.2cm} l c c c c c p{2.5cm}}",
        r"\toprule",
        r"\textbf{Task (Study)} & \textbf{Metric} & \textbf{Pub.\ $\Delta$} & "
        r"\textbf{Reprod.\ Author $\Delta$} & \textbf{Reprod.?} & "
        r"\textbf{Symmetric $\Delta$} & \textbf{Verdict} & \textbf{\% Shift Expl.\ (Top)} \\",
        r"\midrule",
    ]
    for t in gap["tasks"]:
        lbl, met = short[t["task_key"]]
        pub = "100\\% (claim)" if t["task_key"] == "eeg_qsvm" else _pct(t["published_delta"], 1) + "\\%"
        rep = _pct(t["reproduced_author_delta"], 2) + "\\%"
        rep_ok = r"\textbf{Yes}" if t["reproduced"] else "No"
        sym = _pct(t["symmetric_b1_delta"], 2) + "\\%"
        v_short = {
            "Reversed": r"\textbf{Reversed}",
            "Claimed magnitude excluded": "Margin excl.",
            "Inconclusive": "Inconclusive",
        }[t["verdict_3way"]]
        if t["reproduced"] and t["pct_shift_explained"] is not None:
            exp = f"{t['pct_shift_explained']:.1f}\\% ({factor_lbl[t['top_factor']]})"
        else:
            exp = "Not reprod."
        rows.append(f"{lbl} & {met} & {pub} & {rep} & {rep_ok} & {sym} & {v_short} & {exp} \\\\")
    rows += [
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\small \textit{{Summary:}} {gap['n_reproduced']}/10 tasks reproduced within tolerance ($\max(3\text{{ pp}}, \text{{CI}}_{{95}}\text{{ half-width}})$); 0/10 retained quantum advantage under symmetric CV.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table1_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_r10_table2(b12: dict, pi: dict) -> None:
    # Keep the 6-column simplified task table from R8/R9 and append 95% Prediction Intervals
    r8t.make_table2(b12)
    t2_path = MS / "table2_body.tex"
    txt = t2_path.read_text(encoding="utf-8")
    comp_pi = pi["B2_meta_analysis_10tasks"]["untuned_comparator"]["pi95"]
    prep_pi = pi["B2_meta_analysis_10tasks"]["global_preprocessing"]["pi95"]
    leak_pi = pi["B2_meta_analysis_10tasks"]["subject_leakage"]["pi95"]
    ret_pi = pi["overall_retest_meta"]["pi95"]
    pi_row = (
        rf"\multicolumn{{6}}{{l}}{{\small \textit{{95\% Prediction Intervals (DL, $t_{{k-2}}$):}} "
        rf"Pooled re-test [{_pct(ret_pi[0], 2)}\%, {_pct(ret_pi[1], 2)}\%]; "
        rf"Comparator [{_pct(comp_pi[0], 2)}\%, {_pct(comp_pi[1], 2)}\%]; "
        rf"Prep.\ [{_pct(prep_pi[0], 2)}\%, {_pct(prep_pi[1], 2)}\%]; "
        rf"Leakage [{_pct(leak_pi[0], 1)}\%, {_pct(leak_pi[1], 1)}\%].}} \\"
    )
    txt = txt.replace(r"\bottomrule", pi_row + "\n" + r"\bottomrule")
    t2_path.write_text(txt, encoding="utf-8")


def make_si_table15_budgets(bud_path: Path) -> None:
    q_budgets = [
        ("CKD (Parthasarathi)", 16, 16, "3-fold inner CV"),
        ("PD Voice (Daga)", 16, 16, "3-fold inner CV"),
        ("Diabetes (Daga)", 16, 16, "3-fold inner CV"),
        ("Schiz. EEG (Aksoy)", 16, 16, "3-fold inner CV"),
        ("Glioma TCGA (Akpinar)", 16, 16, "3-fold inner CV"),
        ("Heart 10\\% (Ghisoni)", 16, 16, "3-fold inner CV"),
        ("Heart Fail. (Tudisco)", 32, 16, "3-fold inner CV"),
        ("Diabetes (Tudisco)", 16, 16, "3-fold inner CV"),
        ("PD Telemon. (Li)", 16, 16, "3-fold inner CV"),
        ("Cleveland (Abdulsalam)", 24, 16, "3-fold inner CV"),
    ]
    rows = [
        r"\begin{tabular}{l c c l}", r"\toprule",
        r"\textbf{Task (Study)} & \textbf{Quantum Configs} & \textbf{Classical Configs} & \textbf{Inner-CV Scheme} \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{A. Per-Task Tuning Budgets in Literature Audit (M4)}} \\",
    ]
    for name, qb, cb, scheme in q_budgets:
        rows.append(f"{name} & {qb} & {cb} & {scheme} \\\\")
    if bud_path.exists():
        bud = _load(bud_path)
        rows += [
            r"\midrule",
            r"\multicolumn{4}{l}{\textbf{B. Classical Tuning-Budget Sensitivity (4, 16, 64 Configs; Quantum Held Fixed)}} \\",
            r"\textbf{Task} & \textbf{Classical Budget} & \textbf{$\Delta$ (95\% NB CI)} & \textbf{Verdict ($p_{\text{NB}}$)} \\",
            r"\midrule",
        ]
        for r in bud["results"]:
            tname = r["task"].replace("_", " ").title()
            ci = r["ci95"]
            rows.append(
                f"{tname} ($Q={r['quantum_budget']}$) & {r['classical_budget']} & "
                f"{_pct(r['mean_delta'], 2)}\\% [{_pct(ci[0], 2)}, {_pct(ci[1], 2)}] & "
                f"{r['verdict']} ($p={r['p_nb']:.4f}$) \\\\"
            )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table15_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table16_rep(rep: dict) -> None:
    rx = rep["reexecuted_10_tasks"]
    nx = rep["non_executed_s2_passed"]
    rows = [
        r"\begin{tabular}{l c c}", r"\toprule",
        r"\textbf{Characteristic} & \textbf{Re-executed ($k=10$ tasks, 8 studies)} & \textbf{Non-executed S2-passed ($N=126$ records)} \\",
        r"\midrule",
        f"Publication year, median [IQR] & {rx['year']['median']:.0f} [{rx['year']['iqr'][0]:.0f}--{rx['year']['iqr'][1]:.0f}] & {nx['year']['median']:.0f} [{nx['year']['iqr'][0]:.0f}--{nx['year']['iqr'][1]:.0f}] ($n={nx['year']['n_with_data']}$) \\\\",
        f"Qubit count, median [IQR] & {rx['qubits']['median']:.1f} [{rx['qubits']['iqr'][0]:.1f}--{rx['qubits']['iqr'][1]:.1f}] & {nx['qubits']['median']:.1f} [{nx['qubits']['iqr'][0]:.1f}--{nx['qubits']['iqr'][1]:.1f}] ($n={nx['qubits']['n_with_data']}$) \\\\",
        f"Sample size $n$, median [IQR] & {rx['sample_size']['median']:.0f} [{rx['sample_size']['iqr'][0]:.0f}--{rx['sample_size']['iqr'][1]:.0f}] & {nx['sample_size']['median']:.0f} [{nx['sample_size']['iqr'][0]:.0f}--{nx['sample_size']['iqr'][1]:.0f}] ($n={nx['sample_size']['n_with_data']}$) \\\\",
        f"\\textit{{Scientific Reports}} share & {rx['scirep_pct']:.1f}\\% & {nx['scirep_pct']:.1f}\\% \\\\",
        f"Open-access / public data & {rx['public_data_pct']:.1f}\\% & {nx['oa_available_pct']:.1f}\\% OA \\\\",
        f"Claimed margin, median [IQR] & +{rx['claimed_margin_pp']['median']:.2f} pp [{rx['claimed_margin_pp']['iqr'][0]:.2f}--{rx['claimed_margin_pp']['iqr'][1]:.2f}] & Not uniformly reported \\\\",
        r"\bottomrule", r"\end{tabular}",
    ]
    (MS / "si_table16_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table17_ctrl_fdr(pa_path: Path, fdr_path: Path) -> None:
    rows = [r"\begin{tabular}{l c c c c}", r"\toprule"]
    if pa_path.exists():
        pa = _load(pa_path)
        rows += [
            r"\multicolumn{5}{l}{\textbf{A. Null-Bias Positive Control: Planted Advantage Under Unchanged Audit Harness (M3)}} \\",
            r"\textbf{DGP ($d=8$)} & \textbf{$n$ (Noise)} & \textbf{Quantum / Classical Acc.} & \textbf{$\Delta$ (95\% NB CI)} & \textbf{Verdict} \\",
            r"\midrule",
        ]
        for r in pa["conditions"]:
            ci = r["ci95"]
            kind_lbl = r["kind"].replace("_", r"\_")
            rows.append(
                f"{kind_lbl} & {r['n']} ({int(r['noise']*100)}\\%) & "
                f"{r['quantum_acc_mean']*100:.1f}\\% / {r['classical_acc_mean']*100:.1f}\\% & "
                f"{_pct(r['mean_delta'], 2)}\\% [{_pct(ci[0], 2)}, {_pct(ci[1], 2)}] & {r['verdict']} \\\\"
            )
    if fdr_path.exists():
        fdr = _load(fdr_path)
        rows += [
            r"\midrule",
            r"\multicolumn{5}{l}{\textbf{B. Benjamini--Hochberg FDR Across All Post-Hoc Tests ($m=" + str(fdr["n_posthoc_tests"]) + r"$)}} \\",
            r"\multicolumn{3}{l}{\textbf{Post-Hoc Test}} & \textbf{Raw $p$} & \textbf{BH $q$-value} \\",
            r"\midrule",
        ]
        for t in fdr["tests"]:
            p_s = r"$<10^{-100}$" if t["p_raw"] < 1e-100 else f"{t['p_raw']:.2e}"
            q_s = r"$<10^{-100}$" if t["q_bh"] < 1e-100 else f"{t['q_bh']:.2e}"
            rows.append(rf"\multicolumn{{3}}{{l}}{{{t['test']}}} & {p_s} & {q_s} \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table17_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    # 1. Run R8 tables first to populate si_table1..12, table3, table4, si_confusion
    r8t.main()
    # 2. Move old Table 1 -> si_table13_body.tex and old Table 4 -> si_table14_body.tex
    shutil.copy2(MS / "table1_body.tex", MS / "si_table13_body.tex")
    shutil.copy2(MS / "table4_body.tex", MS / "si_table14_body.tex")

    # 3. Write new R10 Table 1 (gap accounting) and Table 2 (with prediction intervals)
    gap = _load(R10 / "gap_accounting.json")
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    pi = _load(R10 / "prediction_intervals.json")
    rep = _load(R10 / "representativeness.json")

    make_r10_table1(gap)
    make_r10_table2(b12, pi)
    make_si_table15_budgets(R10 / "budget_sensitivity.json")
    make_si_table16_rep(rep)
    make_si_table17_ctrl_fdr(R10 / "planted_advantage.json", R10 / "posthoc_fdr.json")
    print("Generated all R10 main and SI tables into", MS)


if __name__ == "__main__":
    main()
