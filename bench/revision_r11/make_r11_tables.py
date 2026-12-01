"""Revision R11 — Artifact-Driven LaTeX Table Generator.

Generates:
  - table1_body.tex : 10-task gap accounting, 3-category fidelity, symmetric re-test, S, and E/S
  - table2_body.tex : 10-task attribution drivers & meta-analysis with k>=4 PIs (no wrapped CIs)
  - table3_body.tex : Confirmatory 6-class CheXpert, 5-class sensitivity, Diabetes EHR (no internal labels)
  - si_table1..17   : Existing SI tables + updated R11 si_table16 (representativeness) & si_table17 (planted+oracle)
  - si_table18_body.tex : Landscape SI table with corners-vs-headline check, old-vs-new fidelity, and saturated S, E, I, R
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
from bench.revision_r8 import make_r8_tables as r8t
from bench.revision_r10 import make_r10_tables as r10t

R11 = ROOT / "results" / "revision_r11"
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


def make_r11_table1(gap: dict) -> None:
    short = {
        "ckd": "CKD (Parthasarathi)",
        "stack_parkinsons": "PD Voice (Daga)",
        "stack_pima": "Diabetes (Daga)",
        "eeg_qsvm": "Schiz. EEG (Aksoy)",
        "glioma": "Glioma TCGA (Akpinar)",
        "heart_qnn": "Heart 10\\% (Ghisoni)",
        "tudisco_heart_failure": "Heart Fail. (Tudisco)",
        "tudisco_diabetes": "Diabetes (Tudisco)",
        "li_pd_telemon": "PD Telemon. (Li)",
        "abdulsalam_cleveland": "Cleveland (Abdulsalam)",
    }
    factor_lbl = {
        "comparator": "Comparator",
        "cv_unit": "CV unit",
        "prep_scope": "Prep. scope",
        "pca_scope": "PCA scope",
        "stopping": "Stopping",
    }
    fid_short = {
        "Reproduced": r"\textbf{Reproduced}",
        "Direction reproduced, magnitude differs": r"Dir.\ reprod.\ (mag.)",
        "Not reproduced (sign differs or no gap)": "Not reproduced",
    }
    rows = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{p{2.9cm} r r l r l r p{2.4cm}}",
        r"\toprule",
        r"\textbf{Task (Study)} & \textbf{Pub.\ $\Delta$} & \textbf{Author $\Delta$ (95\% CI)} & "
        r"\textbf{Fidelity} & \textbf{Symmetric $\Delta$ (95\% CI)} & \textbf{Verdict} & "
        r"\textbf{Shift $S$} & \textbf{\% $S$ by main eff.} \\",
        r"\midrule",
    ]
    for t in gap["tasks"]:
        lbl = short[t["task_key"]]
        pub = "100\\% (claim)" if t["task_key"] == "eeg_qsvm" else _pct(t["published_delta"], 1) + "\\%"
        aci = t["headline_author_ci95"]
        auth = f"{_pct(t['headline_author_delta'], 2)} [{_pct(aci[0], 1)}, {_pct(aci[1], 1)}]"
        fid = fid_short[t["fidelity_status"]]
        sci = t["headline_symmetric_ci95"]
        sym = f"{_pct(t['headline_symmetric_delta'], 2)} [{_pct(sci[0], 1)}, {_pct(sci[1], 1)}]"
        v_short = {
            "Reversed": r"\textbf{Reversed}",
            "Claimed magnitude excluded": "Margin excl.",
            "Inconclusive": "Inconclusive",
        }[t["verdict_3way"]]
        shift_s = _pct(t["shift_S"], 2) + "\\%"
        if t["qualifies_for_causal_attribution"] and t["pct_S_explained_by_main_effects"] is not None:
            exp = f"{t['pct_S_explained_by_main_effects']:.1f}\\% ({factor_lbl[t['top_pure_factor']]})"
        else:
            exp = "n/a"
        rows.append(f"{lbl} & {pub} & {auth} & {fid} & {sym} & {v_short} & {shift_s} & {exp} \\\\")
    fc = gap["fidelity_counts"]
    rows += [
        r"\midrule",
        rf"\multicolumn{{8}}{{p{{0.96\textwidth}}}}{{\scriptsize \textit{{Summary:}} {fc['Reproduced']}/10 Reproduced, {fc['Direction reproduced, magnitude differs']}/10 Direction reproduced (magnitude differs), {fc['Not reproduced (sign differs or no gap)']}/10 Not reproduced; 0/10 retained quantum advantage under symmetric nested CV. ``n/a'': published advantage did not appear under the reconstructed author protocol; causal attribution is not applicable.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table1_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_r11_table2(b12: dict, pi: dict) -> None:
    attr = b12["B2_linear_attribution_10tasks"]
    meta = pi["B2_meta_analysis_10tasks"]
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
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{p{2.7cm} l c c c c}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Metric} & \textbf{Comparator} & \textbf{Leakage} & \textbf{Preprocessing} & \textbf{Stopping} \\",
        r"\midrule",
    ]
    for key, lbl, met in order:
        me = attr[key]["main_effects"]
        comp = _pct(me["comparator"]["beta"], 1) + "\\%"
        leak = _pct(me["cv_unit"]["beta"], 1) + "\\%" if "cv_unit" in me else "---"
        pk = "pca_scope" if "pca_scope" in me else ("prep_scope" if "prep_scope" in me else None)
        prep = _pct(me[pk]["beta"], 1) + "\\%" if pk else "---"
        stop = _pct(me["stopping"]["beta"], 1) + "\\%" if "stopping" in me else "---"
        rows.append(f"{lbl} & {met} & {comp} & {leak} & {prep} & {stop} \\\\")

    def _pool_cell(m: dict) -> str:
        lo, hi = m["ci95"]
        return rf"\textbf{{{_pct(m['mu_re'], 2)}\%}} [{_pct(lo, 2)}, {_pct(hi, 2)}] ($k={m['k_studies']}$)"

    c_m = meta["untuned_comparator"]
    l_m = meta["subject_leakage"]
    p_m = meta["global_preprocessing"]
    s_m = meta["test_set_stopping"]
    comp_pi = c_m["pi95"]
    prep_pi = p_m["pi95"]
    ret_pi = pi["overall_retest_meta"]["pi95"]
    rows += [
        r"\midrule",
        rf"\multicolumn{{2}}{{l}}{{\textbf{{Pooled (95\% CI)}}}} & {_pool_cell(c_m)} & {_pool_cell(l_m)} & {_pool_cell(p_m)} & {_pct(s_m['mu_re'], 2)}\% ($k=1$) \\",
        rf"\multicolumn{{6}}{{p{{0.96\textwidth}}}}{{\scriptsize \textit{{95\% Prediction Intervals (DerSimonian--Laird, $t_{{k-2}}$, $k \ge 4$ only):}} Pooled re-test [{_pct(ret_pi[0], 2)}\%, {_pct(ret_pi[1], 2)}\%]; Comparator [{_pct(comp_pi[0], 2)}\%, {_pct(comp_pi[1], 2)}\%]; Preprocessing [{_pct(prep_pi[0], 2)}\%, {_pct(prep_pi[1], 2)}\%]; Subject leakage ($k=3$) and stopping ($k=1$): PI not informative ($k < 4$).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table2_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def clean_table3_labels() -> None:
    p = MS / "table3_body.tex"
    txt = p.read_text(encoding="utf-8")
    repls = [
        ("C1 (6-class):", "Default (6-class):"),
        ("C2 (6-class):", "Tuned (6-class):"),
        ("C1 (5-class):", "Default (5-class):"),
        ("C2 (5-class):", "Tuned (5-class):"),
        ("C2 10-Seed (hier. CI):", "Tuned 10-seed (hier. CI):"),
        ("M2: Order-1 / Order-2", "Fourier surrogate: Order-1 / Order-2"),
        ("B5: Tuned", "EHR: Tuned"),
        ("B5: Order-1", "EHR: Order-1"),
        ("B5 Contrasts:", "EHR contrasts:"),
    ]
    for a, b in repls:
        txt = txt.replace(a, b)
    p.write_text(txt, encoding="utf-8")


def make_si_table17_planted_and_fdr(pa_path: Path, oracle_path: Path, fdr_path: Path) -> None:
    rows = [
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"\textbf{Data-Generating Process} & \textbf{$n$} & \textbf{Noise} & \textbf{Trained $\Delta$ (95\% CI)} & \textbf{Oracle VQC $\Delta$} & \textbf{MDE$_{80}$} & \textbf{Verdict} \\",
        r"\midrule",
    ]
    if pa_path.exists() and oracle_path.exists():
        pa = _load(pa_path)
        ora = _load(oracle_path)
        ora_map = {(r["n"], round(r["noise"], 2)): r for r in ora["conditions"]}
        for r in pa["conditions"]:
            ci = r["ci95"]
            kind = r["kind"].replace("planted_", "").upper()
            if r["kind"] == "planted_vqc":
                o = ora_map[(r["n"], round(r["noise"], 2))]
                ora_s = f"{_pct(o['oracle_minus_classical'], 2)}\\%"
                mde_s = f"{o['mde_80pct_power']*100:.1f} pp"
            else:
                ora_s = "---"
                mde_s = "---"
            rows.append(
                f"{kind} & {r['n']} & {int(r['noise']*100)}\\% & "
                f"{_pct(r['mean_delta'], 2)}\\% [{_pct(ci[0], 1)}, {_pct(ci[1], 1)}] & "
                f"{ora_s} & {mde_s} & {r['verdict']} \\\\"
            )
    if oracle_path.exists():
        spec = _load(oracle_path)["spectrum"]
        rows.append(
            rf"\multicolumn{{7}}{{l}}{{\small \textit{{Planted-VQC Pauli--Fourier spectrum:}} Walsh order-1 = {spec['walsh_order1_frac']*100:.2f}\%, order $\ge 2$ = {spec['walsh_order2plus_frac']*100:.2f}\% (continuous additive $R^2 = {spec['continuous_additive_order1_r2']*100:.2f}$\%).}} \\"
        )
    if fdr_path.exists():
        fdr = _load(fdr_path)
        rows += [
            r"\midrule",
            r"\multicolumn{7}{l}{\textbf{B. Benjamini--Hochberg FDR Across All Post-Hoc Tests ($m=" + str(fdr["n_posthoc_tests"]) + r"$)}} \\",
            r"\multicolumn{5}{l}{\textbf{Post-Hoc Test}} & \textbf{Raw $p$} & \textbf{BH $q$-value} \\",
            r"\midrule",
        ]
        for t in fdr["tests"]:
            p_s = r"$<10^{-100}$" if t["p_raw"] < 1e-100 else f"{t['p_raw']:.2e}"
            q_s = r"$<10^{-100}$" if t["q_bh"] < 1e-100 else f"{t['q_bh']:.2e}"
            rows.append(rf"\multicolumn{{5}}{{l}}{{{t['test']}}} & {p_s} & {q_s} \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table17_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table18_corners_and_fidelity(diag: dict, ga2: dict, fid2: dict) -> None:
    """Landscape SI table: corners-vs-headline check, old-vs-new fidelity, and saturated S, E, I, R."""
    diag_map = {t["task_key"]: t for t in diag["tasks"]}
    fid_map = {t["task_key"]: t for t in fid2["tasks"]}
    rows = [
        r"\begin{tabular}{p{3.0cm} r r r r l l r r r r r}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Pub.\ $\Delta$} & \textbf{Head.\ Auth.} & \textbf{Head.\ Sym.} & "
        r"\textbf{Fac.\ Sym.\ Mism.} & \textbf{Old Fidelity} & \textbf{New Fidelity} & "
        r"\textbf{$S$} & \textbf{$E$} & \textbf{$I$} & \textbf{$R$} & \textbf{$E/S$} \\",
        r"\midrule",
    ]
    for t in ga2["tasks"]:
        k = t["task_key"]
        d = diag_map[k]
        f = fid_map[k]
        mism_r10 = _pct(d["symmetric_corner_mismatch"], 2)
        mism_r11 = _pct(t["symmetric_corner_mismatch"], 2)
        es = f"{t['pct_S_explained_by_main_effects']:.1f}\\%" if t["pct_S_explained_by_main_effects"] is not None else "n/a"
        old_f = "Reprod." if f["old_rule_status"] == "Reproduced" else "Not reprod."
        new_f = {
            "Reproduced": r"\textbf{Reproduced}",
            "Direction reproduced, magnitude differs": "Dir. reprod.",
            "Not reproduced (sign differs or no gap)": "Not reprod.",
        }[f["new_rule_status"]]
        lbl_s = t["task"].split("(")[0].strip().replace("%", r"\%")
        rows.append(
            f"{lbl_s} & {_pct(t['published_delta'], 2)}\\% & "
            f"{_pct(t['headline_author_delta'], 2)}\\% & {_pct(t['headline_symmetric_delta'], 2)}\\% & "
            f"{mism_r10} $\\to$ {mism_r11} & {old_f} & {new_f} & "
            f"{_pct(t['shift_S'], 2)} & {_pct(t['explained_main_effects_E'], 2)} & "
            f"{_pct(t['interaction_sum_I'], 2)} & {_pct(t['residual_R'], 2)} & {es} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table18_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    r8t.main()
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    ga2 = _load(R11 / "gap_accounting_v2.json")
    diag = _load(R11 / "gap_accounting_diagnosis.json")
    fid2 = _load(R11 / "fidelity_v2.json")
    pi2 = _load(R11 / "prediction_intervals_v2.json")

    shutil.copy2(MS / "table1_body.tex", MS / "si_table13_body.tex")
    shutil.copy2(MS / "table4_body.tex", MS / "si_table14_body.tex")

    make_r11_table1(ga2)
    make_r11_table2(b12, pi2)
    clean_table3_labels()

    r10t.make_si_table15_budgets(R10 / "budget_sensitivity.json")
    r10t.make_si_table16_rep(_load(R11 / "representativeness.json"))
    make_si_table17_planted_and_fdr(
        R10 / "planted_advantage.json",
        R11 / "planted_vqc_oracle.json",
        R10 / "posthoc_fdr.json",
    )
    make_si_table18_corners_and_fidelity(diag, ga2, fid2)
    print("Regenerated R11 Main Tables 1-3 and SI Tables 12-18.")


if __name__ == "__main__":
    main()
