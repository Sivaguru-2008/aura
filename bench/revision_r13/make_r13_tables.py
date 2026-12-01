"""Revision R13 — Table Generator using corner-matched attribution_v3.json for Table 2."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
from bench.revision_r8 import make_r8_tables as r8t
from bench.revision_r10 import make_r10_tables as r10t
from bench.revision_r11 import make_r11_tables as r11t
from bench.revision_r12 import make_r12_tables as r12t

R13 = ROOT / "results" / "revision_r13"
R12 = ROOT / "results" / "revision_r12"
R11 = ROOT / "results" / "revision_r11"
R10 = ROOT / "results" / "revision_r10"
R7 = ROOT / "results" / "revision_r7"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _pct(x: float, nd: int = 2) -> str:
    v = 100.0 * x
    t = f"{v:+.{nd}f}"
    if float(t) == 0.0:
        t = f"{0.0:.{nd}f}"
    return t.replace("-", "$-$")


def make_r13_table2(attr3: dict) -> None:
    pt = attr3["per_task_pure_main_effects"]
    meta = attr3["B2_meta_analysis_10tasks"]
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
        me = pt[key]["main_effects"]
        comp = _pct(me["comparator"]["beta"], 2) + "\\%"
        leak = _pct(me["cv_unit"]["beta"], 2) + "\\%" if "cv_unit" in me else "---"
        pk = "pca_scope" if "pca_scope" in me else ("prep_scope" if "prep_scope" in me else None)
        prep = _pct(me[pk]["beta"], 2) + "\\%" if pk else "---"
        stop = _pct(me["stopping"]["beta"], 2) + "\\%" if "stopping" in me else "---"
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
    ret_pi = attr3["overall_retest_meta"]["pi95"]
    rows += [
        r"\midrule",
        rf"\multicolumn{{2}}{{l}}{{\textbf{{Pooled (95\% CI)}}}} & {_pool_cell(c_m)} & {_pool_cell(l_m)} & {_pool_cell(p_m)} & {_pct(s_m['mu_re'], 2)}\% ($k=1$) \\",
        rf"\multicolumn{{6}}{{p{{0.96\textwidth}}}}{{\scriptsize \textit{{95\% Prediction Intervals (DerSimonian--Laird, $t_{{k-2}}$, $k \ge 4$ only):}} Pooled re-test [{_pct(ret_pi[0], 2)}\%, {_pct(ret_pi[1], 2)}\%]; Comparator [{_pct(comp_pi[0], 2)}\%, {_pct(comp_pi[1], 2)}\%]; Preprocessing [{_pct(prep_pi[0], 2)}\%, {_pct(prep_pi[1], 2)}\%]; Subject leakage ($k=3$) and stopping ($k=1$): PI not informative ($k < 4$).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table2_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table19_r13() -> None:
    r12t.make_si_table19_artifact_map()
    p = MS / "si_table19_body.tex"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace(
        r"results/revision_r11/prediction_intervals_v2.json",
        r"results/revision_r13/attribution_v3.json",
    )
    p.write_text(txt, encoding="utf-8")


def main() -> None:
    r8t.main()
    # Archive old R7/R10 fixed-config Table 2 -> si_table12_body.tex
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    r8t.make_table2(b12)
    shutil.copy2(MS / "table2_body.tex", MS / "si_table12_body.tex")

    ga3 = _load(R12 / "gap_accounting_v3.json")
    diag = _load(R11 / "gap_accounting_diagnosis.json")
    fid2 = _load(R11 / "fidelity_v2.json")
    rep3 = _load(R12 / "representativeness_v3.json")
    attr3 = _load(R13 / "attribution_v3.json")

    shutil.copy2(MS / "table1_body.tex", MS / "si_table13_body.tex")
    shutil.copy2(MS / "table4_body.tex", MS / "si_table14_body.tex")

    r12t.make_r12_table1(ga3)
    make_r13_table2(attr3)
    r11t.clean_table3_labels()

    r10t.make_si_table15_budgets(R10 / "budget_sensitivity.json")
    r12t.make_si_table16_like_for_like(rep3)
    r11t.make_si_table17_planted_and_fdr(
        R10 / "planted_advantage.json",
        R11 / "planted_vqc_oracle.json",
        R10 / "posthoc_fdr.json",
    )
    r12t.make_si_table18_v3(diag, ga3, fid2)
    make_si_table19_r13()
    print("Regenerated R13 Main Tables 1-3 and SI Tables 12-19.")


if __name__ == "__main__":
    main()
