"""Revision R12 — Artifact-Driven LaTeX Table Generator.

Updates:
  - table1_body.tex   : Uses gap_accounting_v3.json, fixes top-factor label for negative E/S, flags descriptive decompositions
  - si_table16_body.tex: Like-for-like abstract-regex representativeness + full-text executed column
  - si_table18_body.tex: Adds S and E 95% CIs, decomposition flag, and R10 vs R11 fidelity labels
  - si_table19_body.tex: Artifact-mapping table (moved out of Methods)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
from bench.revision_r8 import make_r8_tables as r8t
from bench.revision_r10 import make_r10_tables as r10t
from bench.revision_r11 import make_r11_tables as r11t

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


def make_r12_table1(gap: dict) -> None:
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
        "3-way interaction": "3-way inter.",
    }
    fid_short = {
        "Reproduced": r"\textbf{Reproduced}",
        "Direction reproduced, magnitude differs": r"Dir.\ reprod.\ (mag.)",
        "Not reproduced (sign differs or no gap)": "Not reproduced",
    }
    rows = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{p{2.9cm} r r l r l r p{2.5cm}}",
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
        dag = r"$^\dagger$" if t["decomposition_flag"] == "descriptive decomposition" else ""
        shift_s = _pct(t["shift_S"], 2) + "\\%" + dag
        if t["qualifies_for_causal_attribution"] and t["pct_S_explained_by_main_effects"] is not None:
            drv = factor_lbl[t["top_driver_label"]]
            if t["pct_S_explained_by_main_effects"] < 0:
                exp = f"{t['pct_S_explained_by_main_effects']:.1f}\\% ({drv})"
            else:
                exp = f"{t['pct_S_explained_by_main_effects']:.1f}\\% ({drv})"
        else:
            exp = "n/a"
        rows.append(f"{lbl} & {pub} & {auth} & {fid} & {sym} & {v_short} & {shift_s} & {exp} \\\\")
    fc = gap["fidelity_counts"]
    rows += [
        r"\midrule",
        rf"\multicolumn{{8}}{{p{{0.96\textwidth}}}}{{\scriptsize \textit{{Summary:}} {fc['Reproduced']}/10 Reproduced, {fc['Direction reproduced, magnitude differs']}/10 Direction reproduced (magnitude differs), {fc['Not reproduced (sign differs or no gap)']}/10 Not reproduced; 0/10 retained advantage under symmetric CV. $^\dagger$Descriptive decomposition (95\% CI of $S$ includes 0; see Supplementary Table~18 for $S$ and $E$ CIs). ``n/a'': published advantage did not appear under reconstructed original protocol.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "table1_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table16_like_for_like(rep: dict) -> None:
    ex_abs = rep["reexecuted_abstract_regex_8_studies"]
    nx_abs = rep["non_executed_abstract_regex_126_records"]
    ex_ft = rep["reexecuted_fulltext_10_tasks"]

    def _fmt(d: dict) -> str:
        if d["n_with_data"] == 0 or d["median"] is None:
            return r"--- ($n=0$)"
        return f"{d['median']:.1f} [{d['iqr'][0]:.1f}--{d['iqr'][1]:.1f}] ($n={d['n_with_data']}$)"

    def _fmty(d: dict) -> str:
        if d["n_with_data"] == 0 or d["median"] is None:
            return r"--- ($n=0$)"
        return f"{d['median']:.0f} [{d['iqr'][0]:.0f}--{d['iqr'][1]:.0f}] ($n={d['n_with_data']}$)"

    rows = [
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"\textbf{Characteristic} & \textbf{Executed (Abstract Regex, $n=11$ recs)} & \textbf{Non-Executed (Abstract Regex, $N=126$)} & \textbf{Executed (Full-Text Verified, 10 tasks)} \\",
        r"\midrule",
        f"Publication year, median [IQR] & {_fmty(ex_abs['year'])} & {_fmty(nx_abs['year'])} & {ex_ft['year']['median']:.0f} [{ex_ft['year']['iqr'][0]:.0f}--{ex_ft['year']['iqr'][1]:.0f}] \\\\",
        f"Qubit count, median [IQR] & {_fmt(ex_abs['qubits'])} & {_fmt(nx_abs['qubits'])} & {ex_ft['qubits']['median']:.1f} [{ex_ft['qubits']['iqr'][0]:.1f}--{ex_ft['qubits']['iqr'][1]:.1f}] \\\\",
        f"Sample size $n$, median [IQR] & {_fmt(ex_abs['sample_size'])} & {_fmt(nx_abs['sample_size'])} & {ex_ft['sample_size']['median']:.0f} [{ex_ft['sample_size']['iqr'][0]:.0f}--{ex_ft['sample_size']['iqr'][1]:.0f}] \\\\",
        f"\\textit{{Scientific Reports}} share & {ex_abs['scirep_pct']:.1f}\\% & {nx_abs['scirep_pct']:.1f}\\% & {ex_ft['scirep_pct']:.1f}\\% \\\\",
        f"Open-access / public data & {ex_abs['oa_available_pct']:.1f}\\% OA & {nx_abs['oa_available_pct']:.1f}\\% OA & {ex_ft['public_data_pct']:.1f}\\% public data \\\\",
        f"Code link / availability & {ex_abs['code_hint_pct']:.1f}\\% (abstract) & {nx_abs['code_hint_pct']:.1f}\\% (abstract) & {ex_ft['public_code_pct']:.1f}\\% (full text) \\\\",
        f"Claimed margin, median [IQR] & Not uniformly reported & Not uniformly reported & +{ex_ft['claimed_margin_pp']['median']:.2f} pp [{ex_ft['claimed_margin_pp']['iqr'][0]:.2f}--{ex_ft['claimed_margin_pp']['iqr'][1]:.2f}] \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (MS / "si_table16_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table18_v3(diag: dict, ga3: dict, fid2: dict) -> None:
    diag_map = {t["task_key"]: t for t in diag["tasks"]}
    fid_map = {t["task_key"]: t for t in fid2["tasks"]}
    rows = [
        r"\begin{tabular}{p{2.9cm} r r l l r r r r l}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Pub.\ $\Delta$} & \textbf{Fac.\ Mism.\ (R10 $\to$ R11)} & "
        r"\textbf{R10 Rule} & \textbf{R11 Rule (Sign+CI)} & \textbf{$S$ (95\% CI)} & "
        r"\textbf{$E$ (95\% CI)} & \textbf{$I$} & \textbf{$E/S$} & \textbf{Status} \\",
        r"\midrule",
    ]
    for t in ga3["tasks"]:
        k = t["task_key"]
        d = diag_map[k]
        f = fid_map[k]
        lbl_s = t["task"].split("(")[0].strip().replace("%", r"\%")
        mism_r10 = _pct(d["symmetric_corner_mismatch"], 2)
        mism_r11 = _pct(t["symmetric_corner_mismatch"], 2)
        sci = t["shift_S_ci95"]
        eci = t["explained_E_ci95"]
        s_str = f"{_pct(t['shift_S'], 2)} [{_pct(sci[0], 1)}, {_pct(sci[1], 1)}]"
        e_str = f"{_pct(t['explained_main_effects_E'], 2)} [{_pct(eci[0], 1)}, {_pct(eci[1], 1)}]"
        es = f"{t['pct_S_explained_by_main_effects']:.1f}\\%" if t["pct_S_explained_by_main_effects"] is not None else "n/a"
        old_f = "Reprod." if f["old_rule_status"] == "Reproduced" else "Not reprod."
        new_f = {
            "Reproduced": r"\textbf{Reproduced}",
            "Direction reproduced, magnitude differs": "Dir. reprod.",
            "Not reproduced (sign differs or no gap)": "Not reprod.",
        }[f["new_rule_status"]]
        status_s = {
            "confirmatory_shift_nonzero": r"\textbf{Confirmatory}",
            "descriptive decomposition": "Descriptive ($0 \\in \\text{CI}_S$)",
            "not_applicable": "n/a",
        }[t["decomposition_flag"]]
        rows.append(
            f"{lbl_s} & {_pct(t['published_delta'], 2)}\\% & {mism_r10} $\\to$ {mism_r11} & "
            f"{old_f} & {new_f} & {s_str} & {e_str} & {_pct(t['interaction_sum_I'], 2)} & {es} & {status_s} \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table18_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_si_table19_artifact_map() -> None:
    items = [
        ("PRISMA 2020 counts \\& 43 hybrid-CNN exclusions", r"\path{results/revision_r7/r7_b4_prisma_summary.json}; \path{results/revision_r10/s3b_reconciled.json}"),
        ("10-task symmetric re-tests \\& meta-analysis", r"\path{results/revision_r7/r7_b1_b2_merged_10tasks.json}"),
        ("Corner-matched factorials \\& $S$/$E$ CIs", r"\path{results/revision_r12/gap_accounting_v3.json}; \path{results/revision_r11/gap_accounting_diagnosis.json}"),
        ("Reproduction fidelity (R10 vs R11 rules)", r"\path{results/revision_r11/fidelity_v2.json}"),
        ("Prediction intervals ($k \\ge 4$ rule)", r"\path{results/revision_r11/prediction_intervals_v2.json}"),
        ("Representativeness (like-for-like regex)", r"\path{results/revision_r12/representativeness_v3.json}"),
        ("Planted-advantage controls \\& VQC oracle", r"\path{results/revision_r10/planted_advantage.json}; \path{results/revision_r11/planted_vqc_oracle.json}"),
        ("Quantum/classical tuning budget sensitivity", r"\path{results/revision_r10/budget_sensitivity.json}"),
        ("6-class CheXpert confirmatory (C1/C2)", r"\path{aura/artifacts/v6_confirmatory.json}; \path{results/revision_r9/p_tost_logspace.json}"),
        ("5-class CheXpert, M1/M2 Fourier, C4--C6", r"\path{results/revision_r7/r7_chexpert_5class.json}; \path{results/revision_r8/c4_recalibrated.json}"),
        ("Diabetes 130-US Hospitals EHR cohort", r"\path{results/revision_r7/r7_b5_ehr_cohort.json}"),
        ("Post-hoc Benjamini--Hochberg FDR ($m=24$)", r"\path{results/revision_r10/posthoc_fdr.json}"),
    ]
    rows = [
        r"\begin{tabular}{p{6.2cm} p{9.5cm}}",
        r"\toprule",
        r"\textbf{Analysis / Manuscript Element} & \textbf{Pinned Artifact Path(s)} \\",
        r"\midrule",
    ]
    for k, v in items:
        rows.append(f"{k} & {v} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table19_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    r8t.main()
    b12 = _load(R7 / "r7_b1_b2_merged_10tasks.json")
    ga3 = _load(R12 / "gap_accounting_v3.json")
    diag = _load(R11 / "gap_accounting_diagnosis.json")
    fid2 = _load(R11 / "fidelity_v2.json")
    pi2 = _load(R11 / "prediction_intervals_v2.json")
    rep3 = _load(R12 / "representativeness_v3.json")

    shutil.copy2(MS / "table1_body.tex", MS / "si_table13_body.tex")
    shutil.copy2(MS / "table4_body.tex", MS / "si_table14_body.tex")

    make_r12_table1(ga3)
    r11t.make_r11_table2(b12, pi2)
    r11t.clean_table3_labels()

    r10t.make_si_table15_budgets(R10 / "budget_sensitivity.json")
    make_si_table16_like_for_like(rep3)
    r11t.make_si_table17_planted_and_fdr(
        R10 / "planted_advantage.json",
        R11 / "planted_vqc_oracle.json",
        R10 / "posthoc_fdr.json",
    )
    make_si_table18_v3(diag, ga3, fid2)
    make_si_table19_artifact_map()
    print("Regenerated R12 Main Tables 1-3 and SI Tables 12-19.")


if __name__ == "__main__":
    main()
