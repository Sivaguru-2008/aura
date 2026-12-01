"""Revision R7 — Unified 10-Task B1 Claimed-Margin Tests, B2 Linear Attribution,
Random-Effects Meta-Analysis, and B3 Predictive Validity across All Re-Executed Clinical QML Tasks.

Merges Tasks 1-6 (results/revision_r7/r7_b1_b2_attribution.json) and Tasks 7-10
(results/revision_r7/r7_b4_new_studies.json) and writes results/revision_r7/r7_b1_b2_merged_10tasks.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from bench.revision_r7.run_r7_b1_b2_attribution import (
    _dersimonian_laird,
    _fit_factorial_linear,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r7"


def main():
    b12 = json.loads((OUT_DIR / "r7_b1_b2_attribution.json").read_text(encoding="utf-8"))
    b4 = json.loads((OUT_DIR / "r7_b4_new_studies.json").read_text(encoding="utf-8"))
    b3 = json.loads((OUT_DIR / "r7_b3_classical_scores.json").read_text(encoding="utf-8"))

    # 1. Unified 10-task B1 table
    b1_10 = list(b12["B1_claimed_margin_tests"])
    for key in ("tudisco_heart_failure", "tudisco_diabetes", "li_pd_telemon", "abdulsalam_cleveland"):
        r = b4[key]["b1"]
        # Attach se and df=24 for uniform schema
        se = (r["retest_ci95"][1] - r["retest_ci95"][0]) / (2 * stats.t.ppf(0.975, 24))
        b1_10.append({**r, "retest_se": float(se), "df": 24})

    # 2. Unified 10-task B2 linear attribution
    attr = dict(b12["B2_linear_attribution"])
    for key, fmap in (
        ("tudisco_heart_failure", {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")}),
        ("tudisco_diabetes", {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")}),
        ("li_pd_telemon", {"comparator": ("untuned", "nested_selected"), "cv_unit": ("recording", "subject")}),
        ("abdulsalam_cleveland", {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")}),
    ):
        attr[key] = _fit_factorial_linear(b4[key]["factorial"]["cells"], fmap)

    # 3. 10-task DerSimonian-Laird random-effects meta-analysis
    meta = {
        "untuned_comparator": _dersimonian_laird([
            (s, attr[s]["main_effects"]["comparator"]["beta"],
             attr[s]["main_effects"]["comparator"]["se"])
            for s in attr
        ]),
        "global_preprocessing": _dersimonian_laird([
            (s, attr[s]["main_effects"][k]["beta"], attr[s]["main_effects"][k]["se"])
            for s, k in (
                ("stack_parkinsons", "pca_scope"),
                ("stack_pima", "pca_scope"),
                ("ckd", "prep_scope"),
                ("glioma", "prep_scope"),
                ("tudisco_heart_failure", "prep_scope"),
                ("tudisco_diabetes", "prep_scope"),
                ("abdulsalam_cleveland", "prep_scope"),
            )
        ]),
        "subject_leakage": _dersimonian_laird([
            (s, attr[s]["main_effects"]["cv_unit"]["beta"],
             attr[s]["main_effects"]["cv_unit"]["se"])
            for s in ("stack_parkinsons", "eeg_qsvm", "li_pd_telemon")
        ]),
        "test_set_stopping": _dersimonian_laird([
            ("heart_qnn", attr["heart_qnn"]["main_effects"]["stopping"]["beta"],
             attr["heart_qnn"]["main_effects"]["stopping"]["se"])
        ]),
    }

    # Overall pooled symmetric re-test delta across all 10 tasks (Nadeau-Bengio inverse-variance RE)
    overall_retest = _dersimonian_laird([
        (r["task"], r["retest_mean"], r["retest_se"]) for r in b1_10
    ])

    # Verdict tallies
    verdicts = {
        v: sum(1 for r in b1_10 if r["verdict_3way"] == v)
        for v in ("Reversed", "Claimed magnitude excluded", "Inconclusive")
    }
    margin_excluded_count = sum(
        1 for r in b1_10 if r["published_margin_excluded"] or r["task"].startswith("Schizophrenia")
    )

    # 4. B3 Predictive Validity across all 10 re-executed tasks:
    # Map each task -> published study core asymmetry violation count (items 1,2,4,5,6,8,9,10,11)
    study_map = {s["study"]: s for s in b3["qml_studies"]}
    task_to_study = [
        ("CKD (Parthasarathi et al.)", "Parthasarathi et al. (2025)"),
        ("Parkinson's Voice (Daga et al.)", "Daga et al. (2026)"),
        ("Pima Diabetes (Daga et al.)", "Daga et al. (2026)"),
        ("Schizophrenia EEG (Aksoy & Cattan)", "Aksoy & Cattan (2024)"),
        ("Glioma Grading (Akpinar & Oduncuoglu)", "Akpinar & Oduncuoglu (2025)"),
        ("Heart Disease 10% (Ghisoni et al.)", "Ghisoni et al. (2026)"),
        ("Heart Failure (Tudisco et al.)", "Tudisco et al. (2025)"),
        ("Diabetes QSVM (Tudisco et al.)", "Tudisco et al. (2025)"),
        ("Parkinson's Telemonitoring (Li et al.)", "Li et al. (2026)"),
        ("Cleveland Heart (Abdulsalam et al.)", "Abdulsalam et al. (2023)"),
    ]
    viol_counts = []
    tot_scores = []
    mfg_gaps = []  # published_delta - retest_mean (in percentage points)
    for tname, stname in task_to_study:
        row_b1 = next(r for r in b1_10 if r["task"] == tname)
        st = study_map[stname]
        v_core = st["core_asymmetry_app"] - st["core_asymmetry_yes"]
        gap_pts = 100.0 * (row_b1["published_delta"] - row_b1["retest_mean"])
        viol_counts.append(v_core)
        tot_scores.append(st["pct_yes"])
        mfg_gaps.append(gap_pts)

    rho_viol, p_viol = stats.spearmanr(viol_counts, mfg_gaps)
    r_viol, pr_viol = stats.pearsonr(viol_counts, mfg_gaps)
    rho_pct, p_pct = stats.spearmanr(tot_scores, mfg_gaps)

    out = {
        "n_tasks": len(b1_10),
        "verdict_counts": verdicts,
        "published_margin_excluded_count": int(margin_excluded_count),
        "overall_retest_meta": overall_retest,
        "B1_10tasks": b1_10,
        "B2_linear_attribution_10tasks": attr,
        "B2_meta_analysis_10tasks": meta,
        "B3_predictive_validity": {
            "n_tasks": len(b1_10),
            "tasks": [
                {"task": t, "study": s, "core_violations": v, "checklist_pct": sc, "manufactured_gap_pts": round(g, 2)}
                for (t, s), v, sc, g in zip(task_to_study, viol_counts, tot_scores, mfg_gaps)
            ],
            "spearman_violations_vs_gap": {"rho": float(rho_viol), "p": float(p_viol)},
            "pearson_violations_vs_gap": {"r": float(r_viol), "p": float(pr_viol)},
            "spearman_total_pct_vs_gap": {"rho": float(rho_pct), "p": float(p_pct)},
        },
    }
    p_out = OUT_DIR / "r7_b1_b2_merged_10tasks.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p_out}")
    print("Verdicts (10 tasks):", verdicts, "| margin excluded:", margin_excluded_count)
    print(f"Overall pooled symmetric re-test delta: {100*overall_retest['mu_re']:+.2f} pts "
          f"[{100*overall_retest['ci95'][0]:+.2f}, {100*overall_retest['ci95'][1]:+.2f}] (I2={overall_retest['I2_pct']:.1f}%)")
    print("\n10-Task B2 Meta-Analysis (percentage points):")
    for k, m in meta.items():
        print(f"  {k:22s} (k={m['k_studies']:2d}): mu_RE={100*m['mu_re']:+.2f} pts "
              f"[{100*m['ci95'][0]:+.2f}, {100*m['ci95'][1]:+.2f}] I2={m['I2_pct']:.1f}%")
    print(f"\nB3 Predictive validity: Spearman rho(violations, mfg_gap) = {rho_viol:+.3f} (p={p_viol:.3f})")


if __name__ == "__main__":
    main()
