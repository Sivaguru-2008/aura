"""Rule P6 drift test for the Revision R8 submission sources (manuscript.tex + supplementary_information.tex).

Each registry entry reads one value from a pinned R8/R7/R6/R5/v6 artifact, formats it
exactly as printed, and asserts that string appears in the LaTeX sources (main text, SI,
and all \\input table bodies).
"""
from __future__ import annotations

import json
import re
from functools import reduce
from pathlib import Path

import pytest

from bench.revision_r6.paths import MIRROR, MS, ROOT

J = {}


def art(rel: str) -> dict:
    if rel not in J:
        J[rel] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    return J[rel]


def get(rel: str, path: str):
    def step(o, k):
        return o[int(k)] if isinstance(o, list) else o[k]
    return reduce(step, path.split("/"), art(rel))


B12 = "results/revision_r7/r7_b1_b2_merged_10tasks.json"
B3 = "results/revision_r7/r7_b3_classical_scores.json"
B5 = "results/revision_r7/r7_b5_ehr_cohort.json"
C5 = "results/revision_r7/r7_chexpert_5class.json"
V7 = "results/revision_r7/r7_c2_v7_capacity.json"
MECH = "results/revision_r5/r5_mechanisms.json"
V6C = "aura/artifacts/v6_confirmatory.json"

# R8 artifacts
B1P = "results/revision_r8/b1_pooling_sensitivity.json"
FAIR = "results/revision_r8/fairness_interaction.json"
MAC = "results/revision_r8/r8_macro_seed_breakdown.json"
C4R = "results/revision_r8/c4_recalibrated.json"
C5S8 = "results/revision_r8/c5_s05.json"
M2V = "results/revision_r8/m2_verify.json"
B3VM = "results/revision_r8/b3_venue_matched.json"

SOURCES = [
    "manuscript.tex",
    "supplementary_information.tex",
    "table1_body.tex",
    "table2_body.tex",
    "table3_body.tex",
    "si_table1_body.tex",
    "si_table2_body.tex",
    "si_table3_body.tex",
    "si_table4_body.tex",
    "si_table5_body.tex",
    "si_table6_body.tex",
    "si_table7_body.tex",
    "si_table8_body.tex",
    "si_table8_note.tex",
    "si_table9_body.tex",
    "si_table10_body.tex",
    "si_table11_body.tex",
    "si_table12_body.tex",
    "si_table13_body.tex",
    "si_table14_body.tex",
    "si_table15_body.tex",
    "si_table16_body.tex",
    "si_table17_body.tex",
    "si_confusion.tex",
]


def _text() -> str:
    t = "\n".join((MS / f).read_text(encoding="utf-8") for f in SOURCES)
    t = t.replace("$-$", "-").replace("{,}", ",")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)  # 56,534 -> 56534
    return re.sub(r"\s+", " ", t)


def f(spec: str, v: float) -> str:
    """'+4' signed 4 dp; '4' plain 4 dp; 'pct2' x100 with 2 dp signed; 'upct2' unsigned; 'e1' mantissa."""
    if spec.startswith("+"):
        return f"{v:+.{int(spec[1:])}f}"
    if spec.startswith("pct"):
        return f"{100 * v:+.{int(spec[3:])}f}"
    if spec.startswith("upct"):
        return f"{100 * v:.{int(spec[4:])}f}"
    if spec.startswith("e"):
        m, e = f"{v:.{int(spec[1:])}e}".split("e")
        return f"{m} \\times 10^{{{int(e)}}}"
    return f"{v:.{int(spec)}f}"


REG = [
    # ---- B1/B2/B4 10-task Literature Audit & T5 Pooling Sensitivities ----
    ("Pooled RE delta", B1P, "descriptive_10tasks/mu_re", "pct2"),
    ("Pooled RE lo", B1P, "descriptive_10tasks/ci95/0", "pct2"),
    ("Pooled RE hi", B1P, "descriptive_10tasks/ci95/1", "pct2"),
    ("Pooled RE I2", B1P, "descriptive_10tasks/I2_pct", "1"),
    ("T5 Accuracy-only k=6", B1P, "accuracy_only_k6/mu_re", "pct2"),
    ("T5 Accuracy-only lo", B1P, "accuracy_only_k6/ci95/0", "pct2"),
    ("T5 Accuracy-only hi", B1P, "accuracy_only_k6/ci95/1", "pct2"),
    ("T5 Standardised t", B1P, "standardised_t_exact_var/mu_re", "+2"),
    ("T5 Drop Tudisco Pima", B1P, "drop_tudisco_diabetes_k9/mu_re", "pct2"),
    ("T5 Drop Daga Pima", B1P, "drop_daga_diabetes_k9/mu_re", "pct2"),
    ("Comp meta", B12, "B2_meta_analysis_10tasks/untuned_comparator/mu_re", "pct2"),
    ("Comp meta lo", B12, "B2_meta_analysis_10tasks/untuned_comparator/ci95/0", "pct2"),
    ("Comp meta hi", B12, "B2_meta_analysis_10tasks/untuned_comparator/ci95/1", "pct2"),
    ("Leakage k=3 primary", B12, "B2_meta_analysis_10tasks/subject_leakage/mu_re", "pct2"),
    ("Leakage k=3 I2", B12, "B2_meta_analysis_10tasks/subject_leakage/I2_pct", "1"),
    ("Prep meta", B12, "B2_meta_analysis_10tasks/global_preprocessing/mu_re", "pct2"),
    ("Stop single task", B12, "B2_meta_analysis_10tasks/test_set_stopping/mu_re", "pct2"),
    ("CKD delta", B12, "B1_10tasks/0/retest_mean", "pct2"),
    ("PD voice delta", B12, "B1_10tasks/1/retest_mean", "pct2"),
    ("Daga diabetes delta", B12, "B1_10tasks/2/retest_mean", "pct2"),
    ("EEG delta", B12, "B1_10tasks/3/retest_mean", "pct2"),
    ("Glioma delta", B12, "B1_10tasks/4/retest_mean", "pct2"),
    ("Heart 10pct delta", B12, "B1_10tasks/5/retest_mean", "pct2"),
    ("Tudisco HF delta", B12, "B1_10tasks/6/retest_mean", "pct2"),
    ("Tudisco DM delta", B12, "B1_10tasks/7/retest_mean", "pct2"),
    ("Li telemon delta", B12, "B1_10tasks/8/retest_mean", "pct2"),
    ("Abdulsalam Cleveland delta", B12, "B1_10tasks/9/retest_mean", "pct2"),
    # ---- B3 20-Paper + Venue-Matched Sci Rep ----
    ("B3 classical mean", B3, "classical_summary/mean_pct", "1"),
    ("B3 QML mean", B3, "qml_summary/mean_pct", "1"),
    ("B3 classical core", B3, "classical_summary/core_asymmetry_mean_pct", "1"),
    ("B3 QML core", B3, "qml_summary/core_asymmetry_mean_pct", "1"),
    ("B3 Mann-Whitney U", B3, "discriminant_validity/total_compliance_mannwhitney_u", "1"),
    ("B3 Spearman rho", B12, "B3_predictive_validity/spearman_violations_vs_gap/rho", "+3"),
    ("B3 VM 10 new SciRep mean", B3VM, "scirep_new_10_vs_qml_10/classical_mean_pct", "1"),
    ("B3 VM all 12 SciRep mean", B3VM, "scirep_all_12_vs_qml_10/classical_mean_pct", "1"),
    # ---- Pre-registered 6-Class Confirmatory (commit 61e777b) ----
    ("6cl C1 delta", V6C, "C1/primary/tost/mean_difference", "+5"),
    ("6cl C1 lo", V6C, "C1/primary/ci95/0", "+5"),
    ("6cl C1 hi", V6C, "C1/primary/ci95/1", "+5"),
    ("6cl C1 y_u1 delta", V6C, "C1_uncertain_as_positive/primary/tost/mean_difference", "+5"),
    ("6cl C1b mean", V6C, "C1b/seed_level/mean", "+5"),
    ("6cl C2 VQC vs PoE", V6C, "C2/primary/tost/mean_difference", "+5"),
    ("6cl C2 VQC vs Gated", V6C, "C2/quantum_vs_gated/tost/mean_difference", "+5"),
    # ---- 5-Class CheXpert Sensitivity ----
    ("C1 PoE NLL", C5, "C1/y_u0/arms/classical/nll", "4"),
    ("C1 Gated NLL", C5, "C1/y_u0/arms/learnable/nll", "4"),
    ("C1 LR NLL", C5, "C1/y_u0/arms/logistic/nll", "4"),
    ("C1 VQC NLL", C5, "C1/y_u0/arms/quantum/nll", "4"),
    ("C1 delta", C5, "C1/y_u0/primary/tost/mean", "+5"),
    ("C1 y_u1 delta", C5, "C1/y_u1/primary/tost/mean", "+5"),
    ("C1b 10-seed delta", C5, "C1b/seed_level/mean", "+5"),
    ("C2 PoE NLL", C5, "C2/arms/classical/nll", "4"),
    ("C2 Gated NLL", C5, "C2/arms/learnable/nll", "4"),
    ("C2 VQC NLL", C5, "C2/arms/quantum/nll", "4"),
    ("C2 VQC vs PoE", C5, "C2/primary/tost/mean", "+5"),
    ("C2 VQC vs Gated", C5, "C2/vs_gated/tost/mean", "+5"),
    ("C2 10-seed delta", C5, "seeds_10/contrasts/c2_vqc_vs_poe/mean", "+5"),
    ("C2 10-seed hier lo", C5, "seeds_10/contrasts/c2_vqc_vs_poe/ci95_hier/0", "+5"),
    ("C2 10-seed hier hi", C5, "seeds_10/contrasts/c2_vqc_vs_poe/ci95_hier/1", "+5"),
    ("BCE PoE AUROC", C5, "multilabel_bce/arms/classical/macro_auroc", "4"),
    ("BCE Gated AUROC", C5, "multilabel_bce/arms/learnable/macro_auroc", "4"),
    ("BCE VQC AUROC", C5, "multilabel_bce/arms/quantum/macro_auroc", "4"),
    # ---- Table 4: 5-Class Subgroups, Macro 10-Seed & Fairness Interaction ----
    ("T4 Normal", C5, "table4/classical/per_class/Normal/delta", "+4"),
    ("T4 Pneumonia", C5, "table4/classical/per_class/Pneumonia/delta", "+4"),
    ("T4 Heart Failure", C5, "table4/classical/per_class/Heart Failure/delta", "+4"),
    ("T4 Lung lesion", C5, "table4/classical/per_class/Lung lesion/delta", "+4"),
    ("T4 Pneumothorax", C5, "table4/classical/per_class/Pneumothorax/delta", "+4"),
    ("T4 Macro Ckpt", MAC, "checkpoint_macro_delta", "+4"),
    ("T4 Macro 10-seed", MAC, "seeds_10_macro_mean", "+4"),
    ("T4 Lung lesion 10s SD", MAC, "per_class_10seed_summary/Lung lesion/sd", "4"),
    ("T4 PTX 10s SD", MAC, "per_class_10seed_summary/Pneumothorax/sd", "4"),
    ("Fair Female", C5, "fairness_subgroups/sex/Female/delta_nll", "+4"),
    ("Fair Male", C5, "fairness_subgroups/sex/Male/delta_nll", "+4"),
    ("Fair <40", C5, "fairness_subgroups/age_band/<40/delta_nll", "+4"),
    ("Fair 40-65", C5, "fairness_subgroups/age_band/40-65/delta_nll", "+4"),
    ("Fair >65", C5, "fairness_subgroups/age_band/>65/delta_nll", "+4"),
    ("Fair Sex p_int", FAIR, "sex_interaction_male_vs_female/p_interaction", "4"),
    ("Fair Age Wald chi2", FAIR, "age_band_interaction_ref_lt40/joint_wald_chi2_df2", "2"),
    ("Fair Age slope 10yr", FAIR, "age_continuous_per_10yr/slope_per_10yr", "+4"),
    ("C6 dECE", C5, "margin_anchoring/delta_ece_for_0.010_nats", "+4"),
    ("C6 HF dNB20", C5, "margin_anchoring/hf_delta_nb20_per_1000", "2"),
    # ---- B5 Second Cohort (Diabetes 63,518) ----
    ("B5 PoE NLL", B5, "arms/classical/nll", "5"),
    ("B5 Gated NLL", B5, "arms/learnable/nll", "5"),
    ("B5 VQC NLL", B5, "arms/quantum/nll", "5"),
    ("B5 Trig1 NLL", B5, "arms/trig1_surrogate/nll", "5"),
    ("B5 VQC AUROC", B5, "arms/quantum/auroc", "4"),
    ("B5 PoE AUROC", B5, "arms/classical/auroc", "4"),
    ("B5 Trig1 AUROC", B5, "arms/trig1_surrogate/auroc", "4"),
    ("B5 VQC vs PoE", B5, "contrasts/vqc_vs_poe/mean", "+5"),
    ("B5 search ratio", B5, "search_ratio_vqc_over_poe", "1"),
    # ---- M1 / M2 / C4 Recalibrated / C5 s=0.5 & s=1.0 / M3 ----
    ("M1 C2 energy ge2", C5, "m1/C2_winner/energy_share_ge2_nonconstant", "upct2"),
    ("M1 C2 anova ge2", C5, "m1/C2_winner/anova_orthogonal_variance_share_ge2", "upct2"),
    ("M2 order1", M2V, "m2_fresh/trig_order1_s0.5/nll", "4"),
    ("M2 order2", M2V, "m2_fresh/trig_order2_s0.5/nll", "4"),
    ("M2 poly2", M2V, "m2_fresh/poly_deg2/nll", "4"),
    ("C4 PoE NLL", C4R, "poe/nll", "4"),
    ("C4 Analytic NLL", C4R, "analytic/nll", "4"),
    ("C4 Shots NoRecal NLL", C4R, "shot_noise_only/no_recalibration/nll", "4"),
    ("C4 Shots Recal NLL", C4R, "shot_noise_only/recalibrated/nll", "4"),
    ("C4 Noise NoRecal NLL", C4R, "noise_model/no_recalibration/nll", "4"),
    ("C4 Noise NoRecal ECE", C4R, "noise_model/no_recalibration/ece", "4"),
    ("C4 Noise Recal NLL", C4R, "noise_model/recalibrated/nll", "4"),
    ("C4 Noise Recal ECE", C4R, "noise_model/recalibrated/ece", "4"),
    ("C4 Noise Recal T*", C4R, "noise_model/recalibrated/temperature", "4"),
    ("C5 lam=0.5 VQC(L6,s0.5)-PoE", C5S8, "sweep/2/contrasts/vqc_L6_s0.5_minus_poe/mean", "+4"),
    ("C5 lam=0.5 VQC(s1.0)-PoE", C5S8, "sweep/2/contrasts/vqc_s1.0_minus_poe/mean", "+4"),
    ("C5 lam=2.0 VQC(s1.0)-PoE", C5S8, "sweep/4/contrasts/vqc_s1.0_minus_poe/mean", "+4"),
    ("M3 BraTS QKL pooled", MECH, "m3_kernels/brats_10q_iqp/official_5fold_subject_auroc/qkl_pooled_oof", "4"),
    ("M3 BraTS RBF pooled", MECH, "m3_kernels/brats_10q_iqp/official_5fold_subject_auroc/rbf_pooled_oof", "4"),
    ("M3 Fusion g_CQ", MECH, "m3_kernels/fusion_8q_product/geometric_difference_g_CQ", "4"),
    # ---- V7 5-class 8q vs 16q capacity grid (Supplementary Table 6) ----
    ("V7 k8 LR NLL", V7, "arms/k8_lr/nll", "4"),
    ("V7 k8 VQC NLL", V7, "arms/k8_vqc/nll", "4"),
    ("V7 k16 LR NLL", V7, "arms/k16_lr/nll", "4"),
    ("V7 k16 VQC NLL", V7, "arms/k16_vqc/nll", "4"),
    ("V7 k16 LR AUROC", V7, "arms/k16_lr/macro_auroc", "4"),
    ("V7 k8 VQC-LR", V7, "contrasts/k8_vqc_minus_lr/delta_nll", "+4"),
    ("V7 k16 VQC-LR", V7, "contrasts/k16_vqc_minus_lr/delta_nll", "+4"),
    ("V7 k16 VQC-MLP", V7, "contrasts/k16_vqc_minus_mlp/delta_nll", "+4"),
]


@pytest.mark.parametrize("label,rel,path,spec", REG, ids=[r[0] for r in REG])
def test_number_in_sources(label, rel, path, spec):
    s = f(spec, float(get(rel, path)))
    text = _text()
    alt = s.lstrip("+")
    assert s in text or (spec.startswith(("+", "pct")) and float(get(rel, path)) >= 0 and alt in text), (
        f"{label}: artifact value '{s}' ({rel}:{path}) not found in manuscript sources"
    )


def test_withdrawn_and_obsolete_terms_absent():
    """R4 inverted-split values, overclaims, and improper pre-registration/singular-author wording must stay absent."""
    text = _text()
    for bad in ("0.0389", "+0.00047", "36/159", "reduced RBF pooled AUROC to 0.7643", "99.97\\% of residual"):
        assert bad not in text, f"obsolete/withdrawn string reappeared: {bad}"
    ms_main = (MS / "manuscript.tex").read_text(encoding="utf-8")
    for banned in ("proving", "prospective", "the authors", "predominantly manufactured", "severe calibration breakdown", "far superior"):
        assert banned.lower() not in ms_main.lower(), f"prohibited overclaim/plural-author term found: {banned}"
    positive_validation_text = ms_main.lower().replace("not been clinically validated", "")
    assert "validated" not in positive_validation_text, (
        "checklist/models must not be described as validated; the explicit negative limitation is allowed"
    )


def test_abstract_word_count_and_no_pvalues():
    ms_main = (MS / "manuscript.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", ms_main, re.S)
    assert m, "Abstract block missing"
    abs_txt = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m.group(1))
    abs_txt = abs_txt.replace("{,}", "").replace("--", " ").replace("$", "")
    words = [w for w in re.split(r"\s+", abs_txt.strip()) if w]
    assert len(words) <= 200, f"Abstract too long: {len(words)} words (limit 200)"
    assert "p=" not in abs_txt.lower() and "p =" not in abs_txt.lower(), "Abstract must not contain p-values"
    assert "12.73" not in abs_txt, "Abstract must not feature +12.73 headline"


def test_generated_inputs_present():
    for f_ in SOURCES:
        assert (MS / f_).exists(), f_
    ms_main = (MS / "manuscript.tex").read_text(encoding="utf-8")
    for inc in ("table1_body", "table2_body", "table3_body"):
        assert f"\\input{{{inc}" in ms_main, inc
    ms_si = (MS / "supplementary_information.tex").read_text(encoding="utf-8")
    for inc in (
        "si_table1_body", "si_table2_body", "si_table3_body", "si_table4_body",
        "si_table5_body", "si_table6_body", "si_table7_body", "si_table8_body",
        "si_table9_body", "si_table10_body", "si_table11_body", "si_table12_body",
        "si_table13_body", "si_table14_body", "si_table15_body", "si_table16_body",
        "si_table17_body", "si_confusion",
    ):
        assert f"\\input{{{inc}" in ms_si, inc


def test_repo_mirror_identical():
    """The in-repo manuscript mirror must equal the working sources."""
    if MS.resolve() == MIRROR.resolve():
        pytest.skip("running on the mirror itself")
    diffs = [f_ for f_ in SOURCES if (MS / f_).read_bytes() != (MIRROR / f_).read_bytes()]
    assert not diffs, f"repo mirror out of sync, run bench/revision_r8/sync_manuscript.py: {diffs}"
