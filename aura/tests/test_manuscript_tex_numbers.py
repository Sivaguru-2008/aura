"""Rule P6 drift test for the submission sources (manuscript.tex + supplementary_information.tex).

Each registry entry reads one value from a pinned artifact, formats it exactly as printed, and
asserts that string appears in the LaTeX sources (main text, SI and the \\input table bodies).
If a check fails, fix the manuscript or re-read the artifact. Never loosen a format to match.

The manuscript directory is resolved by bench/revision_r6/paths.py (``$AURA_MANUSCRIPT_DIR``,
then ``../manuscript``, then the in-repo mirror ``manuscript/``).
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


V6 = "aura/artifacts/v6_confirmatory.json"
CAN = "results/revision_r5/r5_canonical.json"
SEED = "results/revision_r5/r5_seeds.json"
MECH = "results/revision_r5/r5_mechanisms.json"
R6 = "results/revision_r6/r6_fixes.json"
V7 = "aura/artifacts/v7/v7_capacity.json"
FA = "bench/field_audit/results/"

SOURCES = ["manuscript.tex", "supplementary_information.tex", "table2_body.tex", "table5_body.tex",
           "si_table5_body.tex", "si_table7_body.tex", "si_table8_body.tex", "si_confusion.tex"]


def _text() -> str:
    t = "\n".join((MS / f).read_text(encoding="utf-8") for f in SOURCES)
    t = t.replace("$-$", "-").replace("{,}", ",")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)          # 14,969.4 -> 14969.4
    return re.sub(r"\s+", " ", t)


def f(spec: str, v: float) -> str:
    """'+4' signed 4 dp; '4' plain 4 dp; 'pct2' x100 with 2 dp signed; 'upct2' unsigned; 'e1' 1-sig mantissa."""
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


# (label, artifact, key path, format). Values appear verbatim (after $-$ -> -) in the sources.
REG = [
    # ---- C1 (pre-registered primary) ----
    ("C1 delta", V6, "C1/primary/tost/mean_difference", "+4"),
    ("C1 ci95 lo", V6, "C1/primary/ci95/0", "+5"),
    ("C1 ci95 hi", V6, "C1/primary/ci95/1", "+5"),
    ("C1 ci90 lo", V6, "C1/primary/tost/ci90/0", "+4"),
    ("C1 y_u1 delta", V6, "C1_uncertain_as_positive/primary/tost/mean_difference", "+4"),
    ("C1 y_u1 ci lo", V6, "C1_uncertain_as_positive/primary/ci95/0", "+5"),
    ("C1b mean", V6, "C1b/seed_level/mean", "+5"),
    ("C1b ci lo", V6, "C1b/seed_level/ci95_t/0", "+5"),
    ("C1b ci hi", V6, "C1b/seed_level/ci95_t/1", "+5"),
    ("C1b boot lo", V6, "C1b/patient_bootstrap/ci95/0", "+5"),
    ("C1 PoE NLL", V6, "C1/arms/classical/nll", "4"),
    ("C1 VQC NLL", V6, "C1/arms/quantum/nll", "4"),
    ("C1 LR NLL", V6, "C1/arms/logistic/nll", "4"),
    ("C1 Gated NLL", V6, "C1/arms/learnable/nll", "4"),
    ("C1 VQC acc", V6, "C1/arms/quantum/accuracy", "4"),
    ("C1 VQC AUROC", V6, "C1/arms/quantum/macro_auroc", "4"),
    # ---- C2 checkpoint (pre-registered) ----
    ("C2 delta vs PoE", CAN, "table4_canonical/classical/global/mean", "+5"),
    ("C2 ci lo", CAN, "table4_canonical/classical/global/ci95/0", "+5"),
    ("C2 ci hi", CAN, "table4_canonical/classical/global/ci95/1", "+5"),
    ("C2 vs gated", CAN, "table4_canonical/learnable/global/mean", "+5"),
    ("C2 vs gated ci lo", CAN, "table4_canonical/learnable/global/ci95/0", "+5"),
    ("C2 VQC NLL", CAN, "arms/quantum/nll", "4"),
    ("C2 PoE NLL", CAN, "arms/classical/nll", "4"),
    ("C2 Gated NLL", CAN, "arms/learnable/nll", "4"),
    ("C2 y_u1 vs PoE", CAN, "c2_y_u1/vs_poe/mean", "+4"),
    ("C2 dECE", CAN, "paired_calibration/classical/delta_ece", "+4"),
    ("C2 dECE lo", CAN, "paired_calibration/classical/delta_ece_ci95/0", "+4"),
    ("C2 dBrier", CAN, "paired_calibration/classical/delta_brier", "+4"),
    # ---- Table 4 ----
    ("T4 Malignancy", CAN, "table4_canonical/classical/per_class/Malignancy/delta", "+4"),
    ("T4 Malignancy lo", CAN, "table4_canonical/classical/per_class/Malignancy/ci95_boot/0", "+4"),
    ("T4 HF", CAN, "table4_canonical/classical/per_class/Heart Failure/delta", "+4"),
    ("T4 PTX", CAN, "table4_canonical/classical/per_class/Pneumothorax/delta", "+4"),
    ("T4 Pneumonia", CAN, "table4_canonical/classical/per_class/Pneumonia/delta", "+4"),
    ("T4 Normal", CAN, "table4_canonical/classical/per_class/Normal/delta", "+4"),
    ("T4 Malignancy VQC NLL", CAN, "table4_canonical/classical/per_class/Malignancy/nll_quantum", "4"),
    ("T4 Malignancy PoE NLL", CAN, "table4_canonical/classical/per_class/Malignancy/nll_ref", "4"),
    ("macro", CAN, "table4_canonical/classical/macro/delta", "+5"),
    ("macro lo", CAN, "table4_canonical/classical/macro/ci95_boot/0", "+5"),
    ("macro hi", CAN, "table4_canonical/classical/macro/ci95_boot/1", "+5"),
    # ---- 10-seed (post hoc) ----
    ("C1 seeds mean", SEED, "contrasts/c1_vqc_vs_poe/global_nll/mean", "+5"),
    ("C1 seeds lo", SEED, "contrasts/c1_vqc_vs_poe/global_nll/ci95_t9/0", "+5"),
    ("C1 seeds hi", SEED, "contrasts/c1_vqc_vs_poe/global_nll/ci95_t9/1", "+5"),
    ("C2 seeds mean", SEED, "contrasts/c2_vqc_vs_poe/global_nll/mean", "+5"),
    ("C2 seeds lo", SEED, "contrasts/c2_vqc_vs_poe/global_nll/ci95_t9/0", "+5"),
    ("C2 seeds hi", SEED, "contrasts/c2_vqc_vs_poe/global_nll/ci95_t9/1", "+5"),
    ("C2 seeds vs gated", SEED, "contrasts/c2_vqc_vs_gated/global_nll/mean", "+5"),
    ("C2 seeds macro", SEED, "contrasts/c2_vqc_vs_poe/macro_nll/mean", "+5"),
    ("C2 VQC seed mean NLL", SEED, "summaries/c2_winner_vqc/test_nll/mean", "5"),
    ("C2 VQC seed SD", SEED, "summaries/c2_winner_vqc/test_nll/sd", "5"),
    # ---- R6 seed-and-patient CI ----
    ("C2 hier lo", R6, "hierarchical_seed_ci/c2_vqc_vs_poe/ci95/0", "+5"),
    ("C2 hier hi", R6, "hierarchical_seed_ci/c2_vqc_vs_poe/ci95/1", "+5"),
    ("C1 hier lo", R6, "hierarchical_seed_ci/c1_vqc_vs_poe/ci95/0", "+5"),
    ("C1 hier hi", R6, "hierarchical_seed_ci/c1_vqc_vs_poe/ci95/1", "+5"),
    # ---- M2 ----
    ("M2 order1 s0.5", MECH, "m2_surrogates/trig_order1_s0.5/test_nll", "4"),
    ("M2 order2 s0.5", MECH, "m2_surrogates/trig_order2_s0.5/test_nll", "4"),
    ("M2 poly", MECH, "m2_surrogates/poly_deg2/test_nll", "4"),
    ("M2 vqc minus order1", MECH, "m2_surrogates/trig_order1_s0.5/vqc_minus_surrogate/mean", "+4"),
    ("M2 order1 vs PoE", MECH, "m2_surrogates/trig_order1_s0.5/delta_vs_tuned_poe/mean", "+5"),
    # ---- M3 ----
    ("M3 g s=1", MECH, "m3_kernels/fusion_8q_product/geometric_difference_g_CQ", "4"),
    ("M3 BraTS g 0.25", MECH, "m3_kernels/brats_10q_iqp/bandwidth_sweep/0.25/geometric_difference_g_CQ", "2"),
    ("M3 BraTS g 2.0", MECH, "m3_kernels/brats_10q_iqp/bandwidth_sweep/2.0/geometric_difference_g_CQ", "2"),
    ("M3 BraTS KTA 0.25", MECH, "m3_kernels/brats_10q_iqp/bandwidth_sweep/0.25/kta_quantum", "3"),
    ("BraTS QKL pooled", MECH, "m3_kernels/brats_10q_iqp/official_5fold_subject_auroc/qkl_pooled_oof", "4"),
    ("BraTS RBF pooled", MECH, "m3_kernels/brats_10q_iqp/official_5fold_subject_auroc/rbf_pooled_oof", "4"),
    ("BraTS fold mean QKL", MECH, "m3_kernels/brats_10q_iqp/official_5fold_subject_auroc/qkl_fold_mean", "4"),
    # ---- compute ----
    ("VQC search s", MECH, "pareto/quantum/total_seconds_36_configs", "1"),
    ("PoE search s", MECH, "pareto/classical/total_seconds_36_configs", "1"),
    ("Gated search s", MECH, "pareto/learnable/total_seconds_36_configs", "1"),
    ("VQC selected s", V6, "C2/quantum/selected/seconds", "1"),
    ("PoE selected s", V6, "C2/classical/selected/seconds", "1"),
    # ---- field audit (mean-fold Nadeau-Bengio) ----
    ("PD lo", MECH, "field_audit_nb_mean_fold/stack_parkinsons/exact_mean_fold_nb/ci95/0", "pct2"),
    ("PD hi", MECH, "field_audit_nb_mean_fold/stack_parkinsons/exact_mean_fold_nb/ci95/1", "pct2"),
    ("Pima lo", MECH, "field_audit_nb_mean_fold/stack_pima/exact_mean_fold_nb/ci95/0", "pct2"),
    ("Pima hi", MECH, "field_audit_nb_mean_fold/stack_pima/exact_mean_fold_nb/ci95/1", "pct2"),
    ("EEG lo", MECH, "field_audit_nb_mean_fold/eeg_qsvm/exact_mean_fold_nb/ci95/0", "pct2"),
    ("EEG hi", MECH, "field_audit_nb_mean_fold/eeg_qsvm/exact_mean_fold_nb/ci95/1", "pct2"),
    ("CKD lo", MECH, "field_audit_nb_mean_fold/ckd/exact_mean_fold_nb/ci95/0", "pct2"),
    ("CKD hi", MECH, "field_audit_nb_mean_fold/ckd/exact_mean_fold_nb/ci95/1", "pct2"),
    ("Glioma hi", MECH, "field_audit_nb_mean_fold/glioma/exact_mean_fold_nb/ci95/1", "pct2"),
    ("Heart NB lo", R6, "heart_inference/nb/ci95/0", "pct2"),
    ("Heart NB hi", R6, "heart_inference/nb/ci95/1", "pct2"),
    ("Heart naive lo", R6, "heart_inference/uncorrected_paired_t/ci95/0", "pct2"),
    ("Heart naive hi", R6, "heart_inference/uncorrected_paired_t/ci95/1", "pct2"),
    ("Heart delta", R6, "heart_inference/mean", "pct2"),
    # ---- R6 re-analyses ----
    ("Vector scaling delta", R6, "vector_scaling/delta_vqc_vs_classical_vector/mean", "+4"),
    ("Vector scaling lo", R6, "vector_scaling/delta_vqc_vs_classical_vector/ci95/0", "+4"),
    ("PCA10 fold mean", R6, "brats_pca10_control/arms/pca10_tanh/fold_mean_auroc", "3"),
    ("128d fold mean", R6, "brats_pca10_control/arms/128d/fold_mean_auroc", "3"),
    ("M3 g s=0.5", R6, "m3_product_kernel/s0.5/geometric_difference_g_CQ", "2"),
    ("DCA Malignancy 0.05", R6, "dca_paired_bootstrap/per_class/Malignancy/at_0.05/dNB", "+4"),
    ("DCA Malignancy lo", R6, "dca_paired_bootstrap/per_class/Malignancy/at_0.05/ci95/0", "+4"),
    ("DCA Malignancy hi", R6, "dca_paired_bootstrap/per_class/Malignancy/at_0.05/ci95/1", "+4"),
    ("DCA HF max", R6, "dca_paired_bootstrap/per_class/Heart Failure/dNB_at_max", "+4"),
    ("Top-1 agreement", R6, "operating_points/top1_agreement_vqc_poe", "upct2"),
    # ---- v7 (Supplementary Table 6) ----
    ("v7 16q vs LR", V7, "contrasts/k16_vqc_minus_lr/delta_nll", "+4"),
    ("v7 16q vs MLP macro", V7, "contrasts/k16_vqc_minus_mlp/macro_delta_nll", "+4"),
]


@pytest.mark.parametrize("label,rel,path,spec", REG, ids=[r[0] for r in REG])
def test_number_in_sources(label, rel, path, spec):
    s = f(spec, float(get(rel, path)))
    text = _text()
    alt = s.lstrip("+")
    assert s in text or (spec.startswith(("+", "pct")) and float(get(rel, path)) >= 0 and alt in text), \
        f"{label}: artifact value '{s}' ({rel}:{path}) not found in manuscript sources"


def test_pre_registered_c1_verdict_and_ratio():
    text = _text()
    ratio = get(MECH, "pareto/quantum/total_seconds_36_configs") / get(MECH, "pareto/classical/total_seconds_36_configs")
    assert f"{ratio:.1f}" in text
    assert get(V6, "C1/primary/reading") == "quantum materially worse"
    lo = get(SEED, "contrasts/c1_vqc_vs_poe/global_nll/ci95_t9/0")
    assert lo < 0.010 and "lower bound below" in text  # 10-seed C1 is qualified, not "materially worse"


def test_withdrawn_numbers_absent():
    """Values computed on the inverted R4 split, or wrong metrics, must not reappear."""
    text = _text()
    for bad in ("0.0389", "+0.00047", "36/159", "reduced RBF pooled AUROC to 0.7643", "99.97\\% of residual", "-24.97", "+25.64",
                "starving the first-order", "zero clinical Net Benefit gain", "via finite-sample calibration overfitting"):
        assert bad not in text, f"withdrawn value/claim reappeared: {bad}"


def test_generated_inputs_present():
    for f_ in SOURCES:
        assert (MS / f_).exists(), f_
    ms = (MS / "supplementary_information.tex").read_text(encoding="utf-8")
    for inc in ("si_table5_body", "si_table7_body", "si_table8_body", "si_confusion", "table5_body"):
        assert f"\\input{{{inc}" in ms, inc


def test_repo_mirror_identical():
    """The in-repo manuscript mirror must equal the working sources (single source of truth)."""
    if MS.resolve() == MIRROR.resolve():
        pytest.skip("running on the mirror itself")
    diffs = [f_ for f_ in SOURCES if (MS / f_).read_bytes() != (MIRROR / f_).read_bytes()]
    assert not diffs, f"repo mirror out of sync, run bench/revision_r6/sync_manuscript.py: {diffs}"
