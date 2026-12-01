"""R10-14: Benjamini-Hochberg FDR correction across all post-hoc hypothesis tests."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R8 = ROOT / "results" / "revision_r8"
R9 = ROOT / "results" / "revision_r9"
OUT = ROOT / "results" / "revision_r10" / "posthoc_fdr.json"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, pvals[i] * m / rank)
        q[i] = val
        prev = val
    return q


def main() -> None:
    c5 = _load(R7 / "r7_chexpert_5class.json")
    b5 = _load(R7 / "r7_b5_ehr_cohort.json")
    v7 = _load(R7 / "r7_c2_v7_capacity.json")
    fair = _load(R8 / "fairness_interaction.json")
    mac = _load(R8 / "r8_macro_seed_breakdown.json")
    c4r = _load(R8 / "c4_recalibrated.json")
    b3_r9 = _load(R9 / "b3_qml_regex.json")

    tests = [
        ("5-class C1: Default VQC vs PoE (yu0)", float(c5["C1"]["y_u0"]["primary"]["tost"]["p_two_sided"])),
        ("5-class C1: Default VQC vs PoE (yu1)", float(c5["C1"]["y_u1"]["primary"]["tost"]["p_two_sided"])),
        ("5-class C1b: Ring CNOT vs No-CNOT (10 seeds)", float(c5["C1b"]["seed_level"]["p"])),
        ("5-class C2: Tuned VQC vs PoE TOST (yu0)", float(c5["C2"]["primary"]["tost"]["p_tost"])),
        ("5-class C2: Tuned VQC vs Gated TOST (yu0)", float(c5["C2"]["vs_gated"]["tost"]["p_tost"])),
        ("5-class C2: Tuned VQC vs PoE TOST (yu1)", float(c5["C2"]["y_u1"]["vs_poe"]["tost"]["p_tost"])),
        ("5-class C2 10-seed: VQC vs PoE TOST", float(c5["seeds_10"]["contrasts"]["c2_vqc_vs_poe"]["p_tost_hier"])),
        ("5-class C2 10-seed: VQC vs Gated TOST", float(c5["seeds_10"]["contrasts"]["c2_vqc_vs_gated"]["p_tost_hier"])),
        ("5-class M2: VQC vs Order-2 Fourier LR", float(c5["m2"]["trig_order2_s0.5"]["vqc_minus_surrogate"]["p"])),
        ("5-class 16q PCA: VQC vs LR", float(v7["contrasts"]["k16_vqc_minus_lr"]["p_two_sided"])),
        ("Diabetes EHR (B5): VQC vs PoE TOST", float(b5["contrasts"]["vqc_vs_poe"]["p_tost"])),
        ("Diabetes EHR (B5): VQC vs Order-1 Fourier LR", float(b5["contrasts"]["vqc_vs_trig1"]["p_two_sided"])),
        ("C4 Shot noise vs PoE (NLL)", float(c4r["shot_noise_only"]["no_recalibration"]["p_vs_poe"])),
        ("C4 FakeMarrakesh uncal vs PoE (NLL)", float(c4r["noise_model"]["no_recalibration"]["p_vs_poe"])),
        ("C4 FakeMarrakesh recal vs PoE (NLL)", float(c4r["noise_model"]["recalibrated"]["p_vs_poe"])),
        ("CheXpert 5-class macro 10-seed TOST", float(mac["seeds_10_macro_p_tost"])),
        ("Fairness HC3: Sex interaction", float(fair["sex_interaction_male_vs_female"]["p_interaction"])),
        ("Fairness HC3: Age joint Wald", float(fair["age_band_interaction_ref_lt40"]["p_joint_chi2"])),
        ("Fairness HC3: Age linear trend", float(fair["age_continuous_per_10yr"]["p_interaction"])),
        ("Checklist B3: 20 classical vs 10 QML (total)", float(b3_r9["method_matched_comparisons"]["all_20_classical_vs_10_qml"]["p_total_one_sided"])),
        ("Checklist B3: 20 classical vs 10 QML (core)", float(b3_r9["method_matched_comparisons"]["all_20_classical_vs_10_qml"]["p_core_one_sided"])),
        ("Checklist B3: 10 SciRep vs 10 QML (total)", float(b3_r9["method_matched_comparisons"]["10_venue_matched_scientific_reports_vs_10_qml"]["p_total_one_sided"])),
        ("Checklist B3: 12 SciRep vs 10 QML (total)", float(b3_r9["method_matched_comparisons"]["all_12_scientific_reports_classical_vs_10_qml"]["p_total_one_sided"])),
        ("Checklist B3: 12 SciRep vs 10 QML (core)", float(b3_r9["method_matched_comparisons"]["all_12_scientific_reports_classical_vs_10_qml"]["p_core_one_sided"])),
    ]

    qs = bh_fdr([p for _, p in tests])
    rows = [{"test": name, "p_raw": p, "q_bh": q} for (name, p), q in zip(tests, qs)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"n_posthoc_tests": len(rows), "tests": rows}, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['test']:46s} | p={r['p_raw']:.3e} | q_BH={r['q_bh']:.3e}")


if __name__ == "__main__":
    main()
