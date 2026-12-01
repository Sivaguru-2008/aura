"""R11-1: Diagnose the R10 '100% explained' gap accounting result across all 10 tasks."""
from __future__ import annotations

import json
from pathlib import Path

from bench.revision_r7.run_r7_b1_b2_attribution import FA_RES

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R10 = ROOT / "results" / "revision_r10"
OUT = ROOT / "results" / "revision_r11" / "gap_accounting_diagnosis.json"

FACTOR_SPECS = {
    "ckd": {"comparator": ("untuned_rf", "nested_selected"), "prep_scope": ("global", "in_fold")},
    "stack_parkinsons": {
        "comparator": ("untuned_rbf", "nested_selected"),
        "cv_unit": ("recording", "subject"),
        "pca_scope": ("global", "in_fold"),
    },
    "stack_pima": {"comparator": ("untuned_rbf", "nested_selected"), "pca_scope": ("global", "in_fold")},
    "eeg_qsvm": {"comparator": ("untuned_svm", "nested_selected"), "cv_unit": ("epoch_5s", "subject")},
    "glioma": {"comparator": ("untuned_svc", "nested_selected"), "prep_scope": ("global", "in_fold")},
    "heart_qnn": {"comparator": ("untuned_nn", "nested_selected"), "stopping": ("test_cost", "val_split")},
    "tudisco_heart_failure": {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")},
    "tudisco_diabetes": {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")},
    "li_pd_telemon": {"comparator": ("untuned", "nested_selected"), "cv_unit": ("recording", "subject")},
    "abdulsalam_cleveland": {"comparator": ("untuned", "nested_selected"), "prep_scope": ("global", "in_fold")},
}


def _cell_lookup(cells: list[dict], fmap: dict[str, tuple[str, str]]) -> dict[tuple[int, ...], float]:
    names = list(fmap.keys())
    out = {}
    for c in cells:
        bits = tuple(1 if c[f] == fmap[f][0] else 0 for f in names)
        out[bits] = float(c["delta"]["mean"])
    return out


def _saturated_decomposition(cells: list[dict], fmap: dict[str, tuple[str, str]]) -> dict:
    names = list(fmap.keys())
    k = len(names)
    table = _cell_lookup(cells, fmap)
    base = table[(0,) * k]
    paper = table[(1,) * k]
    pure_main = {}
    for j, fname in enumerate(names):
        bits = [0] * k
        bits[j] = 1
        pure_main[fname] = table[tuple(bits)] - base
    interactions = {}
    if k == 2:
        b12 = table[(1, 1)] - table[(1, 0)] - table[(0, 1)] + table[(0, 0)]
        interactions[f"{names[0]}*{names[1]}"] = b12
    elif k == 3:
        b12 = table[(1, 1, 0)] - table[(1, 0, 0)] - table[(0, 1, 0)] + table[(0, 0, 0)]
        b13 = table[(1, 0, 1)] - table[(1, 0, 0)] - table[(0, 0, 1)] + table[(0, 0, 0)]
        b23 = table[(0, 1, 1)] - table[(0, 1, 0)] - table[(0, 0, 1)] + table[(0, 0, 0)]
        b123 = (
            table[(1, 1, 1)]
            - table[(1, 1, 0)] - table[(1, 0, 1)] - table[(0, 1, 1)]
            + table[(1, 0, 0)] + table[(0, 1, 0)] + table[(0, 0, 1)]
            - table[(0, 0, 0)]
        )
        interactions[f"{names[0]}*{names[1]}"] = b12
        interactions[f"{names[0]}*{names[2]}"] = b13
        interactions[f"{names[1]}*{names[2]}"] = b23
        interactions[f"{names[0]}*{names[1]}*{names[2]}"] = b123
    return {
        "factorial_symmetric_corner": base,
        "factorial_paper_corner": paper,
        "pure_main_effects": pure_main,
        "pure_main_sum": sum(pure_main.values()),
        "interactions": interactions,
        "interaction_sum": sum(interactions.values()),
    }


def main() -> None:
    ga10 = json.loads((R10 / "gap_accounting.json").read_text(encoding="utf-8"))
    b12 = json.loads((R7 / "r7_b1_b2_attribution.json").read_text(encoding="utf-8"))
    b4 = json.loads((R7 / "r7_b4_new_studies.json").read_text(encoding="utf-8"))
    pd_fac = json.loads((FA_RES / "factors_parkinsons.json").read_text(encoding="utf-8"))
    pima_fac = json.loads((FA_RES / "factors_pima.json").read_text(encoding="utf-8"))

    cells_by_key = {
        "stack_parkinsons": pd_fac["cells"],
        "stack_pima": pima_fac["cells"],
        "ckd": b12["B2_factorials"]["ckd"]["cells"],
        "glioma": b12["B2_factorials"]["glioma"]["cells"],
        "heart_qnn": b12["B2_factorials"]["heart_qnn"]["cells"],
        "eeg_qsvm": b12["B2_factorials"]["eeg_qsvm"]["cells"],
        "tudisco_heart_failure": b4["tudisco_heart_failure"]["factorial"]["cells"],
        "tudisco_diabetes": b4["tudisco_diabetes"]["factorial"]["cells"],
        "li_pd_telemon": b4["li_pd_telemon"]["factorial"]["cells"],
        "abdulsalam_cleveland": b4["abdulsalam_cleveland"]["factorial"]["cells"],
    }

    rows = []
    for t in ga10["tasks"]:
        k = t["task_key"]
        fmap = FACTOR_SPECS[k]
        sat = _saturated_decomposition(cells_by_key[k], fmap)
        sym_mismatch = sat["factorial_symmetric_corner"] - float(t["symmetric_b1_delta"])
        headline_shift = float(t["reproduced_author_delta"]) - float(t["symmetric_b1_delta"])
        rows.append({
            "task_key": k,
            "task": t["task"],
            "published_delta": float(t["published_delta"]),
            "headline_author_delta": float(t["reproduced_author_delta"]),
            "headline_symmetric_delta": float(t["symmetric_b1_delta"]),
            "headline_shift_S": headline_shift,
            "r10_factorial_paper_corner": sat["factorial_paper_corner"],
            "r10_factorial_symmetric_corner": sat["factorial_symmetric_corner"],
            "symmetric_corner_mismatch": sym_mismatch,
            "r10_ols_main_effects_no_interaction": t["main_effects"],
            "r10_ols_sum": float(t["sum_attributable_effects"]),
            "r10_pct_explained_reported": t["pct_shift_explained"],
            "saturated_pure_main_effects": sat["pure_main_effects"],
            "saturated_pure_main_sum": sat["pure_main_sum"],
            "saturated_interactions": sat["interactions"],
            "saturated_interaction_sum": sat["interaction_sum"],
        })

    out = {
        "diagnosis_summary": (
            "R10 reported ~100% explained on 9/10 tasks (and 105.2% on Parkinson's) for two reasons: "
            "(1) R10 defined shift using the factorial's own symmetric corner rather than the headline "
            "5x5 nested CV symmetric re-test, hiding corner mismatches up to -19.28 pp (Tudisco Heart Failure) "
            "and -10.10 pp (EEG); (2) R10's OLS model omitted interaction terms on 2^2 designs, where "
            "b1_OLS + b2_OLS == Delta_11 - Delta_00 identically by algebra because each main effect absorbs "
            "half of the two-way interaction b12."
        ),
        "n_tasks": len(rows),
        "tasks": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("Task                   | pub    | auth   | h_sym  | f_sym  | mism   | r10_%  | pure_E | inter_I")
    for r in rows:
        print(
            f"{r['task_key']:22s} | {r['published_delta']*100:+6.2f} | {r['headline_author_delta']*100:+6.2f} | "
            f"{r['headline_symmetric_delta']*100:+6.2f} | {r['r10_factorial_symmetric_corner']*100:+6.2f} | "
            f"{r['symmetric_corner_mismatch']*100:+6.2f} | {r['r10_pct_explained_reported']:6.1f} | "
            f"{r['saturated_pure_main_sum']*100:+6.2f} | {r['saturated_interaction_sum']*100:+6.2f}"
        )


if __name__ == "__main__":
    main()
