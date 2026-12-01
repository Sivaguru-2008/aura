"""R11-2 & R11-3: Recompute gap accounting (pure main effects E/S, corner-matched) and fidelity_v2."""
from __future__ import annotations

import json
from pathlib import Path

from bench.revision_r7.run_r7_b1_b2_attribution import FA_RES
from bench.revision_r11.compute_fidelity_v2 import classify_fidelity
from bench.revision_r11.diagnose_gap_accounting import FACTOR_SPECS, _saturated_decomposition

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
MF = ROOT / "results" / "revision_r11" / "matched_factorials"
OUT_GA = ROOT / "results" / "revision_r11" / "gap_accounting_v2.json"
OUT_FID = ROOT / "results" / "revision_r11" / "fidelity_v2.json"

TASK_ORDER = [
    ("ckd", "CKD (Parthasarathi et al.)"),
    ("stack_parkinsons", "Parkinson's Voice (Daga et al.)"),
    ("stack_pima", "Pima Diabetes (Daga et al.)"),
    ("eeg_qsvm", "Schizophrenia EEG (Aksoy & Cattan)"),
    ("glioma", "Glioma Grading (Akpinar & Oduncuoglu)"),
    ("heart_qnn", "Heart Disease 10% (Ghisoni et al.)"),
    ("tudisco_heart_failure", "Heart Failure (Tudisco et al.)"),
    ("tudisco_diabetes", "Diabetes QSVM (Tudisco et al.)"),
    ("li_pd_telemon", "Parkinson's Telemonitoring (Li et al.)"),
    ("abdulsalam_cleveland", "Cleveland Heart (Abdulsalam et al.)"),
]


def _find_corner(cells: list[dict], fmap: dict[str, tuple[str, str]], paper: bool) -> dict:
    idx = 0 if paper else 1
    for c in cells:
        if all(c.get(f) == fmap[f][idx] for f in fmap):
            return c
    raise KeyError(f"Missing {'paper' if paper else 'symmetric'} corner for {fmap}")


def main() -> None:
    merged = json.loads((R7 / "r7_b1_b2_merged_10tasks.json").read_text(encoding="utf-8"))
    b12 = json.loads((R7 / "r7_b1_b2_attribution.json").read_text(encoding="utf-8"))
    b4 = json.loads((R7 / "r7_b4_new_studies.json").read_text(encoding="utf-8"))
    pd_fac = json.loads((FA_RES / "factors_parkinsons.json").read_text(encoding="utf-8"))
    pima_fac = json.loads((FA_RES / "factors_pima.json").read_text(encoding="utf-8"))

    b1_by_name = {r["task"]: r for r in merged["B1_10tasks"]}

    # Use corner-matched factorials where rerun, original where |mismatch| < 1.0 pp
    cells_by_key = {
        "ckd": (b12["B2_factorials"]["ckd"]["cells"], "original_r7_within_1pp"),
        "stack_parkinsons": (json.loads((MF / "stack_parkinsons.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "stack_pima": (pima_fac["cells"], "original_r7_within_1pp"),
        "eeg_qsvm": (json.loads((MF / "eeg_qsvm.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "glioma": (json.loads((MF / "glioma.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "heart_qnn": (json.loads((MF / "heart_qnn.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "tudisco_heart_failure": (json.loads((MF / "tudisco_heart_failure.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "tudisco_diabetes": (json.loads((MF / "tudisco_diabetes.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "li_pd_telemon": (json.loads((MF / "li_pd_telemon.json").read_text(encoding="utf-8"))["cells"], "r11_corner_matched_rerun"),
        "abdulsalam_cleveland": (b4["abdulsalam_cleveland"]["factorial"]["cells"], "original_r7_within_1pp"),
    }

    r10_ga = json.loads((ROOT / "results" / "revision_r10" / "gap_accounting.json").read_text(encoding="utf-8"))
    r10_by_key = {t["task_key"]: t for t in r10_ga["tasks"]}

    ga_rows = []
    fid_rows = []
    fid_counts = {
        "Reproduced": 0,
        "Direction reproduced, magnitude differs": 0,
        "Not reproduced (sign differs or no gap)": 0,
    }
    fid_changes = []

    for key, b1_name in TASK_ORDER:
        b1 = b1_by_name[b1_name]
        fmap = FACTOR_SPECS[key]
        cells, source_tag = cells_by_key[key]
        paper_cell = _find_corner(cells, fmap, paper=True)
        sym_cell = _find_corner(cells, fmap, paper=False)
        sat = _saturated_decomposition(cells, fmap)

        pub = float(b1["published_delta"])
        auth_delta = float(paper_cell["delta"]["mean"])
        auth_ci = [float(paper_cell["delta"]["ci95"][0]), float(paper_cell["delta"]["ci95"][1])]
        sym_b1 = float(b1["retest_mean"])
        sym_b1_ci = [float(b1["retest_ci95"][0]), float(b1["retest_ci95"][1])]
        fac_sym = float(sym_cell["delta"]["mean"])
        corner_mismatch = fac_sym - sym_b1

        S = auth_delta - sym_b1
        E = float(sat["pure_main_sum"])
        I = float(sat["interaction_sum"])
        R = S - E - I

        fid_status, fid_reason = classify_fidelity(pub, auth_delta, auth_ci)
        fid_counts[fid_status] += 1

        old_fid = r10_by_key[key]["fidelity_status"]
        if old_fid != fid_status:
            fid_changes.append({
                "task_key": key,
                "task": b1_name,
                "old_rule": old_fid,
                "new_rule": fid_status,
                "reason": fid_reason,
            })

        qualifies_causal = (fid_status in ("Reproduced", "Direction reproduced, magnitude differs")) and (abs(S) >= 0.02)
        if abs(S) < 0.02:
            pct_E = None
            pct_note = "shift too small to decompose (|S| < 2 pp)"
        else:
            pct_E = 100.0 * E / S
            pct_note = "computed"

        top_factor = max(sat["pure_main_effects"].items(), key=lambda kv: abs(kv[1]))[0]

        ga_rows.append({
            "task_key": key,
            "task": b1_name,
            "metric": b1["metric"],
            "factorial_source": source_tag,
            "published_delta": pub,
            "headline_author_delta": auth_delta,
            "headline_author_ci95": auth_ci,
            "headline_symmetric_delta": sym_b1,
            "headline_symmetric_ci95": sym_b1_ci,
            "factorial_paper_corner": sat["factorial_paper_corner"],
            "factorial_symmetric_corner": fac_sym,
            "symmetric_corner_mismatch": corner_mismatch,
            "verdict_3way": b1["verdict_3way"],
            "fidelity_status": fid_status,
            "qualifies_for_causal_attribution": qualifies_causal,
            "shift_S": S,
            "main_effects_pure": sat["pure_main_effects"],
            "explained_main_effects_E": E,
            "interactions": sat["interactions"],
            "interaction_sum_I": I,
            "residual_R": R,
            "pct_S_explained_by_main_effects": pct_E,
            "pct_explained_note": pct_note,
            "top_pure_factor": top_factor,
        })

        fid_rows.append({
            "task_key": key,
            "task": b1_name,
            "metric": b1["metric"],
            "published_delta": pub,
            "reproduced_author_delta": auth_delta,
            "reproduced_author_ci95": auth_ci,
            "old_rule_status": old_fid,
            "new_rule_status": fid_status,
            "classification_reason": fid_reason,
        })

    n_causal = sum(1 for r in ga_rows if r["qualifies_for_causal_attribution"])
    max_mismatch = max(abs(r["symmetric_corner_mismatch"]) for r in ga_rows)

    ga_out = {
        "corner_matching_tolerance": 0.01,
        "max_abs_symmetric_corner_mismatch": max_mismatch,
        "n_tasks": len(ga_rows),
        "n_qualifying_causal_attribution": n_causal,
        "fidelity_counts": fid_counts,
        "tasks": ga_rows,
    }
    fid_out = {
        "rule": "Reproduced: same sign as published AND published_delta in reproduced 95% CI; "
                "Direction reproduced, magnitude differs: same sign AND published_delta outside 95% CI; "
                "Not reproduced (sign differs or no gap): sign differs or published 0 excluded by CI.",
        "n_tasks": len(fid_rows),
        "counts": fid_counts,
        "changes_from_r10": fid_changes,
        "tasks": fid_rows,
    }
    OUT_GA.write_text(json.dumps(ga_out, indent=2) + "\n", encoding="utf-8")
    OUT_FID.write_text(json.dumps(fid_out, indent=2) + "\n", encoding="utf-8")

    print(f"Max |corner mismatch|: {max_mismatch*100:.2f} pp | Causal-qualifying tasks: {n_causal}/10")
    print("Fidelity counts:", fid_counts)
    print("\nTask                   | pub    | auth   | sym    | S      | E      | I      | R     | E/S %  | Fidelity")
    for r in ga_rows:
        pct_s = f"{r['pct_S_explained_by_main_effects']:6.1f}" if r["pct_S_explained_by_main_effects"] is not None else "   n/a"
        print(
            f"{r['task_key']:22s} | {r['published_delta']*100:+6.2f} | {r['headline_author_delta']*100:+6.2f} | "
            f"{r['headline_symmetric_delta']*100:+6.2f} | {r['shift_S']*100:+6.2f} | "
            f"{r['explained_main_effects_E']*100:+6.2f} | {r['interaction_sum_I']*100:+6.2f} | "
            f"{r['residual_R']*100:+5.2f} | {pct_s} | {r['fidelity_status']}"
        )


if __name__ == "__main__":
    main()
