"""R10-1 & R10-2: Gap accounting and reproduction fidelity across the 10 audited tasks."""
from __future__ import annotations

import json
from pathlib import Path

from bench.revision_r7.run_r7_b1_b2_attribution import FA_RES

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT = ROOT / "results" / "revision_r10" / "gap_accounting.json"

# Mapping from B2 key -> B1 display name and author-protocol cell selector
TASK_MAP = [
    ("ckd", "CKD (Parthasarathi et al.)", {"comparator": "untuned_rf", "prep_scope": "global"}),
    ("stack_parkinsons", "Parkinson's Voice (Daga et al.)", {"comparator": "untuned_rbf", "cv_unit": "recording", "pca_scope": "global"}),
    ("stack_pima", "Pima Diabetes (Daga et al.)", {"comparator": "untuned_rbf", "pca_scope": "global"}),
    ("eeg_qsvm", "Schizophrenia EEG (Aksoy & Cattan)", {"comparator": "untuned_svm", "cv_unit": "epoch_5s"}),
    ("glioma", "Glioma Grading (Akpinar & Oduncuoglu)", {"comparator": "untuned_svc", "prep_scope": "global"}),
    ("heart_qnn", "Heart Disease 10% (Ghisoni et al.)", {"comparator": "untuned_nn", "stopping": "test_cost"}),
    ("tudisco_heart_failure", "Heart Failure (Tudisco et al.)", {"comparator": "untuned", "prep_scope": "global"}),
    ("tudisco_diabetes", "Diabetes QSVM (Tudisco et al.)", {"comparator": "untuned", "prep_scope": "global"}),
    ("li_pd_telemon", "Parkinson's Telemonitoring (Li et al.)", {"comparator": "untuned", "cv_unit": "recording"}),
    ("abdulsalam_cleveland", "Cleveland Heart (Abdulsalam et al.)", {"comparator": "untuned", "prep_scope": "global"}),
]


def _find_cell(cells: list[dict], selector: dict[str, str]) -> dict:
    for c in cells:
        if all(c.get(k) == v for k, v in selector.items()):
            return c
    raise KeyError(f"No cell matching {selector} in {len(cells)} cells")


def main() -> None:
    merged = json.loads((R7 / "r7_b1_b2_merged_10tasks.json").read_text(encoding="utf-8"))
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

    b1_by_name = {r["task"]: r for r in merged["B1_10tasks"]}
    b2_by_key = merged["B2_linear_attribution_10tasks"]

    rows = []
    for key, b1_name, selector in TASK_MAP:
        b1 = b1_by_name[b1_name]
        b2 = b2_by_key[key]
        paper_cell = _find_cell(cells_by_key[key], selector)
        pub_delta = float(b1["published_delta"])
        rep_delta = float(paper_cell["delta"]["mean"])
        rep_ci95 = [float(paper_cell["delta"]["ci95"][0]), float(paper_cell["delta"]["ci95"][1])]
        rep_hw = 0.5 * (rep_ci95[1] - rep_ci95[0])
        tol = max(0.03, rep_hw)
        abs_diff = abs(pub_delta - rep_delta)
        reproduced = abs_diff <= tol

        sym_cell_delta = float(b2["symmetric_cell_delta"])
        sym_b1_delta = float(b1["retest_mean"])
        sym_b1_ci95 = [float(b1["retest_ci95"][0]), float(b1["retest_ci95"][1])]
        shift = rep_delta - sym_cell_delta
        effects = {k: float(v["beta"]) for k, v in b2["main_effects"].items()}
        sum_effects = sum(effects.values())
        residual = shift - sum_effects
        pct_explained = (100.0 * sum_effects / shift) if abs(shift) > 1e-9 else None
        top_factor = max(effects.items(), key=lambda kv: abs(kv[1]))[0]

        rows.append({
            "task_key": key,
            "task": b1_name,
            "metric": b1["metric"],
            "published_delta": pub_delta,
            "reproduced_author_delta": rep_delta,
            "reproduced_author_ci95": rep_ci95,
            "reproduced_ci_half_width": rep_hw,
            "fidelity_tolerance": tol,
            "abs_pub_minus_rep": abs_diff,
            "reproduced": reproduced,
            "fidelity_status": "Reproduced" if reproduced else "Not reproduced as published",
            "symmetric_cell_delta": sym_cell_delta,
            "symmetric_b1_delta": sym_b1_delta,
            "symmetric_b1_ci95": sym_b1_ci95,
            "verdict_3way": b1["verdict_3way"],
            "author_to_symmetric_shift": shift,
            "main_effects": effects,
            "sum_attributable_effects": sum_effects,
            "residual": residual,
            "pct_shift_explained": pct_explained,
            "top_factor": top_factor,
        })

    n_rep = sum(1 for r in rows if r["reproduced"])
    out = {
        "tolerance_rule": "|published_delta - reproduced_author_delta| <= max(0.03, reproduced_95pct_CI_half_width)",
        "n_tasks": len(rows),
        "n_reproduced": n_rep,
        "n_not_reproduced": len(rows) - n_rep,
        "tasks": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for r in rows:
        pct_s = f"{r['pct_shift_explained']:.1f}%" if r["pct_shift_explained"] is not None else "N/A"
        print(
            f"{r['task_key']:22s} | pub={r['published_delta']*100:+6.2f} | "
            f"rep={r['reproduced_author_delta']*100:+6.2f} (tol={r['fidelity_tolerance']*100:5.2f}) | "
            f"{r['fidelity_status']:27s} | sym={r['symmetric_cell_delta']*100:+6.2f} | "
            f"shift={r['author_to_symmetric_shift']*100:+6.2f} | sum={r['sum_attributable_effects']*100:+6.2f} | "
            f"res={r['residual']*100:+5.2f} | exp={pct_s:6s} | top={r['top_factor']}"
        )


if __name__ == "__main__":
    main()
