"""R12-4: Add Nadeau-Bengio 95% CIs for S and E per task (gap_accounting_v3.json)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import stats

from bench.revision_r7.run_r7_b1_b2_attribution import FA_RES
from bench.revision_r11.diagnose_gap_accounting import FACTOR_SPECS

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R11 = ROOT / "results" / "revision_r11"
MF = R11 / "matched_factorials"
OUT = ROOT / "results" / "revision_r12" / "gap_accounting_v3.json"


def _cell_se(cell: dict) -> float:
    lo, hi = cell["delta"]["ci95"]
    df = max(int(cell.get("folds", 25)) - 1, 1)
    tcrit = float(stats.t.ppf(0.975, df))
    return float((hi - lo) / (2.0 * tcrit))


def _cell_by_bits(cells: list[dict], fmap: dict[str, tuple[str, str]]) -> dict[tuple[int, ...], dict]:
    names = list(fmap.keys())
    return {tuple(1 if c[f] == fmap[f][0] else 0 for f in names): c for c in cells}


def main() -> None:
    ga2 = json.loads((R11 / "gap_accounting_v2.json").read_text(encoding="utf-8"))
    b12 = json.loads((R7 / "r7_b1_b2_attribution.json").read_text(encoding="utf-8"))
    b4 = json.loads((R7 / "r7_b4_new_studies.json").read_text(encoding="utf-8"))
    pima_fac = json.loads((FA_RES / "factors_pima.json").read_text(encoding="utf-8"))

    cells_by_key = {
        "ckd": b12["B2_factorials"]["ckd"]["cells"],
        "stack_parkinsons": json.loads((MF / "stack_parkinsons.json").read_text(encoding="utf-8"))["cells"],
        "stack_pima": pima_fac["cells"],
        "eeg_qsvm": json.loads((MF / "eeg_qsvm.json").read_text(encoding="utf-8"))["cells"],
        "glioma": json.loads((MF / "glioma.json").read_text(encoding="utf-8"))["cells"],
        "heart_qnn": json.loads((MF / "heart_qnn.json").read_text(encoding="utf-8"))["cells"],
        "tudisco_heart_failure": json.loads((MF / "tudisco_heart_failure.json").read_text(encoding="utf-8"))["cells"],
        "tudisco_diabetes": json.loads((MF / "tudisco_diabetes.json").read_text(encoding="utf-8"))["cells"],
        "li_pd_telemon": json.loads((MF / "li_pd_telemon.json").read_text(encoding="utf-8"))["cells"],
        "abdulsalam_cleveland": b4["abdulsalam_cleveland"]["factorial"]["cells"],
    }

    tcrit = float(stats.t.ppf(0.975, 24))
    rows = []
    for t in ga2["tasks"]:
        k_key = t["task_key"]
        fmap = FACTOR_SPECS[k_key]
        k = len(fmap)
        table = _cell_by_bits(cells_by_key[k_key], fmap)

        se_auth = _cell_se(table[(1,) * k])
        sym_lo, sym_hi = t["headline_symmetric_ci95"]
        se_sym = float((sym_hi - sym_lo) / (2.0 * tcrit))
        se_S = math.sqrt(se_auth ** 2 + se_sym ** 2)
        S = float(t["shift_S"])
        S_ci95 = [S - tcrit * se_S, S + tcrit * se_S]

        se_base = _cell_se(table[(0,) * k])
        se_e_sq = (k * se_base) ** 2
        for j in range(k):
            bits = [0] * k
            bits[j] = 1
            se_e_sq += _cell_se(table[tuple(bits)]) ** 2
        se_E = math.sqrt(se_e_sq)
        E = float(t["explained_main_effects_E"])
        E_ci95 = [E - tcrit * se_E, E + tcrit * se_E]

        s_includes_zero = (S_ci95[0] <= 0.0 <= S_ci95[1])
        if not t["qualifies_for_causal_attribution"]:
            decomp_flag = "not_applicable"
        elif s_includes_zero:
            decomp_flag = "descriptive decomposition"
        else:
            decomp_flag = "confirmatory_shift_nonzero"

        # Fix top_pure_factor label for negative E/S (e.g. Parkinson's Voice: 3-way interaction)
        top_driver = (
            "3-way interaction"
            if (t["qualifies_for_causal_attribution"] and t["pct_S_explained_by_main_effects"] is not None and t["pct_S_explained_by_main_effects"] < 0)
            else t["top_pure_factor"]
        )

        rows.append({
            **t,
            "top_driver_label": top_driver,
            "se_S": se_S,
            "shift_S_ci95": S_ci95,
            "S_ci95_includes_zero": s_includes_zero,
            "se_E": se_E,
            "explained_E_ci95": E_ci95,
            "decomposition_flag": decomp_flag,
        })

    out = {
        **{k: v for k, v in ga2.items() if k != "tasks"},
        "ci_method": "Nadeau-Bengio cell-level SEs (df=24), conservative independent-cell propagation",
        "tasks": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("Task                   | S (95% CI)                 | E (95% CI)                 | Flag")
    for r in rows:
        sci = r["shift_S_ci95"]
        eci = r["explained_E_ci95"]
        print(
            f"{r['task_key']:22s} | {r['shift_S']*100:+6.2f} [{sci[0]*100:+6.2f}, {sci[1]*100:+6.2f}] | "
            f"{r['explained_main_effects_E']*100:+6.2f} [{eci[0]*100:+6.2f}, {eci[1]*100:+6.2f}] | {r['decomposition_flag']}"
        )


if __name__ == "__main__":
    main()
