"""R13-1: Recompute Table 2 per-task main effects and pooled DL meta-analysis from corner-matched factorials."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import stats

from bench.revision_r7.run_r7_b1_b2_attribution import FA_RES, _dersimonian_laird
from bench.revision_r11.diagnose_gap_accounting import FACTOR_SPECS
from bench.revision_r12.compute_gap_accounting_v3 import _cell_by_bits, _cell_se

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R11 = ROOT / "results" / "revision_r11"
R12 = ROOT / "results" / "revision_r12"
MF = R11 / "matched_factorials"
OUT = ROOT / "results" / "revision_r13" / "attribution_v3.json"


def _pi95(entry: dict) -> list[float] | None:
    k = entry["k_studies"]
    if k < 4:
        return None
    mu = float(entry["mu_re"])
    se = float(entry["se_re"])
    tau2 = float(entry["tau2"])
    t_crit = float(stats.t.ppf(0.975, df=k - 2))
    hw = t_crit * math.sqrt(se ** 2 + tau2)
    return [mu - hw, mu + hw]


def main() -> None:
    ga3 = json.loads((R12 / "gap_accounting_v3.json").read_text(encoding="utf-8"))
    b12 = json.loads((R7 / "r7_b1_b2_attribution.json").read_text(encoding="utf-8"))
    b4 = json.loads((R7 / "r7_b4_new_studies.json").read_text(encoding="utf-8"))
    pima_fac = json.loads((FA_RES / "factors_pima.json").read_text(encoding="utf-8"))
    pi_old = json.loads((R11 / "prediction_intervals_v2.json").read_text(encoding="utf-8"))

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

    per_task = {}
    for t in ga3["tasks"]:
        key = t["task_key"]
        fmap = FACTOR_SPECS[key]
        names = list(fmap.keys())
        k = len(names)
        table = _cell_by_bits(cells_by_key[key], fmap)
        se_base = _cell_se(table[(0,) * k])

        effs = {}
        for j, fname in enumerate(names):
            bits = [0] * k
            bits[j] = 1
            beta = float(t["main_effects_pure"][fname])
            se_eff = math.sqrt(_cell_se(table[tuple(bits)]) ** 2 + se_base ** 2)
            effs[fname] = {"beta": beta, "se": se_eff}

        # Verify sum of main effects == E in Table 1
        sum_b = sum(v["beta"] for v in effs.values())
        assert abs(sum_b - t["explained_main_effects_E"]) < 1e-12, f"Mismatch on {key}"
        per_task[key] = {
            "task": t["task"],
            "metric": t["metric"],
            "main_effects": effs,
            "sum_main_effects_E": sum_b,
        }

    comp_list = [(k, per_task[k]["main_effects"]["comparator"]["beta"], per_task[k]["main_effects"]["comparator"]["se"]) for k in per_task]
    prep_list = [
        (k, per_task[k]["main_effects"][pk]["beta"], per_task[k]["main_effects"][pk]["se"])
        for k in per_task
        for pk in ("pca_scope", "prep_scope")
        if pk in per_task[k]["main_effects"]
    ]
    leak_list = [
        (k, per_task[k]["main_effects"]["cv_unit"]["beta"], per_task[k]["main_effects"]["cv_unit"]["se"])
        for k in per_task
        if "cv_unit" in per_task[k]["main_effects"]
    ]
    stop_list = [
        ("heart_qnn", per_task["heart_qnn"]["main_effects"]["stopping"]["beta"], per_task["heart_qnn"]["main_effects"]["stopping"]["se"])
    ]

    meta = {}
    for mkey, elist in (
        ("untuned_comparator", comp_list),
        ("global_preprocessing", prep_list),
        ("subject_leakage", leak_list),
        ("test_set_stopping", stop_list),
    ):
        dl = _dersimonian_laird(elist)
        pi = _pi95(dl)
        meta[mkey] = {**dl, "pi95": pi, "pi_note": "not informative (k < 4)" if pi is None else "reported"}

    out = {
        "overall_retest_meta": pi_old["overall_retest_meta"],
        "per_task_pure_main_effects": per_task,
        "B2_meta_analysis_10tasks": meta,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== Old (R7/R10 fixed-config OLS) vs New (R13 corner-matched pure main effects) ===")
    for mkey in ("untuned_comparator", "global_preprocessing", "subject_leakage", "test_set_stopping"):
        o = pi_old["B2_meta_analysis_10tasks"][mkey]
        n = meta[mkey]
        print(
            f"{mkey:22s} (k={n['k_studies']:2d}): "
            f"OLD={o['mu_re']*100:+6.2f} [{o['ci95'][0]*100:+6.2f},{o['ci95'][1]*100:+6.2f}] I2={o['I2_pct']:4.1f}% | "
            f"NEW={n['mu_re']*100:+6.2f} [{n['ci95'][0]*100:+6.2f},{n['ci95'][1]*100:+6.2f}] I2={n['I2_pct']:4.1f}% PI={n['pi95']}"
        )


if __name__ == "__main__":
    main()
