"""R10-10: Compute 95% DerSimonian-Laird prediction intervals (t_{k-2} * sqrt(se^2 + tau^2))."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R8 = ROOT / "results" / "revision_r8"
OUT = ROOT / "results" / "revision_r10" / "prediction_intervals.json"


def _pi95(entry: dict) -> list[float] | None:
    k = entry["k_studies"]
    if k < 3:
        return None
    mu = float(entry["mu_re"])
    se = float(entry["se_re"])
    tau2 = float(entry["tau2"])
    t_crit = float(stats.t.ppf(0.975, df=k - 2))
    hw = t_crit * math.sqrt(se ** 2 + tau2)
    return [mu - hw, mu + hw]


def main() -> None:
    merged = json.loads((R7 / "r7_b1_b2_merged_10tasks.json").read_text(encoding="utf-8"))
    pool_sens = json.loads((R8 / "b1_pooling_sensitivity.json").read_text(encoding="utf-8"))

    out = {
        "formula": "mu_re +/- t_{k-2, 0.975} * sqrt(se_re^2 + tau2)",
        "overall_retest_meta": {
            **merged["overall_retest_meta"],
            "pi95": _pi95(merged["overall_retest_meta"]),
        },
        "B2_meta_analysis_10tasks": {},
        "T5_pooling_sensitivity": {},
    }
    for k, v in merged["B2_meta_analysis_10tasks"].items():
        out["B2_meta_analysis_10tasks"][k] = {**v, "pi95": _pi95(v)}
    for k in ("descriptive_10tasks", "accuracy_only_k6", "standardised_t_exact_var", "drop_tudisco_diabetes_k9", "drop_daga_diabetes_k9"):
        v = pool_sens[k]
        out["T5_pooling_sensitivity"][k] = {**v, "pi95": _pi95(v)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("Overall retest:", out["overall_retest_meta"]["mu_re"], "CI:", out["overall_retest_meta"]["ci95"], "PI:", out["overall_retest_meta"]["pi95"])
    for k, v in out["B2_meta_analysis_10tasks"].items():
        print(f"  {k:22s}: mu={v['mu_re']:+.4f} CI={v['ci95']} PI={v['pi95']}")


if __name__ == "__main__":
    main()
