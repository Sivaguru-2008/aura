"""Document whether a selection correction is needed for the C2 TOST.

C2 configurations were selected using the development calibration split, while
the reported contrast is evaluated once on the untouched FRESH test cohort.
That independent evaluation makes a validation-selection correction to the
test-set TOST inapplicable. The preregistered equivalence margin is retained.
"""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT = ROOT / "results" / "revision_r8" / "t1_selection_correction.json"


def main() -> None:
    result = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))
    primary = result["C2"]["primary"]["tost"]
    n_test = result["n_test"]
    if primary["n"] != n_test:
        raise ValueError("C2 TOST sample size does not match the untouched test cohort")

    payload = {
        "analysis": "C2 validation-selection audit for independent test-set TOST",
        "n_configs": 36,
        "selection_factor": None,
        "proposed_iid_normal_selection_factor": 2.17,
        "selection_correction_applied": False,
        "adjusted_margin_nats": 0.010,
        "tost_p_adjusted": None,
        "tost_p_unadjusted": primary["p_tost"],
        "test_n": n_test,
        "conclusion": (
            "No Hobbs-Liechty adjustment is applied to the reported test-set TOST: "
            "the 36-config search was ranked on development calibration data and "
            "the contrast was evaluated once on the untouched test cohort. The "
            "pre-registered ±0.010-nat margin is retained; the test-set TOST p-value "
            "is unchanged. The 2.17 expected-maximum factor would apply to selected "
            "validation estimates, not this independent test estimate."
        ),
        "source": "results/revision_r7/r7_chexpert_5class.json",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
