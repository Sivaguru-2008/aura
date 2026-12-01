"""Recompute 6-class C2 TOST p-values from paired artifact predictions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "aura" / "artifacts" / "v6" / "C2_probs_canonical.npz"
OUTPUT = ROOT / "results" / "revision_r9" / "p_tost_logspace.json"
MARGIN = 0.010


def paired_tost(y: np.ndarray, q: np.ndarray, ref: np.ndarray) -> dict:
    idx = np.arange(len(y))
    difference = -np.log(q[idx, y]) + np.log(ref[idx, y])
    n = int(difference.size)
    mean = float(difference.mean())
    se = float(difference.std(ddof=1) / np.sqrt(n))
    df = n - 1
    t_lower = (mean + MARGIN) / se
    t_upper = (mean - MARGIN) / se
    logp_lower = float(stats.t.logsf(t_lower, df))
    logp_upper = float(stats.t.logcdf(t_upper, df))
    logp_tost = max(logp_lower, logp_upper)
    return {
        "n": n, "mean_difference": mean, "se": se, "df": df, "margin": MARGIN,
        "t_lower": t_lower, "t_upper": t_upper,
        "log_p_lower": logp_lower, "log_p_upper": logp_upper,
        "log_p_tost": logp_tost, "p_tost": float(np.exp(logp_tost)),
    }


def main() -> None:
    arrays = np.load(SOURCE)
    y, q = arrays["yte"], arrays["probs_quantum"]
    result = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "method": "paired Student-t TOST; tail probabilities evaluated with scipy.stats.t.logsf/logcdf",
        "contrasts": {
            "vqc_minus_poe": paired_tost(y, q, arrays["probs_classical"]),
            "vqc_minus_gated": paired_tost(y, q, arrays["probs_learnable"]),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["contrasts"], indent=2))


if __name__ == "__main__":
    main()
