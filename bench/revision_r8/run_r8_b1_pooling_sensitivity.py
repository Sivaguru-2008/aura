"""Revision R8 — T5: Pooling Sensitivity, Standardised Effect, Duplicate-Pima Removal, and Leave-One-Out Influence.

Reads results/revision_r7/r7_b1_b2_merged_10tasks.json and writes
results/revision_r8/b1_pooling_sensitivity.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from bench.revision_r7.run_r7_b1_b2_attribution import _dersimonian_laird

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "results" / "revision_r7" / "r7_b1_b2_merged_10tasks.json"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    b12 = json.loads(IN_PATH.read_text(encoding="utf-8"))
    tasks = b12["B1_10tasks"]

    # Baseline descriptive pool across all 10 tasks (mixed metrics + duplicate Pima)
    all_10 = [(r["task"], r["retest_mean"], r["retest_se"]) for r in tasks]
    pool_all = _dersimonian_laird(all_10)

    # (a) Accuracy-metric tasks only (k = 6)
    acc_tasks = [(r["task"], r["retest_mean"], r["retest_se"]) for r in tasks if r["metric"] == "accuracy"]
    pool_acc = _dersimonian_laird(acc_tasks)

    # (b) Standardised effect (Delta / SE_NB, df = 24)
    # Under df = 24, Var(t) = df/(df-2) + t^2 / (2*df) (large-df noncentral-t variance approximation)
    df = 24.0
    std_items_exact = []
    std_items_unit = []
    for r in tasks:
        z = r["retest_mean"] / r["retest_se"]
        se_z = math.sqrt(df / (df - 2.0) + (z ** 2) / (2.0 * df))
        std_items_exact.append((r["task"], z, se_z))
        std_items_unit.append((r["task"], z, 1.0))
    pool_std_exact = _dersimonian_laird(std_items_exact)
    pool_std_unit = _dersimonian_laird(std_items_unit)

    # (c) Drop duplicate Pima Diabetes task (one at a time)
    drop_tudisco_pima = [(r["task"], r["retest_mean"], r["retest_se"]) for r in tasks if r["task"] != "Diabetes QSVM (Tudisco et al.)"]
    drop_daga_pima = [(r["task"], r["retest_mean"], r["retest_se"]) for r in tasks if r["task"] != "Pima Diabetes (Daga et al.)"]
    pool_drop_tudisco = _dersimonian_laird(drop_tudisco_pima)
    pool_drop_daga = _dersimonian_laird(drop_daga_pima)

    # (d) Full leave-one-out influence analysis across all 10 tasks
    loo = []
    for i, dropped in enumerate(tasks):
        sub = [(r["task"], r["retest_mean"], r["retest_se"]) for j, r in enumerate(tasks) if j != i]
        m = _dersimonian_laird(sub)
        loo.append({
            "dropped_task": dropped["task"],
            "dropped_metric": dropped["metric"],
            "dropped_delta": dropped["retest_mean"],
            "k_remaining": m["k_studies"],
            "mu_re": m["mu_re"],
            "ci95": m["ci95"],
            "I2_pct": m["I2_pct"],
            "excludes_zero": m["ci95"][1] < 0.0 or m["ci95"][0] > 0.0,
        })

    out = {
        "descriptive_10tasks": pool_all,
        "accuracy_only_k6": pool_acc,
        "standardised_t_exact_var": pool_std_exact,
        "standardised_t_unit_var": pool_std_unit,
        "drop_tudisco_diabetes_k9": pool_drop_tudisco,
        "drop_daga_diabetes_k9": pool_drop_daga,
        "leave_one_out": loo,
    }
    p_out = OUT_DIR / "b1_pooling_sensitivity.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p_out}")
    print(f"All 10 (descriptive): {100*pool_all['mu_re']:+.2f} pts [{100*pool_all['ci95'][0]:+.2f}, {100*pool_all['ci95'][1]:+.2f}] I2={pool_all['I2_pct']:.1f}%")
    print(f"(a) Accuracy only (k={pool_acc['k_studies']}): {100*pool_acc['mu_re']:+.2f} pts [{100*pool_acc['ci95'][0]:+.2f}, {100*pool_acc['ci95'][1]:+.2f}] I2={pool_acc['I2_pct']:.1f}%")
    print(f"(b) Standardised Delta/SE: {pool_std_exact['mu_re']:+.2f} [{pool_std_exact['ci95'][0]:+.2f}, {pool_std_exact['ci95'][1]:+.2f}] I2={pool_std_exact['I2_pct']:.1f}%")
    print(f"(c1) Drop Tudisco Pima (k=9): {100*pool_drop_tudisco['mu_re']:+.2f} pts [{100*pool_drop_tudisco['ci95'][0]:+.2f}, {100*pool_drop_tudisco['ci95'][1]:+.2f}] I2={pool_drop_tudisco['I2_pct']:.1f}%")
    print(f"(c2) Drop Daga Pima (k=9):    {100*pool_drop_daga['mu_re']:+.2f} pts [{100*pool_drop_daga['ci95'][0]:+.2f}, {100*pool_drop_daga['ci95'][1]:+.2f}] I2={pool_drop_daga['I2_pct']:.1f}%")
    print("LOO range:", f"[{100*min(r['mu_re'] for r in loo):+.2f}, {100*max(r['mu_re'] for r in loo):+.2f}] pts, all exclude 0:", all(r["excludes_zero"] for r in loo))


if __name__ == "__main__":
    main()
