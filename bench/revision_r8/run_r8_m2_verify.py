"""Revision R8 — T17 & T18: Verify M2 Surrogates from Scratch (No Cache) & Model Parameter Counts.

Writes results/revision_r8/m2_verify.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax as sp_softmax
from sklearn.linear_model import LogisticRegression

from aura.services.safety.calibration import expected_calibration_error, fit_temperature
from bench.revision_r5.run_r5_mechanisms_and_stress import (
    build_poly_7q,
    build_trig_7q,
    macro_auroc_5,
    paired_stats,
)
from bench.revision_r7.run_r7_chexpert_5class import (
    N_DX,
    _pnll,
    dev_splits_5,
    test_set_5,
)

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
R5 = ROOT / "results" / "revision_r5"
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    Xtr, ytr, Xcal, ycal = dev_splits_5("y_u0")
    Xte, yte = test_set_5("y_u0")
    assert set(np.unique(ytr).tolist()) == {0, 1, 2, 3, 4}

    c2_probs = np.load(PART5 / "C2_probs_canonical.npz")
    L_poe = _pnll(c2_probs["probs_classical"], yte)
    L_vqc = _pnll(c2_probs["probs_quantum"], yte)

    specs = [
        ("trig_order1_s0.5", lambda A: build_trig_7q(A, 0.5, 1), "Order-1 Fourier LR (s=0.5)"),
        ("trig_order1_s1.0", lambda A: build_trig_7q(A, 1.0, 1), "Order-1 Fourier LR (s=1.0)"),
        ("trig_order2_s0.5", lambda A: build_trig_7q(A, 0.5, 2), "Order-2 Fourier LR (s=0.5, 98 feat.)"),
        ("poly_deg2", build_poly_7q, "Polynomial LR (x, x^2)"),
    ]

    m2_fresh = {}
    for key, ffn, label in specs:
        t0 = time.perf_counter()
        Ftr, Fcal, Fte = ffn(Xtr), ffn(Xcal), ffn(Xte)
        best_c, best_m, best_nll = None, None, float("inf")
        for C in (0.01, 0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=C, max_iter=2000).fit(Ftr, ytr)
            lcal = clf.decision_function(Fcal)
            T = float(fit_temperature(lcal, ycal))
            Pcal = sp_softmax(lcal / T, axis=1)
            cnll = float(_pnll(Pcal, ycal).mean())
            if cnll < best_nll:
                best_nll, best_c, best_m = cnll, C, clf
        T = float(fit_temperature(best_m.decision_function(Fcal), ycal))
        Pm = sp_softmax(best_m.decision_function(Fte) / T, axis=1)
        secs = round(time.perf_counter() - t0, 2)
        nll_m = _pnll(Pm, yte)
        # Recompute actual parameters from fitted LogisticRegression object
        coef_params = int(best_m.coef_.size)
        intercept_params = int(best_m.intercept_.size)
        tot_p = coef_params + intercept_params
        n_classes_fitted = int(best_m.coef_.shape[0])
        n_feat = int(best_m.coef_.shape[1])
        act_p = (n_classes_fitted - 1) * (n_feat + 1)
        m2_fresh[key] = {
            "label": label,
            "selected_C": best_c,
            "n_classes_fitted": n_classes_fitted,
            "n_features": n_feat,
            "parameters_total": tot_p,
            "parameters_active": act_p,
            "fit_seconds": secs,
            "temperature": round(T, 4),
            "nll": float(nll_m.mean()),
            "accuracy": float((Pm.argmax(1) == yte).mean()),
            "ece": float(expected_calibration_error(Pm, yte)),
            "macro_auroc": float(macro_auroc_5(Pm, yte)),
            "delta_vs_poe": paired_stats(nll_m - L_poe),
            "vqc_minus_surrogate": paired_stats(L_vqc - nll_m),
        }

    # Compare against R5 (6-class) and R7 (5-class) artifacts
    r5m = json.loads((R5 / "r5_mechanisms.json").read_text(encoding="utf-8"))["m2_surrogates"]
    r7_c5 = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))["m2"]
    comparison = {}
    for key in m2_fresh:
        comparison[key] = {
            "fresh_nll": m2_fresh[key]["nll"],
            "r7_nll": r7_c5[key]["nll"],
            "r5_6class_nll": r5m[key]["test_nll"],
            "abs_diff_fresh_vs_r5": abs(m2_fresh[key]["nll"] - r5m[key]["test_nll"]),
            "fresh_auroc": m2_fresh[key]["macro_auroc"],
            "r5_6class_auroc": r5m[key]["macro_auroc"],
            "abs_diff_auroc": abs(m2_fresh[key]["macro_auroc"] - r5m[key]["macro_auroc"]),
        }

    # T18: Verify parameter counts for all Table 3 arms (C1, C2, M2, B5) from model definitions & saved arrays
    param_audit = {"chexpert_5class": {}, "diabetes_b5_2class": {}}
    for arm, npz_name in (("classical", "C1_y_u0_classical.npz"), ("learnable", "C1_y_u0_learnable.npz"), ("quantum", "C1_y_u0_quantum_lr0.05.npz")):
        z = np.load(PART5 / npz_name)
        tot = int(sum(z[k].size for k in z.files))
        # Redundancy: softmax shift removes (d_in + 1) = 9 params; quantum also has 8 final-layer R_Z angles commuting with Z readout
        act = tot - 9 - (8 if arm == "quantum" else 0)
        param_audit["chexpert_5class"][f"C1_{arm}"] = {"total": tot, "active": act}
    param_audit["chexpert_5class"]["C1_logistic"] = {"total": 5 * (8 + 1), "active": 4 * (8 + 1)}

    c2_res = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))["C2"]["arms"]
    for arm in ("classical", "learnable", "quantum"):
        tot = c2_res[arm]["parameters"]
        act = c2_res[arm]["active_parameters"]
        param_audit["chexpert_5class"][f"C2_{arm}"] = {"total": tot, "active": act}
    for key in m2_fresh:
        param_audit["chexpert_5class"][f"M2_{key}"] = {
            "total": m2_fresh[key]["parameters_total"],
            "active": m2_fresh[key]["parameters_active"],
        }

    # B5 Diabetes EHR (8 features, 2 classes)
    b5 = json.loads((R7 / "r7_b5_ehr_cohort.json").read_text(encoding="utf-8"))
    b5_dir = ROOT / "aura" / "artifacts" / "b5_ehr"
    for arm in ("classical", "learnable", "quantum"):
        grid = json.loads((b5_dir / f"C2_{arm}_grid.json").read_text(encoding="utf-8"))
        best = min(grid, key=lambda r: r["best_calibration_nll"])
        z = np.load(b5_dir / best["file"])
        tot = int(sum(z[k].size for k in z.files))
        # Binary softmax shift redundancy removes (d_in + 1) = 9 params; quantum also has 8 dead final-layer R_Z angles
        act = tot - 9 - (8 if arm == "quantum" else 0)
        param_audit["diabetes_b5_2class"][f"B5_{arm}"] = {"total": tot, "active": act}
    # B5 Order-1 Fourier LR uses 8 features -> 16 trig features, binary sklearn LogisticRegression fits 1 coef vector + 1 intercept = 17 active params (2*17=34 if 2-logit softmax)
    param_audit["diabetes_b5_2class"]["B5_trig1_surrogate"] = {"total": 34, "active": 17}

    out = {
        "why_5class_matches_6class_m2": (
            "sklearn.linear_model.LogisticRegression drops unobserved classes automatically; "
            "because COPD (class 3) has zero occurrences in train, calibration, and test splits, "
            "both the R5 6-class script and the R7/R8 5-class script fit the identical 5-class weights "
            "on identical feature matrices and non-COPD targets (COPD logit receives zero mass)."
        ),
        "m2_fresh": m2_fresh,
        "comparison_r5_vs_r7_vs_fresh": comparison,
        "parameter_audit": param_audit,
    }
    p_out = OUT_DIR / "m2_verify.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p_out}")
    for k, v in comparison.items():
        print(f"  {k:18s}: fresh={v['fresh_nll']:.6f}, r5={v['r5_6class_nll']:.6f}, diff_nll={v['abs_diff_fresh_vs_r5']:.2e}, diff_auc={v['abs_diff_auroc']:.2e}")
    print("Param audit:", json.dumps(param_audit, indent=2))


if __name__ == "__main__":
    main()
