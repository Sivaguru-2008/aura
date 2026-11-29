"""Revision R8 — T7 & T8: 10-Seed Per-Class Macro Breakdown & Demographic Fairness Interaction Tests.

Writes:
  - results/revision_r8/r8_macro_seed_breakdown.json (T7)
  - results/revision_r8/fairness_interaction.json (T8)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.special import softmax as sp_softmax

from aura.ml.evaluation import v6_confirmatory as v6
from aura.services.safety.calibration import fit_temperature
from bench.revision_r7.run_r7_chexpert_5class import (
    CLASSES_5,
    N_DX,
    SEEDS,
    _encode_batch,
    _fast_forward_from_psi0,
    _pnll,
    _ring_perm,
    _z_signs,
    dev_splits_5,
    test_set_5,
)

ROOT = Path(__file__).resolve().parents[2]
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
SEED_DIR5 = PART5 / "seeds"
R7 = ROOT / "results" / "revision_r7"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _hc3_ols(X: np.ndarray, y: np.ndarray) -> dict:
    """OLS with HC3 heteroskedasticity-robust covariance."""
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # Leverage h_i = x_i^T (X^T X)^{-1} x_i
    h = np.sum((X @ XtX_inv) * X, axis=1)
    scale = (resid / np.maximum(1.0 - h, 1e-8)) ** 2
    meat = (X * scale[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(cov))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=n - p)
    return {
        "n": int(n),
        "df_resid": int(n - p),
        "beta": beta.tolist(),
        "se_hc3": se.tolist(),
        "t": t_vals.tolist(),
        "p": p_vals.tolist(),
        "cov_hc3": cov,
    }


def run_fairness_interaction() -> dict:
    d = np.load(PART5 / "C2_probs_canonical.npz")
    yte = d["yte"]
    P_q = d["probs_quantum"]
    P_c = d["probs_classical"]
    diff = _pnll(P_q, yte) - _pnll(P_c, yte)  # VQC minus PoE per patient

    rows = v6.fresh_rows()
    keep = np.load(v6.FRESH)["row"]
    matched = [rows[i] for i in keep]
    sex_arr = np.array([r.get("Sex", "Unknown") for r in matched])
    age_arr = np.array([float(r["Age"]) if r.get("Age") else np.nan for r in matched])

    # 1. Sex interaction: d_i = b0 + b1 * I(Sex == Male) on Female/Male (N = 56,533)
    m_sex = (sex_arr == "Female") | (sex_arr == "Male")
    is_male = (sex_arr[m_sex] == "Male").astype(float)
    X_sex = np.column_stack([np.ones(m_sex.sum()), is_male])
    ols_sex = _hc3_ols(X_sex, diff[m_sex])

    # 2. Age band interaction: d_i = b0 + b1 * I(40-65) + b2 * I(>65) (ref: <40; N = 56,534)
    m_age = ~np.isnan(age_arr)
    a_val = age_arr[m_age]
    d_age = diff[m_age]
    ind_mid = ((a_val >= 40) & (a_val <= 65)).astype(float)
    ind_old = (a_val > 65).astype(float)
    X_band = np.column_stack([np.ones(m_age.sum()), ind_mid, ind_old])
    ols_band = _hc3_ols(X_band, d_age)
    # Joint Wald test on [b1, b2] = 0
    b_sub = np.array(ols_band["beta"][1:])
    cov_sub = ols_band["cov_hc3"][1:, 1:]
    wald_chi2 = float(b_sub.T @ np.linalg.inv(cov_sub) @ b_sub)
    wald_f = wald_chi2 / 2.0
    p_band_joint = float(stats.chi2.sf(wald_chi2, df=2))
    p_band_f = float(stats.f.sf(wald_f, dfn=2, dfd=int(m_age.sum()) - 3))

    # 3. Continuous age interaction (per 10 years, centered at 60)
    X_cont = np.column_stack([np.ones(m_age.sum()), (a_val - 60.0) / 10.0])
    ols_cont = _hc3_ols(X_cont, d_age)

    # Remove non-JSON ndarray
    for o in (ols_sex, ols_band, ols_cont):
        o.pop("cov_hc3", None)

    c5 = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))
    subgroups = c5["fairness_subgroups"]
    max_abs_subgroup_mean = max(
        abs(g["delta_nll"])
        for grp in ("sex", "age_band")
        for g in subgroups[grp].values()
    )

    out = {
        "n_total": int(len(diff)),
        "n_sex_binary": int(m_sex.sum()),
        "n_sex_unknown": int((~m_sex).sum()),
        "n_age_valid": int(m_age.sum()),
        "max_abs_subgroup_delta_nll": float(max_abs_subgroup_mean),
        "sex_interaction_male_vs_female": {
            "female_mean": float(ols_sex["beta"][0]),
            "male_minus_female": float(ols_sex["beta"][1]),
            "se_hc3": float(ols_sex["se_hc3"][1]),
            "ci95": [
                float(ols_sex["beta"][1] - 1.96 * ols_sex["se_hc3"][1]),
                float(ols_sex["beta"][1] + 1.96 * ols_sex["se_hc3"][1]),
            ],
            "t": float(ols_sex["t"][1]),
            "p_interaction": float(ols_sex["p"][1]),
        },
        "age_band_interaction_ref_lt40": {
            "lt40_mean": float(ols_band["beta"][0]),
            "mid_40_65_minus_lt40": float(ols_band["beta"][1]),
            "mid_40_65_se_hc3": float(ols_band["se_hc3"][1]),
            "mid_40_65_p": float(ols_band["p"][1]),
            "gt65_minus_lt40": float(ols_band["beta"][2]),
            "gt65_se_hc3": float(ols_band["se_hc3"][2]),
            "gt65_p": float(ols_band["p"][2]),
            "joint_wald_chi2_df2": wald_chi2,
            "joint_wald_f_df2": wald_f,
            "p_joint_chi2": p_band_joint,
            "p_joint_f": p_band_f,
        },
        "age_continuous_per_10yr": {
            "at_age60_mean": float(ols_cont["beta"][0]),
            "slope_per_10yr": float(ols_cont["beta"][1]),
            "se_hc3": float(ols_cont["se_hc3"][1]),
            "ci95": [
                float(ols_cont["beta"][1] - 1.96 * ols_cont["se_hc3"][1]),
                float(ols_cont["beta"][1] + 1.96 * ols_cont["se_hc3"][1]),
            ],
            "t": float(ols_cont["t"][1]),
            "p_interaction": float(ols_cont["p"][1]),
        },
        "subgroup_summaries": subgroups,
    }
    (OUT_DIR / "fairness_interaction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_macro_seed_breakdown() -> dict:
    c5 = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))
    _, _, Xcal, ycal = dev_splits_5("y_u0")
    Xte, yte = test_set_5("y_u0")
    c2_q_cfg = c5["C2"]["arms"]["quantum"]["selected_config"]

    perm8, zs8 = _ring_perm(8, "ring"), _z_signs(8)
    psi_cal = _encode_batch(Xcal, c2_q_cfg[1], 8)
    psi_te = _encode_batch(Xte, c2_q_cfg[1], 8)

    per_seed = []
    by_class = {cn: [] for cn in CLASSES_5}
    for sd in SEEDS:
        zq = np.load(SEED_DIR5 / f"c2_vqc_seed{sd}.npz")
        th, W, b = torch.tensor(zq["p0"]), torch.tensor(zq["p1"]), torch.tensor(zq["p2"])
        with torch.no_grad():
            lc_q = (_fast_forward_from_psi0(psi_cal, th, perm8, zs8) @ W.T + b).numpy()
            lt_q = (_fast_forward_from_psi0(psi_te, th, perm8, zs8) @ W.T + b).numpy()
        Tq = float(fit_temperature(lc_q, ycal))
        Pq = sp_softmax(lt_q / Tq, axis=1)

        zc = np.load(SEED_DIR5 / f"c2_poe_seed{sd}.npz")
        Wc, bc = torch.tensor(zc["p0"]), torch.tensor(zc["p1"])
        with torch.no_grad():
            lc_c = (torch.tensor(Xcal, dtype=torch.float64) @ Wc.T + bc).numpy()
            lt_c = (torch.tensor(Xte, dtype=torch.float64) @ Wc.T + bc).numpy()
        Tc = float(fit_temperature(lc_c, ycal))
        Pc = sp_softmax(lt_c / Tc, axis=1)

        d = _pnll(Pq, yte) - _pnll(Pc, yte)
        cls_d = {CLASSES_5[c]: float(d[yte == c].mean()) for c in range(N_DX)}
        for cn, val in cls_d.items():
            by_class[cn].append(val)
        per_seed.append({
            "seed": int(sd),
            "global_delta": float(d.mean()),
            "macro_delta": float(np.mean(list(cls_d.values()))),
            "per_class_delta": cls_d,
        })

    per_class_summary = {}
    for cn in CLASSES_5:
        arr = np.array(by_class[cn])
        m = float(arr.mean())
        sd_val = float(arr.std(ddof=1))
        se = sd_val / np.sqrt(len(SEEDS))
        t9 = float(stats.t.ppf(0.975, len(SEEDS) - 1))
        per_class_summary[cn] = {
            "n_test": int((yte == CLASSES_5.index(cn)).sum()),
            "prevalence_pct": round(100.0 * float((yte == CLASSES_5.index(cn)).mean()), 2),
            "mean": m,
            "sd": sd_val,
            "ci95_t9": [m - t9 * se, m + t9 * se],
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    macro_arr = np.array([r["macro_delta"] for r in per_seed])
    m_mac = float(macro_arr.mean())
    se_mac = float(macro_arr.std(ddof=1) / np.sqrt(len(SEEDS)))
    t9 = float(stats.t.ppf(0.975, len(SEEDS) - 1))
    out = {
        "checkpoint_seed": 7,
        "checkpoint_macro_delta": per_seed[0]["macro_delta"],
        "checkpoint_macro_p_tost": c5["table4"]["classical"]["macro"]["p_tost"],
        "seeds_10_macro_mean": m_mac,
        "seeds_10_macro_sd": float(macro_arr.std(ddof=1)),
        "seeds_10_macro_ci95_t9": [m_mac - t9 * se_mac, m_mac + t9 * se_mac],
        "seeds_10_macro_p_tost": float(max(stats.t.sf((m_mac + 0.010) / se_mac, 9), stats.t.cdf((m_mac - 0.010) / se_mac, 9))),
        "per_class_10seed_summary": per_class_summary,
        "per_seed": per_seed,
    }
    (OUT_DIR / "r8_macro_seed_breakdown.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    fair = run_fairness_interaction()
    print("[T8 Fairness Interaction]")
    print("  Sex (Male - Female):", fair["sex_interaction_male_vs_female"])
    print("  Age band joint:", fair["age_band_interaction_ref_lt40"])
    print("  Age cont /10yr:", fair["age_continuous_per_10yr"])
    mac = run_macro_seed_breakdown()
    print("[T7 Macro 10-Seed Breakdown]")
    print(f"  Checkpoint macro={mac['checkpoint_macro_delta']:+.5f}, 10-seed macro={mac['seeds_10_macro_mean']:+.5f} (p_TOST={mac['seeds_10_macro_p_tost']:.3f})")
    for cn, v in mac["per_class_10seed_summary"].items():
        print(f"  {cn:15s}: mean={v['mean']:+.4f}, sd={v['sd']:.4f}")


if __name__ == "__main__":
    main()
