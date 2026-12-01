"""Revision R7 — B5 Second Clinical Cohort Confirmatory Replication.

Replicates the exact pre-registered C2 protocol (8,000 dev patients: 6,400 train /
1,600 calibration, seed 7; 36-config symmetric search per arm; scalar temperature
scaling; frozen scoring on untouched held-out patients) on a second large clinical
cohort: UCI Diabetes 130-US Hospitals EHR cohort (deduplicated strictly to one
encounter per unique patient_nbr -> 71,518 unique patients, 63,518 untouched test
patients), predicting 30-day hospital readmission (<30 days).

Writes results/revision_r7/r7_b5_ehr_cohort.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.special import softmax as sp_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from aura.ml.evaluation import v6_confirmatory as v6
from aura.services.safety.calibration import expected_calibration_error, fit_temperature
from bench.revision_r5.run_r5_mechanisms_and_stress import build_poly_7q, build_trig_7q
from bench.revision_r7.run_r7_chexpert_5class import (
    _encode_batch,
    _fast_forward_from_psi0,
    _ring_perm,
    _z_signs,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_ZIP = ROOT / "bench" / "field_audit" / "data" / "ehr_diabetes_296.zip"
PART_B5 = ROOT / "aura" / "artifacts" / "b5_ehr"
OUT_DIR = ROOT / "results" / "revision_r7"
PART_B5.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_DX = 2
N_DEV = 8000
SPLIT_SEED = 7
MARGIN = 0.010
MAX_WORKERS = int(os.environ.get("R7_WORKERS", "6"))


def load_ehr_cohort():
    with zipfile.ZipFile(DATA_ZIP) as z:
        df = pd.read_csv(z.open("diabetic_data.csv"))
    # Strict patient-level deduplication: first encounter per unique patient_nbr
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first").reset_index(drop=True)
    # Parse age brackets '[0-10)' -> 5, ..., '[90-100)' -> 95
    age_map = {f"[{10*i}-{10*(i+1)})": 10 * i + 5.0 for i in range(10)}
    df["age_mid"] = df["age"].map(age_map).fillna(55.0)
    feats = [
        "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    ]
    X_raw = df[feats].to_numpy(dtype=np.float64)
    y = (df["readmitted"] == "<30").to_numpy(dtype=int)
    sex = df["gender"].to_numpy(dtype=str)
    age = df["age_mid"].to_numpy(dtype=float)

    # Deterministic partition: first 8,000 patients dev (6400/1600), rest untouched test
    X_dev_raw, y_dev = X_raw[:N_DEV], y[:N_DEV]
    X_te_raw, y_te = X_raw[N_DEV:], y[N_DEV:]
    perm = np.random.default_rng(SPLIT_SEED).permutation(N_DEV)
    tr, cal = perm[:6400], perm[6400:]

    # Fit 1st/99th percentile [0, 1] scaling strictly on training patients perm[:6400]
    lo = np.percentile(X_dev_raw[tr], 1, axis=0)
    hi = np.percentile(X_dev_raw[tr], 99, axis=0)
    scale_fn = lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    Xtr = scale_fn(X_dev_raw[tr])
    Xcal = scale_fn(X_dev_raw[cal])
    Xte = scale_fn(X_te_raw)
    return Xtr, y_dev[tr], Xcal, y_dev[cal], Xte, y_te, sex[N_DEV:], age[N_DEV:], feats


def _pnll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def _tost(d):
    n, m, se = len(d), float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    p1 = float(stats.t.sf((m + MARGIN) / se, n - 1))
    p2 = float(stats.t.cdf((m - MARGIN) / se, n - 1))
    t95 = float(stats.t.ppf(0.975, n - 1))
    return {"mean": m, "se": se, "ci95": [m - t95 * se, m + t95 * se],
            "p_two_sided": float(2 * stats.t.sf(abs(m / se), n - 1)),
            "p_tost": max(p1, p2), "n": int(n)}


def _train_classical(arm, cfg, Xtr, ytr, Xcal, ycal):
    lr, wd, sd = cfg
    torch.manual_seed(SPLIT_SEED)
    d = Xtr.shape[1]
    if arm == "classical":
        W = torch.nn.Parameter(sd * torch.randn(N_DX, d, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
        params, fwd = [W, b], lambda X: X @ W.T + b
    else:
        A = torch.nn.Parameter(0.5 * sd * torch.randn(d, d, dtype=torch.float64))
        c = torch.nn.Parameter(torch.zeros(d, dtype=torch.float64))
        W = torch.nn.Parameter(sd * torch.randn(N_DX, d, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
        params, fwd = [A, c, W, b], lambda X: (torch.sigmoid(X @ A.T + c) * X) @ W.T + b
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float64), torch.tensor(ytr, dtype=torch.long)
    Xc, yc = torch.tensor(Xcal, dtype=torch.float64), torch.tensor(ycal, dtype=torch.long)
    rng = np.random.default_rng(SPLIT_SEED)
    best_c, best_ep, best_st, bad = float("inf"), 0, [p.detach().clone() for p in params], 0
    for ep in range(1, 151):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), 50):
            opt.zero_grad()
            loss = loss_fn(fwd(Xt[perm[i:i + 50]]), yt[perm[i:i + 50]])
            loss.backward()
            opt.step()
        with torch.no_grad():
            cv = float(loss_fn(fwd(Xc), yc).item())
        if cv < best_c - 1e-6:
            best_c, best_ep, best_st, bad = cv, ep, [p.detach().clone() for p in params], 0
        else:
            bad += 1
            if bad >= 20:
                break
    with torch.no_grad():
        for p, s in zip(params, best_st):
            p.copy_(s)
    return params, best_c, best_ep


_B5_CACHE = {}


def _train_b5_vqc_job(task: dict) -> dict:
    torch.set_num_threads(1)
    out_path = Path(task["out_path"])
    if out_path.exists() and out_path.with_suffix(".json").exists():
        return json.loads(out_path.with_suffix(".json").read_text())
    if "data" not in _B5_CACHE:
        _B5_CACHE["data"] = load_ehr_cohort()
    Xtr, ytr, Xcal, ycal, _, _, _, _, _ = _B5_CACHE["data"]
    L, sc, sd, lr = task["config"]
    if sc not in _B5_CACHE:
        _B5_CACHE[sc] = (_encode_batch(Xtr, sc, 8), _encode_batch(Xcal, sc, 8))
    psi_tr, psi_cal = _B5_CACHE[sc]
    yt, yc = torch.tensor(ytr, dtype=torch.long), torch.tensor(ycal, dtype=torch.long)
    perm8, zs8 = _ring_perm(8, "ring"), _z_signs(8)

    t0 = time.perf_counter()
    torch.manual_seed(SPLIT_SEED)
    theta = torch.nn.Parameter(sd * torch.randn(L, 8, 2, dtype=torch.float64))
    W = torch.nn.Parameter(0.1 * torch.randn(N_DX, 8, dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
    params = [theta, W, b]
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(SPLIT_SEED)
    best_c, best_ep, best_st, bad = float("inf"), 0, [p.detach().clone() for p in params], 0
    for ep in range(1, 151):
        p_idx = rng.permutation(len(Xtr))
        for i in range(0, len(p_idx), 50):
            idx = p_idx[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(_fast_forward_from_psi0(psi_tr[idx], theta, perm8, zs8) @ W.T + b, yt[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            cv = float(loss_fn(_fast_forward_from_psi0(psi_cal, theta, perm8, zs8) @ W.T + b, yc).item())
        if cv < best_c - 1e-6:
            best_c, best_ep, best_st, bad = cv, ep, [p.detach().clone() for p in params], 0
        else:
            bad += 1
            if bad >= 20:
                break
    secs = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        for p, s in zip(params, best_st):
            p.copy_(s)
    np.savez(out_path, p0=theta.detach().numpy(), p1=W.detach().numpy(), p2=b.detach().numpy())
    meta = {
        "idx": task["idx"], "config": task["config"], "file": out_path.name,
        "best_calibration_nll": float(best_c), "best_epoch": int(best_ep),
        "parameters": int(sum(p.numel() for p in params)), "seconds": secs,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    t0 = time.perf_counter()
    Xtr, ytr, Xcal, ycal, Xte, yte, sex_te, age_te, feats = load_ehr_cohort()
    print(f"[B5 EHR] train={len(ytr)} cal={len(ycal)} test={len(yte)} pos_rate_te={yte.mean():.4f}", flush=True)

    q_configs = v6._draw(v6.Q_SPACE)
    c_configs = v6._draw(v6.C_SPACE)

    # 1. Classical & Learnable 36 configs
    for arm in ("classical", "learnable"):
        gpath = PART_B5 / f"C2_{arm}_grid.json"
        if not gpath.exists():
            log = []
            for idx, cfg in enumerate(c_configs):
                t_s = time.perf_counter()
                params, bc, bep = _train_classical(arm, cfg, Xtr, ytr, Xcal, ycal)
                ppath = PART_B5 / f"C2_{arm}_{idx:02d}.npz"
                np.savez(ppath, **{f"p{i}": p.detach().numpy() for i, p in enumerate(params)})
                log.append({"idx": idx, "config": list(cfg), "file": ppath.name,
                            "best_calibration_nll": bc, "best_epoch": bep,
                            "parameters": int(sum(p.numel() for p in params)),
                            "seconds": round(time.perf_counter() - t_s, 2)})
            gpath.write_text(json.dumps(log, indent=2))
            print(f"[B5:{arm}] 36 configs in {sum(r['seconds'] for r in log):.1f}s", flush=True)

    # 2. Quantum 36 configs
    q_jobs = [{"idx": idx, "config": list(cfg), "out_path": str(PART_B5 / f"C2_quantum_{idx:02d}.npz")}
              for idx, cfg in enumerate(q_configs)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        q_log = list(ex.map(_train_b5_vqc_job, q_jobs))
    (PART_B5 / "C2_quantum_grid.json").write_text(json.dumps(q_log, indent=2))

    # 3. Score winners on 63,518 untouched patients
    probs, arms, compute = {}, {}, {}
    d = Xtr.shape[1]
    for arm in ("classical", "learnable", "quantum"):
        log = json.loads((PART_B5 / f"C2_{arm}_grid.json").read_text())
        compute[arm] = {"total_seconds_36": round(sum(r["seconds"] for r in log), 1)}
        best = min(log, key=lambda r: r["best_calibration_nll"])
        compute[arm]["selected_seconds"] = best["seconds"]
        compute[arm]["selected_config"] = best["config"]
        z = np.load(PART_B5 / best["file"])
        if arm == "quantum":
            L, sc, sd, lr = best["config"]
            perm8, zs8 = _ring_perm(8, "ring"), _z_signs(8)
            with torch.no_grad():
                th = torch.tensor(z["p0"], dtype=torch.float64)
                W = torch.tensor(z["p1"], dtype=torch.float64)
                b = torch.tensor(z["p2"], dtype=torch.float64)
                lcal = (_fast_forward_from_psi0(_encode_batch(Xcal, sc, 8), th, perm8, zs8) @ W.T + b).numpy()
                lte = (_fast_forward_from_psi0(_encode_batch(Xte, sc, 8), th, perm8, zs8) @ W.T + b).numpy()
        else:
            with torch.no_grad():
                if arm == "classical":
                    W, b = torch.tensor(z["p0"]), torch.tensor(z["p1"])
                    fwd = lambda X: X @ W.T + b
                else:
                    A, c, W, b = torch.tensor(z["p0"]), torch.tensor(z["p1"]), torch.tensor(z["p2"]), torch.tensor(z["p3"])
                    fwd = lambda X: (torch.sigmoid(X @ A.T + c) * X) @ W.T + b
                lcal = fwd(torch.tensor(Xcal, dtype=torch.float64)).numpy()
                lte = fwd(torch.tensor(Xte, dtype=torch.float64)).numpy()
        T = float(fit_temperature(lcal, ycal))
        P = sp_softmax(lte / T, axis=1)
        probs[arm] = P
        arms[arm] = {
            "selected_config": best["config"],
            "temperature": round(T, 4),
            "nll": float(_pnll(P, yte).mean()),
            "accuracy": float((P.argmax(1) == yte).mean()),
            "auroc": float(roc_auc_score(yte, P[:, 1])),
            "ece": float(expected_calibration_error(P, yte)),
        }

    # 4. Classical Fourier surrogate (Order 1)
    sc_q = compute["quantum"]["selected_config"][1]
    # Note: build_trig_7q uses first 7 features; here all 8 features are active -> build sin/cos on all 8!
    def trig8(X, s):
        return np.hstack([np.cos(np.pi * s * X), np.sin(np.pi * s * X)])
    Ftr, Fcal, Fte = trig8(Xtr, sc_q), trig8(Xcal, sc_q), trig8(Xte, sc_q)
    best_cnll, best_m, t_s = float("inf"), None, time.perf_counter()
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = LogisticRegression(C=C, max_iter=1500).fit(Ftr, ytr)
        lc = clf.decision_function(Fcal)
        lc2 = np.column_stack([-lc / 2, lc / 2])
        T = float(fit_temperature(lc2, ycal))
        Pc = sp_softmax(lc2 / T, axis=1)
        cn = float(_pnll(Pc, ycal).mean())
        if cn < best_cnll:
            best_cnll, best_m = cn, clf
    lc2 = np.column_stack([-best_m.decision_function(Fcal) / 2, best_m.decision_function(Fcal) / 2])
    T_s = float(fit_temperature(lc2, ycal))
    lt2 = np.column_stack([-best_m.decision_function(Fte) / 2, best_m.decision_function(Fte) / 2])
    Ps = sp_softmax(lt2 / T_s, axis=1)
    arms["trig1_surrogate"] = {
        "nll": float(_pnll(Ps, yte).mean()),
        "auroc": float(roc_auc_score(yte, Ps[:, 1])),
        "ece": float(expected_calibration_error(Ps, yte)),
        "fit_seconds": round(time.perf_counter() - t_s, 2),
    }

    nlls = {k: _pnll(v, yte) for k, v in probs.items()}
    nlls["trig1_surrogate"] = _pnll(Ps, yte)
    out = {
        "cohort": "UCI Diabetes 130-US Hospitals (1999-2008), 1 encounter per patient",
        "features": feats,
        "n_dev_train": len(ytr), "n_dev_cal": len(ycal), "n_test": len(yte),
        "test_positive_rate": float(yte.mean()),
        "arms": arms,
        "compute": compute,
        "search_ratio_vqc_over_poe": round(compute["quantum"]["total_seconds_36"] / compute["classical"]["total_seconds_36"], 1),
        "contrasts": {
            "vqc_vs_poe": _tost(nlls["quantum"] - nlls["classical"]),
            "vqc_vs_gated": _tost(nlls["quantum"] - nlls["learnable"]),
            "vqc_vs_trig1": _tost(nlls["quantum"] - nlls["trig1_surrogate"]),
        },
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "r7_b5_ehr_cohort.json").write_text(json.dumps(out, indent=2))
    print(f"[B5 EHR] DONE in {out['total_runtime_seconds']}s: "
          f"PoE={arms['classical']['nll']:.5f}, VQC={arms['quantum']['nll']:.5f}, "
          f"delta={out['contrasts']['vqc_vs_poe']['mean']:+.5f}, p_tost={out['contrasts']['vqc_vs_poe']['p_tost']:.2e}", flush=True)


if __name__ == "__main__":
    main()
