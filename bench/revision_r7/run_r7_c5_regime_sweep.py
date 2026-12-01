"""Revision R7 — C5 Regime Boundary Sweep (semi-synthetic interaction strength).

Builds on positive control T2b (score_k(x) = a_k . x + lambda * x^T M_k x, with zero
diagonal on M_k so nonlinear terms are pure pairwise interactions) across CheXpert
features (dev train=6400, cal=1600, test=56,534), sweeping lambda in
{0.0, 0.25, 0.5, 1.0, 2.0, 4.0}.

Compares PoE (linear), Attention-Gated Head, Tuned-architecture VQC (8q, L=4, s=0.5
and s=1.0), Order-1 Fourier LR (s=0.5), and Order-2 Fourier LR (s=0.5, 98 features)
with per-arm calibration on cal split, mapping where VQC beats Order-1 Fourier / PoE
and where Order-2 Fourier catches up.

Writes results/revision_r7/r7_c5_regime_sweep.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy import stats
from scipy.special import softmax as sp_softmax
from sklearn.linear_model import LogisticRegression

from aura.services.safety.calibration import expected_calibration_error, fit_temperature
from bench.revision_r5.run_r5_mechanisms_and_stress import build_trig_7q
from bench.revision_r7.run_r7_chexpert_5class import (
    _build_gated_5,
    _build_linear_5,
    _encode_batch,
    _fast_forward_from_psi0,
    _pnll,
    _ring_perm,
    _train_torch_head,
    _z_signs,
    dev_splits_5,
    test_set_5,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
N_DX = 5
_C5_CTX = {}


def make_t2b_targets(Xtr, Xcal, Xte, lam: float, seed: int = 11):
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    a = rng.normal(0, 0.5, size=(N_DX, d))
    M = rng.normal(0, 1.5, size=(N_DX, d, d))
    M = 0.5 * (M + np.transpose(M, (0, 2, 1)))
    for k in range(N_DX):
        np.fill_diagonal(M[k], 0.0)

    def y_of(X):
        lin = X @ a.T
        quad = np.einsum("ni,kij,nj->nk", X, M, X)
        return (lin + lam * quad).argmax(axis=1)

    return y_of(Xtr), y_of(Xcal), y_of(Xte)


def _get_ctx():
    if "data" not in _C5_CTX:
        torch.set_num_threads(1)
        Xtr, _, Xcal, _ = dev_splits_5("y_u0")
        Xte, _ = test_set_5("y_u0")
        psi_cache = {
            sc: (_encode_batch(Xtr, sc, 8), _encode_batch(Xcal, sc, 8), _encode_batch(Xte, sc, 8))
            for sc in (0.5, 1.0)
        }
        F1_tr, F1_cal, F1_te = build_trig_7q(Xtr, 0.5, 1), build_trig_7q(Xcal, 0.5, 1), build_trig_7q(Xte, 0.5, 1)
        F2_tr, F2_cal, F2_te = build_trig_7q(Xtr, 0.5, 2), build_trig_7q(Xcal, 0.5, 2), build_trig_7q(Xte, 0.5, 2)
        _C5_CTX["data"] = (
            Xtr, Xcal, Xte, psi_cache, _ring_perm(8, "ring"), _z_signs(8),
            F1_tr, F1_cal, F1_te, F2_tr, F2_cal, F2_te,
        )
    return _C5_CTX["data"]


def _run_one_lambda(lam: float) -> dict:
    ckpt = OUT_DIR / f"r7_c5_lam_{lam:.2f}.json"
    if ckpt.exists():
        return json.loads(ckpt.read_text())

    (Xtr, Xcal, Xte, psi_cache, perm8, zs8,
     F1_tr, F1_cal, F1_te, F2_tr, F2_cal, F2_te) = _get_ctx()
    d = Xtr.shape[1]
    ytr, ycal, yte = make_t2b_targets(Xtr, Xcal, Xte, lam)
    row = {"lambda": lam, "arms": {}}

    # 1. PoE & Gated Head (best lr in {0.01, 0.05})
    probs = {}
    for aname, bfn in (("poe", lambda: _build_linear_5(d, 0.1)),
                       ("gated", lambda: _build_gated_5(d, 0.1))):
        best_nll, best_p = float("inf"), None
        for lr in (0.01, 0.05):
            rec, params, fwd = _train_torch_head(bfn(), Xtr, ytr, Xcal, ycal, lr, 0.0, 7, max_epochs=80, patience=12)
            if rec["best_calibration_nll"] < best_nll:
                best_nll = rec["best_calibration_nll"]
                with torch.no_grad():
                    lcal = fwd(torch.tensor(Xcal, dtype=torch.float64)).numpy()
                    lte = fwd(torch.tensor(Xte, dtype=torch.float64)).numpy()
                T = float(fit_temperature(lcal, ycal))
                best_p = sp_softmax(lte / T, axis=1)
        probs[aname] = best_p

    # 2. VQC (8q, L=4, s=0.5 and s=1.0; best of lr in {0.01, 0.05})
    for sc in (0.5, 1.0):
        aname = f"vqc_s{sc}"
        ptr, pcal, pte = psi_cache[sc]
        best_nll, best_p = float("inf"), None
        for lr in (0.01, 0.05):
            torch.manual_seed(7)
            th = torch.nn.Parameter(0.1 * torch.randn(4, 8, 2, dtype=torch.float64))
            W = torch.nn.Parameter(0.1 * torch.randn(N_DX, 8, dtype=torch.float64))
            b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
            opt = torch.optim.Adam([th, W, b], lr=lr)
            loss_fn = torch.nn.CrossEntropyLoss()
            yt, yc = torch.tensor(ytr, dtype=torch.long), torch.tensor(ycal, dtype=torch.long)
            rng = np.random.default_rng(7)
            bc, bad, bst = float("inf"), 0, [p.detach().clone() for p in (th, W, b)]
            for _ in range(60):
                pi = rng.permutation(len(Xtr))
                for i in range(0, len(pi), 50):
                    idx = pi[i:i + 50]
                    opt.zero_grad()
                    loss = loss_fn(_fast_forward_from_psi0(ptr[idx], th, perm8, zs8) @ W.T + b, yt[idx])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    cv = float(loss_fn(_fast_forward_from_psi0(pcal, th, perm8, zs8) @ W.T + b, yc).item())
                if cv < bc - 1e-5:
                    bc, bad, bst = cv, 0, [p.detach().clone() for p in (th, W, b)]
                else:
                    bad += 1
                    if bad >= 10:
                        break
            if bc < best_nll:
                best_nll = bc
                with torch.no_grad():
                    for p, s in zip((th, W, b), bst):
                        p.copy_(s)
                    lcal = (_fast_forward_from_psi0(pcal, th, perm8, zs8) @ W.T + b).numpy()
                    lte = (_fast_forward_from_psi0(pte, th, perm8, zs8) @ W.T + b).numpy()
                T = float(fit_temperature(lcal, ycal))
                best_p = sp_softmax(lte / T, axis=1)
        probs[aname] = best_p

    # 3. Order-1 & Order-2 Fourier LR (s=0.5)
    for aname, Ftr, Fcal, Fte in (("trig1_s0.5", F1_tr, F1_cal, F1_te),
                                  ("trig2_s0.5", F2_tr, F2_cal, F2_te)):
        best_c_nll, best_p = float("inf"), None
        for C in (0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=C, max_iter=1500).fit(Ftr, ytr)
            lcal = clf.decision_function(Fcal)
            T = float(fit_temperature(lcal, ycal))
            Pcal = sp_softmax(lcal / T, axis=1)
            cnll = float(_pnll(Pcal, ycal).mean())
            if cnll < best_c_nll:
                best_c_nll = cnll
                best_p = sp_softmax(clf.decision_function(Fte) / T, axis=1)
        probs[aname] = best_p

    nlls = {k: _pnll(v, yte) for k, v in probs.items()}
    for k, P in probs.items():
        row["arms"][k] = {
            "nll": float(nlls[k].mean()),
            "accuracy": float((P.argmax(1) == yte).mean()),
            "ece": float(expected_calibration_error(P, yte)),
        }
    row["contrasts"] = {}
    for vkey in ("vqc_s0.5", "vqc_s1.0"):
        for rkey in ("poe", "trig1_s0.5", "trig2_s0.5", "gated"):
            d_arr = nlls[vkey] - nlls[rkey]
            m, se = float(d_arr.mean()), float(d_arr.std(ddof=1) / np.sqrt(len(d_arr)))
            row["contrasts"][f"{vkey}_minus_{rkey}"] = {
                "mean": m, "ci95": [m - 1.96 * se, m + 1.96 * se],
                "p": float(2 * stats.norm.sf(abs(m / se))),
            }
    ckpt.write_text(json.dumps(row, indent=2))
    print(f"[C5 lam={lam:4.2f}] PoE={row['arms']['poe']['nll']:.4f} "
          f"VQC0.5={row['arms']['vqc_s0.5']['nll']:.4f} VQC1.0={row['arms']['vqc_s1.0']['nll']:.4f} "
          f"Trig1={row['arms']['trig1_s0.5']['nll']:.4f} Trig2={row['arms']['trig2_s0.5']['nll']:.4f}", flush=True)
    return row


def main():
    t0 = time.perf_counter()
    workers = min(6, int(os.environ.get("R7_WORKERS", "6")))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        sweep = list(ex.map(_run_one_lambda, LAMBDAS))
    out = {"lambdas": LAMBDAS, "sweep": sweep, "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (OUT_DIR / "r7_c5_regime_sweep.json").write_text(json.dumps(out, indent=2))
    print(f"[C5] DONE in {out['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
