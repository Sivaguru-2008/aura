"""Revision R8 — T10: C5 Regime Boundary Sweep including Tuned C2 Architecture (L=6, s=0.5) & L=4 (s=0.5, s=1.0).

Writes results/revision_r8/c5_s05.json.
"""
from __future__ import annotations

import json
import os
import time
import concurrent.futures
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.special import softmax as sp_softmax

from aura.services.safety.calibration import expected_calibration_error, fit_temperature
from bench.revision_r7.run_r7_c5_regime_sweep import LAMBDAS, N_DX, _get_ctx, make_t2b_targets
from bench.revision_r7.run_r7_chexpert_5class import _fast_forward_from_psi0, _pnll

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _train_vqc_c5(L: int, sc: float, ytr, ycal, yte, ptr, pcal, pte, perm8, zs8) -> tuple[np.ndarray, dict]:
    best_nll, best_p = float("inf"), None
    for lr in (0.01, 0.05):
        torch.manual_seed(7)
        th = torch.nn.Parameter(0.1 * torch.randn(L, 8, 2, dtype=torch.float64))
        W = torch.nn.Parameter(0.1 * torch.randn(N_DX, 8, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
        opt = torch.optim.Adam([th, W, b], lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        yt, yc = torch.tensor(ytr, dtype=torch.long), torch.tensor(ycal, dtype=torch.long)
        rng = np.random.default_rng(7)
        bc, bad, bst = float("inf"), 0, [p.detach().clone() for p in (th, W, b)]
        for _ in range(60):
            pi = rng.permutation(len(ytr))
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
    nll = _pnll(best_p, yte)
    return nll, {
        "nll": float(nll.mean()),
        "accuracy": float((best_p.argmax(1) == yte).mean()),
        "ece": float(expected_calibration_error(best_p, yte)),
    }


def _augment_lambda(row_old: dict) -> dict:
    """Add the C2-tuned L=6 arm and paired PoE contrast for one lambda."""
    (Xtr, Xcal, Xte, psi_cache, perm8, zs8, *_) = _get_ctx()
    ptr_05, pcal_05, pte_05 = psi_cache[0.5]
    lam = row_old["lambda"]
    ytr, ycal, yte = make_t2b_targets(Xtr, Xcal, Xte, lam)
    nll_l6, arm_l6 = _train_vqc_c5(6, 0.5, ytr, ycal, yte, ptr_05, pcal_05, pte_05, perm8, zs8)
    from bench.revision_r7.run_r7_chexpert_5class import _build_linear_5, _train_torch_head

    best_nll, best_poe_p = float("inf"), None
    for lr in (0.01, 0.05):
        rec, _, fwd = _train_torch_head(
            _build_linear_5(Xtr.shape[1], 0.1), Xtr, ytr, Xcal, ycal,
            lr, 0.0, 7, max_epochs=80, patience=12,
        )
        if rec["best_calibration_nll"] < best_nll:
            best_nll = rec["best_calibration_nll"]
            with torch.no_grad():
                lcal = fwd(torch.tensor(Xcal, dtype=torch.float64)).numpy()
                lte = fwd(torch.tensor(Xte, dtype=torch.float64)).numpy()
            T = float(fit_temperature(lcal, ycal))
            best_poe_p = sp_softmax(lte / T, axis=1)

    nll_poe = _pnll(best_poe_p, yte)
    d = nll_l6 - nll_poe
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    contrast_l6_poe = {
        "mean": m,
        "ci95": [m - 1.96 * se, m + 1.96 * se],
        "p": float(2 * stats.norm.sf(abs(m / se))),
    }
    arms = dict(row_old["arms"])
    arms["vqc_L6_s0.5"] = arm_l6
    contrasts = dict(row_old["contrasts"])
    contrasts["vqc_L6_s0.5_minus_poe"] = contrast_l6_poe
    result = {"lambda": lam, "arms": arms, "contrasts": contrasts}
    print(
        f"[C5 R8 lam={lam:.2f}] PoE={arms['poe']['nll']:.4f} | "
        f"VQC(L4,s0.5)={arms['vqc_s0.5']['nll']:.4f} | "
        f"VQC(L6,s0.5)={arm_l6['nll']:.4f} ({m:+.4f}) | "
        f"VQC(L4,s1.0)={arms['vqc_s1.0']['nll']:.4f} ({contrasts['vqc_s1.0_minus_poe']['mean']:+.4f})",
        flush=True,
    )
    return result


def main() -> None:
    """Run per-lambda additions in parallel and checkpoint completed results."""
    t0 = time.perf_counter()
    c5_old = json.loads((R7 / "r7_c5_regime_sweep.json").read_text(encoding="utf-8"))
    checkpoint = OUT_DIR / "c5_s05_partial.json"
    completed = {}
    if checkpoint.is_file():
        completed = {row["lambda"]: row for row in json.loads(checkpoint.read_text(encoding="utf-8"))["sweep"]}
    pending = [row for row in c5_old["sweep"] if row["lambda"] not in completed]
    workers = min(len(pending), int(os.environ.get("R8_C5_WORKERS", "6")))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_augment_lambda, row): row["lambda"] for row in pending}
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            completed[row["lambda"]] = row
            checkpoint.write_text(
                json.dumps({"sweep": [completed[key] for key in sorted(completed)]}, indent=2),
                encoding="utf-8",
            )

    out = {
        "description": "C5 pairwise-interaction sweep comparing PoE, Gated, VQC(L=4,s=0.5), VQC(L=6,s=0.5 C2-tuned), VQC(L=4,s=1.0), Order-1/2 Fourier LR",
        "lambdas": LAMBDAS,
        "sweep": [completed[row["lambda"]] for row in c5_old["sweep"]],
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT_DIR / "c5_s05.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    checkpoint.unlink(missing_ok=True)
    print(f"Wrote {p_out}")


if __name__ == "__main__":
    main()
