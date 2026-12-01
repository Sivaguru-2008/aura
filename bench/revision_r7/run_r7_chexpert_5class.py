"""Revision R7 — 5-class CheXpert retraining (A4), fairness subgroups (C1),
multi-label BCE sensitivity (A4), clinical translation (C3), and margin anchoring (C6).

Drops the unreachable Class 3 (COPD, 0 occurrences) so all arms use 5 active classes:
  0: Normal, 1: Pneumonia, 2: Heart Failure, 3: Lung lesion, 4: Pneumothorax.

Uses verified bit-exact fast statevector simulation (_fast_forward_from_psi0) with
CPU multiprocessing so all 36 C2 configurations, C1, C1b, and 10-seed replications
retrain cleanly without GPU thermal crashes.

Writes results/revision_r7/r7_chexpert_5class.json and checkpoints under
aura/artifacts/v6_5class/.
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
from scipy.optimize import minimize
from scipy.special import softmax as sp_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from aura.common.mathx import softmax
from aura.ml.evaluation import matched_optimiser as mo
from aura.ml.evaluation import v6_confirmatory as v6
from aura.ml.evaluation import v6_mechanism as vm
from aura.services.fusion.device import entangler_pairs
from aura.services.safety.calibration import expected_calibration_error, fit_temperature
from bench.revision_r5.run_r5_mechanisms_and_stress import (
    boot_ece_ci,
    build_poly_7q,
    build_trig_7q,
    coherent_7q_spectrum,
    jeffreys_ci95,
    macro_auroc_5,
    paired_stats,
)

ROOT = Path(__file__).resolve().parents[2]
PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
SEED_DIR5 = PART5 / "seeds"
OUT_DIR = ROOT / "results" / "revision_r7"
PART5.mkdir(parents=True, exist_ok=True)
SEED_DIR5.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_DX = 5
CLASSES_5 = ["Normal", "Pneumonia", "Heart Failure", "Lung lesion", "Pneumothorax"]
REMAP_6_TO_5 = np.array([0, 1, 2, -1, 3, 4], dtype=int)
SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
MARGIN = 0.010
MAX_WORKERS = int(os.environ.get("R7_WORKERS", "6"))


def remap_labels(y: np.ndarray) -> np.ndarray:
    assert not np.any(y == 3), "Expected zero COPD occurrences in CheXpert"
    out = REMAP_6_TO_5[y]
    assert np.all((out >= 0) & (out < N_DX))
    return out


def dev_splits_5(labels: str = "y_u0"):
    Xtr, ytr, Xcal, ycal = v6.dev_splits(labels)
    return Xtr, remap_labels(ytr), Xcal, remap_labels(ycal)


def test_set_5(labels: str = "y_u0"):
    Xte, yte = v6.test_set(labels)
    return Xte, remap_labels(yte)


def _pnll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def _brier(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    Y = np.eye(P.shape[1])[y]
    return ((P - Y) ** 2).sum(1)


def _tost_t(d: np.ndarray, margin: float = MARGIN) -> dict:
    n, m, se = len(d), float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    p1 = float(stats.t.sf((m + margin) / se, n - 1))
    p2 = float(stats.t.cdf((m - margin) / se, n - 1))
    t95 = float(stats.t.ppf(0.975, n - 1))
    t90 = float(stats.t.ppf(0.95, n - 1))
    return {
        "mean": m, "se": se,
        "ci95": [m - t95 * se, m + t95 * se],
        "ci90": [m - t90 * se, m + t90 * se],
        "p_two_sided": float(2 * stats.t.sf(abs(m / se), n - 1)),
        "p_tost": max(p1, p2),
        "n": int(n),
    }


def _reading(d: np.ndarray) -> dict:
    t = _tost_t(d, MARGIN)
    lo90, hi90 = t["ci90"]
    lo95, hi95 = t["ci95"]
    m = t["mean"]
    inside = lo90 > -MARGIN and hi90 < MARGIN
    if inside and lo95 <= 0 <= hi95:
        verdict = "equivalent within ±0.01 nats"
    elif inside:
        verdict = ("detectable difference, quantum " + ("worse" if m > 0 else "better")
                   + ", smaller than the margin; practically equivalent")
    elif lo95 > MARGIN:
        verdict = "quantum materially worse"
    elif lo95 > 0:
        verdict = "quantum worse; size relative to margin unresolved"
    elif hi95 < 0:
        verdict = "A QUANTUM BENEFIT SURVIVED"
    else:
        verdict = "inconclusive"
    return {"tost": t, "ci95": [round(lo95, 5), round(hi95, 5)],
            "p_two_sided": t["p_two_sided"], "reading": verdict}


# --------------------------------------------------------------------------- #
# Fast bit-exact statevector helpers
# --------------------------------------------------------------------------- #
def _ring_perm(n: int = 8, entangler: str = "ring") -> torch.Tensor:
    dim = 1 << n
    psi = torch.arange(dim, dtype=torch.long).reshape((1,) + (2,) * n)
    for c, t in entangler_pairs(entangler, n):
        psi = psi.clone()
        idx = [slice(None)] * (n + 1)
        idx[c + 1] = 1
        tt = t if t < c else t - 1
        psi[tuple(idx)] = psi[tuple(idx)].flip(tt + 1)
    return psi.reshape(dim)


def _encode_batch(X: np.ndarray, scale: float, n: int = 8) -> torch.Tensor:
    Xt = torch.tensor(X[:, :n] * scale, dtype=torch.float64)
    B = Xt.shape[0]
    psi = torch.zeros((B,) + (2,) * n, dtype=torch.complex128)
    psi[(slice(None),) + (0,) * n] = 1.0
    for i in range(n):
        th = np.pi * Xt[:, i]
        c, s = torch.cos(th / 2), torch.sin(th / 2)
        m = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex128)
        psi = psi.movedim(i + 1, -1)
        shp = psi.shape
        psi = torch.einsum("bij,b...j->b...i", m, psi.reshape(shp[0], -1, 2)).reshape(shp)
        psi = psi.movedim(-1, i + 1)
    return psi.contiguous()


def _z_signs(n: int = 8) -> torch.Tensor:
    idx = torch.arange(1 << n)
    cols = [(1.0 - 2.0 * ((idx >> (n - 1 - i)) & 1).to(torch.float64)) for i in range(n)]
    return torch.stack(cols, dim=-1)


def _fast_forward_from_psi0(psi0: torch.Tensor, theta: torch.Tensor, perm: torch.Tensor,
                            z_signs: torch.Tensor) -> torch.Tensor:
    B = psi0.shape[0]
    n = theta.shape[1]
    psi = psi0
    c_all, s_all = torch.cos(theta[:, :, 0] / 2), torch.sin(theta[:, :, 0] / 2)
    e_all = torch.exp(-0.5j * theta[:, :, 1].to(torch.complex128))
    ec = e_all * c_all.to(torch.complex128)
    es = e_all * s_all.to(torch.complex128)
    for layer in range(theta.shape[0]):
        for i in range(n):
            m = torch.stack([
                torch.stack([ec[layer, i], -es[layer, i]]),
                torch.stack([es[layer, i].conj(), ec[layer, i].conj()]),
            ])
            psi = psi.movedim(i + 1, -1) @ m.T
            psi = psi.movedim(-1, i + 1)
        psi = psi.reshape(B, -1)[:, perm].reshape((B,) + (2,) * n)
    probs = (psi.real ** 2 + psi.imag ** 2).reshape(B, -1)
    return probs @ z_signs


def verify_fast_parity() -> float:
    r = np.random.default_rng(42)
    X = r.uniform(0, 1, (16, 8))
    th = torch.tensor(r.normal(0, 0.3, (4, 8, 2)), dtype=torch.float64, requires_grad=True)
    th2 = th.detach().clone().requires_grad_(True)
    ref_fn = v6.torch_circuit(8, 4, "ring")
    y_ref = ref_fn(torch.tensor(X * 0.5), th)
    y_ref.sum().backward()
    psi0 = _encode_batch(X, 0.5, 8)
    y_fast = _fast_forward_from_psi0(psi0, th2, _ring_perm(8, "ring"), _z_signs(8))
    y_fast.sum().backward()
    val_diff = float((y_ref - y_fast).abs().max().item())
    grad_diff = float((th.grad - th2.grad).abs().max().item())
    assert max(val_diff, grad_diff) < 1e-12, (val_diff, grad_diff)
    return max(val_diff, grad_diff)


# --------------------------------------------------------------------------- #
# Builders (5 classes)
# --------------------------------------------------------------------------- #
def _build_linear_5(d: int, sd: float = 0.1):
    def build():
        W = torch.nn.Parameter(sd * torch.randn(N_DX, d, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
        return [W, b], lambda X: X @ W.T + b
    return build


def _build_gated_5(d: int, sd: float = 0.1):
    def build():
        A = torch.nn.Parameter(0.5 * sd * torch.randn(d, d, dtype=torch.float64))
        c = torch.nn.Parameter(torch.zeros(d, dtype=torch.float64))
        W = torch.nn.Parameter(sd * torch.randn(N_DX, d, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
        return [A, c, W, b], lambda X: (torch.sigmoid(X @ A.T + c) * X) @ W.T + b
    return build


def _train_torch_head(build, Xtr, ytr, Xcal, ycal, lr: float, wd: float = 0.0,
                      seed: int = 7, max_epochs: int = 150, patience: int = 20):
    torch.manual_seed(seed)
    np.random.seed(seed)
    params, forward = build()
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float64)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xcal_t = torch.tensor(Xcal, dtype=torch.float64)
    ycal_t = torch.tensor(ycal, dtype=torch.long)
    rng = np.random.default_rng(seed)
    best_cal = float("inf")
    best_ep = 0
    best_state = [p.detach().clone() for p in params]
    bad = 0
    ep = 0
    for ep in range(1, max_epochs + 1):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(forward(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            cal_nll = float(loss_fn(forward(Xcal_t), ycal_t).item())
        if cal_nll < best_cal - 1e-6:
            best_cal = cal_nll
            best_ep = ep
            best_state = [p.detach().clone() for p in params]
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    return {
        "lr": lr, "best_calibration_nll": best_cal, "best_epoch": best_ep,
        "epochs_run": ep, "stopped_early": bad >= patience,
    }, params, forward


# Global worker cache for fast quantum training
_W_CACHE = {}


def _get_worker_psi0(labels: str, scale: float, n: int = 8):
    key = (labels, scale, n)
    if key not in _W_CACHE:
        Xtr, ytr, Xcal, ycal = dev_splits_5(labels)
        _W_CACHE[key] = (
            _encode_batch(Xtr, scale, n), torch.tensor(ytr, dtype=torch.long),
            _encode_batch(Xcal, scale, n), torch.tensor(ycal, dtype=torch.long),
            _ring_perm(n, "ring"), _ring_perm(n, "none"), _z_signs(n),
        )
    return _W_CACHE[key]


def _train_fast_vqc_job(task: dict) -> dict:
    torch.set_num_threads(1)
    out_path = Path(task["out_path"])
    if out_path.exists():
        meta_path = out_path.with_suffix(".json")
        if meta_path.exists():
            return json.loads(meta_path.read_text())

    n = task.get("n_qubits", 8)
    L = task["n_layers"]
    sc = task["scale"]
    sd = task["sd"]
    lr = task["lr"]
    seed = task["seed"]
    labels = task.get("labels", "y_u0")
    entangler = task.get("entangler", "ring")
    max_epochs = task.get("max_epochs", 150)
    patience = task.get("patience", 20)

    psi_tr, yt, psi_cal, yc, perm_ring, perm_none, zs = _get_worker_psi0(labels, sc, n)
    perm = perm_ring if entangler == "ring" else perm_none

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    theta = torch.nn.Parameter(sd * torch.randn(L, n, 2, dtype=torch.float64))
    W = torch.nn.Parameter(0.1 * torch.randn(N_DX, n, dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros(N_DX, dtype=torch.float64))
    params = [theta, W, b]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=0.0)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    best_cal = float("inf")
    best_ep = 0
    best_state = [p.detach().clone() for p in params]
    bad = 0
    ep = 0
    for ep in range(1, max_epochs + 1):
        p_idx = rng.permutation(len(psi_tr))
        for i in range(0, len(p_idx), 50):
            idx = p_idx[i:i + 50]
            opt.zero_grad()
            logits = _fast_forward_from_psi0(psi_tr[idx], theta, perm, zs) @ W.T + b
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()
        if patience < max_epochs:
            with torch.no_grad():
                cal_logits = _fast_forward_from_psi0(psi_cal, theta, perm, zs) @ W.T + b
                cal_nll = float(loss_fn(cal_logits, yc).item())
            if cal_nll < best_cal - 1e-6:
                best_cal = cal_nll
                best_ep = ep
                best_state = [p.detach().clone() for p in params]
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        else:
            best_state = [p.detach().clone() for p in params]
            best_ep = ep
    secs = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    np.savez(out_path, p0=theta.detach().numpy(), p1=W.detach().numpy(), p2=b.detach().numpy())
    meta = {
        **{k: v for k, v in task.items() if k != "out_path"},
        "file": out_path.name,
        "best_calibration_nll": float(best_cal),
        "best_epoch": int(best_ep),
        "epochs_run": int(ep),
        "stopped_early": bool(bad >= patience and patience < max_epochs),
        "parameters": int(sum(p.numel() for p in params)),
        "seconds": secs,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def _eval_vqc_probs(param_path: Path, n_qubits: int, scale: float, entangler: str,
                    Xcal: np.ndarray, ycal: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, float]:
    z = np.load(param_path)
    th = torch.tensor(z["p0"], dtype=torch.float64)
    W = torch.tensor(z["p1"], dtype=torch.float64)
    b = torch.tensor(z["p2"], dtype=torch.float64)
    perm = _ring_perm(n_qubits, entangler)
    zs = _z_signs(n_qubits)
    with torch.no_grad():
        psi_cal = _encode_batch(Xcal, scale, n_qubits)
        l_cal = (_fast_forward_from_psi0(psi_cal, th, perm, zs) @ W.T + b).numpy()
        psi_te = _encode_batch(Xte, scale, n_qubits)
        l_te = (_fast_forward_from_psi0(psi_te, th, perm, zs) @ W.T + b).numpy()
    T = float(fit_temperature(l_cal, ycal))
    return sp_softmax(l_te / T, axis=1), T


def _eval_torch_probs(build, param_path: Path, Xcal: np.ndarray, ycal: np.ndarray,
                      Xte: np.ndarray) -> tuple[np.ndarray, float]:
    params, fwd = build()
    z = np.load(param_path)
    with torch.no_grad():
        for i, p in enumerate(params):
            p.copy_(torch.tensor(z[f"p{i}"]))
        l_cal = fwd(torch.tensor(Xcal, dtype=torch.float64)).numpy()
        l_te = fwd(torch.tensor(Xte, dtype=torch.float64)).numpy()
    T = float(fit_temperature(l_cal, ycal))
    return sp_softmax(l_te / T, axis=1), T


def _arm_summary(P: np.ndarray, y: np.ndarray, T: float, params_total: int, params_active: int) -> dict:
    nll_i = _pnll(P, y)
    corr = P.argmax(1) == y
    return {
        "n": int(len(y)),
        "parameters": params_total,
        "active_parameters": params_active,
        "temperature": round(T, 4),
        "accuracy": float(corr.mean()),
        "accuracy_ci95_jeffreys": jeffreys_ci95(int(corr.sum()), len(y)),
        "nll": float(nll_i.mean()),
        "ece": float(expected_calibration_error(P, y)),
        "ece_ci95_boot": boot_ece_ci(P, y, B=1000),
        "brier": float(_brier(P, y).mean()),
        "macro_auroc": float(macro_auroc_5(P, y)),
    }


def _active_params(arm: str, n_layers: int = 3) -> tuple[int, int]:
    # Softmax shift redundancy removes (8 + 1) = 9 params across all heads.
    if arm in ("classical", "logistic"):
        return 45, 36
    if arm == "learnable":
        return 117, 108
    if arm == "quantum":
        tot = n_layers * 8 * 2 + 5 * 8 + 5
        # Remove 9 softmax shift + 8 dead final-layer RZ angles
        return tot, tot - 17
    raise ValueError(arm)


# --------------------------------------------------------------------------- #
# Stages: C1, C1b, C2, 10-seed, Table 4, DCA, Fairness, Multi-label, M1/M2/C6
# --------------------------------------------------------------------------- #
def run_c1_all() -> dict:
    out = {}
    for lab in ("y_u0", "y_u1"):
        Xtr, ytr, Xcal, ycal = dev_splits_5(lab)
        Xte, yte = test_set_5(lab)
        d = Xtr.shape[1]
        fitting = {}
        probs = {}
        arms = {}

        # Classical PoE & Learnable Gated
        for name, bfn in (("classical", lambda: _build_linear_5(d, 0.1)),
                          ("learnable", lambda: _build_gated_5(d, 0.1))):
            ppath = PART5 / f"C1_{lab}_{name}.npz"
            fpath = PART5 / f"C1_{lab}_{name}_fit.json"
            if not ppath.exists() or not fpath.exists():
                best, runs, best_p = None, [], None
                for lr in mo.LR_GRID:
                    t0 = time.perf_counter()
                    rec, params, _ = _train_torch_head(bfn(), Xtr, ytr, Xcal, ycal, lr, 0.0, 7)
                    rec["seconds"] = round(time.perf_counter() - t0, 2)
                    runs.append(rec)
                    if best is None or rec["best_calibration_nll"] < best["best_calibration_nll"]:
                        best, best_p = rec, params
                np.savez(ppath, **{f"p{i}": p.detach().numpy() for i, p in enumerate(best_p)})
                meta = {"selected_lr": best["lr"], "grid": runs, "seconds": sum(r["seconds"] for r in runs)}
                fpath.write_text(json.dumps(meta, indent=2))
            else:
                meta = json.loads(fpath.read_text())
            fitting[name] = meta
            P, T = _eval_torch_probs(bfn(), ppath, Xcal, ycal, Xte)
            probs[name] = P
            tot, act = _active_params(name)
            arms[name] = _arm_summary(P, yte, T, tot, act)

        # L-BFGS logistic anchor
        lr_clf = LogisticRegression(C=1e6, max_iter=2000, tol=1e-6).fit(Xtr, ytr)
        l_cal = lr_clf.decision_function(Xcal)
        l_te = lr_clf.decision_function(Xte)
        T_lr = float(fit_temperature(l_cal, ycal))
        P_lr = sp_softmax(l_te / T_lr, axis=1)
        probs["logistic"] = P_lr
        tot, act = _active_params("logistic")
        arms["logistic"] = _arm_summary(P_lr, yte, T_lr, tot, act)

        # Quantum (L=3, s=1.0, sd=0.1, lr grid)
        q_jobs = [
            {"n_qubits": 8, "n_layers": 3, "scale": 1.0, "sd": 0.1, "lr": lr, "seed": 7,
             "labels": lab, "entangler": "ring",
             "out_path": str(PART5 / f"C1_{lab}_quantum_lr{lr}.npz")}
            for lr in mo.LR_GRID
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, MAX_WORKERS)) as ex:
            q_runs = list(ex.map(_train_fast_vqc_job, q_jobs))
        q_best = min(q_runs, key=lambda r: r["best_calibration_nll"])
        q_path = PART5 / q_best["file"]
        fitting["quantum"] = {"selected_lr": q_best["lr"], "grid": q_runs,
                              "seconds": round(sum(r["seconds"] for r in q_runs), 2)}
        P_q, T_q = _eval_vqc_probs(q_path, 8, 1.0, "ring", Xcal, ycal, Xte)
        probs["quantum"] = P_q
        tot, act = _active_params("quantum", 3)
        arms["quantum"] = _arm_summary(P_q, yte, T_q, tot, act)

        np.savez_compressed(PART5 / f"C1_{lab}_probs.npz", yte=yte, **{f"probs_{k}": v for k, v in probs.items()})
        nlls = {k: _pnll(v, yte) for k, v in probs.items()}
        contrasts = {
            f"{a}_vs_classical": _reading(nlls[a] - nlls["classical"])
            for a in ("quantum", "learnable", "logistic")
        }
        out[lab] = {
            "arms": arms,
            "fitting": fitting,
            "primary": contrasts["quantum_vs_classical"],
            "contrasts_vs_poe": contrasts,
        }
        print(f"[C1:{lab}] VQC vs PoE delta={out[lab]['primary']['tost']['mean']:+.5f} "
              f"({out[lab]['primary']['reading']})", flush=True)
    return out


def run_c1b_all() -> dict:
    _, _, Xcal, ycal = dev_splits_5("y_u0")
    Xte, yte = test_set_5("y_u0")
    jobs = []
    for sd in SEEDS:
        for ent in ("ring", "none"):
            jobs.append({
                "n_qubits": 7, "n_layers": 3, "scale": 1.0, "sd": 0.1, "lr": 0.05,
                "seed": sd, "labels": "y_u0", "entangler": ent,
                "max_epochs": 30, "patience": 999,
                "out_path": str(PART5 / f"C1b_seed{sd}_{ent}.npz"),
            })
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        list(ex.map(_train_fast_vqc_job, jobs))

    seed_deltas = []
    per_pat = []
    for sd in SEEDS:
        Pr, _ = _eval_vqc_probs(PART5 / f"C1b_seed{sd}_ring.npz", 7, 1.0, "ring", Xcal, ycal, Xte)
        Pn, _ = _eval_vqc_probs(PART5 / f"C1b_seed{sd}_none.npz", 7, 1.0, "none", Xcal, ycal, Xte)
        dr = _pnll(Pr, yte) - _pnll(Pn, yte)
        seed_deltas.append(float(dr.mean()))
        per_pat.append(dr)
    d_arr = np.array(seed_deltas)
    mean_s = float(d_arr.mean())
    se_s = float(d_arr.std(ddof=1) / np.sqrt(len(SEEDS)))
    t95 = float(stats.t.ppf(0.975, len(SEEDS) - 1))
    d_pat = np.mean(per_pat, axis=0)
    rng = np.random.default_rng(0)
    boot = np.array([d_pat[rng.integers(0, len(yte), len(yte))].mean() for _ in range(2000)])
    out = {
        "n_better_without_cnot": int(sum(x > 0 for x in seed_deltas)),
        "seed_deltas": seed_deltas,
        "seed_level": {
            "mean": mean_s, "sd": float(d_arr.std(ddof=1)),
            "ci95_t9": [mean_s - t95 * se_s, mean_s + t95 * se_s],
            "t": float(mean_s / se_s), "p": float(2 * stats.t.sf(abs(mean_s / se_s), len(SEEDS) - 1)),
        },
        "patient_bootstrap": {
            "mean": float(d_pat.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        },
    }
    print(f"[C1b] ring - none delta={mean_s:+.5f}, p={out['seed_level']['p']:.4f}, "
          f"{out['n_better_without_cnot']}/10 better without CNOT", flush=True)
    return out


def run_c2_all() -> dict:
    Xtr, ytr, Xcal, ycal = dev_splits_5("y_u0")
    Xte, yte = test_set_5("y_u0")
    _, _, _, ycal1 = dev_splits_5("y_u1")
    _, yte1 = test_set_5("y_u1")
    d = Xtr.shape[1]

    q_configs = v6._draw(v6.Q_SPACE)
    c_configs = v6._draw(v6.C_SPACE)

    # Classical & Learnable C2 grids
    for arm, bmaker in (("classical", _build_linear_5), ("learnable", _build_gated_5)):
        gpath = PART5 / f"C2_{arm}_grid.json"
        if gpath.exists() and len(json.loads(gpath.read_text())) == len(c_configs):
            continue
        log = []
        for idx, cfg in enumerate(c_configs):
            lr, wd, sd = cfg
            ppath = PART5 / f"C2_{arm}_{idx:02d}.npz"
            t0 = time.perf_counter()
            rec, params, _ = _train_torch_head(bmaker(d, sd), Xtr, ytr, Xcal, ycal, lr, wd, 7)
            secs = round(time.perf_counter() - t0, 2)
            np.savez(ppath, **{f"p{i}": p.detach().numpy() for i, p in enumerate(params)})
            log.append({"idx": idx, "config": list(cfg), "file": ppath.name,
                        **rec, "parameters": int(sum(p.numel() for p in params)), "seconds": secs})
        gpath.write_text(json.dumps(log, indent=2))
        print(f"[C2:{arm}] 36 configs finished in {sum(r['seconds'] for r in log):.1f}s", flush=True)

    # Quantum C2 36 configs in parallel CPU workers
    q_gpath = PART5 / "C2_quantum_grid.json"
    q_jobs = []
    for idx, cfg in enumerate(q_configs):
        L, sc, sd, lr = cfg
        q_jobs.append({
            "idx": idx, "config": list(cfg),
            "n_qubits": 8, "n_layers": L, "scale": sc, "sd": sd, "lr": lr,
            "seed": 7, "labels": "y_u0", "entangler": "ring",
            "out_path": str(PART5 / f"C2_quantum_{idx:02d}.npz"),
        })
    print(f"[C2:quantum] running 36 configs across {MAX_WORKERS} CPU workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        q_log = list(ex.map(_train_fast_vqc_job, q_jobs))
    q_gpath.write_text(json.dumps(q_log, indent=2))
    print(f"[C2:quantum] 36 configs finished, total compute {sum(r['seconds'] for r in q_log):.1f}s", flush=True)

    # Select winners & evaluate on untouched 56,534 patients
    probs, probs_u1, arms, compute = {}, {}, {}, {}
    for arm in ("classical", "learnable", "quantum"):
        log = json.loads((PART5 / f"C2_{arm}_grid.json").read_text())
        compute[arm] = {"total_seconds_36": round(sum(r["seconds"] for r in log), 1)}
        best = min(log, key=lambda r: r["best_calibration_nll"])
        compute[arm]["selected_seconds"] = best["seconds"]
        compute[arm]["selected_config"] = best["config"]
        ppath = PART5 / best["file"]
        if arm == "quantum":
            L, sc, sd, lr = best["config"]
            P, T = _eval_vqc_probs(ppath, 8, sc, "ring", Xcal, ycal, Xte)
            P1, _ = _eval_vqc_probs(ppath, 8, sc, "ring", Xcal, ycal1, Xte)
            tot, act = _active_params("quantum", L)
        else:
            _, _, sd = best["config"]
            bfn = (_build_linear_5 if arm == "classical" else _build_gated_5)(d, sd)
            P, T = _eval_torch_probs(bfn, ppath, Xcal, ycal, Xte)
            P1, _ = _eval_torch_probs(bfn, ppath, Xcal, ycal1, Xte)
            tot, act = _active_params(arm)
        probs[arm] = P
        probs_u1[arm] = P1
        arms[arm] = {**_arm_summary(P, yte, T, tot, act), "selected_config": best["config"]}

    np.savez_compressed(PART5 / "C2_probs_canonical.npz", yte=yte, yte_u1=yte1,
                        **{f"probs_{k}": v for k, v in probs.items()})
    nll = {k: _pnll(v, yte) for k, v in probs.items()}
    nll1 = {k: _pnll(v, yte1) for k, v in probs_u1.items()}
    out = {
        "arms": arms,
        "compute": compute,
        "search_ratio_vqc_over_poe": round(compute["quantum"]["total_seconds_36"] / compute["classical"]["total_seconds_36"], 1),
        "selected_ratio_vqc_over_poe": round(compute["quantum"]["selected_seconds"] / compute["classical"]["selected_seconds"], 1),
        "primary": _reading(nll["quantum"] - nll["classical"]),
        "vs_gated": _reading(nll["quantum"] - nll["learnable"]),
        "gated_vs_poe": _reading(nll["learnable"] - nll["classical"]),
        "y_u1": {
            "vs_poe": _reading(nll1["quantum"] - nll1["classical"]),
            "vs_gated": _reading(nll1["quantum"] - nll1["learnable"]),
        },
        "top1_agreement_vqc_poe": float((probs["quantum"].argmax(1) == probs["classical"].argmax(1)).mean()),
    }
    print(f"[C2] VQC vs PoE delta={out['primary']['tost']['mean']:+.5f} ({out['primary']['reading']}), "
          f"ratio={out['search_ratio_vqc_over_poe']}x", flush=True)
    return out


def run_10seeds_all(c1_res: dict, c2_res: dict) -> dict:
    Xtr, ytr, Xcal, ycal = dev_splits_5("y_u0")
    Xte, yte = test_set_5("y_u0")
    d = Xtr.shape[1]

    c1_q_lr = c1_res["y_u0"]["fitting"]["quantum"]["selected_lr"]
    c1_c_lr = c1_res["y_u0"]["fitting"]["classical"]["selected_lr"]
    c2_q_cfg = c2_res["arms"]["quantum"]["selected_config"]    # [L, sc, sd, lr]
    c2_c_cfg = c2_res["arms"]["classical"]["selected_config"]  # [lr, wd, sd]
    c2_g_cfg = c2_res["arms"]["learnable"]["selected_config"]  # [lr, wd, sd]

    # Quantum 10 seeds (C1 + C2)
    q_jobs = []
    for sd in SEEDS:
        q_jobs.append({
            "n_qubits": 8, "n_layers": 3, "scale": 1.0, "sd": 0.1, "lr": c1_q_lr,
            "seed": sd, "labels": "y_u0", "entangler": "ring",
            "out_path": str(SEED_DIR5 / f"c1_vqc_seed{sd}.npz"),
        })
        q_jobs.append({
            "n_qubits": 8, "n_layers": c2_q_cfg[0], "scale": c2_q_cfg[1],
            "sd": c2_q_cfg[2], "lr": c2_q_cfg[3],
            "seed": sd, "labels": "y_u0", "entangler": "ring",
            "out_path": str(SEED_DIR5 / f"c2_vqc_seed{sd}.npz"),
        })
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        list(ex.map(_train_fast_vqc_job, q_jobs))

    # Classical 10 seeds (C1 PoE, C2 PoE, C2 Gated)
    for arm_tag, bfn, lr, wd in (
        ("c1_poe", lambda: _build_linear_5(d, 0.1), c1_c_lr, 0.0),
        ("c2_poe", lambda: _build_linear_5(d, c2_c_cfg[2]), c2_c_cfg[0], c2_c_cfg[1]),
        ("c2_gated", lambda: _build_gated_5(d, c2_g_cfg[2]), c2_g_cfg[0], c2_g_cfg[1]),
    ):
        for sd in SEEDS:
            ppath = SEED_DIR5 / f"{arm_tag}_seed{sd}.npz"
            if ppath.exists():
                continue
            _, params, _ = _train_torch_head(bfn(), Xtr, ytr, Xcal, ycal, lr, wd, sd)
            np.savez(ppath, **{f"p{i}": p.detach().numpy() for i, p in enumerate(params)})

    # Score all seeds
    per_seed_nll, per_seed_pnll, summaries = {}, {}, {}
    arm_specs = [
        ("c1_poe", "classical", None, lambda: _build_linear_5(d, 0.1)),
        ("c1_vqc", "quantum", (8, 1.0, "ring"), None),
        ("c2_poe", "classical", None, lambda: _build_linear_5(d, c2_c_cfg[2])),
        ("c2_gated", "learnable", None, lambda: _build_gated_5(d, c2_g_cfg[2])),
        ("c2_vqc", "quantum", (8, c2_q_cfg[1], "ring"), None),
    ]
    for tag, kind, qspec, bfn in arm_specs:
        nlls, accs, eces, aucs, pnlls = [], [], [], [], []
        for sd in SEEDS:
            ppath = SEED_DIR5 / f"{tag}_seed{sd}.npz"
            if kind == "quantum":
                P, _ = _eval_vqc_probs(ppath, qspec[0], qspec[1], qspec[2], Xcal, ycal, Xte)
            else:
                P, _ = _eval_torch_probs(bfn(), ppath, Xcal, ycal, Xte)
            pn = _pnll(P, yte)
            pnlls.append(pn)
            nlls.append(float(pn.mean()))
            accs.append(float((P.argmax(1) == yte).mean()))
            eces.append(float(expected_calibration_error(P, yte)))
            aucs.append(macro_auroc_5(P, yte))
        per_seed_nll[tag] = nlls
        per_seed_pnll[tag] = np.stack(pnlls)  # [10, N]
        summaries[tag] = {
            "nll_mean": float(np.mean(nlls)), "nll_sd": float(np.std(nlls, ddof=1)),
            "acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs, ddof=1)),
            "ece_mean": float(np.mean(eces)), "ece_sd": float(np.std(eces, ddof=1)),
            "auroc_mean": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs, ddof=1)),
        }

    contrasts = {}
    for name, a, b in (
        ("c1_vqc_vs_poe", "c1_vqc", "c1_poe"),
        ("c2_vqc_vs_poe", "c2_vqc", "c2_poe"),
        ("c2_vqc_vs_gated", "c2_vqc", "c2_gated"),
    ):
        D = per_seed_pnll[a] - per_seed_pnll[b]  # [10, N]
        S, N = D.shape
        s_means = D.mean(1)
        m = float(s_means.mean())
        se_t9 = float(s_means.std(ddof=1) / np.sqrt(S))
        se_hier = float(np.sqrt(s_means.var(ddof=1) / S + D.mean(0).var(ddof=1) / N))
        t9 = float(stats.t.ppf(0.975, S - 1))
        macro_seeds = np.array([np.mean([D[s, yte == c].mean() for c in range(N_DX)]) for s in range(S)])
        mm = float(macro_seeds.mean())
        se_m = float(macro_seeds.std(ddof=1) / np.sqrt(S))
        contrasts[name] = {
            "mean": m,
            "ci95_t9": [m - t9 * se_t9, m + t9 * se_t9],
            "p_two_sided_t9": float(2 * stats.t.sf(abs(m / se_t9), S - 1)),
            "p_tost_t9": float(max(stats.t.sf((m + MARGIN) / se_t9, S - 1), stats.t.cdf((m - MARGIN) / se_t9, S - 1))),
            "ci95_hier": [m - t9 * se_hier, m + t9 * se_hier],
            "p_tost_hier": float(max(stats.t.sf((m + MARGIN) / se_hier, S - 1), stats.t.cdf((m - MARGIN) / se_hier, S - 1))),
            "macro_mean": mm,
            "macro_ci95_t9": [mm - t9 * se_m, mm + t9 * se_m],
            "macro_p_tost_t9": float(max(stats.t.sf((mm + MARGIN) / se_m, S - 1), stats.t.cdf((mm - MARGIN) / se_m, S - 1))),
        }
    print(f"[10-seed] C2 VQC vs PoE: {contrasts['c2_vqc_vs_poe']['mean']:+.5f}, "
          f"hier CI={contrasts['c2_vqc_vs_poe']['ci95_hier']}", flush=True)
    return {"summaries": summaries, "contrasts": contrasts, "per_seed_nll": per_seed_nll}


def run_downstream_5class(c2_res: dict) -> dict:
    d = np.load(PART5 / "C2_probs_canonical.npz")
    yte = d["yte"]
    P = {k: d[f"probs_{k}"] for k in ("classical", "learnable", "quantum")}
    L = {k: _pnll(P[k], yte) for k in P}
    rng = np.random.default_rng(20261128)
    B = 2000

    # 1. Table 4 class decomposition + operating points + confusion matrix
    table4 = {}
    for ref in ("classical", "learnable"):
        diff = L["quantum"] - L[ref]
        per = {}
        for c, cname in enumerate(CLASSES_5):
            m = yte == c
            dc = diff[m]
            boots = [rng.choice(dc, len(dc)).mean() for _ in range(B)]
            per[cname] = {
                "n": int(m.sum()), "prevalence": float(m.mean()),
                "nll_quantum": float(L["quantum"][m].mean()),
                "nll_ref": float(L[ref][m].mean()),
                "delta": float(dc.mean()),
                "ci95_boot": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "brier_quantum": float(((P["quantum"][:, c] - (yte == c)) ** 2).mean()),
                "brier_ref": float(((P[ref][:, c] - (yte == c)) ** 2).mean()),
            }
        idx = {c: np.where(yte == c)[0] for c in range(N_DX)}
        macro_boot = np.array([np.mean([diff[rng.choice(ix, len(ix))].mean() for ix in idx.values()]) for _ in range(B)])
        macro = float(np.mean([per[cn]["delta"] for cn in CLASSES_5]))
        se = macro_boot.std(ddof=1)
        table4[ref] = {
            "per_class": per,
            "macro": {
                "delta": macro,
                "ci95_boot": [float(np.percentile(macro_boot, 2.5)), float(np.percentile(macro_boot, 97.5))],
                "p_tost": float(max(stats.norm.sf((macro + MARGIN) / se), stats.norm.cdf((macro - MARGIN) / se))),
            },
        }

    # Operating points & confusion matrices
    op = {"per_class": {}}
    pred_q, pred_c = P["quantum"].argmax(1), P["classical"].argmax(1)
    for c, cname in enumerate(CLASSES_5):
        pos = yte == c
        tp_q, tp_c = int(((pred_q == c) & pos).sum()), int(((pred_c == c) & pos).sum())
        n_pos = int(pos.sum())
        op["per_class"][cname] = {
            "n": n_pos, "vqc_tp": tp_q, "poe_tp": tp_c, "diff_tp": tp_q - tp_c,
            "vqc_sens": tp_q / n_pos, "poe_sens": tp_c / n_pos, "diff_sens": (tp_q - tp_c) / n_pos,
        }
    cm_q = np.zeros((N_DX, N_DX), dtype=int)
    cm_c = np.zeros((N_DX, N_DX), dtype=int)
    for yt, pq, pc in zip(yte, pred_q, pred_c):
        cm_q[yt, pq] += 1
        cm_c[yt, pc] += 1
    op["confusion_vqc"] = cm_q.tolist()
    op["confusion_poe"] = cm_c.tolist()

    # 2. DCA paired bootstrap (50 thresholds)
    thr = np.round(np.arange(0.01, 0.51, 0.01), 2)
    dca = {}
    for c, cname in enumerate(CLASSES_5):
        yb = (yte == c).astype(np.int64)
        pq, pc = P["quantum"][:, c], P["classical"][:, c]

        def nb_w(p, w):
            order = np.argsort(-p, kind="stable")
            ps, ws, ys = p[order], w[order], yb[order]
            ctp, cfp = np.cumsum(ws * ys), np.cumsum(ws * (1 - ys))
            k = np.searchsorted(-ps, -thr, side="right")
            tp = np.where(k > 0, ctp[np.maximum(k - 1, 0)], 0.0)
            fp = np.where(k > 0, cfp[np.maximum(k - 1, 0)], 0.0)
            N = ws.sum()
            return tp / N - fp / N * thr / (1 - thr)

        ones = np.ones(len(yte))
        nb_q, nb_c = nb_w(pq, ones), nb_w(pc, ones)
        dnb = nb_q - nb_c
        boots = np.empty((B, len(thr)))
        for b in range(B):
            w = np.bincount(rng.integers(0, len(yte), len(yte)), minlength=len(yte)).astype(float)
            boots[b] = nb_w(pq, w) - nb_w(pc, w)
        lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
        prev = float(yb.mean())
        entry = {
            "prevalence": prev, "thresholds": thr.tolist(),
            "quantum": nb_q.tolist(), "classical": nb_c.tolist(),
            "treat_all": (prev - (1 - prev) * thr / (1 - thr)).tolist(),
            "dNB": dnb.tolist(), "ci95_lo": lo.tolist(), "ci95_hi": hi.tolist(),
        }
        for t in (0.05, 0.10, 0.20, 0.39):
            j = int(np.argmin(np.abs(thr - t)))
            entry[f"at_{t:.2f}"] = {"threshold": float(thr[j]), "dNB": float(dnb[j]),
                                    "ci95": [float(lo[j]), float(hi[j])]}
        dca[cname] = entry

    # 3. C1 Fairness Subgroups: Sex and Age joined from CheXpert train.csv
    rows = v6.fresh_rows()
    keep = np.load(v6.FRESH)["row"]
    matched = [rows[i] for i in keep]
    sex_arr = np.array([r.get("Sex", "Unknown") for r in matched])
    age_arr = np.array([float(r["Age"]) if r.get("Age") else np.nan for r in matched])

    subgroups = {"sex": {}, "age_band": {}}
    masks_sex = {"Female": sex_arr == "Female", "Male": sex_arr == "Male"}
    masks_age = {
        "<40": age_arr < 40,
        "40-65": (age_arr >= 40) & (age_arr <= 65),
        ">65": age_arr > 65,
    }
    diff_pat = L["quantum"] - L["classical"]
    hf_idx = CLASSES_5.index("Heart Failure")
    ll_idx = CLASSES_5.index("Lung lesion")
    ptx_idx = CLASSES_5.index("Pneumothorax")

    for group_type, mask_dict in (("sex", masks_sex), ("age_band", masks_age)):
        for gname, gm in mask_dict.items():
            yg = yte[gm]
            dg = diff_pat[gm]
            tost = _tost_t(dg, MARGIN)
            hf_m = yg == hf_idx
            ll_m = yg == ll_idx
            ptx_m = yg == ptx_idx
            pq_g, pc_g = pred_q[gm], pred_c[gm]
            # Heart failure NB at pt = 0.20; Lung lesion NB at pt = 0.05
            def nb_pt(prob, ybin, pt):
                pos = prob >= pt
                return float(((pos & ybin).sum() - (pos & (~ybin)).sum() * pt / (1 - pt)) / len(ybin))

            subgroups[group_type][gname] = {
                "n": int(gm.sum()),
                "vqc_nll": float(L["quantum"][gm].mean()),
                "poe_nll": float(L["classical"][gm].mean()),
                "delta_nll": tost["mean"],
                "ci95": tost["ci95"],
                "p_tost": tost["p_tost"],
                "hf_n": int(hf_m.sum()),
                "hf_sens_vqc": float((pq_g[hf_m] == hf_idx).mean()),
                "hf_sens_poe": float((pc_g[hf_m] == hf_idx).mean()),
                "ll_sens_vqc": float((pq_g[ll_m] == ll_idx).mean()),
                "ll_sens_poe": float((pc_g[ll_m] == ll_idx).mean()),
                "ptx_sens_vqc": float((pq_g[ptx_m] == ptx_idx).mean()),
                "ptx_sens_poe": float((pc_g[ptx_m] == ptx_idx).mean()),
                "hf_dNB_0.20": nb_pt(P["quantum"][gm, hf_idx], hf_m, 0.20) - nb_pt(P["classical"][gm, hf_idx], hf_m, 0.20),
                "ll_dNB_0.05": nb_pt(P["quantum"][gm, ll_idx], ll_m, 0.05) - nb_pt(P["classical"][gm, ll_idx], ll_m, 0.05),
            }

    # 4. C6 Equivalence margin anchoring (what +-0.010 nats means clinically)
    # Perturb C2 PoE temperature T so delta_NLL = +0.010, and also compare per-class shifts
    Xtr, ytr, Xcal, ycal = dev_splits_5("y_u0")
    Xte, _ = test_set_5("y_u0")
    c2_poe_cfg = c2_res["arms"]["classical"]["selected_config"]
    c2_poe_log = json.loads((PART5 / "C2_classical_grid.json").read_text())
    c2_poe_best = min(c2_poe_log, key=lambda r: r["best_calibration_nll"])
    params_poe, fwd_poe = _build_linear_5(Xtr.shape[1], c2_poe_cfg[2])()
    zp = np.load(PART5 / c2_poe_best["file"])
    with torch.no_grad():
        for i, p in enumerate(params_poe):
            p.copy_(torch.tensor(zp[f"p{i}"]))
        l_cal_poe = fwd_poe(torch.tensor(Xcal, dtype=torch.float64)).numpy()
        l_te_poe = fwd_poe(torch.tensor(Xte, dtype=torch.float64)).numpy()
    T_opt = float(fit_temperature(l_cal_poe, ycal))
    base_nll = float(L["classical"].mean())
    base_ece = float(expected_calibration_error(P["classical"], yte))
    # Find T_degraded > T_opt where test NLL increases by exactly +0.010 nats
    from scipy.optimize import brentq
    T_deg = brentq(lambda T: float(_pnll(sp_softmax(l_te_poe / T, axis=1), yte).mean()) - (base_nll + 0.010),
                   T_opt, T_opt * 3.0)
    P_deg = sp_softmax(l_te_poe / T_deg, axis=1)
    ece_deg = float(expected_calibration_error(P_deg, yte))
    hf_nb_base = dca["Heart Failure"]["classical"][int(np.argmin(np.abs(thr - 0.20)))]
    hf_yb = (yte == hf_idx).astype(int)
    pos_deg = P_deg[:, hf_idx] >= 0.20
    hf_nb_deg = float(((pos_deg & (hf_yb == 1)).sum() - (pos_deg & (hf_yb == 0)).sum() * 0.20 / 0.80) / len(yte))
    # Also compute TOST sensitivity curve over deltas for global and macro
    deltas = [0.0015, 0.0025, 0.005, 0.010, 0.015, 0.025, 0.035, 0.040]
    tost_curve = []
    dg = L["quantum"] - L["classical"]
    se_g = float(dg.std(ddof=1) / np.sqrt(len(dg)))
    mg = float(dg.mean())
    mm = table4["classical"]["macro"]["delta"]
    se_m = float((table4["classical"]["macro"]["ci95_boot"][1] - mm) / 1.96)
    for dl in deltas:
        pg = float(max(stats.t.sf((mg + dl) / se_g, len(dg) - 1), stats.t.cdf((mg - dl) / se_g, len(dg) - 1)))
        pm = float(max(stats.norm.sf((mm + dl) / se_m), stats.norm.cdf((mm - dl) / se_m)))
        tost_curve.append({"margin": dl, "p_tost_global": pg, "p_tost_macro": pm})

    anchoring = {
        "T_opt": T_opt, "T_at_plus_0.010_nats": float(T_deg),
        "ece_at_opt": base_ece, "ece_at_plus_0.010_nats": ece_deg,
        "delta_ece_for_0.010_nats": ece_deg - base_ece,
        "hf_nb20_at_opt": hf_nb_base, "hf_nb20_at_plus_0.010_nats": hf_nb_deg,
        "hf_delta_nb20_per_1000": (hf_nb_deg - hf_nb_base) * 1000.0,
        "tost_sensitivity_curve": tost_curve,
    }

    # 5. M1 + M2 surrogates (5 classes)
    c1_q_log = json.loads((PART5 / "C1_y_u0_quantum_lr0.05.json").read_text()) if (PART5 / "C1_y_u0_quantum_lr0.05.json").exists() else None
    c1_grid = [json.loads((PART5 / f"C1_y_u0_quantum_lr{lr}.json").read_text()) for lr in mo.LR_GRID]
    c1_best_q = min(c1_grid, key=lambda r: r["best_calibration_nll"])
    z_c1 = np.load(PART5 / c1_best_q["file"])
    c2_q_log = json.loads((PART5 / "C2_quantum_grid.json").read_text())
    c2_best_q = min(c2_q_log, key=lambda r: r["best_calibration_nll"])
    z_c2 = np.load(PART5 / c2_best_q["file"])
    m1 = {
        "C1_default": coherent_7q_spectrum(z_c1["p0"], z_c1["p1"], z_c1["p2"], 8, "ring", 1.0, Xte),
        "C2_winner": coherent_7q_spectrum(z_c2["p0"], z_c2["p1"], z_c2["p2"], 8, "ring", c2_best_q["scale"], Xte),
    }

    # M2 surrogates
    s_c2 = c2_best_q["scale"]
    specs = [
        (f"trig_order1_s{s_c2}", lambda A, s=s_c2: build_trig_7q(A, s, 1), f"Order-1 Trig LR (s={s_c2})"),
        ("trig_order1_s1.0", lambda A: build_trig_7q(A, 1.0, 1), "Order-1 Trig LR (s=1.0)"),
        (f"trig_order2_s{s_c2}", lambda A, s=s_c2: build_trig_7q(A, s, 2), f"Order-2 Trig LR (s={s_c2}, 98 feat.)"),
        ("poly_deg2", build_poly_7q, "Polynomial LR (x, x^2)"),
    ]
    m2 = {}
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
        n_feat = Ftr.shape[1]
        tot_p = N_DX * (n_feat + 1)
        act_p = (N_DX - 1) * (n_feat + 1)
        m2[key] = {
            "label": label, "C": best_c, "n_features": n_feat,
            "parameters": tot_p, "active_parameters": act_p,
            "fit_seconds": secs,
            **_arm_summary(Pm, yte, T, tot_p, act_p),
            "delta_vs_poe": paired_stats(nll_m - L["classical"]),
            "vqc_minus_surrogate": paired_stats(L["quantum"] - nll_m),
        }

    # 6. A4 Multi-label BCE sensitivity analysis (5 binary one-vs-rest clinical findings)
    # Using raw CheXpert columns on DEV (perm[:6400] / perm[6400:8000]) and FRESH (56,534)
    from aura.ml.evaluation.chexpert_external import select_studies, _positive
    dev_rows = select_studies(8000)
    perm_dev = np.random.default_rng(v6.SPLIT_SEED).permutation(len(dev_rows))
    tr_idx, cal_idx = perm_dev[:6400], perm_dev[6400:]

    def multi_targets(row_list):
        Y = np.zeros((len(row_list), 5), dtype=np.float64)
        for i, r in enumerate(row_list):
            nf = _positive(r.get("No Finding", ""), 0)
            pna = max(_positive(r.get("Pneumonia", ""), 0), _positive(r.get("Consolidation", ""), 0),
                      _positive(r.get("Lung Opacity", ""), 0))
            hf = max(_positive(r.get("Edema", ""), 0), _positive(r.get("Cardiomegaly", ""), 0),
                     _positive(r.get("Pleural Effusion", ""), 0))
            ll = _positive(r.get("Lung Lesion", ""), 0)
            ptx = _positive(r.get("Pneumothorax", ""), 0)
            Y[i] = [nf, pna, hf, ll, ptx]
        return Y

    Y_dev_ml = multi_targets(dev_rows)
    Y_te_ml = multi_targets(matched)
    Y_tr_ml, Y_cal_ml = Y_dev_ml[tr_idx], Y_dev_ml[cal_idx]

    # Train 5-output BCE heads: LR (L-BFGS per finding), PoE, Gated, and C2-config VQC
    ml_res = {"targets": ["No Finding", "Pneumonia/Opacity", "Heart Failure (Edema/Cardio/Effusion)",
                          "Lung Lesion", "Pneumothorax"], "arms": {}}
    # Precompute C2-scale quantum readout on dev and test
    psi_tr_ml = _encode_batch(Xtr, s_c2, 8)
    psi_cal_ml = _encode_batch(Xcal, s_c2, 8)
    psi_te_ml = _encode_batch(Xte, s_c2, 8)
    ring8, zs8 = _ring_perm(8, "ring"), _z_signs(8)

    def fit_bce_head(arm_name: str):
        torch.manual_seed(7)
        bce = torch.nn.BCEWithLogitsLoss()
        Yt = torch.tensor(Y_tr_ml, dtype=torch.float64)
        Yc = torch.tensor(Y_cal_ml, dtype=torch.float64)
        if arm_name == "quantum":
            L_q, _, sd_q, lr_q = c2_best_q["config"]
            th = torch.nn.Parameter(sd_q * torch.randn(L_q, 8, 2, dtype=torch.float64))
            W = torch.nn.Parameter(0.1 * torch.randn(5, 8, dtype=torch.float64))
            b = torch.nn.Parameter(torch.zeros(5, dtype=torch.float64))
            params = [th, W, b]
            opt = torch.optim.Adam(params, lr=lr_q)
            fwd_tr = lambda idx: _fast_forward_from_psi0(psi_tr_ml[idx], th, ring8, zs8) @ W.T + b
            fwd_cal = lambda: _fast_forward_from_psi0(psi_cal_ml, th, ring8, zs8) @ W.T + b
            fwd_te = lambda: _fast_forward_from_psi0(psi_te_ml, th, ring8, zs8) @ W.T + b
        elif arm_name == "classical":
            lr_c, wd_c, sd_c = c2_res["arms"]["classical"]["selected_config"]
            params, fwd_t = _build_linear_5(Xtr.shape[1], sd_c)()
            opt = torch.optim.Adam(params, lr=lr_c, weight_decay=wd_c)
            Xt, Xc, Xtt = torch.tensor(Xtr), torch.tensor(Xcal), torch.tensor(Xte)
            fwd_tr = lambda idx: fwd_t(Xt[idx])
            fwd_cal = lambda: fwd_t(Xc)
            fwd_te = lambda: fwd_t(Xtt)
        else:
            lr_g, wd_g, sd_g = c2_res["arms"]["learnable"]["selected_config"]
            params, fwd_t = _build_gated_5(Xtr.shape[1], sd_g)()
            opt = torch.optim.Adam(params, lr=lr_g, weight_decay=wd_g)
            Xt, Xc, Xtt = torch.tensor(Xtr), torch.tensor(Xcal), torch.tensor(Xte)
            fwd_tr = lambda idx: fwd_t(Xt[idx])
            fwd_cal = lambda: fwd_t(Xc)
            fwd_te = lambda: fwd_t(Xtt)

        rng_ml = np.random.default_rng(7)
        best_c, bad, best_st = float("inf"), 0, [p.detach().clone() for p in params]
        for _ in range(80):
            p_i = rng_ml.permutation(len(Xtr))
            for i in range(0, len(p_i), 50):
                opt.zero_grad()
                loss = bce(fwd_tr(p_i[i:i + 50]), Yt[p_i[i:i + 50]])
                loss.backward()
                opt.step()
            with torch.no_grad():
                cv = float(bce(fwd_cal(), Yc).item())
            if cv < best_c - 1e-6:
                best_c, bad, best_st = cv, 0, [p.detach().clone() for p in params]
            else:
                bad += 1
                if bad >= 12:
                    break
        with torch.no_grad():
            for p, s in zip(params, best_st):
                p.copy_(s)
            z_cal = fwd_cal().numpy()
            z_te = fwd_te().numpy()
        # Per-finding Platt/temperature calibration on cal split
        aucs, bces = {}, {}
        for j, tname in enumerate(ml_res["targets"]):
            from sklearn.linear_model import LogisticRegression as LR1
            platt = LR1(C=1e6).fit(z_cal[:, j:j + 1], Y_cal_ml[:, j])
            prob = platt.predict_proba(z_te[:, j:j + 1])[:, 1]
            aucs[tname] = float(roc_auc_score(Y_te_ml[:, j], prob))
            yt_j = Y_te_ml[:, j]
            bces[tname] = float(-np.mean(yt_j * np.log(np.clip(prob, 1e-12, 1)) +
                                         (1 - yt_j) * np.log(np.clip(1 - prob, 1e-12, 1))))
        return {"per_finding_auroc": aucs, "macro_auroc": float(np.mean(list(aucs.values()))),
                "per_finding_bce": bces, "mean_bce": float(np.mean(list(bces.values())))}

    for aname in ("classical", "learnable", "quantum"):
        ml_res["arms"][aname] = fit_bce_head(aname)
    print(f"[A4 multi-label BCE] macro AUROC: PoE={ml_res['arms']['classical']['macro_auroc']:.4f}, "
          f"Gated={ml_res['arms']['learnable']['macro_auroc']:.4f}, "
          f"VQC={ml_res['arms']['quantum']['macro_auroc']:.4f}", flush=True)

    return {
        "table4": table4,
        "operating_points": op,
        "dca": dca,
        "fairness_subgroups": subgroups,
        "margin_anchoring": anchoring,
        "m1": m1,
        "m2": m2,
        "multilabel_bce": ml_res,
    }


def main():
    t0 = time.perf_counter()
    diff = verify_fast_parity()
    print(f"[R7 CheXpert 5-class] fast simulator parity max diff = {diff:.2e}", flush=True)
    c1_res = run_c1_all()
    c1b_res = run_c1b_all()
    c2_res = run_c2_all()
    seeds_res = run_10seeds_all(c1_res, c2_res)
    down_res = run_downstream_5class(c2_res)
    out = {
        "classes": CLASSES_5,
        "n_dev_train": 6400, "n_dev_cal": 1600, "n_test": int(len(test_set_5()[1])),
        "fast_parity_max_diff": diff,
        "C1": c1_res,
        "C1b": c1b_res,
        "C2": c2_res,
        "seeds_10": seeds_res,
        **down_res,
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    out_file = OUT_DIR / "r7_chexpert_5class.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"[R7 CheXpert 5-class] DONE in {out['total_runtime_seconds']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
