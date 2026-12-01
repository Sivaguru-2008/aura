"""Revision R7 — C2 Complete 8-qubit & 16-qubit Capacity Grid (5 classes, all 6 configs x 4 seeds).

Completes the full 6-configuration grid (L in {2, 4, 6} x s in {0.5, 1.0}) and
4-seed robustness (seeds 0, 101, 202, 303) for both PCA-8 and PCA-16 under the
5-class CheXpert scheme (post hoc after test unblinding).

Includes thermal-safety pauses between heavy 16-qubit runs and checkpoints every
config/seed to aura/artifacts/v7_5class/.
Writes results/revision_r7/r7_c2_v7_capacity.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aura.common.config import ARTIFACTS, ensure_dirs  # noqa: E402
from aura.ml.evaluation import v7_capacity as v7  # noqa: E402

PART7 = ARTIFACTS / "v7_5class"
OUT_DIR = ROOT / "results" / "revision_r7"
PART7.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CLASSES = 5
REMAP_6_TO_5 = np.array([0, 1, 2, -1, 3, 4], dtype=int)
EXTRA_SEEDS = (101, 202, 303)
MARGIN = 0.010


def load_features_5(k: int | str):
    Xtr, ytr6, Xcal, ycal6, Xte, yte6 = v7.load_features(k)
    return Xtr, REMAP_6_TO_5[ytr6], Xcal, REMAP_6_TO_5[ycal6], Xte, REMAP_6_TO_5[yte6]


def _build5(arm, cfg, k, device, seed):
    import torch
    torch.manual_seed(seed)
    if arm == "vqc":
        m = v7.Reupload(k, cfg["L"], cfg["s"], device, seed)
        # Override W, c for 5 classes
        g = torch.Generator().manual_seed(seed + 17)
        m.W = (0.1 * torch.randn(k, N_CLASSES, generator=g)).to(device).requires_grad_()
        m.c = torch.zeros(N_CLASSES, device=device).requires_grad_()
        return m, 0.0
    if arm == "lr":
        net = torch.nn.Linear(k, N_CLASSES).to(device)
        return net, cfg["wd"]
    net = torch.nn.Sequential(
        torch.nn.Linear(k, cfg["h"]), torch.nn.ReLU(), torch.nn.Linear(cfg["h"], N_CLASSES)
    ).to(device)
    return net, cfg["wd"]


def train5(arm, cfg, k, data, seed, device, max_epochs=80, patience=8):
    import torch
    Xtr, ytr, Xcal, ycal = data
    model, wd = _build5(arm, cfg, k, device, seed)
    params = v7._params(model)
    lr = 0.02 if arm == "vqc" else 0.01
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(ytr, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)
    is_k16_vqc = (arm == "vqc" and k == 16)
    bs = 16 if is_k16_vqc else 128
    accum = 4 if is_k16_vqc else 1
    bs_eval = 32 if is_k16_vqc else 1024
    best, best_state, bad, epochs = np.inf, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        perm = rng.permutation(len(Xtr))
        opt.zero_grad()
        step_ctr = 0
        for i in range(0, len(perm), bs):
            j = torch.as_tensor(perm[i:i + bs], device=device)
            loss = torch.nn.functional.cross_entropy(model(Xt[j]), yt[j]) / accum
            loss.backward()
            step_ctr += 1
            if step_ctr % accum == 0 or i + bs >= len(perm):
                opt.step()
                opt.zero_grad()
        if is_k16_vqc and device == "cuda":
            torch.cuda.empty_cache()
        zc = v7._logits(model, Xcal, device, bs=bs_eval)
        zc = zc - zc.max(1, keepdims=True)
        v = float(-(zc[np.arange(len(ycal)), ycal] - np.log(np.exp(zc).sum(1))).mean())
        epochs = ep + 1
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = [p.detach().clone() for p in params]
        else:
            bad += 1
            if bad >= patience:
                break
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    T, cal_nll = v7._temp(v7._logits(model, Xcal, device, bs=bs_eval), ycal)
    return model, {
        "cal_nll_raw": best, "T": T, "cal_nll": cal_nll, "epochs": epochs,
        "train_s": round(time.perf_counter() - t0, 1),
        "n_params": int(sum(p.numel() for p in params)),
    }


def _metrics5(P, y):
    from sklearn.metrics import roc_auc_score
    from aura.services.safety.calibration import expected_calibration_error
    nll_i = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))
    auc = float(np.mean([roc_auc_score(y == c, P[:, c]) for c in range(N_CLASSES)]))
    return nll_i, {
        "nll": float(nll_i.mean()),
        "accuracy": float((P.argmax(1) == y).mean()),
        "macro_auroc": auc,
        "ece": float(expected_calibration_error(P, y)),
    }


def _paired5(d, y):
    n = len(d)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    t1, t2 = (m + MARGIN) / se, (m - MARGIN) / se
    p_tost = float(max(1 - stats.norm.cdf(t1), stats.norm.cdf(t2)))
    macro = float(np.mean([d[y == c].mean() for c in range(N_CLASSES)]))
    rng = np.random.default_rng(0)
    idx_by = [np.flatnonzero(y == c) for c in range(N_CLASSES)]
    boots = [np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx_by]) for _ in range(2000)]
    return {
        "delta_nll": m, "ci95": [m - 1.96 * se, m + 1.96 * se],
        "p_two_sided": float(2 * stats.norm.sf(abs(m / se))), "p_tost": p_tost,
        "equivalent": bool(p_tost < 0.05),
        "macro_delta_nll": macro,
        "macro_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def main():
    import torch
    ensure_dirs()
    device = v7._device()
    print(f"[v7_5class] device={device}", flush=True)
    log_path = PART7 / "fit_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    def save_log():
        log_path.write_text(json.dumps(log, indent=2))

    # 1. Fit all 6 configs x 4 seeds for k in {8, 16} x {lr, mlp, vqc}
    for k in (8, 16):
        Xtr, ytr, Xcal, ycal, _, _ = load_features_5(k)
        for arm in ("lr", "mlp", "vqc"):
            data = (v7._inputs(arm, Xtr, Xtr), ytr, v7._inputs(arm, Xtr, Xcal), ycal)
            for ci, cfg in enumerate(v7.GRIDS[arm]):
                key = f"k{k}_{arm}_c{ci}_s0"
                if key not in log:
                    m, info = train5(arm, cfg, k, data, seed=0, device=device)
                    torch.save([p.detach().cpu() for p in v7._params(m)], PART7 / f"{key}.pt")
                    log[key] = {"k": k, "arm": arm, "cfg": cfg, "seed": 0, **info}
                    save_log()
                    print(f"[fit] {key} {cfg} cal_nll={info['cal_nll']:.4f} ({info['train_s']}s)", flush=True)
                    if arm == "vqc" and k == 16:
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        time.sleep(3)
            cands = {kk: vv for kk, vv in log.items()
                     if not kk.startswith("_") and vv["k"] == k and vv["arm"] == arm and vv["seed"] == 0}
            sel = min(cands, key=lambda kk: cands[kk]["cal_nll"])
            log.setdefault("_selected", {})[f"k{k}_{arm}"] = sel
            ci = sel.split("_c")[1].split("_")[0]
            for sd in EXTRA_SEEDS:
                key = f"k{k}_{arm}_c{ci}_s{sd}"
                if key not in log:
                    m, info = train5(arm, log[sel]["cfg"], k, data, seed=sd, device=device)
                    torch.save([p.detach().cpu() for p in v7._params(m)], PART7 / f"{key}.pt")
                    log[key] = {"k": k, "arm": arm, "cfg": log[sel]["cfg"], "seed": sd, **info}
                    save_log()
                    print(f"[fit] {key} cal_nll={info['cal_nll']:.4f} ({info['train_s']}s)", flush=True)
                    if arm == "vqc" and k == 16:
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        time.sleep(3)
            save_log()

    # Context arms
    for fs in ("f8", "e1024"):
        key = f"ctx_{fs}_lr"
        if key not in log:
            Xtr, ytr, Xcal, ycal, _, _ = load_features_5(fs)
            best = None
            for ci, cfg in enumerate(v7.GRIDS["lr"]):
                m, info = train5("lr", cfg, Xtr.shape[1], (Xtr, ytr, Xcal, ycal), seed=0, device=device)
                if best is None or info["cal_nll"] < best[1]["cal_nll"]:
                    best = (m, info, cfg)
            torch.save([p.detach().cpu() for p in v7._params(best[0])], PART7 / f"{key}.pt")
            log[key] = {"k": fs, "arm": "lr", "cfg": best[2], "seed": 0, **best[1]}
            save_log()

    # 2. Score all once on 56,534 patients
    res = {
        "status": "POST-HOC (completed after test unblinding, 5-class, all 6 configs x 4 seeds)",
        "margin_nats": MARGIN, "grids": v7.GRIDS, "extra_seeds": list(EXTRA_SEEDS),
        "device": device, "arms": {}, "contrasts": {}, "seed_robustness": {},
        "all_configs": {},
    }
    nll_store = {}
    for k in (8, 16):
        Xtr, ytr, Xcal, ycal, Xte, yte = load_features_5(k)
        for arm in ("lr", "mlp", "vqc"):
            sel = log["_selected"][f"k{k}_{arm}"]
            ci = sel.split("_c")[1].split("_")[0]
            per_seed = []
            for sd in (0,) + EXTRA_SEEDS:
                key = f"k{k}_{arm}_c{ci}_s{sd}"
                info = log[key]
                m, _ = _build5(arm, info["cfg"], k, device, 0)
                saved = torch.load(PART7 / f"{key}.pt", weights_only=True)
                with torch.no_grad():
                    for p, s in zip(v7._params(m), saved):
                        p.copy_(s.to(device))
                bs_eval = 32 if (arm == "vqc" and k == 16) else 1024
                P = v7._probs(v7._logits(m, v7._inputs(arm, Xtr, Xte), device, bs=bs_eval), info["T"])
                nll_i, met = _metrics5(P, yte)
                per_seed.append(met["nll"])
                if sd == 0:
                    nll_store[(k, arm)] = nll_i
                    res["arms"][f"k{k}_{arm}"] = {
                        "selected": sel, "cfg": info["cfg"], "n_params": info["n_params"],
                        "T": info["T"], "train_s": info["train_s"], **met,
                    }
            res["seed_robustness"][f"k{k}_{arm}"] = {
                "test_nll_mean": float(np.mean(per_seed)),
                "test_nll_sd": float(np.std(per_seed, ddof=1)),
                "n_seeds": len(per_seed),
                "per_seed_nll": per_seed,
            }
            # Record cal NLLs for all 6 configs
            res["all_configs"][f"k{k}_{arm}"] = [
                {"cfg": log[f"k{k}_{arm}_c{c_i}_s0"]["cfg"],
                 "cal_nll": log[f"k{k}_{arm}_c{c_i}_s0"]["cal_nll"],
                 "train_s": log[f"k{k}_{arm}_c{c_i}_s0"]["train_s"]}
                for c_i in range(len(v7.GRIDS[arm]))
            ]
        for ref in ("lr", "mlp"):
            res["contrasts"][f"k{k}_vqc_minus_{ref}"] = _paired5(nll_store[(k, "vqc")] - nll_store[(k, ref)], yte)

    for fs in ("f8", "e1024"):
        Xtr, ytr, Xcal, ycal, Xte, yte = load_features_5(fs)
        key = f"ctx_{fs}_lr"
        info = log[key]
        m, _ = _build5("lr", info["cfg"], Xtr.shape[1], device, 0)
        saved = torch.load(PART7 / f"{key}.pt", weights_only=True)
        with torch.no_grad():
            for p, s in zip(v7._params(m), saved):
                p.copy_(s.to(device))
        _, met = _metrics5(v7._probs(v7._logits(m, Xte, device), info["T"]), yte)
        res["arms"][key] = {"cfg": info["cfg"], "n_params": info["n_params"], **met}

    res["n_test"] = int(len(yte))
    out_file = OUT_DIR / "r7_c2_v7_capacity.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"[v7_5class] DONE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
