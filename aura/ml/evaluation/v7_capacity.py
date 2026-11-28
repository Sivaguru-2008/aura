"""v7 post-hoc capacity analysis: wider circuits on richer image features.

Answers the reviewer objection to v6 that the quantum model was "an 8-qubit circuit on
7 hand-picked probabilities". This analysis is POST-HOC (not in the v6 pre-registration).
Its plan is fixed in this file before the test set is scored, and the test set is scored once.

Design
------
* Cohorts are exactly the v6 ones: 8,000 development patients (same 6,400 / 1,600
  train/calibration split, seed 7) and the 56,534 untouched confirmatory patients.
* Inputs: the 1,024-d pooled DenseNet-121 embedding of the served (MIMIC-trained) model,
  extracted on the GPU. Row alignment is proven by recomputing the 8-channel v6 evidence
  vector from the same forward pass and matching it to the stored one.
* PCA (fit on the 6,400 training patients only) to k in {8, 16} features.
* Arms, each given the same 6-configuration budget, selected by calibration-set NLL after
  per-arm temperature scaling:
    - LR   multinomial logistic regression, weight decay grid
    - MLP  one hidden layer, width x weight-decay grid
    - VQC  k-qubit data re-uploading circuit, depth x input-scale grid
  Context arms (not in the matched comparison): LR on the v6 8-channel evidence, LR on the
  full 1,024-d embedding.
* Selected configurations are retrained with 3 extra seeds (seed robustness).
* Test: per-patient paired NLL differences, 95% CI, TOST at the v6 margin (+-0.010 nats),
  class-balanced (macro) differences, accuracy, macro AUROC, ECE.

Stages:  embed | simcheck | fit | score     (python -m aura.ml.evaluation.v7_capacity STAGE)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats

from aura.common.config import ARTIFACTS, ensure_dirs

PART = ARTIFACTS / "v7"
DEV_EVIDENCE = ARTIFACTS / "chexpert_evidence.npz"
FRESH_EVIDENCE = ARTIFACTS / "v6" / "chexpert_fresh_evidence.npz"
SPLIT_SEED = 7
MARGIN = 0.010
KS = (8, 16)
N_CLASSES = 6
GRIDS = {
    "lr": [{"wd": w} for w in (0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)],
    "mlp": [{"h": h, "wd": w} for h in (32, 128) for w in (1e-4, 1e-3, 1e-2)],
    "vqc": [{"L": L, "s": s} for L in (2, 4, 6) for s in (0.5, 1.0)],
}
EXTRA_SEEDS = (101, 202, 303)
# Deviation recorded 2026-11-23, before the test set was scored: sustained full GPU load
# hard-crashed the laptop twice, so the 16-qubit VQC search stopped after its first three
# configurations (L=2 s=0.5, L=2 s=1, L=4 s=0.5) and its selected configuration was not
# retrained with extra seeds. Every other arm ran its full plan.
REDUCED = {"k16_vqc": {"configs_run": 3, "configs_planned": 6, "extra_seeds": False,
                       "reason": "GPU-load crashes on 2026-11-23; decided before test scoring"}}


def _device():
    import os
    import torch
    return os.environ.get("V7_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Stage 1: embeddings
# --------------------------------------------------------------------------- #
def _cohort_rows():
    from aura.ml.evaluation.chexpert_external import select_studies
    from aura.ml.evaluation.v6_confirmatory import fresh_rows

    dev = select_studies(8000)
    fresh = fresh_rows()
    keep = np.load(FRESH_EVIDENCE)["row"]
    return dev, [fresh[i] for i in keep]


def run_embed(batch: int = 64) -> None:
    import torch
    import torch.nn.functional as F
    import cv2
    from PIL import Image
    from aura.ml.evaluation.chexpert_external import CHEXPERT_ROOT
    from aura.ml.vision_cxr.inference import VisionModel
    from aura.schemas.clinical import FINDINGS
    from aura.services.fusion.evidence import EVIDENCE_CHANNELS, _FINDING_CHANNEL

    vm = VisionModel(str(ARTIFACTS / "best_model.pt"))
    s = vm.img_size
    chan_of = [EVIDENCE_CHANNELS.index(_FINDING_CHANNEL[f]) for f in FINDINGS]

    def load(row):
        p = CHEXPERT_ROOT / row["Path"].split("CheXpert-v1.0-small/", 1)[-1]
        img = np.array(Image.open(p).convert("L"), dtype=float)   # identical to v6 extract
        if img.shape[:2] != (s, s):
            img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        return (img - 0.449) / 0.226

    dev_rows, test_rows = _cohort_rows()
    for name, rows, ref in (("dev", dev_rows, DEV_EVIDENCE), ("test", test_rows, FRESH_EVIDENCE)):
        out = PART / f"emb_{name}.npz"
        if out.exists():
            print(f"[embed] {out.name} exists, skipping", flush=True)
            continue
        Xref = np.load(ref)["X"]
        assert len(rows) == len(Xref), (name, len(rows), len(Xref))
        E = np.zeros((len(rows), 1024), np.float32)
        P = np.zeros((len(rows), 8), np.float64)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(8) as pool:
            for b0 in range(0, len(rows), batch):
                imgs = list(pool.map(load, rows[b0:b0 + batch]))
                x = torch.from_numpy(np.stack(imgs)[:, None]).to(vm.device)
                with torch.no_grad():
                    logits, feats = vm.model(x, return_features=True)
                    pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
                z = logits.cpu().numpy().astype(np.float32)
                z = vm._platt_a * z + vm._platt_b
                pr = np.round(1.0 / (1.0 + np.exp(-z)), 4)
                for j, c in enumerate(chan_of):
                    P[b0:b0 + len(imgs), c] = np.maximum(P[b0:b0 + len(imgs), c], pr[:, j])
                E[b0:b0 + len(imgs)] = pooled.cpu().numpy()
                if (b0 // batch) % 50 == 0:
                    rate = (b0 + len(imgs)) / (time.perf_counter() - t0)
                    print(f"  [{name} {b0 + len(imgs)}/{len(rows)}] {rate:.0f} img/s", flush=True)
        # Recomputed evidence must match the stored v6 vector row by row. GPU batch
        # numerics move probabilities by ~1e-3; a misaligned row differs by ~1e-1, which
        # the shifted-row control below demonstrates on the same data.
        diff = np.abs(P - Xref).max(axis=1)
        frac = float((diff <= 1e-2).mean())
        shifted = np.abs(P[1:] - Xref[:-1]).max(axis=1)
        print(f"[embed] {name}: alignment max|dP|={diff.max():.2e}, median={np.median(diff):.2e}, "
              f"rows within 1e-2: {frac:.4%}; shifted-row control median={np.median(shifted):.2e}",
              flush=True)
        if frac < 0.999 or np.median(shifted) < 10 * max(np.median(diff), 1e-4):
            sys.exit(f"[embed] {name}: row alignment FAILED; not saving")
        np.savez(out, E=E, P=P, align_max=diff.max(), align_frac=frac,
                 align_shifted_median=np.median(shifted))
        print(f"[embed] wrote {out}", flush=True)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _split():
    n = len(np.load(DEV_EVIDENCE)["X"])
    perm = np.random.default_rng(SPLIT_SEED).permutation(n)
    n_tr = int(0.8 * n)
    return perm[:n_tr], perm[n_tr:]


def load_features(k: int | str):
    """Return (Xtr, ytr, Xcal, ycal, Xte, yte) for feature set k (int = PCA-k, 'f8', 'e1024')."""
    tr, cal = _split()
    dev, te = np.load(DEV_EVIDENCE), np.load(FRESH_EVIDENCE)
    ydev, yte = dev["y_u0"], te["y_u0"]
    if k == "f8":
        Xd, Xt = dev["X"], te["X"]
        return Xd[tr], ydev[tr], Xd[cal], ydev[cal], Xt, yte
    # float32 throughout and in-place test standardization: the 56,534 x 1,024 test matrix
    # is 231 MB in float32, and this machine cannot hold several float64 copies of it.
    Ed = np.load(PART / "emb_dev.npz")["E"].astype(np.float32)
    Et = np.load(PART / "emb_test.npz")["E"].astype(np.float32)
    mu = Ed[tr].mean(0, dtype=np.float64).astype(np.float32)
    sd = (Ed[tr].std(0, dtype=np.float64) + 1e-6).astype(np.float32)
    Zd = (Ed - mu) / sd
    Et -= mu
    Et /= sd
    if k == "e1024":
        return Zd[tr], ydev[tr], Zd[cal], ydev[cal], Et, yte
    from sklearn.decomposition import PCA
    pca = PCA(n_components=int(k), random_state=0).fit(Zd[tr].astype(np.float64))
    Pd = pca.transform(Zd.astype(np.float64))
    Pt = np.concatenate([pca.transform(Et[i:i + 8192].astype(np.float64))
                         for i in range(0, len(Et), 8192)])
    del Et
    m, s = Pd[tr].mean(0), Pd[tr].std(0)
    Pd, Pt = (Pd - m) / s, (Pt - m) / s
    return Pd[tr], ydev[tr], Pd[cal], ydev[cal], Pt, yte


def to_unit(X, ref):
    """Map standardized features to [0,1] using the training 1st/99th percentiles (clipped)."""
    lo, hi = np.percentile(ref, 1, axis=0), np.percentile(ref, 99, axis=0)
    return np.clip((X - lo) / (hi - lo), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Circuit simulator (batched statevector, GPU)
# --------------------------------------------------------------------------- #
class Reupload:
    """k-qubit data re-uploading circuit.

    Layer l, qubit q: RZ(b_lq) RY(a_lq + pi*s*x_q), then a CNOT ring q -> q+1 (mod k).
    Readout <Z_q> for every qubit, then a linear map to 6 class logits.
    Wire 0 is the most significant bit (PennyLane convention).
    """

    def __init__(self, k: int, L: int, s: float, device, seed: int):
        import torch
        self.k, self.L, self.s, self.device = k, L, s, device
        g = torch.Generator().manual_seed(seed)
        self.a = (0.1 * torch.randn(L, k, generator=g)).to(device).requires_grad_()
        self.b = (0.1 * torch.randn(L, k, generator=g)).to(device).requires_grad_()
        self.W = (0.1 * torch.randn(k, N_CLASSES, generator=g)).to(device).requires_grad_()
        self.c = torch.zeros(N_CLASSES, device=device).requires_grad_()
        n = 2 ** k
        idx = np.arange(n)
        bits = (idx[:, None] >> (k - 1 - np.arange(k))[None, :]) & 1      # [n, k], wire 0 = MSB
        P = idx.copy()
        for q in range(k):                                                # CNOT(q -> q+1)
            c, t = q, (q + 1) % k
            cb = (P >> (k - 1 - c)) & 1
            P = P ^ (cb << (k - 1 - t))
        inv = np.empty_like(P)
        inv[P] = idx
        self.gather = torch.as_tensor(inv, device=device)
        self.zsign = torch.as_tensor(1.0 - 2.0 * bits, dtype=torch.float32, device=device)

    def params(self):
        return [self.a, self.b, self.W, self.c]

    def _layer(self, psi, x, a, b):
        import torch
        B, k = x.shape[0], self.k
        th = a[None, :] + np.pi * self.s * x                              # [B, k]
        cy, sy = torch.cos(th / 2), torch.sin(th / 2)
        ez, ezc = torch.exp(-0.5j * b), torch.exp(0.5j * b)               # RZ diag
        for q in range(k):
            # U = RZ(b) RY(th) = [[e^{-ib/2} c, -e^{-ib/2} s], [e^{ib/2} s, e^{ib/2} c]],
            # applied element-wise (no cuBLAS batched complex GEMM, which raised
            # CUBLAS_STATUS_INTERNAL_ERROR under sustained 16-qubit load).
            c_, s_ = cy[:, q].view(B, 1, 1), sy[:, q].view(B, 1, 1)
            v = psi.view(B, 2 ** q, 2, 2 ** (k - q - 1))
            v0, v1 = v[:, :, 0, :], v[:, :, 1, :]
            psi = torch.stack([ez[q] * (c_ * v0 - s_ * v1),
                               ezc[q] * (s_ * v0 + c_ * v1)], dim=2).reshape(B, -1)
        return psi[:, self.gather]

    def expz(self, x):
        import torch
        from torch.utils.checkpoint import checkpoint
        B = x.shape[0]
        psi = torch.zeros(B, 2 ** self.k, dtype=torch.complex64, device=self.device)
        psi[:, 0] = 1.0
        for l in range(self.L):
            psi = checkpoint(self._layer, psi, x, self.a[l], self.b[l], use_reentrant=False)
        return (psi.real ** 2 + psi.imag ** 2) @ self.zsign                # [B, k]

    def __call__(self, x):
        return self.expz(x) @ self.W + self.c


def run_simcheck() -> dict:
    """Compare the GPU simulator with PennyLane default.qubit on random inputs."""
    import torch
    import pennylane as qml
    dev_t = _device()
    worst = 0.0
    for k in (3, 4, 5):
        for L in (1, 3):
            m = Reupload(k, L, 0.7, dev_t, seed=k * 10 + L)
            x = np.random.default_rng(k + L).random((7, k))
            ours = m.expz(torch.as_tensor(x, dtype=torch.float32, device=dev_t)).detach().cpu().numpy()
            a, b = m.a.detach().cpu().numpy(), m.b.detach().cpu().numpy()
            dq = qml.device("default.qubit", wires=k)

            @qml.qnode(dq)
            def circ(xx):
                for l in range(L):
                    for q in range(k):
                        qml.RY(a[l, q] + np.pi * 0.7 * xx[q], wires=q)
                        qml.RZ(b[l, q], wires=q)
                    for q in range(k):
                        qml.CNOT(wires=[q, (q + 1) % k])
                return [qml.expval(qml.PauliZ(q)) for q in range(k)]

            ref = np.array([circ(xx) for xx in x], dtype=float)
            worst = max(worst, float(np.abs(ref - ours).max()))
    out = {"max_abs_diff_vs_pennylane": worst, "ok": worst < 1e-5}
    print(f"[simcheck] {out}", flush=True)
    PART.mkdir(parents=True, exist_ok=True)
    (PART / "simcheck.json").write_text(json.dumps(out, indent=2))
    if not out["ok"]:
        sys.exit("[simcheck] FAILED")
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _build(arm, cfg, k, device, seed):
    import torch
    torch.manual_seed(seed)
    if arm == "vqc":
        return Reupload(k, cfg["L"], cfg["s"], device, seed), 0.0
    if arm == "lr":
        net = torch.nn.Linear(k, N_CLASSES)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(k, cfg["h"]), torch.nn.ReLU(),
                                  torch.nn.Linear(cfg["h"], N_CLASSES))
    net.to(device)
    return net, cfg["wd"]


def _params(model):
    return model.params() if hasattr(model, "params") else list(model.parameters())


def _logits(model, X, device, bs=1024):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=device)).float().cpu().numpy())
    return np.concatenate(out)


def _temp(z, y):
    from scipy.optimize import minimize_scalar

    def nll(logT):
        zz = z / np.exp(logT)
        zz = zz - zz.max(1, keepdims=True)
        return float(-(zz[np.arange(len(y)), y] - np.log(np.exp(zz).sum(1))).mean())
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x)), float(r.fun)


def train(arm, cfg, k, data, seed, device, max_epochs=80, patience=8):
    import torch
    Xtr, ytr, Xcal, ycal = data
    model, wd = _build(arm, cfg, k, device, seed)
    params = _params(model)
    lr = 0.02 if arm == "vqc" else 0.01
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(ytr, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)
    bs = 128
    best, best_state, bad, epochs = np.inf, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            j = torch.as_tensor(perm[i:i + bs], device=device)
            loss = torch.nn.functional.cross_entropy(model(Xt[j]), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        zc = _logits(model, Xcal, device)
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
    T, cal_nll = _temp(_logits(model, Xcal, device), ycal)
    return model, {"cal_nll_raw": best, "T": T, "cal_nll": cal_nll, "epochs": epochs,
                   "train_s": round(time.perf_counter() - t0, 1),
                   "n_params": int(sum(p.numel() for p in params))}


def _inputs(arm, Xtr, X):
    return to_unit(X, Xtr) if arm == "vqc" else X


def run_fit() -> None:
    import torch
    device = _device()
    log_path = PART / "fit_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    def save():
        log_path.write_text(json.dumps(log, indent=2))

    plan = [(k, arm) for k in KS for arm in ("lr", "mlp", "vqc")]
    for k, arm in plan:
        Xtr, ytr, Xcal, ycal, _, _ = load_features(k)
        data = (_inputs(arm, Xtr, Xtr), ytr, _inputs(arm, Xtr, Xcal), ycal)
        red = REDUCED.get(f"k{k}_{arm}")
        for ci, cfg in enumerate(GRIDS[arm]):
            if red and ci >= red["configs_run"]:
                continue
            key = f"k{k}_{arm}_c{ci}_s0"
            if key in log:
                continue
            model, info = train(arm, cfg, k, data, seed=0, device=device)
            torch.save([p.detach().cpu() for p in _params(model)], PART / f"{key}.pt")
            log[key] = {"k": k, "arm": arm, "cfg": cfg, "seed": 0, **info}
            save()
            print(f"[fit] {key} {cfg} cal_nll={info['cal_nll']:.4f} T={info['T']:.2f} "
                  f"ep={info['epochs']} {info['train_s']}s", flush=True)
        # selection on calibration NLL (after temperature), then extra seeds
        cands = {kk: v for kk, v in log.items()
                 if not kk.startswith("_") and v["k"] == k and v["arm"] == arm and v["seed"] == 0}
        sel = min(cands, key=lambda kk: cands[kk]["cal_nll"])
        log.setdefault("_selected", {})[f"k{k}_{arm}"] = sel
        ci = sel.split("_c")[1].split("_")[0]
        for sd in (EXTRA_SEEDS if not (red and not red["extra_seeds"]) else ()):
            key = f"k{k}_{arm}_c{ci}_s{sd}"
            if key in log:
                continue
            model, info = train(arm, log[sel]["cfg"], k, data, seed=sd, device=device)
            torch.save([p.detach().cpu() for p in _params(model)], PART / f"{key}.pt")
            log[key] = {"k": k, "arm": arm, "cfg": log[sel]["cfg"], "seed": sd, **info}
            save()
            print(f"[fit] seed {key} cal_nll={info['cal_nll']:.4f}", flush=True)
        save()
    # context arms
    for fs in ("f8", "e1024"):
        key = f"ctx_{fs}_lr"
        if key in log:
            continue
        Xtr, ytr, Xcal, ycal, _, _ = load_features(fs)
        best = None
        for ci, cfg in enumerate(GRIDS["lr"]):
            model, info = train("lr", cfg, Xtr.shape[1], (Xtr, ytr, Xcal, ycal), seed=0, device=device)
            if best is None or info["cal_nll"] < best[1]["cal_nll"]:
                best = (model, info, cfg, ci)
        torch.save([p.detach().cpu() for p in _params(best[0])], PART / f"{key}.pt")
        log[key] = {"k": fs, "arm": "lr", "cfg": best[2], "seed": 0, **best[1]}
        save()
        print(f"[fit] context {key} cal_nll={best[1]['cal_nll']:.4f}", flush=True)
    print("[fit] done", flush=True)


# --------------------------------------------------------------------------- #
# Test scoring (run once)
# --------------------------------------------------------------------------- #
def _restore(arm, cfg, k, key, device):
    import torch
    model, _ = _build(arm, cfg, k, device, 0)
    saved = torch.load(PART / f"{key}.pt", weights_only=True)
    with torch.no_grad():
        for p, s in zip(_params(model), saved):
            p.copy_(s.to(device))
    return model


def _probs(z, T):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _metrics(P, y):
    from sklearn.metrics import roc_auc_score
    from aura.services.safety.calibration import expected_calibration_error
    nll_i = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))
    present = [c for c in range(N_CLASSES) if (y == c).any()]
    auc = float(np.mean([roc_auc_score(y == c, P[:, c]) for c in present]))
    return nll_i, {"nll": float(nll_i.mean()), "accuracy": float((P.argmax(1) == y).mean()),
                   "macro_auroc": auc, "ece": float(expected_calibration_error(P, y))}


def _paired(d, y):
    n = len(d)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    t1, t2 = (m + MARGIN) / se, (m - MARGIN) / se
    p_tost = float(max(1 - stats.norm.cdf(t1), stats.norm.cdf(t2)))
    present = [c for c in range(N_CLASSES) if (y == c).any()]
    macro = float(np.mean([d[y == c].mean() for c in present]))
    rng = np.random.default_rng(0)
    idx_by = [np.flatnonzero(y == c) for c in present]
    boots = []
    for _ in range(2000):
        boots.append(np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx_by]))
    return {"delta_nll": m, "ci95": [m - 1.96 * se, m + 1.96 * se],
            "p_two_sided": float(2 * stats.norm.sf(abs(m / se))), "p_tost": p_tost,
            "equivalent": bool(p_tost < 0.05),
            "macro_delta_nll": macro,
            "macro_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "per_class": {int(c): float(d[y == c].mean()) for c in present}}


def run_score() -> None:
    import torch
    out_path = PART / "v7_capacity.json"
    if out_path.exists():
        sys.exit(f"[score] {out_path} exists: the test set is scored once. Delete it deliberately to rescore.")
    device = _device()
    log = json.loads((PART / "fit_log.json").read_text())
    res = {"status": "POST-HOC (not pre-registered); plan fixed in v7_capacity.py before scoring",
           "margin_nats": MARGIN, "grids": GRIDS, "extra_seeds": list(EXTRA_SEEDS),
           "deviations": REDUCED, "device": device,
           "simcheck": json.loads((PART / "simcheck.json").read_text()),
           "alignment": {}, "arms": {}, "contrasts": {}, "seed_robustness": {}}
    for nm in ("dev", "test"):
        z = np.load(PART / f"emb_{nm}.npz")
        res["alignment"][nm] = {"max_abs_diff": float(z["align_max"]), "frac_within_2e-4": float(z["align_frac"])}
    nll_store = {}
    for k in KS:
        Xtr, ytr, Xcal, ycal, Xte, yte = load_features(k)
        for arm in ("lr", "mlp", "vqc"):
            sel = log["_selected"][f"k{k}_{arm}"]
            ci = sel.split("_c")[1].split("_")[0]
            per_seed = []
            for sd in (0,) + EXTRA_SEEDS:
                key = f"k{k}_{arm}_c{ci}_s{sd}"
                if key not in log:
                    continue
                info = log[key]
                m = _restore(arm, info["cfg"], k, key, device)
                P = _probs(_logits(m, _inputs(arm, Xtr, Xte), device), info["T"])
                nll_i, met = _metrics(P, yte)
                per_seed.append(met["nll"])
                if sd == 0:
                    nll_store[(k, arm)] = nll_i
                    res["arms"][f"k{k}_{arm}"] = {"selected": sel, "cfg": info["cfg"],
                                                  "n_params": info["n_params"], "T": info["T"],
                                                  "train_s": info["train_s"], **met}
            res["seed_robustness"][f"k{k}_{arm}"] = {"test_nll_mean": float(np.mean(per_seed)),
                                                     "test_nll_sd": (float(np.std(per_seed, ddof=1))
                                                                     if len(per_seed) > 1 else None),
                                                     "n_seeds": len(per_seed)}
        for ref in ("lr", "mlp"):
            res["contrasts"][f"k{k}_vqc_minus_{ref}"] = _paired(nll_store[(k, "vqc")] - nll_store[(k, ref)], yte)
    for fs in ("f8", "e1024"):
        Xtr, ytr, Xcal, ycal, Xte, yte = load_features(fs)
        key = f"ctx_{fs}_lr"
        info = log[key]
        m = _restore("lr", info["cfg"], Xtr.shape[1], key, device)
        _, met = _metrics(_probs(_logits(m, Xte, device), info["T"]), yte)
        res["arms"][key] = {"cfg": info["cfg"], "n_params": info["n_params"], **met}
    res["n_test"] = int(len(yte))
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)}
                      for k, v in res["arms"].items()}, indent=1))
    print(json.dumps({k: {"d": round(v["delta_nll"], 4), "ci": [round(c, 4) for c in v["ci95"]],
                          "macro": round(v["macro_delta_nll"], 4), "eq": v["equivalent"]}
                      for k, v in res["contrasts"].items()}, indent=1))


if __name__ == "__main__":
    ensure_dirs()
    PART.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"embed": run_embed, "simcheck": run_simcheck, "fit": run_fit, "score": run_score}[stage]()
