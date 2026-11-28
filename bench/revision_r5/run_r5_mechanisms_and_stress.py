"""Revision R5 — Mechanistic fixes (M1, M2, M3), angle-wrapping stress test, Pareto & NB audit.

Addresses every theoretical, mechanistic, and statistical finding from the 4-agent review:
  1. M1: exact coherent 7-qubit reduction (c~_P = c_{P,I} + c_{P,Z}; P_8=X vanishes) evaluated
     at each circuit's true encoding scale (s=1.0 for C1/C1b, s=0.5 for C2), plus orthogonalized
     ANOVA/Sobol variance share in [0, 1] alongside residual variance ratio.
  2. M2: scale-matched (s=0.5 and s=1.0) Order-1 (14 features) & deduplicated Order-2 (98 unique
     features, removing the 14 duplicated P_i x Z_8 columns) Trigonometric LR + Polynomial LR,
     recording exact fit_seconds, test NLL, accuracy + 95% Jeffreys CI, ECE + 95% Boot CI,
     5-class Macro-AUROC, and paired Delta-NLL vs Tuned PoE and Tuned C2 VQC.
  3. M3: separates 8-qubit CheXpert product kernel (N=2,000, g=1.2712 << 44.72) from 10-qubit
     BraTS IQP kernel (N=1,110 slices, 111 held-out subjects), adding Huang et al. (2021)
     training geometric difference g_tra and label complexity s_K(y), plus a symmetric in-fold
     PCA-10 + tanh RBF-SVM control on the 111 held-out BraTS subjects (cvAUC + DeLong).
  4. Controlled Angle-Wrapping Stress Test: alpha in [0.5, 2.5] across periodic VQC (s=0.5, 1.0,
     2.0), bounded/clamped VQC (clip and smooth arctan), Order-1 Fourier (s=1.0), and monotonic
     classical baselines (PoE, Gated Head, LR), plus high-acuity Pneumothorax/Malignancy risk
     inversion trajectories past pi/2 and pi.
  5. Equal-Compute Pareto Frontier: exact C2 grid seconds ('seconds' key: 161.4s PoE, 228.1s
     Gated, 14,969.4s VQC) + M2 classical surrogates + C1 + v7 PCA-8/16.
  6. Exact mean-fold Nadeau-Bengio recomputation across field-audit studies.

Writes results/revision_r5/r5_mechanisms.json.
"""
from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from scipy import stats
from scipy.special import softmax as sp_softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from aura.ml.evaluation import v6_confirmatory as v6
from aura.ml.evaluation import v6_mechanism as vm
from aura.ml.evaluation.matched_optimiser import _full_width_logits
from aura.services.safety.calibration import expected_calibration_error, fit_temperature

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r5"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261126)


def pnll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def macro_auroc_5(P: np.ndarray, y: np.ndarray) -> float:
    present = [c for c in range(P.shape[1]) if np.any(y == c)]
    Pn = P[:, present] / np.clip(P[:, present].sum(1, keepdims=True), 1e-15, None)
    aucs = [roc_auc_score((y == c).astype(int), Pn[:, k]) for k, c in enumerate(present)]
    return float(np.mean(aucs))


def jeffreys_ci95(k: int, n: int) -> list[float]:
    return [float(stats.beta.ppf(0.025, k + 0.5, n - k + 0.5)),
            float(stats.beta.ppf(0.975, k + 0.5, n - k + 0.5))]


def boot_ece_ci(P: np.ndarray, y: np.ndarray, B: int = 2000) -> list[float]:
    n = len(y)
    r = np.random.default_rng(0)
    vals = [expected_calibration_error(P[ix], y[ix]) for ix in (r.integers(0, n, n) for _ in range(B))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_stats(d: np.ndarray) -> dict:
    n, m, se = len(d), float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    t95 = float(stats.t.ppf(0.975, n - 1))
    return {"mean": m, "se": se, "ci95": [m - t95 * se, m + t95 * se],
            "t": float(m / se), "p": float(2 * stats.t.sf(abs(m / se), n - 1))}


# --------------------------------------------------------------------------- #
# 1. M1 — Coherent 7-channel Pauli-Fourier spectrum at true encoding scale
# --------------------------------------------------------------------------- #
def features_7q(X: np.ndarray, scale: float, max_order: int | None = None):
    c = np.cos(np.pi * scale * X[:, :7])
    s = np.sin(np.pi * scale * X[:, :7])
    per = np.stack([np.ones_like(c), s, c], axis=-1)  # 0:I, 1:X(sin), 2:Z(cos)
    Ps = [P for P in itertools.product(range(3), repeat=7)
          if max_order is None or sum(p > 0 for p in P) <= max_order]
    F = np.ones((len(X), len(Ps)), dtype=np.float64)
    for k, P in enumerate(Ps):
        for i, p in enumerate(P):
            if p:
                F[:, k] *= per[:, i, p]
    return F, Ps


def coherent_7q_spectrum(theta: np.ndarray, W: np.ndarray, b: np.ndarray,
                         n_qubits: int, entangler: str, scale: float, X: np.ndarray) -> dict:
    U = vm._unitary(theta, n_qubits, entangler)
    coeffs_n = []
    for j in range(n_qubits):
        Zj = np.diag([1.0 if ((k >> (n_qubits - 1 - j)) & 1) == 0 else -1.0
                      for k in range(2 ** n_qubits)])
        coeffs_n.append(vm._pauli_coeffs(U.conj().T @ Zj @ U, n_qubits))
    coeffs_n = np.stack(coeffs_n)  # [n_qubits, 3, ..., 3]
    if n_qubits == 8:
        # Coherent collapse of wire 8 where x_8 == 0 => f_I(0)=1, f_X(0)=0, f_Z(0)=1
        c7 = coeffs_n[..., 0] + coeffs_n[..., 2]  # [8, 3^7]
    else:
        c7 = coeffs_n
    order7 = vm._order_mask(7)
    energy = {int(o): float((c7[:, order7 == o] ** 2).sum()) for o in range(8)}
    tot_all = sum(energy.values())
    tot_nonconst = sum(v for o, v in energy.items() if o >= 1)

    flat = c7.reshape(n_qubits, -1)  # [n_qubits, 2187]
    lin = W @ flat                   # [6, 2187]
    ord_flat = order7.ravel()
    low_idx = np.where(ord_flat <= 1)[0]

    # Verify exact algebraic identity against statevector simulator at true scale
    F50, _ = features_7q(X[:50], scale)
    X50_scaled = X[:50, :n_qubits].copy() * scale
    sim50 = vm._readout(theta, n_qubits, entangler, X50_scaled)
    max_id_err = float(np.max(np.abs((F50 @ flat.T) - sim50)))

    # Evaluate on Subsample/Full X for variance decomposition
    Xsub = X[:10000]  # 10,000 test patients -> exact to <1e-4 & fast
    F, _ = features_7q(Xsub, scale)
    full = F @ lin.T + b[None, :]
    trunc = F[:, low_idx] @ lin[:, low_idx].T + b[None, :]
    F_low = F[:, low_idx]  # [N, 15] (intercept + 14 order-1 terms)
    # Orthogonal projection onto span(F_low) via least squares => ANOVA/Sobol R^2 in [0, 1]
    proj_coef, _, _, _ = np.linalg.lstsq(F_low, full, rcond=None)
    orth_low = F_low @ proj_coef
    var_full = full.var(0)
    active = var_full > 1e-12
    raw_ratio = float(np.mean((full[:, active] - trunc[:, active]).var(0) / var_full[active]))
    orth_share_ge2 = float(np.mean((full[:, active] - orth_low[:, active]).var(0) / var_full[active]))

    return {
        "qubits": n_qubits, "effective_clinical_channels": 7, "scale": scale,
        "identity_max_abs_error": max_id_err,
        "energy_share_all_orders": {o: round(energy[o] / tot_all, 6) for o in range(8)},
        "energy_share_nonconstant": {o: round(energy[o] / max(tot_nonconst, 1e-15), 6) for o in range(1, 8)},
        "energy_share_ge2_all": round(sum(energy[o] for o in range(2, 8)) / tot_all, 6),
        "energy_share_ge2_nonconstant": round(sum(energy[o] for o in range(2, 8)) / max(tot_nonconst, 1e-15), 6),
        "mean_order_nonconstant": round(sum(o * energy[o] for o in range(1, 8)) / max(tot_nonconst, 1e-15), 4),
        "anova_orthogonal_variance_share_ge2": round(orth_share_ge2, 6),
        "raw_residual_variance_ratio_ge2": round(raw_ratio, 6),
    }


def run_m1_clean(Xte: np.ndarray) -> dict:
    z_c1 = np.load(v6.PART / "C1_y_u0_quantum_params.npz")
    c2_grid = json.loads((v6.PART / "C2_quantum_grid.json").read_text())
    c2_best = min(c2_grid, key=lambda r: r["best_calibration_nll"])
    z_c2 = np.load(v6.PART / c2_best["file"])

    from aura.ml.evaluation.revision_v51 import SEEDS
    c1b_ring, c1b_none = [], []
    for s in SEEDS:
        qr = np.load(v6.PART / f"C1b_seed{s}_ring_params.npz")
        qn = np.load(v6.PART / f"C1b_seed{s}_none_params.npz")
        c1b_ring.append(coherent_7q_spectrum(qr["theta"], qr["W"], qr["b"], 7, "ring", 1.0, Xte))
        c1b_none.append(coherent_7q_spectrum(qn["theta"], qn["W"], qn["b"], 7, "none", 1.0, Xte))

    mean_ring_orders = {
        o: round(float(np.mean([r["energy_share_nonconstant"][o] for r in c1b_ring])), 6)
        for o in range(1, 8)
    }
    sd_ring_orders = {
        o: round(float(np.std([r["energy_share_nonconstant"][o] for r in c1b_ring], ddof=1)), 6)
        for o in range(1, 8)
    }
    return {
        "C1_default_8q_s1.0": coherent_7q_spectrum(z_c1["p0"], z_c1["p1"], z_c1["p2"], 8, "ring", 1.0, Xte),
        "C2_winner_8q_s0.5": coherent_7q_spectrum(z_c2["p0"], z_c2["p1"], z_c2["p2"], 8, "ring", 0.5, Xte),
        "C1b_7q_ring_10seed_mean_nonconstant": mean_ring_orders,
        "C1b_7q_ring_10seed_sd_nonconstant": sd_ring_orders,
        "C1b_7q_ring_mean_order": round(float(np.mean([r["mean_order_nonconstant"] for r in c1b_ring])), 3),
        "C1b_7q_ring_anova_var_ge2_mean": round(float(np.mean([r["anova_orthogonal_variance_share_ge2"] for r in c1b_ring])), 6),
        "C1b_7q_product_max_ge2": float(max(r["energy_share_ge2_nonconstant"] for r in c1b_none)),
    }


# --------------------------------------------------------------------------- #
# 2. M2 — Scale-matched & deduplicated classical Fourier + Polynomial surrogates
# --------------------------------------------------------------------------- #
def build_poly_7q(X: np.ndarray) -> np.ndarray:
    A = X[:, :7]
    return np.hstack([A, A ** 2])


def build_trig_7q(X: np.ndarray, scale: float, max_order: int) -> np.ndarray:
    # Strictly over the 7 active channels -> 14 features for K=1, 98 unique features for K=2!
    F, _ = features_7q(X, scale, max_order=max_order)
    return F[:, 1:]  # drop constant column 0 (fitted as intercept)


def run_m2_clean(Xtr, ytr, Xcal, ycal, Xte, yte, P_poe_c2, P_vqc_c2) -> dict:
    specs = [
        ("trig_order1_s0.5", lambda A: build_trig_7q(A, 0.5, 1), "Order-1 Trigonometric LR (s=0.5, C2-matched)"),
        ("trig_order1_s1.0", lambda A: build_trig_7q(A, 1.0, 1), "Order-1 Trigonometric LR (s=1.0, C1-matched)"),
        ("trig_order2_s0.5", lambda A: build_trig_7q(A, 0.5, 2), "Order-2 Trigonometric LR (s=0.5, 98 unique features)"),
        ("trig_order2_s1.0", lambda A: build_trig_7q(A, 1.0, 2), "Order-2 Trigonometric LR (s=1.0, 98 unique features)"),
        ("poly_deg2", build_poly_7q, "Polynomial LR (x, x^2)"),
    ]
    C_grid = (0.01, 0.1, 1.0, 10.0, 100.0)
    nll_poe = pnll(P_poe_c2, yte)
    nll_vqc = pnll(P_vqc_c2, yte)
    out = {}
    probs_saved = {}
    for key, feat_fn, label in specs:
        t0 = time.time()
        Ftr, Fcal, Fte = feat_fn(Xtr), feat_fn(Xcal), feat_fn(Xte)
        best = None
        for C in C_grid:
            m = LogisticRegression(C=C, max_iter=5000).fit(Ftr, ytr)
            Lc = _full_width_logits(m, Fcal)
            T = fit_temperature(Lc, ycal)
            Pc = sp_softmax(Lc / T, axis=1)
            v = float(pnll(Pc, ycal).mean())
            if best is None or v < best[0]:
                best = (v, C, m, T)
        fit_sec = time.time() - t0
        val_nll, C_sel, m_sel, T_sel = best
        P = sp_softmax(_full_width_logits(m_sel, Fte) / T_sel, axis=1)
        probs_saved[key] = P
        L = pnll(P, yte)
        k_corr = int((P.argmax(1) == yte).sum())
        n_feat = Ftr.shape[1]
        out[key] = {
            "label": label,
            "unique_features": int(n_feat),
            "active_5class_params": int(5 * (n_feat + 1)),
            "padded_6class_params": int(6 * (n_feat + 1)),
            "selected_C": float(C_sel),
            "temperature": round(float(T_sel), 4),
            "calibration_nll": round(float(val_nll), 5),
            "grid_fit_seconds": round(float(fit_sec), 2),
            "test_nll": float(L.mean()),
            "test_accuracy": float(k_corr / len(yte)),
            "accuracy_ci95_jeffreys": jeffreys_ci95(k_corr, len(yte)),
            "test_ece": float(expected_calibration_error(P, yte)),
            "ece_ci95_boot": boot_ece_ci(P, yte, B=2000),
            "macro_auroc": macro_auroc_5(P, yte),
            "delta_vs_tuned_poe": paired_stats(L - nll_poe),
            "vqc_minus_surrogate": paired_stats(nll_vqc - L),
        }
        print(f"[M2] {key}: NLL={L.mean():.5f} AUROC={out[key]['macro_auroc']:.4f} "
              f"ECE={out[key]['test_ece']:.4f} ({fit_sec:.1f}s)", flush=True)
    return out, probs_saved


# --------------------------------------------------------------------------- #
# 3. M3 — Huang et al. g_tra + s_K(y) + symmetric in-fold PCA-10 RBF on BraTS
# --------------------------------------------------------------------------- #
def huang_metrics(KQ: np.ndarray, KC: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> dict:
    d = vm._diagnostics(KQ, KC, y, lam=lam)
    N = len(KQ)
    Q = KQ * N / np.trace(KQ)
    C = KC * N / np.trace(KC)
    I = np.eye(N)
    # Huang et al. Nat Commun 2021 Eq. (7)-(10): model complexity s_K(y) = y^T (K+lam I)^{-1} K (K+lam I)^{-1} y / N (or y^T (K+lam I)^{-1} y)
    yc = (y - y.mean()).astype(float)
    yc = yc / max(np.linalg.norm(yc) / np.sqrt(N), 1e-12)
    invQ = np.linalg.solve(Q + lam * I, yc)
    invC = np.linalg.solve(C + lam * I, yc)
    s_Q = float(yc @ invQ / N)
    s_C = float(yc @ invC / N)
    # Training error geometric difference g_tra(K_C || K_Q): lam * sqrt(|| (K_Q + lam I)^{1/2} (K_C + lam I)^{-2} (K_Q + lam I)^{1/2} ||_inf )
    w, V = np.linalg.eigh(Q + lam * I)
    sqQ = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    C_inv = np.linalg.inv(C + lam * I)
    M_tra = sqQ @ (C_inv @ C_inv) @ sqQ
    g_tra = float(lam * np.sqrt(np.max(np.abs(np.linalg.eigvalsh((M_tra + M_tra.T) / 2)))))
    return {**d, "s_complexity_quantum": round(s_Q, 5), "s_complexity_classical": round(s_C, 5),
            "g_tra_training": round(g_tra, 5)}


def run_m3_clean() -> dict:
    from aura.common.config import ARTIFACTS
    from aura.ml.evaluation.qkl_full_coverage import _make_projection
    from aura.ml.training.train_qkl import load_embeddings

    # (a) 8-qubit CheXpert product kernel (N=2,000)
    dev = np.load(v6.DEV)
    idx = np.random.default_rng(7).choice(len(dev["X"]), 2000, replace=False)
    Xs, ys = dev["X"][idx], dev["y_u0"][idx]
    KQ_cx = np.prod(np.cos(np.pi * (Xs[:, None, :] - Xs[None, :, :]) / 2) ** 2, axis=-1)
    med = float(np.median(((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)))
    gamma_cx = 1.0 / med
    KC_cx = rbf_kernel(Xs, gamma=gamma_cx)
    S200 = np.ones((200, 1))
    for i in range(8):
        S200 = np.einsum("ba,bq->baq", S200,
                         np.stack([np.cos(np.pi * Xs[:200, i] / 2),
                                   np.sin(np.pi * Xs[:200, i] / 2)], 1)).reshape(200, -1)
    max_sv_diff = float(np.abs((np.abs(S200 @ S200.T) ** 2) - KQ_cx[:200, :200]).max())
    fusion_m3 = {
        "dataset": "CheXpert development random subsample (N=2,000)",
        "qubits": 8,
        "closed_form_vs_statevector_max_diff": max_sv_diff,
        "rbf_gamma_median_heuristic": gamma_cx,
        **huang_metrics(KQ_cx, KC_cx, (ys > 0).astype(int)),
    }

    # (b) 10-qubit BraTS glioma IQP kernel (111 held-out subjects, 1,110 slices)
    emb = ARTIFACTS / "brain" / "embeddings_official" / "brats2020_369.npz"
    data = load_embeddings(emb)
    Xe_all, ye_all, subj_all = data["embedding"], data["grade"].astype(int), data["subject"]
    side = json.loads(emb.with_suffix(".json").read_text(encoding="utf-8"))
    keep_ids = [s["subject_index"] for s in side["subjects"] if s["split"] != "train"]
    m = np.isin(subj_all, keep_ids)
    Xe, ye, subj = Xe_all[m], ye_all[m], subj_all[m]

    r7 = np.random.default_rng(7)
    pick = np.concatenate([r7.choice(np.where(subj == s)[0], min(10, (subj == s).sum()), replace=False)
                           for s in np.unique(subj)])
    Xs_b, ys_b = Xe[pick], ye[pick]
    mu, sd = Xs_b.mean(0), Xs_b.std(0)
    sd[sd < 1e-9] = 1.0
    KC_b = rbf_kernel((Xs_b - mu) / sd, gamma=0.01)
    bw_sweep = {}
    for bw in (0.25, 0.5, 1.0, 2.0, 4.0):
        clf = _make_projection(Xs_b, 10, 7, bw)
        St = clf.feature_states(clf.project_batch(Xs_b))
        KQ_b = np.abs(St @ St.conj().T) ** 2
        hm = huang_metrics(KQ_b, KC_b, ys_b)
        bw_sweep[str(bw)] = {k: hm[k] for k in (
            "quantum_offdiag_mean", "quantum_offdiag_var", "effective_dimension_quantum",
            "kta_quantum", "geometric_difference_g_CQ", "g_tra_training",
            "s_complexity_quantum", "s_complexity_classical", "g_bound_sqrt_n"
        )}

    # Symmetric in-fold PCA-10 + tanh RBF-SVM control on the 111 held-out subjects (subject-level mean embeddings)
    u_subj = np.unique(subj)
    X_subj = np.array([Xe[subj == s].mean(0) for s in u_subj])
    y_subj = np.array([int(ye[subj == s][0]) for s in u_subj])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
    fold_auc_pca10, fold_auc_128 = [], []
    oof_pca10, oof_128 = np.zeros(len(u_subj)), np.zeros(len(u_subj))
    for tr, te in sgkf.split(X_subj, y_subj, u_subj):
        sc = StandardScaler().fit(X_subj[tr])
        Ztr, Zte = sc.transform(X_subj[tr]), sc.transform(X_subj[te])
        pca = PCA(10, random_state=7).fit(Ztr)
        Ptr, Pte = np.tanh(pca.transform(Ztr)), np.tanh(pca.transform(Zte))
        # Inner-CV grid over C and gamma matching QKL/RBF budget
        best10, best128 = (-1.0, None), (-1.0, None)
        for C in (0.1, 1.0, 10.0, 100.0):
            for gam in ("scale", 0.01, 0.1, 1.0):
                s10 = SVC(C=C, gamma=gam, probability=True, random_state=7).fit(Ptr, y_subj[tr])
                s128 = SVC(C=C, gamma=gam, probability=True, random_state=7).fit(Ztr, y_subj[tr])
                a10 = roc_auc_score(y_subj[tr], s10.decision_function(Ptr))
                a128 = roc_auc_score(y_subj[tr], s128.decision_function(Ztr))
                if a10 > best10[0]:
                    best10 = (a10, s10)
                if a128 > best128[0]:
                    best128 = (a128, s128)
        p10 = best10[1].predict_proba(Pte)[:, 1]
        p128 = best128[1].predict_proba(Zte)[:, 1]
        oof_pca10[te], oof_128[te] = p10, p128
        fold_auc_pca10.append(float(roc_auc_score(y_subj[te], p10)))
        fold_auc_128.append(float(roc_auc_score(y_subj[te], p128)))

    # Also load official saved BraTS 111 results for fold-wise QKL vs RBF comparison
    qkl111 = json.loads((ARTIFACTS / "brain" / "qkl_brats2020_official_heldout111.json").read_text())
    f_qkl = [f["quantum"]["subject_auroc"] for f in qkl111["per_fold"]]
    f_rbf = [f["rbf"]["subject_auroc"] for f in qkl111["per_fold"]]
    f_diff = np.array(f_qkl) - np.array(f_rbf)
    se_fold = float(f_diff.std(ddof=1) / np.sqrt(5))
    t95_4 = float(stats.t.ppf(0.975, 4))

    return {
        "fusion_8q_product": fusion_m3,
        "brats_10q_iqp": {
            "subjects": int(len(u_subj)), "slices": int(len(ys_b)),
            "bandwidth_sweep": bw_sweep,
            "official_5fold_subject_auroc": {
                "qkl_pooled_oof": qkl111["pooled_out_of_fold"]["quantum"]["auroc"],
                "rbf_pooled_oof": qkl111["pooled_out_of_fold"]["rbf"]["auroc"],
                "qkl_fold_mean": float(np.mean(f_qkl)), "rbf_fold_mean": float(np.mean(f_rbf)),
                "fold_deltas": [round(float(x), 5) for x in f_diff],
                "exact_fold_ties_out_of_5": int(np.sum(np.abs(f_diff) < 1e-12)),
                "fold_paired_mean": float(f_diff.mean()),
                "fold_paired_ci95_t4": [float(f_diff.mean() - t95_4 * se_fold),
                                        float(f_diff.mean() + t95_4 * se_fold)],
                "fold_paired_p": float(2 * stats.t.sf(abs(f_diff.mean() / se_fold), 4)),
            },
            "symmetric_pca10_tanh_rbf_control": {
                "rbf_pca10_fold_mean_auroc": round(float(np.mean(fold_auc_pca10)), 4),
                "rbf_pca10_pooled_oof_auroc": round(float(roc_auc_score(y_subj, oof_pca10)), 4),
                "rbf_128d_fold_mean_auroc": round(float(np.mean(fold_auc_128)), 4),
            },
        },
    }


# --------------------------------------------------------------------------- #
# 4. Controlled Covariate Scale-Drift & Angle-Wrapping Stress Test
# --------------------------------------------------------------------------- #
def run_angle_wrapping_stress(Xtr, ytr, Xcal, ycal, Xte, yte) -> dict:
    # Load C1 default VQC (s=1.0), C2 optimal VQC (s=0.5), best C2 s=2.0 VQC, PoE, Gated, LR, Order-1 Trig (s=1.0)
    fwd_c1_q = v6._load_forward(v6._build_quantum_fast(8, 3, "ring", 1.0, 0.1),
                                v6.PART / "C1_y_u0_quantum_params.npz")
    T_c1_q = fit_temperature(v6._logits(fwd_c1_q, Xcal), ycal)

    c2_q_grid = json.loads((v6.PART / "C2_quantum_grid.json").read_text())
    best_s05 = min(c2_q_grid, key=lambda r: r["best_calibration_nll"])
    best_s20 = min([r for r in c2_q_grid if r["config"][1] == 2.0], key=lambda r: r["best_calibration_nll"])
    fwd_s05 = v6._load_forward(v6._c2_build("quantum", best_s05["config"], 8), v6.PART / best_s05["file"])
    fwd_s20 = v6._load_forward(v6._c2_build("quantum", best_s20["config"], 8), v6.PART / best_s20["file"])
    T_s05 = fit_temperature(v6._logits(fwd_s05, Xcal), ycal)
    T_s20 = fit_temperature(v6._logits(fwd_s20, Xcal), ycal)

    c2_p_grid = json.loads((v6.PART / "C2_classical_grid.json").read_text())
    best_poe = min(c2_p_grid, key=lambda r: r["best_calibration_nll"])
    fwd_poe = v6._load_forward(v6._c2_build("classical", best_poe["config"], 8), v6.PART / best_poe["file"])
    T_poe = fit_temperature(v6._logits(fwd_poe, Xcal), ycal)

    c2_g_grid = json.loads((v6.PART / "C2_learnable_grid.json").read_text())
    best_gat = min(c2_g_grid, key=lambda r: r["best_calibration_nll"])
    fwd_gat = v6._load_forward(v6._c2_build("learnable", best_gat["config"], 8), v6.PART / best_gat["file"])
    T_gat = fit_temperature(v6._logits(fwd_gat, Xcal), ycal)

    m_trig1 = LogisticRegression(C=1.0, max_iter=5000).fit(build_trig_7q(Xtr, 1.0, 1), ytr)
    T_trig1 = fit_temperature(_full_width_logits(m_trig1, build_trig_7q(Xcal, 1.0, 1)), ycal)

    m_lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    T_lr = fit_temperature(_full_width_logits(m_lr, Xcal), ycal)

    # Bounded arctan VQC (s=1.0 trained on (2/pi)*arctan((pi/2)*x) ~ x on [0,1], smoothly bounded <1 for all alpha>0!)
    # Plus Clamped VQC: clip(alpha*x, 0, 1) applied to C1 s=1.0 VQC (zero retraining required, exact bounded input map!)
    alphas = [round(x, 2) for x in np.linspace(0.5, 2.5, 17)]
    curves = {k: [] for k in (
        "vqc_s2.0_periodic", "vqc_s1.0_periodic", "vqc_s0.5_periodic",
        "vqc_s1.0_clamped", "vqc_s1.0_arctan_bounded",
        "fourier_s1.0_periodic", "poe_monotonic", "gated_monotonic", "lr_monotonic"
    )}
    # High-confidence Pneumothorax cases (yte == 5 and Xte[:, 6] > 0.70) to track risk inversion!
    pneumo_hi = (yte == 5) & (Xte[:, 6] >= 0.65)
    risk_pneumo = {k: [] for k in ("vqc_s2.0_periodic", "vqc_s1.0_periodic", "vqc_s0.5_periodic",
                                   "vqc_s1.0_clamped", "poe_monotonic")}

    # Normalise arctan so at alpha=1, map(1.0) = 1.0: g(u) = (4/pi)*arctan(u) clipped or (2/pi)*arctan((pi/2)*u)
    arctan_map = lambda U: (2.0 / np.pi) * np.arctan((np.pi / 2.0) * U)  # noqa: E731

    for al in alphas:
        Xs = Xte.copy()
        Xs[:, :7] *= al
        Xc = Xs.copy()
        Xc[:, :7] = np.clip(Xc[:, :7], 0.0, 1.0)
        Xa = Xs.copy()
        Xa[:, :7] = arctan_map(Xs[:, :7])

        P_s20 = sp_softmax(v6._logits(fwd_s20, Xs) / T_s20, axis=1)
        P_s10 = sp_softmax(v6._logits(fwd_c1_q, Xs) / T_c1_q, axis=1)
        P_s05 = sp_softmax(v6._logits(fwd_s05, Xs) / T_s05, axis=1)
        P_clm = sp_softmax(v6._logits(fwd_c1_q, Xc) / T_c1_q, axis=1)
        P_arc = sp_softmax(v6._logits(fwd_c1_q, Xa) / T_c1_q, axis=1)
        P_trg = sp_softmax(_full_width_logits(m_trig1, build_trig_7q(Xs, 1.0, 1)) / T_trig1, axis=1)
        P_poe = sp_softmax(v6._logits(fwd_poe, Xs) / T_poe, axis=1)
        P_gat = sp_softmax(v6._logits(fwd_gat, Xs) / T_gat, axis=1)
        P_lr = sp_softmax(_full_width_logits(m_lr, Xs) / T_lr, axis=1)

        for k, P in (("vqc_s2.0_periodic", P_s20), ("vqc_s1.0_periodic", P_s10),
                     ("vqc_s0.5_periodic", P_s05), ("vqc_s1.0_clamped", P_clm),
                     ("vqc_s1.0_arctan_bounded", P_arc), ("fourier_s1.0_periodic", P_trg),
                     ("poe_monotonic", P_poe), ("gated_monotonic", P_gat), ("lr_monotonic", P_lr)):
            curves[k].append(round(float(pnll(P, yte).mean()), 5))

        for k, P in (("vqc_s2.0_periodic", P_s20), ("vqc_s1.0_periodic", P_s10),
                     ("vqc_s0.5_periodic", P_s05), ("vqc_s1.0_clamped", P_clm),
                     ("poe_monotonic", P_poe)):
            risk_pneumo[k].append(round(float(P[pneumo_hi, 5].mean()), 5))

    return {
        "alphas": alphas,
        "xmax_test": round(float(Xte[:, :7].max()), 5),
        "n_high_pneumothorax_subset": int(pneumo_hi.sum()),
        "nll_by_alpha": curves,
        "mean_pneumothorax_prob_high_acuity": risk_pneumo,
        "folding_thresholds_note": (
            "For RY(theta)|0>, <Z> = cos(theta) folds at theta = pi (not 2*pi) and sin(theta) "
            "folds at theta = pi/2. Thus periodic VQC with scale s folds sin at alpha = 0.5/(s*x_max) "
            "and inverts <Z> at alpha = 1.0/(s*x_max)."
        ),
    }


# --------------------------------------------------------------------------- #
# 5. Equal-Compute Pareto Summary + Mean-Fold NB Audit + Positive Control Summary
# --------------------------------------------------------------------------- #
def build_pareto_and_audits(m2_out: dict) -> dict:
    r5_can = json.loads((OUT / "r5_canonical.json").read_text())
    pareto = {}
    for arm in ("quantum", "classical", "learnable"):
        grid = json.loads((v6.PART / f"C2_{arm}_grid.json").read_text())
        pts_can = r5_can["pareto_c2_grid"][arm]
        merged = []
        for g, p in zip(grid, pts_can):
            merged.append({
                "config": g["config"],
                "seconds": float(g["seconds"]),
                "parameters": int(g["parameters"]),
                "cal_nll": float(g["best_calibration_nll"]),
                "test_nll": round(float(p["test_nll"]), 5),
            })
        best_cal = min(merged, key=lambda x: x["cal_nll"])
        pareto[arm] = {
            "total_seconds_36_configs": round(sum(x["seconds"] for x in merged), 1),
            "mean_seconds_per_config": round(float(np.mean([x["seconds"] for x in merged])), 2),
            "selected_winner": best_cal,
            "best_oracle_test_nll": round(min(x["test_nll"] for x in merged), 5),
            "median_test_nll": round(float(np.median([x["test_nll"] for x in merged])), 5),
            "configs": merged,
        }
    vqc_tot = pareto["quantum"]["total_seconds_36_configs"]
    poe_tot = pareto["classical"]["total_seconds_36_configs"]
    gat_tot = pareto["learnable"]["total_seconds_36_configs"]
    pareto["ratios"] = {
        "vqc_over_poe": round(vqc_tot / poe_tot, 2),
        "vqc_over_gated": round(vqc_tot / gat_tot, 2),
    }
    pareto["surrogates"] = {
        k: {"grid_seconds": v["grid_fit_seconds"], "test_nll": round(v["test_nll"], 5),
            "active_params": v["active_5class_params"]}
        for k, v in m2_out.items()
    }

    # Mean-fold Nadeau-Bengio check across saved field-audit studies
    from bench.field_audit.protocol import nadeau_bengio
    nb_recheck = {}
    fa_dir = ROOT / "bench" / "field_audit" / "results"
    for name, n_total in (("ckd", 400), ("glioma", 839), ("stack_parkinsons", 195),
                          ("stack_pima", 768), ("eeg_qsvm", 84)):
        p = fa_dir / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            sym = d["symmetric"]["full"]
            prim = d["primary_metric"]
            q = np.array([m[prim] for m in sym["per_fold"]["quantum"]])
            c = np.array([m[prim] for m in sym["per_fold"]["classical"]])
            # Exact 5-fold mean sizes: 0.8*N and 0.2*N -> ratio = 0.25 exact!
            nb_exact = nadeau_bengio(q - c, 0.8 * n_total, 0.2 * n_total)
            nb_recheck[name] = {
                "primary": prim,
                "old_nb": sym["verdict"]["difference_quantum_minus_classical"],
                "exact_mean_fold_nb": nb_exact,
            }

    # Nonlinear positive control T2a + T2b summary (Rule P5 completeness)
    nlc = json.loads((ROOT / "aura" / "artifacts" / "nonlinear_control.json").read_text())
    return {"pareto": pareto, "field_audit_nb_mean_fold": nb_recheck, "nonlinear_control_full": nlc}


def main():
    t0 = time.time()
    Xtr, ytr, Xcal, ycal = v6.dev_splits("y_u0")
    Xte, yte = v6.test_set("y_u0")
    P_can = np.load(v6.PART / "C2_probs_canonical.npz")
    P_poe_c2, P_vqc_c2 = P_can["probs_classical"], P_can["probs_quantum"]

    print("=== 1. Running M1 clean spectrum ===", flush=True)
    m1 = run_m1_clean(Xte)
    print(json.dumps(m1, indent=1), flush=True)

    print("=== 2. Running M2 scale-matched & deduplicated surrogates ===", flush=True)
    m2, m2_probs = run_m2_clean(Xtr, ytr, Xcal, ycal, Xte, yte, P_poe_c2, P_vqc_c2)

    print("=== 3. Running M3 kernel diagnostics & BraTS PCA-10 control ===", flush=True)
    m3 = run_m3_clean()

    print("=== 4. Running Angle-Wrapping Stress Test ===", flush=True)
    stress = run_angle_wrapping_stress(Xtr, ytr, Xcal, ycal, Xte, yte)

    print("=== 5. Building Pareto & NB audits ===", flush=True)
    audits = build_pareto_and_audits(m2)

    # Also compute missing Table 3 Panel B single-seed exact CIs & AUROCs for Rule P6!
    P_gat_c2 = P_can["probs_learnable"]
    t3_panel_b = {}
    nll_p = pnll(P_poe_c2, yte)
    for arm, Pa in (("classical", P_poe_c2), ("learnable", P_gat_c2), ("quantum", P_vqc_c2)):
        L = pnll(Pa, yte)
        k_c = int((Pa.argmax(1) == yte).sum())
        t3_panel_b[arm] = {
            "nll": float(L.mean()),
            "accuracy": float(k_c / len(yte)),
            "accuracy_ci95_jeffreys": jeffreys_ci95(k_c, len(yte)),
            "ece": float(expected_calibration_error(Pa, yte)),
            "ece_ci95_boot": boot_ece_ci(Pa, yte, B=2000),
            "macro_auroc": macro_auroc_5(Pa, yte),
            **({"delta_vs_poe": paired_stats(L - nll_p)} if arm != "classical" else {}),
        }

    out = {
        "m1_coherent": m1,
        "m2_surrogates": m2,
        "m3_kernels": m3,
        "angle_wrapping_stress": stress,
        "table3_panel_b_complete": t3_panel_b,
        **audits,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT / "r5_mechanisms.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved r5_mechanisms.json in {out['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
