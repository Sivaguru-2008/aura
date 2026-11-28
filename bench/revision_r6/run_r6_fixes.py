"""Revision R6: re-analyses requested by the R5 adversarial review (no retraining).

Every quantity is computed from on-disk artifacts that R5 already produced. Nothing here
trains a model; the whole script runs in a few minutes on CPU.

  1. dca_paired_bootstrap   ΔNB(VQC − PoE) with paired bootstrap 95% CIs over the full
                            threshold grid, per acute class (R5 review M3 / Ref1-M5, Ref3-M1).
  2. hierarchical_seed_ci   Correct seed + patient variance decomposition for the 10-seed
                            contrasts: Var_seed/S + Var_i(d̄_i)/N (Ref1-m1).
  3. heart_inference        Nadeau–Bengio vs uncorrected paired-t for the 10%-subset heart
                            arm, plus the NB inflation factor (Ref1-M6).
  4. vector_scaling         12-parameter vector scaling refitted on the CANONICAL calibration
                            split perm[6400:8000] (replaces the R4 perm[:1600] result; Ref1-M1).
  5. m3_product_kernel_s05  CheXpert 8-qubit product kernel at the C2 scale s = 0.5
                            (Ref2-M5; R5 hard-coded s = 1).
  6. brats_pca10_control    Symmetric in-fold PCA-10+tanh vs 128-d RBF-SVM with NESTED
                            inner-CV selection (R5 selected on training AUROC; Ref1-M7, Ref2-M3).
  7. operating_points       SI Table 5 + confusion matrices from C2_probs_canonical.npz, so
                            those numbers have an artifact (Ref4-B4).
  8. scale_drift_summary    α = 1 anchored read-out of the R5 angle-wrapping stress arrays
                            (Ref2-B1): no new computation, just the honest anchors.

    python -m bench.revision_r6.run_r6_fixes
Writes results/revision_r6/r6_fixes.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "results" / "revision_r5"
OUT = ROOT / "results" / "revision_r6"
OUT.mkdir(parents=True, exist_ok=True)
V6 = ROOT / "aura" / "artifacts" / "v6"
SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
MARGIN = 0.010
CLASSES = ["Normal", "Pneumonia", "Heart Failure", "COPD", "Malignancy", "Pneumothorax"]
B = 2000
rng = np.random.default_rng(20261127)


def _pnll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


# --------------------------------------------------------------------------------------
def dca_paired_bootstrap() -> dict:
    d = np.load(V6 / "C2_probs_canonical.npz")
    y = d["yte"]
    can = json.loads((R5 / "r5_canonical.json").read_text())
    n = len(y)
    out = {}
    for cname in ("Pneumonia", "Heart Failure", "Malignancy", "Pneumothorax", "Normal"):
        c = CLASSES.index(cname)
        thr = np.array(can["decision_curves"][cname]["thresholds"])
        yb = (y == c).astype(np.int64)
        pq, pc = d["probs_quantum"][:, c], d["probs_classical"][:, c]

        def nb_weighted(p, w):
            # NB(t) = TP/N − FP/N · t/(1−t), with bootstrap multiplicity weights w
            order = np.argsort(-p, kind="stable")
            ps, ws, ys = p[order], w[order], yb[order]
            ctp, cfp = np.cumsum(ws * ys), np.cumsum(ws * (1 - ys))
            k = np.searchsorted(-ps, -thr, side="right")  # count with p >= t
            tp = np.where(k > 0, ctp[np.maximum(k - 1, 0)], 0.0)
            fp = np.where(k > 0, cfp[np.maximum(k - 1, 0)], 0.0)
            N = ws.sum()
            return tp / N - fp / N * thr / (1 - thr)

        ones = np.ones(n)
        dnb = nb_weighted(pq, ones) - nb_weighted(pc, ones)
        boots = np.empty((B, len(thr)))
        for b in range(B):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            boots[b] = nb_weighted(pq, w) - nb_weighted(pc, w)
        lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
        excl = (lo > 0) | (hi < 0)
        imax = int(np.argmax(np.abs(dnb)))
        out[cname] = {
            "prevalence": float(yb.mean()),
            "thresholds": thr.tolist(),
            "dNB": dnb.tolist(), "ci95_lo": lo.tolist(), "ci95_hi": hi.tolist(),
            "max_abs_dNB": float(np.abs(dnb[imax])), "dNB_at_max": float(dnb[imax]),
            "threshold_at_max": float(thr[imax]),
            "ci95_at_max": [float(lo[imax]), float(hi[imax])],
            "n_thresholds": int(len(thr)),
            "n_thresholds_ci_excludes_zero": int(excl.sum()),
            "thresholds_ci_excludes_zero": thr[excl].tolist(),
            "dNB_where_ci_excludes_zero": dnb[excl].tolist(),
        }
        for t in (0.05, 0.10, 0.20):
            j = int(np.argmin(np.abs(thr - t)))
            out[cname][f"at_{t:.2f}"] = {"threshold": float(thr[j]), "dNB": float(dnb[j]),
                                         "ci95": [float(lo[j]), float(hi[j])]}
    return {"B": B, "grid": [float(min(out["Normal"]["thresholds"])),
                             float(max(out["Normal"]["thresholds"]))],
            "per_class": out}


# --------------------------------------------------------------------------------------
def hierarchical_seed_ci() -> dict:
    pairs = {"c1_vqc_vs_poe": ("c1_default_vqc", "c1_default_poe"),
             "c2_vqc_vs_poe": ("c2_winner_vqc", "c2_tuned_poe"),
             "c2_vqc_vs_gated": ("c2_winner_vqc", "c2_tuned_gated")}
    res = {}
    for key, (a, b) in pairs.items():
        D = np.stack([np.load(V6 / "seeds" / f"{a}_seed{s}_eval.npz")["pnll"]
                      - np.load(V6 / "seeds" / f"{b}_seed{s}_eval.npz")["pnll"] for s in SEEDS])
        S, N = D.shape
        seed_means = D.mean(1)
        dbar_i = D.mean(0)
        var_seed = seed_means.var(ddof=1)
        var_pat = dbar_i.var(ddof=1)
        se = float(np.sqrt(var_seed / S + var_pat / N))
        m = float(seed_means.mean())
        t = stats.t.ppf(0.975, S - 1)
        p1 = stats.t.sf((m + MARGIN) / se, S - 1)
        p2 = stats.t.cdf((m - MARGIN) / se, S - 1)
        res[key] = {"mean": m, "se": se, "ci95": [m - t * se, m + t * se],
                    "p_tost": float(max(p1, p2)), "df": S - 1,
                    "seed_sd": float(np.sqrt(var_seed)), "patient_se": float(np.sqrt(var_pat / N)),
                    "formula": "Var_seed/S + Var_i(seed-averaged d_i)/N; all seeds share one test set"}
    return res


# --------------------------------------------------------------------------------------
def heart_inference() -> dict:
    h = json.loads((ROOT / "bench" / "field_audit" / "results" / "heart_qnn.json").read_text())
    arm = h["symmetric"]["train_10pct"]
    q = np.array([f["accuracy"] for f in arm["per_fold"]["quantum"]])
    c = np.array([f["accuracy"] for f in arm["per_fold"]["classical"]])
    d = q - c
    J = len(d)
    ntr, nte = arm["n_train_per_fold"], arm["n_test_per_fold"]
    s2 = d.var(ddof=1)
    se_naive = np.sqrt(s2 / J)
    se_nb = np.sqrt((1 / J + nte / ntr) * s2)
    t975 = stats.t.ppf(0.975, J - 1)
    m = float(d.mean())
    return {"n_folds": J, "n_train_mean": ntr, "n_test_mean": nte, "mean": m,
            "nb": {"ci95": [m - t975 * se_nb, m + t975 * se_nb],
                   "p": float(2 * stats.t.sf(abs(m / se_nb), J - 1))},
            "uncorrected_paired_t": {"ci95": [m - t975 * se_naive, m + t975 * se_naive],
                                     "p": float(2 * stats.t.sf(abs(m / se_naive), J - 1))},
            "nb_se_inflation": float(se_nb / se_naive),
            "note": "NB rho ~ n_test/n_train assumes heavily overlapping training sets; independent "
                    "10% subsamples overlap far less, so the NB interval is conservative (an upper "
                    "bound on width) and the uncorrected interval is anti-conservative."}


# --------------------------------------------------------------------------------------
def vector_scaling() -> dict:
    from aura.ml.evaluation import v6_confirmatory as v6
    from aura.services.safety.calibration import expected_calibration_error, fit_temperature
    from bench.revision_r5.run_r5_canonical import load_arm

    Xtr, ytr, Xcal, ycal = v6.dev_splits("y_u0")
    Xte, yte = v6.test_set("y_u0")
    K = 6

    def fit_vs(L, yv):
        def loss(p):
            z = L * p[:K] + p[K:]
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            return float(-lp[np.arange(len(yv)), yv].mean()
                         + 1e-3 * np.sum((p[:K] - 1) ** 2) + 1e-3 * np.sum(p[K:] ** 2))
        return minimize(loss, np.r_[np.ones(K), np.zeros(K)], method="L-BFGS-B").x

    out = {"calibration_split": "perm[6400:8000] (canonical v6.dev_splits)", "arms": {}}
    L = {}
    for arm in ("quantum", "classical", "learnable"):
        fwd, best, _ = load_arm(arm, Xtr, Xcal)
        Lc, Lt = v6._logits(fwd, Xcal), v6._logits(fwd, Xte)
        p = fit_vs(Lc, ycal)
        Pv = softmax(Lt * p[:K] + p[K:], axis=1)
        T = fit_temperature(Lc, ycal)
        Ps = softmax(Lt / T, axis=1)
        L[arm] = {"vector": _pnll(Pv, yte), "scalar": _pnll(Ps, yte)}
        out["arms"][arm] = {"vector_nll": float(L[arm]["vector"].mean()),
                            "vector_ece": float(expected_calibration_error(Pv, yte)),
                            "scalar_nll": float(L[arm]["scalar"].mean()),
                            "scalar_ece": float(expected_calibration_error(Ps, yte))}
    for ref in ("classical", "learnable"):
        d = L["quantum"]["vector"] - L[ref]["vector"]
        se = d.std(ddof=1) / np.sqrt(len(d))
        m = float(d.mean())
        out[f"delta_vqc_vs_{ref}_vector"] = {
            "mean": m, "ci95": [m - 1.96 * se, m + 1.96 * se],
            "p_tost": float(max(stats.norm.sf((m + MARGIN) / se), stats.norm.cdf((m - MARGIN) / se)))}
    return out


# --------------------------------------------------------------------------------------
def m3_product_kernel_s05() -> dict:
    from aura.ml.evaluation import v6_confirmatory as v6
    from bench.revision_r5.run_r5_mechanisms_and_stress import huang_metrics
    from sklearn.metrics.pairwise import rbf_kernel

    dev = np.load(v6.DEV)
    idx = np.random.default_rng(7).choice(len(dev["X"]), 2000, replace=False)
    Xs, ys = dev["X"][idx], dev["y_u0"][idx]
    res = {}
    for s in (0.5, 1.0):
        KQ = np.prod(np.cos(np.pi * s * (Xs[:, None, :] - Xs[None, :, :]) / 2) ** 2, axis=-1)
        med = float(np.median(((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)))
        KC = rbf_kernel(Xs, gamma=1.0 / med)
        hm = huang_metrics(KQ, KC, (ys > 0).astype(int))
        res[f"s{s}"] = {k: float(hm[k]) for k in (
            "quantum_offdiag_mean", "effective_dimension_quantum", "kta_quantum",
            "geometric_difference_g_CQ", "g_bound_sqrt_n", "g_tra_training",
            "s_complexity_quantum", "s_complexity_classical")}
    res["note"] = ("Kernel |<psi(x)|psi(x')>|^2 = prod_i cos^2(pi s (x_i - x'_i)/2) for "
                   "R_Y(pi s x) product encoding; s = 0.5 matches the tuned C2 VQC.")
    return res


# --------------------------------------------------------------------------------------
def brats_pca10_control() -> dict:
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from aura.common.config import ARTIFACTS
    from aura.ml.training.train_qkl import load_embeddings

    emb = ARTIFACTS / "brain" / "embeddings_official" / "brats2020_369.npz"
    data = load_embeddings(emb)
    Xe_all, ye_all, subj_all = data["embedding"], data["grade"].astype(int), data["subject"]
    side = json.loads(emb.with_suffix(".json").read_text(encoding="utf-8"))
    keep = [s["subject_index"] for s in side["subjects"] if s["split"] != "train"]
    m = np.isin(subj_all, keep)
    Xe, ye, subj = Xe_all[m], ye_all[m], subj_all[m]
    us = np.unique(subj)
    Xs = np.array([Xe[subj == s].mean(0) for s in us])
    ys = np.array([int(ye[subj == s][0]) for s in us])
    grid = [(C, g) for C in (0.1, 1.0, 10.0, 100.0) for g in ("scale", 0.01, 0.1, 1.0)]

    def feats(Ztr, Zte, mode):
        if mode == "128d":
            return Ztr, Zte
        p = PCA(10, random_state=7).fit(Ztr)
        return np.tanh(p.transform(Ztr)), np.tanh(p.transform(Zte))

    def select(Xtr, ytr, mode):
        inner = StratifiedKFold(3, shuffle=True, random_state=7)
        scores = []
        for C, g in grid:
            a = []
            for itr, iva in inner.split(Xtr, ytr):
                sc = StandardScaler().fit(Xtr[itr])
                Ftr, Fva = feats(sc.transform(Xtr[itr]), sc.transform(Xtr[iva]), mode)
                clf = SVC(C=C, gamma=g).fit(Ftr, ytr[itr])
                a.append(roc_auc_score(ytr[iva], clf.decision_function(Fva)))
            scores.append(np.mean(a))
        return grid[int(np.argmax(scores))]

    outer = StratifiedGroupKFold(5, shuffle=True, random_state=7)
    res = {"design": "subject-mean embeddings, 111 held-out subjects, outer 5-fold "
                     "StratifiedGroupKFold, inner 3-fold CV selection over C x gamma (16 configs)",
           "arms": {}}
    for mode in ("128d", "pca10_tanh"):
        oof, folds = np.zeros(len(us)), []
        for tr, te in outer.split(Xs, ys, us):
            C, g = select(Xs[tr], ys[tr], mode)
            sc = StandardScaler().fit(Xs[tr])
            Ftr, Fte = feats(sc.transform(Xs[tr]), sc.transform(Xs[te]), mode)
            s = SVC(C=C, gamma=g).fit(Ftr, ys[tr]).decision_function(Fte)
            oof[te] = s
            folds.append(float(roc_auc_score(ys[te], s)))
        res["arms"][mode] = {"fold_auroc": folds, "fold_mean_auroc": float(np.mean(folds)),
                             "pooled_oof_auroc": float(roc_auc_score(ys, oof))}
    res["delta_pca10_minus_128d_fold_mean"] = (res["arms"]["pca10_tanh"]["fold_mean_auroc"]
                                               - res["arms"]["128d"]["fold_mean_auroc"])
    return res


# --------------------------------------------------------------------------------------
def operating_points() -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    d = np.load(V6 / "C2_probs_canonical.npz")
    y = d["yte"]
    present = [c for c in range(6) if np.any(y == c)]
    arms = {"quantum": "Tuned VQC", "classical": "Tuned PoE", "learnable": "Tuned Gated Head"}
    out = {"classes_order": [CLASSES[c] for c in present], "per_class": {}, "confusion": {}}
    for a in arms:
        P = d[f"probs_{a}"]
        pred = P.argmax(1)
        cm = np.array([[int(np.sum((y == r) & (pred == k))) for k in present] for r in present])
        out["confusion"][a] = cm.tolist()
    for c in present:
        yb = y == c
        row = {"n": int(yb.sum()), "prevalence": float(yb.mean())}
        for a in arms:
            P = d[f"probs_{a}"]
            pr = P.argmax(1) == c
            tp, fp = np.sum(pr & yb), np.sum(pr & ~yb)
            fn, tn = np.sum(~pr & yb), np.sum(~pr & ~yb)
            row[a] = {"sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                      "ppv": float(tp / max(tp + fp, 1)), "auroc": float(roc_auc_score(yb, P[:, c])),
                      "auprc": float(average_precision_score(yb, P[:, c])), "tp": int(tp)}
        out["per_class"][CLASSES[c]] = row
    hf = out["per_class"]["Heart Failure"]
    out["hf_additional_tp_poe_minus_vqc"] = hf["classical"]["tp"] - hf["quantum"]["tp"]
    out["top1_agreement_vqc_poe"] = float(np.mean(d["probs_quantum"].argmax(1)
                                                  == d["probs_classical"].argmax(1)))
    return out


# --------------------------------------------------------------------------------------
def scale_drift_summary() -> dict:
    mech = json.loads((R5 / "r5_mechanisms.json").read_text())
    a = mech["angle_wrapping_stress"]
    al = np.array(a["alphas"])
    i1 = int(np.argmin(np.abs(al - 1.0)))
    xmax = a["xmax_test"]
    out = {"alphas": al.tolist(), "alpha1_index": i1, "xmax_test": xmax,
           "n_high_pneumothorax_subset": a["n_high_pneumothorax_subset"],
           "risk": {}, "nll": {}}
    for k, v in a["mean_pneumothorax_prob_high_acuity"].items():
        v = np.array(v)
        ip = int(np.argmax(v))
        out["risk"][k] = {"at_alpha1": float(v[i1]), "at_alpha_max": float(v[-1]),
                          "peak": float(v[ip]), "alpha_at_peak": float(al[ip]),
                          "min": float(v.min()), "alpha_at_min": float(al[int(np.argmin(v))]),
                          "monotone_nondecreasing": bool(np.all(np.diff(v) >= -1e-9))}
    for k, v in a["nll_by_alpha"].items():
        v = np.array(v)
        out["nll"][k] = {"at_alpha1": float(v[i1]), "at_alpha_max": float(v[-1]),
                         "increase": float(v[-1] - v[i1])}
    s_of = {"vqc_s2.0_periodic": 2.0, "vqc_s1.0_periodic": 1.0, "vqc_s0.5_periodic": 0.5}
    out["alpha_where_theta_max_reaches_pi"] = {k: 1.0 / (s * xmax) for k, s in s_of.items()}
    out["arctan_arm_note"] = ("vqc_s1.0_arctan_bounded applies the C1 (s=1.0) weights to "
                              "(2/pi)arctan-mapped inputs WITHOUT retraining; its risk curve "
                              "was not recorded. Not used for any claim.")
    return out


def main():
    t0 = time.time()
    res = {"revision": "R6", "generated": time.strftime("%Y-%m-%d"),
           "inputs": ["results/revision_r5/r5_canonical.json", "results/revision_r5/r5_mechanisms.json",
                      "aura/artifacts/v6/C2_probs_canonical.npz", "aura/artifacts/v6/seeds/*_eval.npz",
                      "bench/field_audit/results/heart_qnn.json"]}
    for name, fn in [("hierarchical_seed_ci", hierarchical_seed_ci), ("heart_inference", heart_inference),
                     ("scale_drift_summary", scale_drift_summary), ("operating_points", operating_points),
                     ("dca_paired_bootstrap", dca_paired_bootstrap),
                     ("m3_product_kernel", m3_product_kernel_s05),
                     ("brats_pca10_control", brats_pca10_control), ("vector_scaling", vector_scaling)]:
        t = time.time()
        res[name] = fn()
        print(f"[{name}] {time.time() - t:.1f}s", flush=True)
        (OUT / "r6_fixes.json").write_text(json.dumps(res, indent=1))
    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "r6_fixes.json").write_text(json.dumps(res, indent=1))
    print(f"done in {res['runtime_seconds']}s")


if __name__ == "__main__":
    main()
