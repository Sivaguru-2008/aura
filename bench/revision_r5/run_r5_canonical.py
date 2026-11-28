"""Revision R5: canonical-split re-analysis + clinical-utility / stress-test upgrades.

Fixes the perm[:1600] calibration inversion found in R4 (run_a3/run_a1/run_a2) by using
only v6_confirmatory.dev_splits() (train = perm[:6400], cal = perm[6400:8000]).
No retraining: every number is computed from the on-disk C2 checkpoints.

Writes results/revision_r5/r5_canonical.json and aura/artifacts/v6/C2_probs_canonical.npz.

    python -m bench.revision_r5.run_r5_canonical            # everything
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import softmax

from aura.ml.evaluation import v6_confirmatory as v6
from aura.services.safety.calibration import expected_calibration_error, fit_temperature

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r5"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Pneumonia", "Heart Failure", "COPD", "Malignancy", "Pneumothorax"]
ARMS = ("quantum", "classical", "learnable")
MARGIN = 0.010
B = 2000
rng = np.random.default_rng(20261126)


def pnll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def tost_t(d, margin=MARGIN):
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p1 = stats.t.sf((m + margin) / se, n - 1)
    p2 = stats.t.cdf((m - margin) / se, n - 1)
    t95 = stats.t.ppf(0.975, n - 1)
    t90 = stats.t.ppf(0.95, n - 1)
    return {"mean": float(m), "se": float(se), "ci95": [float(m - t95 * se), float(m + t95 * se)],
            "ci90": [float(m - t90 * se), float(m + t90 * se)],
            "p_two_sided": float(2 * stats.t.sf(abs(m / se), n - 1)),
            "p_tost": float(max(p1, p2)), "n": int(n)}


def load_arm(arm, Xtr, Xcal):
    log = json.loads((v6.PART / f"C2_{arm}_grid.json").read_text())
    best = min(log, key=lambda r: r["best_calibration_nll"])
    fwd = v6._load_forward(v6._c2_build(arm, best["config"], Xtr.shape[1]), v6.PART / best["file"])
    return fwd, best, log


def calibrated(fwd, Xcal, ycal, X):
    T = fit_temperature(v6._logits(fwd, Xcal), ycal)
    return softmax(v6._logits(fwd, X) / T, axis=1), float(T)


def brier(P, y):
    Y = np.eye(P.shape[1])[y]
    return ((P - Y) ** 2).sum(1)


def net_benefit(p, y, thr):
    n = len(y)
    out = []
    for t in thr:
        pos = p >= t
        tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def main():
    t0 = time.time()
    Xtr, ytr, Xcal, ycal = v6.dev_splits("y_u0")
    Xte, yte = v6.test_set("y_u0")
    _, _, _, ycal1 = v6.dev_splits("y_u1")
    _, yte1 = v6.test_set("y_u1")
    res = {"split": "canonical dev_splits(): train perm[:6400], cal perm[6400:8000] (seed 7)",
           "n_test": int(len(yte))}

    fwds, P, P1, T = {}, {}, {}, {}
    for arm in ARMS:
        fwd, best, _ = load_arm(arm, Xtr, Xcal)
        fwds[arm] = (fwd, best)
        P[arm], T[arm] = calibrated(fwd, Xcal, ycal, Xte)
        # y_u1 sensitivity: same y_u0-trained checkpoints, temperature refit on y_u1 cal labels
        P1[arm], _ = calibrated(fwd, Xcal, ycal1, Xte)
    np.savez_compressed(ROOT / "aura" / "artifacts" / "v6" / "C2_probs_canonical.npz",
                        yte=yte, yte_u1=yte1, **{f"probs_{a}": P[a] for a in ARMS})

    # ---- 1. global + Table 4 class decomposition (canonical) -------------------------
    L = {a: pnll(P[a], yte) for a in ARMS}
    res["arms"] = {a: {"temperature": T[a], "nll": float(L[a].mean()),
                       "accuracy": float((P[a].argmax(1) == yte).mean()),
                       "ece": float(expected_calibration_error(P[a], yte)),
                       "brier": float(brier(P[a], yte).mean()),
                       "config": fwds[a][1]["config"]} for a in ARMS}
    present = [c for c in range(6) if np.any(yte == c)]
    table4 = {}
    for ref in ("classical", "learnable"):
        d = L["quantum"] - L[ref]
        per = {}
        for c in present:
            m = yte == c
            dc = d[m]
            boots = [rng.choice(dc, len(dc)).mean() for _ in range(B)]
            per[CLASSES[c]] = {"n": int(m.sum()), "prevalence": float(m.mean()),
                               "nll_quantum": float(L["quantum"][m].mean()),
                               "nll_ref": float(L[ref][m].mean()), "delta": float(dc.mean()),
                               "ci95_boot": [float(np.percentile(boots, 2.5)),
                                             float(np.percentile(boots, 97.5))]}
        weighted = sum(per[k]["prevalence"] * per[k]["delta"] for k in per)
        idx = {c: np.where(yte == c)[0] for c in present}
        macro_boot = []
        for _ in range(B):
            macro_boot.append(np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx.values()]))
        macro_boot = np.array(macro_boot)
        macro = float(np.mean([per[k]["delta"] for k in per]))
        se = macro_boot.std(ddof=1)
        p_tost = max(stats.norm.sf((macro + MARGIN) / se), stats.norm.cdf((macro - MARGIN) / se))
        table4[ref] = {"per_class": per, "global": tost_t(d),
                       "prevalence_weighted": float(weighted),
                       "identity_check_abs_diff": float(abs(weighted - d.mean())),
                       "macro": {"delta": macro, "se_boot": float(se),
                                 "ci95_boot": [float(np.percentile(macro_boot, 2.5)),
                                               float(np.percentile(macro_boot, 97.5))],
                                 "ci90_boot": [float(np.percentile(macro_boot, 5)),
                                               float(np.percentile(macro_boot, 95))],
                                 "p_tost_normal": float(p_tost)}}
    res["table4_canonical"] = table4

    # ---- 2. C2 under y_u1 (replaces the C1 number pasted into C2) ---------------------
    L1 = {a: pnll(P1[a], yte1) for a in ARMS}
    res["c2_y_u1"] = {"note": "y_u0-trained C2 checkpoints, temperature refit on y_u1 calibration labels",
                      "vs_poe": tost_t(L1["quantum"] - L1["classical"]),
                      "vs_gated": tost_t(L1["quantum"] - L1["learnable"])}

    # ---- 3. paired calibration contrasts ---------------------------------------------
    pc = {}
    n = len(yte)
    Bq = brier(P["quantum"], yte)
    for ref in ("classical", "learnable"):
        Br = brier(P[ref], yte)
        de, db = [], []
        for _ in range(B):
            ix = rng.integers(0, n, n)
            de.append(expected_calibration_error(P["quantum"][ix], yte[ix])
                      - expected_calibration_error(P[ref][ix], yte[ix]))
            db.append(Bq[ix].mean() - Br[ix].mean())
        pc[ref] = {"delta_ece": float(res["arms"]["quantum"]["ece"] - res["arms"][ref]["ece"]),
                   "delta_ece_ci95": [float(np.percentile(de, 2.5)), float(np.percentile(de, 97.5))],
                   "delta_brier": float(Bq.mean() - Br.mean()),
                   "delta_brier_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}
    res["paired_calibration"] = pc

    # ---- 4. per-class Brier, reliability, decision curves -----------------------------
    thr = np.round(np.arange(0.01, 0.51, 0.01), 2)
    dca, rel = {}, {}
    for c in present:
        yb = (yte == c).astype(int)
        prev = yb.mean()
        entry = {"prevalence": float(prev), "thresholds": thr.tolist(),
                 "treat_all": (prev - (1 - prev) * thr / (1 - thr)).tolist()}
        for a in ARMS:
            p = P[a][:, c]
            entry[a] = net_benefit(p, yb, thr).tolist()
            entry[f"brier_{a}"] = float(((p - yb) ** 2).mean())
            bins = np.quantile(p, np.linspace(0, 1, 11))
            bid = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
            rel.setdefault(CLASSES[c], {})[a] = {
                "mean_pred": [float(p[bid == k].mean()) for k in range(10)],
                "obs_rate": [float(yb[bid == k].mean()) for k in range(10)]}
        # paired net-benefit difference at clinically plausible thresholds
        for t in (0.05, 0.10, 0.20):
            ix_t = int(round(t * 100)) - 1
            diffs = []
            for _ in range(500):
                ix = rng.integers(0, n, n)
                diffs.append(net_benefit(P["quantum"][ix, c], yb[ix], [t])[0]
                             - net_benefit(P["classical"][ix, c], yb[ix], [t])[0])
            entry[f"dNB_q_minus_poe_at_{t}"] = {
                "delta": float(entry["quantum"][ix_t] - entry["classical"][ix_t]),
                "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        dca[CLASSES[c]] = entry
    res["decision_curves"] = dca
    res["reliability"] = rel

    # ---- 5. controlled covariate scale-drift stress test -----------------------------
    from sklearn.linear_model import LogisticRegression
    (OUT / "r5_canonical_partial.json").write_text(json.dumps(res, indent=1))
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)

    def lr_logits(X):
        full = np.full((len(X), 6), 1e-15)
        full[:, lr.classes_] = lr.predict_proba(X)
        return np.log(full)

    Tlr = fit_temperature(lr_logits(Xcal), ycal)

    def lr_probs(X):
        return softmax(lr_logits(X) / Tlr, axis=1)

    alphas = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    sd = {"alphas": alphas, "max_angle_over_pi_quantum": [], "nll": {k: [] for k in
          ("quantum", "classical", "learnable", "logistic")}}
    s_q = fwds["quantum"][1]["config"][1]
    Tq = {a: fit_temperature(v6._logits(fwds[a][0], Xcal), ycal) for a in ARMS}
    for al in alphas:
        Xs = Xte * al
        Xs[:, 7] = Xte[:, 7]
        sd["max_angle_over_pi_quantum"].append(float(s_q * Xs.max()))
        for a in ARMS:
            Pa = softmax(v6._logits(fwds[a][0], Xs) / Tq[a], axis=1)
            sd["nll"][a].append(float(pnll(Pa, yte).mean()))
        sd["nll"]["logistic"].append(float(pnll(lr_probs(Xs), yte).mean()))
    sd["note"] = ("Test covariates 1-7 multiplied by alpha (prior-risk channel untouched); models and "
                  "temperatures frozen from development. Angle = pi*s*x; cos folds at pi, sin at pi/2.")
    res["scale_drift"] = sd

    # ---- 6. equal-compute Pareto (all 108 C2 configs scored on test) ------------------
    pareto = {}
    for arm in ARMS:
        log = json.loads((v6.PART / f"C2_{arm}_grid.json").read_text())
        pts = []
        for r in log:
            fwd = v6._load_forward(v6._c2_build(arm, r["config"], Xtr.shape[1]), v6.PART / r["file"])
            Pa, _ = calibrated(fwd, Xcal, ycal, Xte)
            pts.append({"config": r["config"], "fit_seconds": r.get("fit_seconds"),
                        "cal_nll": r["best_calibration_nll"], "test_nll": float(pnll(Pa, yte).mean())})
        pareto[arm] = pts
    res["pareto_c2_grid"] = pareto

    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "r5_canonical.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("arms", "c2_y_u1", "paired_calibration")}, indent=1))
    for ref, t4 in table4.items():
        print(ref, "weighted", t4["prevalence_weighted"], "global", t4["global"]["mean"],
              "macro", t4["macro"])
    print("scale drift", sd["nll"])
    print("done in", res["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
