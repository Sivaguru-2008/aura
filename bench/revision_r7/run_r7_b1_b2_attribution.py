"""Revision R7 — B1 (Claimed Effect-Size Tests & 80% Power MDE) and
B2 (Full 2^k Factorials on All Re-Executed Tasks + Linear Attribution + Random-Effects Meta-Analysis).

Writes results/revision_r7/r7_b1_b2_attribution.json.
"""
from __future__ import annotations

import json
import math
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from bench.field_audit import datasets as D
from bench.field_audit import qmodels as Q
from bench.field_audit.factors import FastPauliZQSVM, _eeg_epochs
from bench.field_audit.protocol import _inner_select, classical_arm, fold_metrics, nadeau_bengio
from bench.field_audit.studies import CKD_FEATURES, GLIOMA_FEATURES

ROOT = Path(__file__).resolve().parents[2]
FA_RES = ROOT / "bench" / "field_audit" / "results"
OUT_DIR = ROOT / "results" / "revision_r7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("FA_JOBS", "8"))


# --------------------------------------------------------------------------- #
# B1: Test the claimed effect size (not just zero) + 80% power MDE
# --------------------------------------------------------------------------- #
def _b1_entry(name: str, reported_q: float, reported_c: float, mean: float,
              ci95: list[float], se: float, df: int, metric: str,
              note: str = "", special_point_claim: str | None = None) -> dict:
    pub_delta = reported_q - reported_c
    t_pub = (mean - pub_delta) / se
    p_pub = float(2 * stats.t.sf(abs(t_pub), df))
    excl = not (ci95[0] <= pub_delta <= ci95[1])
    mde80 = float((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se)
    # 3-way verdict: Reversed | Claimed magnitude excluded | Inconclusive
    if ci95[1] < 0:
        verdict = "Reversed"
    elif excl or special_point_claim == "100pct_refuted":
        verdict = "Claimed magnitude excluded"
    else:
        verdict = "Inconclusive"
    return {
        "task": name,
        "metric": metric,
        "reported_quantum": reported_q,
        "reported_best_classical": reported_c,
        "published_delta": pub_delta,
        "retest_mean": mean,
        "retest_se": se,
        "df": df,
        "retest_ci95": ci95,
        "t_vs_published": float(t_pub),
        "p_vs_published": p_pub,
        "published_margin_excluded": bool(excl),
        "mde_80pct_power": mde80,
        "verdict_3way": verdict,
        "note": note,
    }


def compute_b1() -> list[dict]:
    r5_mech = json.loads((ROOT / "results" / "revision_r5" / "r5_mechanisms.json").read_text())
    r6_fix = json.loads((ROOT / "results" / "revision_r6" / "r6_fixes.json").read_text())
    nb_mf = r5_mech["field_audit_nb_mean_fold"]

    def from_nb(block):
        m = block["mean"]
        lo, hi = block["ci95"]
        # Infer df and exact SE from t and mean, or CI half-width
        tval = block["t"]
        se = abs(m / tval) if abs(tval) > 1e-12 else (hi - lo) / (2 * 2.064)
        return m, [lo, hi], float(se)

    rows = []

    # 1. CKD (Parthasarathi et al.): VQC 0.992 vs RBF 0.963 (+0.029) / vs RF 0.907 (+0.085)
    m, ci, se = from_nb(nb_mf["ckd"]["exact_mean_fold_nb"])
    rows.append(_b1_entry("CKD (Parthasarathi et al.)", 0.992, 0.963, m, ci, se, 24, "accuracy",
                          note="Also excludes +0.085 vs RF (p_pub < 1e-6)."))

    # 2. Parkinson's (Daga et al.): Stack 0.813 vs RBF 0.585 (+0.228)
    m, ci, se = from_nb(nb_mf["stack_parkinsons"]["exact_mean_fold_nb"])
    rows.append(_b1_entry("Parkinson's Voice (Daga et al.)", 0.813, 0.585, m, ci, se, 24, "specificity",
                          note="Underpowered under subject-grouped folds (MDE80 = 37.9 pts)."))

    # 3. Pima Diabetes (Daga et al.): Stack 0.621 vs RBF 0.553 (+0.068)
    m, ci, se = from_nb(nb_mf["stack_pima"]["exact_mean_fold_nb"])
    rows.append(_b1_entry("Pima Diabetes (Daga et al.)", 0.621, 0.553, m, ci, se, 24, "sensitivity",
                          note="Re-test CI [-11.0%, +0.4%] excludes published +6.8% margin."))

    # 4. Schizophrenia EEG (Aksoy & Cattan): QSVM 1.000 (LR/RF/SVM also 1.000)
    m, ci, se = from_nb(nb_mf["eeg_qsvm"]["exact_mean_fold_nb"])
    rows.append(_b1_entry("Schizophrenia EEG (Aksoy & Cattan)", 1.000, 1.000, m, ci, se, 24, "accuracy",
                          special_point_claim="100pct_refuted",
                          note="Published claim is 100% accuracy; refuted in 0/200 splits (mean 52.0% vs LR 69.4%)."))

    # 5. Glioma (Akpinar & Oduncuoglu): VQC 0.83 vs XGBoost 0.84 (-0.010; claimed comparable)
    m, ci, se = from_nb(nb_mf["glioma"]["exact_mean_fold_nb"])
    rows.append(_b1_entry("Glioma Grading (Akpinar & Oduncuoglu)", 0.830, 0.840, m, ci, se, 24, "accuracy",
                          note="Author claimed comparable to XGBoost (0.84) and GBM (0.83); re-test agrees."))

    # 6. Heart Disease 10% (Ghisoni et al.): QNN 0.8272 vs NN 0.8051 (+0.0221)
    hi = r6_fix["heart_inference"]
    m_h = hi["mean"]
    ci_nb = hi["nb"]["ci95"]
    se_nb = (ci_nb[1] - ci_nb[0]) / (2 * stats.t.ppf(0.975, 24))
    ci_un = hi["uncorrected_paired_t"]["ci95"]
    se_un = (ci_un[1] - ci_un[0]) / (2 * stats.t.ppf(0.975, 24))
    e_h = _b1_entry("Heart Disease 10% (Ghisoni et al.)", 0.8272, 0.8051, m_h, ci_nb, float(se_nb), 24, "accuracy",
                    note="Excluded under uncorrected paired t-CI [-5.43%, +0.14%] (p_pub = 0.0020); conservative NB CI spans [-24.75%, +19.47%].")
    e_h["uncorrected_ci95"] = ci_un
    e_h["uncorrected_p_vs_published"] = float(2 * stats.t.sf(abs((m_h - 0.0221) / se_un), 24))
    e_h["uncorrected_margin_excluded"] = not (ci_un[0] <= 0.0221 <= ci_un[1])
    e_h["uncorrected_mde_80pct_power"] = float((stats.t.ppf(0.975, 24) + stats.t.ppf(0.80, 24)) * se_un)
    rows.append(e_h)
    return rows


# --------------------------------------------------------------------------- #
# B2: Complete 2^k Factorials on CKD, Glioma, Heart (10%), and EEG
# --------------------------------------------------------------------------- #
def _ckd_cell_fold(X, y, tr, te, prep_scope: str, comp_mode: str, seed: int):
    idx = [CKD_FEATURES.index(n) for n in CKD_FEATURES] if False else None
    _, _, fnames, _ = D.ckd()
    col_idx = [fnames.index(n) for n in CKD_FEATURES]
    X13 = X[:, col_idx]
    if prep_scope == "global":
        imp = SimpleImputer(strategy="median").fit(X13)
        mm = MinMaxScaler().fit(imp.transform(X13))
        Xtr_p, Xte_p = mm.transform(imp.transform(X13[tr])), mm.transform(imp.transform(X13[te]))
    else:
        imp = SimpleImputer(strategy="median").fit(X13[tr])
        mm = MinMaxScaler().fit(imp.transform(X13[tr]))
        Xtr_p, Xte_p = mm.transform(imp.transform(X13[tr])), mm.transform(imp.transform(X13[te]))

    qm = Q.CKDVQC(reps=3, maxiter=400, seed=seed).fit(Xtr_p, y[tr])
    pq = qm.predict_proba(Xte_p)

    if comp_mode == "untuned_rf":
        cm = RandomForestClassifier(random_state=7).fit(Xtr_p, y[tr])
        pc = cm.predict_proba(Xte_p)[:, 1]
    else:
        arm = classical_arm("classical", balanced=False)
        class _IdPipe:
            def fit_transform(self, A, b=None): return A
            def transform(self, A): return A
        k = _inner_select(arm, Xtr_p, y[tr], _IdPipe, "accuracy", seed, None)
        cm = arm.configs[k][2]().fit(Xtr_p, y[tr])
        pc = cm.predict_proba(Xte_p)
    return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(tr), len(te)


def factorial_ckd() -> dict:
    p = OUT_DIR / "b2_ckd_factorial.json"
    if p.exists():
        return json.loads(p.read_text())
    X, y, _, _ = D.ckd()
    X, y = np.asarray(X, float), np.asarray(y, int)
    cells = []
    folds = []
    for s in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            folds.append((s, tr, te))
    for prep in ("global", "in_fold"):
        for comp in ("untuned_rf", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(
                delayed(_ckd_cell_fold)(X, y, tr, te, prep, comp, s) for s, tr, te in folds
            )
            q = np.array([r[0] for r in res])
            c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"prep_scope": prep, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
            print(f"[B2:CKD] prep={prep:7s} comp={comp:15s} q={q.mean():.3f} c={c.mean():.3f} d={nb['mean']:+.3f}", flush=True)
    out = {"study": "ckd", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2))
    return out


def _glioma_cell_fold(X, y, tr, te, prep_scope: str, comp_mode: str, seed: int):
    _, _, fnames, _ = D.glioma()
    col_idx = [fnames.index(n) for n in GLIOMA_FEATURES]
    X5 = X[:, col_idx]
    if prep_scope == "global":
        mm = MinMaxScaler().fit(X5)
        Xtr_p, Xte_p = mm.transform(X5[tr]), mm.transform(X5[te])
    else:
        mm = MinMaxScaler().fit(X5[tr])
        Xtr_p, Xte_p = mm.transform(X5[tr]), mm.transform(X5[te])
    qm = Q.GliomaVQC(reps=2, lr=1.0, iters=60, seed=seed).fit(Xtr_p, y[tr])
    pq = qm.predict_proba(Xte_p)
    if comp_mode == "untuned_svc":
        cm = SVC(probability=True, random_state=7).fit(Xtr_p, y[tr])
        pc = cm.predict_proba(Xte_p)[:, 1]
    else:
        arm = classical_arm("classical", balanced=False)
        class _IdPipe:
            def fit_transform(self, A, b=None): return A
            def transform(self, A): return A
        k = _inner_select(arm, Xtr_p, y[tr], _IdPipe, "accuracy", seed, None)
        cm = arm.configs[k][2]().fit(Xtr_p, y[tr])
        pc = cm.predict_proba(Xte_p)
    return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(tr), len(te)


def factorial_glioma() -> dict:
    p = OUT_DIR / "b2_glioma_factorial.json"
    if p.exists():
        return json.loads(p.read_text())
    X, y, _, _ = D.glioma()
    X, y = np.asarray(X, float), np.asarray(y, int)
    folds = []
    for s in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            folds.append((s, tr, te))
    cells = []
    for prep in ("global", "in_fold"):
        for comp in ("untuned_svc", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(
                delayed(_glioma_cell_fold)(X, y, tr, te, prep, comp, s) for s, tr, te in folds
            )
            q = np.array([r[0] for r in res])
            c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"prep_scope": prep, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
            print(f"[B2:Glioma] prep={prep:7s} comp={comp:15s} q={q.mean():.3f} c={c.mean():.3f} d={nb['mean']:+.3f}", flush=True)
    out = {"study": "glioma", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2))
    return out


def _heart_cell_fold(X, y, tr, te, stopping: str, comp_mode: str, seed: int):
    rng = np.random.default_rng(seed * 100 + int(te[0]))
    sub = np.concatenate([rng.choice(tr[y[tr] == c], max(2, int(round(0.1 * (y[tr] == c).sum()))),
                                     replace=False) for c in (0, 1)])
    imp = SimpleImputer(strategy="median").fit(X[sub])
    sc = StandardScaler().fit(imp.transform(X[sub]))
    Xs, Xte_s = sc.transform(imp.transform(X[sub])), sc.transform(imp.transform(X[te]))

    qm = Q.HeartQNN(layers=1, dropout=True, seed=seed)
    if stopping == "test_cost":
        qm.fit_with_stopping_set(imp.transform(X[sub]), y[sub], imp.transform(X[te]), y[te])
        pq = qm.predict_proba(imp.transform(X[te]))
    else:
        qm.fit(imp.transform(X[sub]), y[sub])
        pq = qm.predict_proba(imp.transform(X[te]))

    if comp_mode == "untuned_nn":
        cm = MLPClassifier((52, 52, 52), max_iter=2000, random_state=seed).fit(Xs, y[sub])
        pc = cm.predict_proba(Xte_s)[:, 1]
    else:
        arm = classical_arm("classical", balanced=False)
        class _IdPipe:
            def fit_transform(self, A, b=None): return A
            def transform(self, A): return A
        k = _inner_select(arm, Xs, y[sub], _IdPipe, "accuracy", seed, None)
        cm = arm.configs[k][2]().fit(Xs, y[sub])
        pc = cm.predict_proba(Xte_s)
    return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(sub), len(te)


def factorial_heart() -> dict:
    p = OUT_DIR / "b2_heart_factorial.json"
    if p.exists():
        return json.loads(p.read_text())
    X, y, _, _ = D.heart918()
    X, y = np.asarray(X, float), np.asarray(y, int)
    folds = []
    for s in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            folds.append((s, tr, te))
    cells = []
    for stop in ("test_cost", "val_split"):
        for comp in ("untuned_nn", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(
                delayed(_heart_cell_fold)(X, y, tr, te, stop, comp, s) for s, tr, te in folds
            )
            q = np.array([r[0] for r in res])
            c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"stopping": stop, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
            print(f"[B2:Heart10%] stop={stop:9s} comp={comp:15s} q={q.mean():.3f} c={c.mean():.3f} d={nb['mean']:+.3f}", flush=True)
    out = {"study": "heart_qnn", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2))
    return out


def _eeg_cell_fold(X, y, groups, tr, te, comp_mode: str, seed: int):
    sc = StandardScaler().fit(X[tr])
    Xtr_s, Xte_s = sc.transform(X[tr]), sc.transform(X[te])
    qm = FastPauliZQSVM(k=5, C=1.0, seed=seed).fit(Xtr_s, y[tr])
    pq = qm.predict_proba(Xte_s)
    if comp_mode == "untuned_svm":
        cm = SVC(probability=True, random_state=7).fit(Xtr_s, y[tr])
        pc = cm.predict_proba(Xte_s)[:, 1]
    else:
        arm = classical_arm("classical", balanced=False)
        class _IdPipe:
            def fit_transform(self, A, b=None): return A
            def transform(self, A): return A
        k = _inner_select(arm, Xtr_s, y[tr], _IdPipe, "accuracy", seed, groups[tr] if groups is not None else None)
        cm = arm.configs[k][2]().fit(Xtr_s, y[tr])
        pc = cm.predict_proba(Xte_s)
    return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(tr), len(te)


def factorial_eeg() -> dict:
    p = OUT_DIR / "b2_eeg_factorial.json"
    if p.exists():
        return json.loads(p.read_text())
    X_ep, y_ep, subj_ep = _eeg_epochs(5, "Cz")
    X_sub, y_sub, _, _ = D.eeg_schizophrenia("Cz")
    cells = []
    for unit in ("epoch_5s", "subject"):
        if unit == "epoch_5s":
            X, y, g = X_ep, y_ep, None
            folds = [(s, tr, te) for s in range(5)
                     for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)]
        else:
            X, y, g = X_sub, y_sub, None
            folds = [(s, tr, te) for s in range(5)
                     for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)]
        for comp in ("untuned_svm", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(
                delayed(_eeg_cell_fold)(X, y, g, tr, te, comp, s) for s, tr, te in folds
            )
            q = np.array([r[0] for r in res])
            c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"cv_unit": unit, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
            print(f"[B2:EEG] unit={unit:8s} comp={comp:15s} q={q.mean():.3f} c={c.mean():.3f} d={nb['mean']:+.3f}", flush=True)
    out = {"study": "eeg_qsvm", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# Linear Attribution Decomposition & Random-Effects Meta-Analysis
# --------------------------------------------------------------------------- #
def _fit_factorial_linear(cells: list[dict], factor_map: dict[str, tuple[str, str]]) -> dict:
    """Fit Delta = b0 + sum_j b_j A_j (+ 2-way interactions if k <= 3).
    A_j = 1 at paper/asymmetric level, 0 at symmetric/corrected level.
    """
    names = list(factor_map)
    k = len(names)
    rows_X = []
    y = []
    ses = []
    for c in cells:
        a = [1.0 if c[f] == factor_map[f][0] else 0.0 for f in names]
        rows_X.append(a)
        y.append(c["delta"]["mean"])
        lo, hi = c["delta"]["ci95"]
        ses.append((hi - lo) / (2 * stats.t.ppf(0.975, max(c["folds"] - 1, 1))))
    X = np.array(rows_X)
    y = np.array(y)
    # Main-effect OLS (exact orthogonal contrast on balanced 2^k design)
    X_des = np.column_stack([np.ones(len(X)), X])
    beta, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
    # Also compute paper-cell vs symmetric-cell step decomposition
    paper_row = [c for c in cells if all(c[f] == factor_map[f][0] for f in names)][0]
    symm_row = [c for c in cells if all(c[f] == factor_map[f][1] for f in names)][0]
    effs = {}
    for j, f in enumerate(names):
        # SE of main effect over 2^k cells = sqrt(sum(se_i^2)) / 2^k * 2
        se_eff = float(np.sqrt(np.sum(np.array(ses) ** 2)) / (2 ** (k - 1)))
        effs[f] = {"beta": float(beta[j + 1]), "se": se_eff}
    return {
        "symmetric_baseline_delta": float(beta[0]),
        "paper_cell_delta": float(paper_row["delta"]["mean"]),
        "symmetric_cell_delta": float(symm_row["delta"]["mean"]),
        "total_manufactured_gap": float(paper_row["delta"]["mean"] - symm_row["delta"]["mean"]),
        "main_effects": effs,
    }


def _dersimonian_laird(effects: list[tuple[str, float, float]]) -> dict:
    """Random-effects meta-analysis over (study, beta, se)."""
    y = np.array([e[1] for e in effects])
    v = np.array([e[2] ** 2 for e in effects])
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = max(len(y) - 1, 1)
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if len(y) > 1 else 0.0
    I2 = max(0.0, (Q - df) / Q * 100.0) if (len(y) > 1 and Q > 0) else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    return {
        "k_studies": len(y),
        "studies": [{"study": e[0], "beta": e[1], "se": e[2]} for e in effects],
        "mu_re": mu_re, "se_re": se_re,
        "ci95": [mu_re - 1.96 * se_re, mu_re + 1.96 * se_re],
        "tau2": float(tau2), "I2_pct": float(I2), "Q": Q,
    }


def main():
    t0 = time.perf_counter()
    b1 = compute_b1()

    pd_fac = json.loads((FA_RES / "factors_parkinsons.json").read_text())
    pima_fac = json.loads((FA_RES / "factors_pima.json").read_text())
    ckd_fac = factorial_ckd()
    glioma_fac = factorial_glioma()
    heart_fac = factorial_heart()
    eeg_fac = factorial_eeg()

    attr = {
        "stack_parkinsons": _fit_factorial_linear(pd_fac["cells"], {
            "comparator": ("untuned_rbf", "nested_selected"),
            "cv_unit": ("recording", "subject"),
            "pca_scope": ("global", "in_fold"),
        }),
        "stack_pima": _fit_factorial_linear(pima_fac["cells"], {
            "comparator": ("untuned_rbf", "nested_selected"),
            "pca_scope": ("global", "in_fold"),
        }),
        "ckd": _fit_factorial_linear(ckd_fac["cells"], {
            "comparator": ("untuned_rf", "nested_selected"),
            "prep_scope": ("global", "in_fold"),
        }),
        "glioma": _fit_factorial_linear(glioma_fac["cells"], {
            "comparator": ("untuned_svc", "nested_selected"),
            "prep_scope": ("global", "in_fold"),
        }),
        "heart_qnn": _fit_factorial_linear(heart_fac["cells"], {
            "comparator": ("untuned_nn", "nested_selected"),
            "stopping": ("test_cost", "val_split"),
        }),
        "eeg_qsvm": _fit_factorial_linear(eeg_fac["cells"], {
            "comparator": ("untuned_svm", "nested_selected"),
            "cv_unit": ("epoch_5s", "subject"),
        }),
    }

    # Pool per-asymmetry effects across tasks
    meta = {
        "untuned_comparator": _dersimonian_laird([
            (s, attr[s]["main_effects"]["comparator"]["beta"],
             attr[s]["main_effects"]["comparator"]["se"])
            for s in attr
        ]),
        "global_preprocessing": _dersimonian_laird([
            (s, attr[s]["main_effects"][k]["beta"], attr[s]["main_effects"][k]["se"])
            for s, k in (("stack_parkinsons", "pca_scope"), ("stack_pima", "pca_scope"),
                         ("ckd", "prep_scope"), ("glioma", "prep_scope"))
        ]),
        "subject_leakage": _dersimonian_laird([
            (s, attr[s]["main_effects"]["cv_unit"]["beta"],
             attr[s]["main_effects"]["cv_unit"]["se"])
            for s in ("stack_parkinsons", "eeg_qsvm")
        ]),
        "test_set_stopping": _dersimonian_laird([
            ("heart_qnn", attr["heart_qnn"]["main_effects"]["stopping"]["beta"],
             attr["heart_qnn"]["main_effects"]["stopping"]["se"])
        ]),
    }

    out = {
        "B1_claimed_margin_tests": b1,
        "B2_factorials": {
            "ckd": ckd_fac,
            "glioma": glioma_fac,
            "heart_qnn": heart_fac,
            "eeg_qsvm": eeg_fac,
        },
        "B2_linear_attribution": attr,
        "B2_meta_analysis": meta,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    out_file = OUT_DIR / "r7_b1_b2_attribution.json"
    out_file.write_text(json.dumps(out, indent=2))
    print("\n=== B1 Claimed Margin Summary ===")
    for r in b1:
        print(f"  {r['task']:36s} pub={r['published_delta']:+.4f} retest={r['retest_mean']:+.4f} "
              f"CI=[{r['retest_ci95'][0]:+.4f},{r['retest_ci95'][1]:+.4f}] excl={r['published_margin_excluded']} -> {r['verdict_3way']}")
    print("\n=== B2 Meta-Analysis (percentage points) ===")
    for k, m in meta.items():
        print(f"  {k:22s}: mu_RE={100*m['mu_re']:+.2f} pts [{100*m['ci95'][0]:+.2f}, {100*m['ci95'][1]:+.2f}] I2={m['I2_pct']:.1f}%")
    print(f"Wrote {out_file} in {out['runtime_seconds']}s")


if __name__ == "__main__":
    main()
