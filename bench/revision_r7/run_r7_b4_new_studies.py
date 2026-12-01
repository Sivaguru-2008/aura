"""Revision R7 — B4 Audit Expansion: Re-execute 4 Additional Clinical QML Tasks (Tasks 7-10).

1. tudisco_heart_failure: Tudisco et al. (IEEE IJCNN 2025 / arXiv:2505.20804),
   UCI Heart Failure Clinical Records (n=299, DEATH_EVENT), QNN vs classical.
2. tudisco_diabetes: Tudisco et al. (IEEE IJCNN 2025 / arXiv:2505.20804),
   Pima Diabetes (n=768), class-weighted ZFeatureMap QSVM vs classical.
3. li_pd_telemon: Li et al. (Sci Rep 2026;16:32849),
   UCI Parkinson's Telemonitoring (n=5,875 recordings, 42 subjects), 6q VQC vs XGBoost.
4. abdulsalam_cleveland: Abdulsalam et al. (IASC 2023;36:761-779),
   UCI Cleveland Heart Disease (n=303), 5q QSVC + Bagging-QSVC vs SVC/ANN.

Runs author-protocol reproduction, 5x5 symmetric nested CV (Nadeau-Bengio),
B1 claimed-margin test + MDE80, and B2 2^k factorials for each task.
Writes results/revision_r7/r7_b4_new_studies.json.
"""
from __future__ import annotations

import json
import math
import os
import time
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from bench.field_audit import datasets as D
from bench.field_audit import qsim
from bench.field_audit.protocol import (
    Arm,
    SklearnModel,
    _inner_select,
    classical_arm,
    fold_metrics,
    nadeau_bengio,
    run_symmetric,
    verdict,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "bench" / "field_audit" / "data"
OUT_DIR = ROOT / "results" / "revision_r7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("FA_JOBS", "6"))


# --------------------------------------------------------------------------- #
# Dataset loaders
# --------------------------------------------------------------------------- #
def load_hf_519():
    with zipfile.ZipFile(DATA_DIR / "heart_failure_519.zip") as z:
        df = pd.read_csv(z.open("heart_failure_clinical_records_dataset.csv"))
    y = df["DEATH_EVENT"].to_numpy(dtype=int)
    X = df.drop(columns=["DEATH_EVENT"]).to_numpy(dtype=float)
    return X, y, None, {"n": len(y), "p": X.shape[1], "pos_rate": float(y.mean())}


def load_pd_telemon():
    with zipfile.ZipFile(DATA_DIR / "pd_telemon_189.zip") as z:
        df = pd.read_csv(z.open("parkinsons_updrs.data"))
    groups = df["subject#"].to_numpy(dtype=int)
    # Binarize total_UPDRS at cohort median (high vs low severity)
    y = (df["total_UPDRS"].to_numpy(dtype=float) >= df["total_UPDRS"].median()).astype(int)
    drop_cols = ["subject#", "motor_UPDRS", "total_UPDRS"]
    feat_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feat_cols].to_numpy(dtype=float)
    return X, y, groups, {"n": len(y), "p": X.shape[1], "subjects": int(len(np.unique(groups))),
                          "features": feat_cols}


def load_cleveland():
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
    df = pd.read_csv(DATA_DIR / "cleveland_heart.data", names=cols, na_values="?")
    y = (df["num"].to_numpy(dtype=float) > 0).astype(int)
    X = df.drop(columns=["num"]).to_numpy(dtype=float)
    return X, y, None, {"n": len(y), "p": X.shape[1], "pos_rate": float(y.mean()),
                        "features": cols[:-1]}


# --------------------------------------------------------------------------- #
# Quantum models for Tasks 7-10
# --------------------------------------------------------------------------- #
class ReupAngleQNN:
    """Tudisco et al. (2025) QNN: PCA-k -> (-1,1), angle encoding + Strongly/Basic
    entangling variational circuit with optional data re-uploading, class-weighted BCE."""

    def __init__(self, k=4, layers=2, reup=True, lr=0.03, epochs=60, seed=7):
        self.k, self.layers, self.reup, self.lr, self.epochs, self.seed = k, layers, reup, lr, epochs, seed

    def _p1(self, theta, A):
        n = A.shape[1]
        s = qsim.State.zeros(A.shape[0], n)
        idx = 0
        for l in range(self.layers):
            if l == 0 or self.reup:
                for q in range(n):
                    s.ry(q, math.pi * A[:, q])
            for q in range(n):
                s.ry(q, theta[idx]); s.rz(q, theta[idx + 1]); idx += 2
            for q in range(n):
                s.cx(q, (q + 1) % n)
        # Softmax over 2-qubit or Z0 readout -> P(class 1)
        return (1.0 - s.expval_z(0)) / 2.0

    def fit(self, X, y):
        torch.set_num_threads(1)
        self.pca = PCA(min(self.k, X.shape[1]), random_state=self.seed).fit(X)
        Z = self.pca.transform(X)
        self.mm = MinMaxScaler((-1.0, 1.0)).fit(Z)
        A = torch.tensor(self.mm.transform(Z), dtype=qsim.RDTYPE)
        yt = torch.tensor(y, dtype=qsim.RDTYPE)
        w1 = float((y == 0).sum() / max((y == 1).sum(), 1))
        wt = torch.where(yt > 0.5, w1, 1.0)
        torch.manual_seed(self.seed)
        n = A.shape[1]
        theta = torch.nn.Parameter(0.1 * torch.randn(2 * n * self.layers, dtype=qsim.RDTYPE))
        opt = torch.optim.Adam([theta], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            p = self._p1(theta, A).clamp(1e-7, 1 - 1e-7)
            loss = -(wt * (yt * torch.log(p) + (1 - yt) * torch.log(1 - p))).mean()
            loss.backward()
            opt.step()
        self.theta = theta.detach()
        return self

    def predict_proba(self, X):
        Z = self.pca.transform(X)
        A = torch.tensor(np.clip(self.mm.transform(Z), -1.0, 1.0), dtype=qsim.RDTYPE)
        with torch.no_grad():
            return self._p1(self.theta, A).numpy()


class TudiscoZFeatureQSVM:
    """Tudisco et al. (2025) QSVM: PCA-k -> (-1,1), Z/ZZ/Angle kernel, class-weighted SVC."""

    def __init__(self, k=6, pauli="Z", reps=2, C=1.0, seed=7):
        self.k, self.pauli, self.reps, self.C, self.seed = k, pauli, reps, C, seed

    def _states(self, X):
        Z = self.pca.transform(X)
        A = np.clip(self.mm.transform(Z), -1.0, 1.0)
        if self.pauli == "Angle":
            s = qsim.State.zeros(A.shape[0], A.shape[1])
            for q in range(A.shape[1]):
                s.ry(q, math.pi * A[:, q])
            return s
        return qsim.pauli_feature_map_single(A, self.pauli, reps=self.reps)

    def fit(self, X, y):
        self.pca = PCA(min(self.k, X.shape[1]), random_state=self.seed).fit(X)
        self.mm = MinMaxScaler((-1.0, 1.0)).fit(self.pca.transform(X))
        self.S_tr = self._states(X)
        K = qsim.fidelity_kernel(self.S_tr, self.S_tr)
        self.svm = SVC(kernel="precomputed", C=self.C, class_weight="balanced",
                       probability=True, random_state=self.seed).fit(K, y)
        return self

    def predict_proba(self, X):
        K = qsim.fidelity_kernel(self._states(X), self.S_tr)
        return self.svm.predict_proba(K)[:, 1]


class LiParkinsonVQC:
    """Li et al. (Sci Rep 2026) 6-qubit ZZFeatureMap(reps=1) + EfficientSU2(reps=1)."""

    def __init__(self, k=6, reps=1, lr=0.05, epochs=60, seed=7):
        self.k, self.reps, self.lr, self.epochs, self.seed = k, reps, lr, epochs, seed

    def _states(self, A):
        s = qsim.zz_feature_map(A, reps=1, entanglement="linear")
        return s

    def _p1(self, theta, A):
        n = A.shape[1]
        s = self._states(A)
        idx = 0
        for _ in range(self.reps):
            for q in range(n):
                s.ry(q, theta[idx]); s.rz(q, theta[idx + 1]); idx += 2
            for q in range(n - 1):
                s.cx(q, q + 1)
        return (1.0 - s.expval_z(n - 1)) / 2.0

    def fit(self, X, y):
        torch.set_num_threads(1)
        # Select top-k features by RF/GB importance inside training fold
        imp = RandomForestClassifier(50, random_state=self.seed).fit(X, y).feature_importances_
        self.cols = np.argsort(-imp)[:self.k]
        self.mm = MinMaxScaler((0.0, 1.0)).fit(X[:, self.cols])
        A = self.mm.transform(X[:, self.cols])
        yt = torch.tensor(y, dtype=qsim.RDTYPE)
        torch.manual_seed(self.seed)
        theta = torch.nn.Parameter(0.1 * torch.randn(2 * self.k * self.reps, dtype=qsim.RDTYPE))
        opt = torch.optim.Adam([theta], lr=self.lr)
        # Subsample up to 600 training rows per step for tractable VQC gradient if huge
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            ix = rng.choice(len(A), min(400, len(A)), replace=False)
            opt.zero_grad()
            p = self._p1(theta, A[ix]).clamp(1e-7, 1 - 1e-7)
            loss = -(yt[ix] * torch.log(p) + (1 - yt[ix]) * torch.log(1 - p)).mean()
            loss.backward()
            opt.step()
        self.theta = theta.detach()
        return self

    def predict_proba(self, X):
        A = np.clip(self.mm.transform(X[:, self.cols]), 0.0, 1.0)
        with torch.no_grad():
            return self._p1(self.theta, A).numpy()


class AbdulsalamClevelandQSVC:
    """Abdulsalam et al. (IASC 2023) 5-qubit QSVC / Bagging-QSVC on RFE-5 features."""

    def __init__(self, pauli="ZZ", reps=2, C=1.0, bagging=1, use_rfe=True, seed=7):
        self.pauli, self.reps, self.C, self.bagging, self.use_rfe, self.seed = (
            pauli, reps, C, bagging, use_rfe, seed
        )

    def _transform(self, X):
        Xs = self.mm.transform(X)
        return np.clip(Xs[:, self.sel_idx], -1.0, 1.0)

    def _states(self, A):
        return qsim.pauli_feature_map_single(A, self.pauli, reps=self.reps)

    def fit(self, X, y):
        self.mm = MinMaxScaler((0.0, math.pi)).fit(X)
        Xs = self.mm.transform(X)
        if self.use_rfe:
            rfe = RFE(LogisticRegression(max_iter=1000, random_state=self.seed), n_features_to_select=5).fit(Xs, y)
            self.sel_idx = np.where(rfe.support_)[0]
        else:
            # Paper's named top-5 features: cp(2), exang(8), slope(10), ca(11), thal(12)
            self.sel_idx = np.array([2, 8, 10, 11, 12], dtype=int)
        A = self._transform(X)
        self.S_tr = self._states(A)
        K = qsim.fidelity_kernel(self.S_tr, self.S_tr)
        if self.bagging <= 1:
            self.clf = SVC(kernel="precomputed", C=self.C, probability=True, random_state=self.seed).fit(K, y)
        else:
            # Bagging bootstrap QSVC ensembles over precomputed kernel rows
            rng = np.random.default_rng(self.seed)
            self.models = []
            for b in range(self.bagging):
                idx = rng.choice(len(y), len(y), replace=True)
                Kb = K[np.ix_(idx, idx)]
                m = SVC(kernel="precomputed", C=self.C, probability=True, random_state=self.seed + b).fit(Kb, y[idx])
                self.models.append((idx, m))
        return self

    def predict_proba(self, X):
        K_te = qsim.fidelity_kernel(self._states(self._transform(X)), self.S_tr)
        if self.bagging <= 1:
            return self.clf.predict_proba(K_te)[:, 1]
        probs = [m.predict_proba(K_te[:, idx])[:, 1] for idx, m in self.models]
        return np.mean(probs, axis=0)


def _grid(cls, **axes):
    out = [{}]
    for k, vs in axes.items():
        out = [dict(o, **{k: v}) for o in out for v in vs]
    return [(cls.__name__, p, (lambda p=p: cls(**p))) for p in out]


# --------------------------------------------------------------------------- #
# Factorials for Tasks 7-10 (B2 expansion)
# --------------------------------------------------------------------------- #
def run_factorial_tudisco(which: str) -> dict:
    if which == "hf":
        X, y, _, _ = load_hf_519()
        q_maker = lambda: ReupAngleQNN(k=5, layers=4, reup=True, lr=0.03, epochs=50, seed=7)
        c_untuned = lambda: SVC(kernel="poly", class_weight="balanced", probability=True, random_state=7)
    else:
        X, y, _, _ = D.pima()
        q_maker = lambda: TudiscoZFeatureQSVM(k=6, pauli="Z", reps=2, C=1.0, seed=7)
        c_untuned = lambda: SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=7)

    folds = [(s, tr, te) for s in range(5) for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)]

    def one(tr, te, prep_scope, comp_mode, s):
        if prep_scope == "global":
            sc = StandardScaler().fit(X)
        else:
            sc = StandardScaler().fit(X[tr])
        Xtr_s, Xte_s = sc.transform(X[tr]), sc.transform(X[te])
        qm = q_maker().fit(Xtr_s, y[tr])
        pq = qm.predict_proba(Xte_s)
        if comp_mode == "untuned":
            cm = c_untuned().fit(Xtr_s, y[tr])
            pc = cm.predict_proba(Xte_s)[:, 1]
        else:
            arm = classical_arm("classical", balanced=True)
            class _Id:
                def fit_transform(self, A, b=None): return A
                def transform(self, A): return A
            k = _inner_select(arm, Xtr_s, y[tr], _Id, "f1", s, None)
            pc = arm.configs[k][2]().fit(Xtr_s, y[tr]).predict_proba(Xte_s)
        return float(f1_score(y[te], pq >= 0.5)), float(f1_score(y[te], pc >= 0.5)), len(tr), len(te)

    cells = []
    for prep in ("global", "in_fold"):
        for comp in ("untuned", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one)(tr, te, prep, comp, s) for s, tr, te in folds)
            q = np.array([r[0] for r in res]); c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"prep_scope": prep, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
    return {"study": f"tudisco_{which}", "metric": "f1", "cells": cells}


def run_factorial_li_pd() -> dict:
    X, y, groups, _ = load_pd_telemon()

    def one(tr, te, cv_unit, comp_mode, s):
        sc = StandardScaler().fit(X[tr])
        Xtr_s, Xte_s = sc.transform(X[tr]), sc.transform(X[te])
        qm = LiParkinsonVQC(k=6, reps=1, lr=0.05, epochs=40, seed=s).fit(Xtr_s, y[tr])
        pq = qm.predict_proba(Xte_s)
        if comp_mode == "untuned":
            cm = LogisticRegression(max_iter=2000).fit(Xtr_s, y[tr])
            pc = cm.predict_proba(Xte_s)[:, 1]
        else:
            arm = classical_arm("classical", balanced=False)
            class _Id:
                def fit_transform(self, A, b=None): return A
                def transform(self, A): return A
            g_tr = groups[tr] if cv_unit == "subject" else None
            k = _inner_select(arm, Xtr_s, y[tr], _Id, "accuracy", s, g_tr)
            pc = arm.configs[k][2]().fit(Xtr_s, y[tr]).predict_proba(Xte_s)
        return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(tr), len(te)

    cells = []
    for unit in ("recording", "subject"):
        if unit == "recording":
            folds = [(s, tr, te) for s in range(5) for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)]
        else:
            folds = [(s, tr, te) for s in range(5) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups)]
        for comp in ("untuned", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one)(tr, te, unit, comp, s) for s, tr, te in folds)
            q = np.array([r[0] for r in res]); c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"cv_unit": unit, "comparator": comp,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c.mean()),
                          "delta": nb, "folds": len(res)})
    return {"study": "li_pd_telemon", "metric": "accuracy", "cells": cells}


def run_factorial_abdulsalam() -> dict:
    X, y, _, _ = load_cleveland()
    folds = [(s, tr, te) for s in range(5) for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)]

    def one(tr, te, prep_scope, comp_mode, s):
        if prep_scope == "global":
            imp = SimpleImputer(strategy="median").fit(X)
            mm = MinMaxScaler((0.0, math.pi)).fit(imp.transform(X))
            Xg = mm.transform(imp.transform(X))
            rfe = RFE(LogisticRegression(max_iter=1000, random_state=7), n_features_to_select=5).fit(Xg, y)
            idx5 = np.where(rfe.support_)[0]
            Xtr_p, Xte_p = Xg[tr][:, idx5], Xg[te][:, idx5]
            qm = AbdulsalamClevelandQSVC(pauli="ZZ", reps=2, C=1.0, bagging=15, use_rfe=False, seed=s)
            # Bypass internal RFE since global RFE-5 already sliced; fit ZZ kernel on 5 cols
            S_tr = qsim.pauli_feature_map_single(Xtr_p, "ZZ", reps=2)
            K = qsim.fidelity_kernel(S_tr, S_tr)
            rng = np.random.default_rng(s)
            preds = []
            S_te = qsim.pauli_feature_map_single(Xte_p, "ZZ", reps=2)
            K_te = qsim.fidelity_kernel(S_te, S_tr)
            for b in range(15):
                bi = rng.choice(len(tr), len(tr), replace=True)
                m = SVC(kernel="precomputed", C=1.0, probability=True, random_state=s + b).fit(K[np.ix_(bi, bi)], y[tr][bi])
                preds.append(m.predict_proba(K_te[:, bi])[:, 1])
            pq = np.mean(preds, axis=0)
            Xtr_c, Xte_c = Xg[tr], Xg[te]
        else:
            imp = SimpleImputer(strategy="median").fit(X[tr])
            sc = StandardScaler().fit(imp.transform(X[tr]))
            Xtr_c, Xte_c = sc.transform(imp.transform(X[tr])), sc.transform(imp.transform(X[te]))
            qm = AbdulsalamClevelandQSVC(pauli="ZZ", reps=2, C=1.0, bagging=15, use_rfe=True, seed=s).fit(Xtr_c, y[tr])
            pq = qm.predict_proba(Xte_c)

        if comp_mode == "untuned":
            cm = SVC(probability=True, random_state=7).fit(Xtr_c, y[tr])
            pc = cm.predict_proba(Xte_c)[:, 1]
        else:
            arm = classical_arm("classical", balanced=False)
            class _Id:
                def fit_transform(self, A, b=None): return A
                def transform(self, A): return A
            k = _inner_select(arm, Xtr_c, y[tr], _Id, "accuracy", s, None)
            pc = arm.configs[k][2]().fit(Xtr_c, y[tr]).predict_proba(Xte_c)
        return float(accuracy_score(y[te], pq >= 0.5)), float(accuracy_score(y[te], pc >= 0.5)), len(tr), len(te)

    cells = []
    for prep in ("global", "in_fold"):
        for comp in ("untuned", "nested_selected"):
            res = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one)(tr, te, prep, comp, s) for s, tr, te in folds)
            q = np.array([r[0] for r in res]); c = np.array([r[1] for r in res])
            nb = nadeau_bengio(q - c, np.mean([r[2] for r in res]), np.mean([r[3] for r in res]))
            cells.append({"prep_scope": prep, "comparator": comp, "quantum_mean": float(q.mean()),
                          "comparator_mean": float(c.mean()), "delta": nb, "folds": len(res)})
    return {"study": "abdulsalam_cleveland", "metric": "accuracy", "cells": cells}


# --------------------------------------------------------------------------- #
# Main execution of Tasks 7-10
# --------------------------------------------------------------------------- #
def b1_stats(name, pub_q, pub_c, vdict, metric):
    d = vdict["difference_quantum_minus_classical"]
    m, ci, tval = d["mean"], d["ci95"], d["t"]
    se = abs(m / tval) if abs(tval) > 1e-12 else (ci[1] - ci[0]) / (2 * stats.t.ppf(0.975, 24))
    pub_delta = pub_q - pub_c
    t_pub = (m - pub_delta) / se
    p_pub = float(2 * stats.t.sf(abs(t_pub), 24))
    excl = not (ci[0] <= pub_delta <= ci[1])
    mde80 = float((stats.t.ppf(0.975, 24) + stats.t.ppf(0.80, 24)) * se)
    if ci[1] < 0:
        v3 = "Reversed"
    elif excl:
        v3 = "Claimed magnitude excluded"
    else:
        v3 = "Inconclusive"
    return {
        "task": name, "metric": metric,
        "reported_quantum": pub_q, "reported_best_classical": pub_c,
        "published_delta": pub_delta, "retest_mean": m, "retest_ci95": ci,
        "p_two_sided": d["p"], "p_vs_published": p_pub,
        "published_margin_excluded": bool(excl),
        "mde_80pct_power": mde80, "verdict_3way": v3,
    }


def main():
    t0 = time.perf_counter()
    results = {}

    # Task 7: Tudisco Heart Failure (F1 primary)
    X, y, g, m = load_hf_519()
    q7 = _grid(ReupAngleQNN, k=(2, 3, 4, 5), layers=(2, 4), reup=(True, False), lr=(0.01, 0.03))
    c7 = classical_arm("classical", balanced=True)
    n7 = Arm("named", [("svm_poly", {}, lambda: SklearnModel(lambda: SVC(kernel="poly", class_weight="balanced", probability=True, random_state=7)))])
    r7 = run_symmetric(X, y, arms=[Arm("quantum", q7), c7, n7],
                       pipeline_factory=lambda: make_pipeline(StandardScaler()),
                       primary="f1", groups=None, n_jobs=N_JOBS)
    v7 = verdict(r7)
    results["tudisco_heart_failure"] = {
        "pmid_or_id": "arXiv:2505.20804 (IJCNN 2025)", "data": m,
        "symmetric": v7,
        "b1": b1_stats("Heart Failure (Tudisco et al.)", 0.42, 0.40, v7, "f1"),
        "factorial": run_factorial_tudisco("hf"),
    }
    print("[Task 7 HF]", results["tudisco_heart_failure"]["b1"], flush=True)

    # Task 8: Tudisco Diabetes QSVM (F1 primary; recall secondary)
    X, y, _, m = D.pima()
    q8 = _grid(TudiscoZFeatureQSVM, k=(3, 4, 6), pauli=("Z", "ZZ", "Angle"), reps=(1, 2), C=(0.1, 1.0))[:16]
    c8 = classical_arm("classical", balanced=True)
    n8 = Arm("named", [("svm_rbf", {}, lambda: SklearnModel(lambda: SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=7)))])
    r8 = run_symmetric(X, y, arms=[Arm("quantum", q8), c8, n8],
                       pipeline_factory=lambda: make_pipeline(StandardScaler()),
                       primary="f1", groups=None, n_jobs=N_JOBS)
    v8 = verdict(r8)
    results["tudisco_diabetes"] = {
        "pmid_or_id": "arXiv:2505.20804 (IJCNN 2025)", "data": m,
        "symmetric": v8,
        "b1": b1_stats("Diabetes QSVM (Tudisco et al.)", 0.723, 0.715, v8, "f1"),
        "factorial": run_factorial_tudisco("pima"),
    }
    print("[Task 8 Diabetes QSVM]", results["tudisco_diabetes"]["b1"], flush=True)

    # Task 9: Li et al. Sci Rep 2026 Parkinson's Telemonitoring (subject-grouped!)
    X, y, groups, m = load_pd_telemon()
    q9 = _grid(LiParkinsonVQC, k=(4, 6), reps=(1, 2), lr=(0.03, 0.05), epochs=(40, 60))
    c9 = classical_arm("classical", balanced=False)
    n9 = Arm("named", [("hist_gb", {}, lambda: SklearnModel(lambda: HistGradientBoostingClassifier(max_depth=4, random_state=7)))])
    r9 = run_symmetric(X, y, arms=[Arm("quantum", q9), c9, n9],
                       pipeline_factory=lambda: make_pipeline(StandardScaler()),
                       primary="accuracy", groups=groups, n_jobs=N_JOBS)
    v9 = verdict(r9)
    results["li_pd_telemon"] = {
        "pmid_or_id": "doi:10.1038/s41598-026-62606-z (Sci Rep 2026)", "data": m,
        "symmetric": v9,
        "b1": b1_stats("Parkinson's Telemonitoring (Li et al.)", 0.931, 0.919, v9, "accuracy"),
        "factorial": run_factorial_li_pd(),
    }
    print("[Task 9 Li PD Telemon]", results["li_pd_telemon"]["b1"], flush=True)

    # Task 10: Abdulsalam et al. (IASC 2023) UCI Cleveland Heart Disease (Bagging-QSVC 90.16% vs SVC/ANN 85.24%)
    X, y, _, m = load_cleveland()
    q10 = _grid(AbdulsalamClevelandQSVC, pauli=("Z", "ZZ"), reps=(1, 2), C=(0.1, 1.0, 10.0), bagging=(1, 15))
    c10 = classical_arm("classical", balanced=False)
    n10 = Arm("named", [("svm_rbf", {}, lambda: SklearnModel(lambda: SVC(probability=True, random_state=7)))])
    r10 = run_symmetric(X, y, arms=[Arm("quantum", q10), c10, n10],
                        pipeline_factory=lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                        primary="accuracy", groups=None, n_jobs=N_JOBS)
    v10 = verdict(r10)
    results["abdulsalam_cleveland"] = {
        "pmid_or_id": "doi:10.32604/iasc.2023.032262 (IASC 2023)", "data": m,
        "symmetric": v10,
        "b1": b1_stats("Cleveland Heart (Abdulsalam et al.)", 0.9016, 0.8524, v10, "accuracy"),
        "factorial": run_factorial_abdulsalam(),
    }
    print("[Task 10 Cleveland QSVC]", results["abdulsalam_cleveland"]["b1"], flush=True)

    results["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    out_file = OUT_DIR / "r7_b4_new_studies.json"
    out_file.write_text(json.dumps(results, indent=2, default=float))
    print(f"[B4 New Studies] DONE in {results['runtime_seconds']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
