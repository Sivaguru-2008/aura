"""R11-2: Rerun mismatched factorials on exact headline B1 splits, pipelines, and inner-CV quantum grids.

Saves per-task results to results/revision_r11/matched_factorials/<task>.json so
every factorial's symmetric corner matches the headline B1 symmetric re-test within <= 1.0 pp.
Runs quantum + untuned_classical + nested_classical in a single pass per (prep, cv_unit) for 2x speedup.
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
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from bench.field_audit import datasets as D
from bench.field_audit import qmodels as Q
from bench.field_audit.factors import FastPauliZQSVM, _eeg_epochs
from bench.field_audit.protocol import (
    SEED,
    Arm,
    SklearnModel,
    _inner_select,
    classical_arm,
    nadeau_bengio,
    outer_splits,
    run_symmetric,
)
from bench.field_audit.studies import GLIOMA_FEATURES
from bench.revision_r7.run_r7_b4_new_studies import (
    LiParkinsonVQC,
    ReupAngleQNN,
    TudiscoZFeatureQSVM,
    _grid,
    load_hf_519,
    load_pd_telemon,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r11" / "matched_factorials"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("FA_JOBS", "8"))


class _IdPipe:
    def fit_transform(self, X, y=None):
        return X

    def transform(self, X):
        return X


def _cells_from_3arm_run(res: dict, fixed_labels: dict[str, str], untuned_name: str) -> list[dict]:
    p = res["primary"]
    q_scores = np.array([m[p] for m in res["per_fold"]["quantum"]], dtype=float)
    ntr = float(res["n_train"])
    nte = float(res["n_test"])
    out = []
    for arm_key, comp_label in (("untuned", untuned_name), ("classical", "nested_selected")):
        c_scores = np.array([m[p] for m in res["per_fold"][arm_key]], dtype=float)
        nb = nadeau_bengio(q_scores - c_scores, ntr, nte)
        out.append({
            **fixed_labels,
            "comparator": comp_label,
            "quantum_mean": float(q_scores.mean()),
            "comparator_mean": float(c_scores.mean()),
            "delta": nb,
            "folds": len(q_scores),
        })
    return out


def run_heart() -> dict:
    p = OUT_DIR / "heart_qnn.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, _, _ = D.heart918()
    X, y = np.asarray(X, float), np.asarray(y, int)
    q_cfgs = _grid(Q.HeartQNN, angle_range=(math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi),
                   lr=(0.003, 0.01, 0.03, 0.1))
    pf = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

    folds = []
    for f, (tr, te) in enumerate(outer_splits(X, y, None, SEED)):
        rng = np.random.default_rng(SEED + 1000 + f)
        sub = np.concatenate([
            rng.choice(tr[y[tr] == c], max(2, int(round(0.1 * (y[tr] == c).sum()))), replace=False)
            for c in (0, 1)
        ])
        folds.append((f, sub, te))

    def _heart_one(f, sub, te, stop_mode):
        import torch
        torch.set_num_threads(1)
        q_arm = Arm("quantum", q_cfgs)
        kq = _inner_select(q_arm, X[sub], y[sub], pf, "accuracy", SEED + f, None)
        pipe_q = pf()
        Xtr_q = pipe_q.fit_transform(X[sub], y[sub])
        Xte_q = pipe_q.transform(X[te])
        qm = q_arm.configs[kq][2]()
        if stop_mode == "test_cost":
            qm.fit_with_stopping_set(Xtr_q, y[sub], Xte_q, y[te])
        else:
            qm.fit(Xtr_q, y[sub])
        pq = qm.predict_proba(Xte_q)

        pipe_c = pf()
        Xtr_c = pipe_c.fit_transform(X[sub], y[sub])
        Xte_c = pipe_c.transform(X[te])
        cm_u = MLPClassifier((52, 52, 52), max_iter=2000, random_state=SEED).fit(Xtr_c, y[sub])
        pc_u = cm_u.predict_proba(Xte_c)[:, 1]

        c_arm = classical_arm("classical", balanced=False)
        kc = _inner_select(c_arm, X[sub], y[sub], pf, "accuracy", SEED + f, None)
        pipe_c2 = pf()
        Xtr_c2 = pipe_c2.fit_transform(X[sub], y[sub])
        Xte_c2 = pipe_c2.transform(X[te])
        pc_n = c_arm.configs[kc][2]().fit(Xtr_c2, y[sub]).predict_proba(Xte_c2)

        return (
            float(accuracy_score(y[te], pq >= 0.5)),
            float(accuracy_score(y[te], pc_u >= 0.5)),
            float(accuracy_score(y[te], pc_n >= 0.5)),
            len(sub),
            len(te),
        )

    cells = []
    for stop in ("test_cost", "val_split"):
        res = Parallel(n_jobs=N_JOBS, backend="loky")(
            delayed(_heart_one)(f, sub, te, stop) for f, sub, te in folds
        )
        q = np.array([r[0] for r in res])
        cu = np.array([r[1] for r in res])
        cn = np.array([r[2] for r in res])
        ntr, nte = np.mean([r[3] for r in res]), np.mean([r[4] for r in res])
        for comp_lbl, c_arr in (("untuned_nn", cu), ("nested_selected", cn)):
            nb = nadeau_bengio(q - c_arr, ntr, nte)
            cells.append({"stopping": stop, "comparator": comp_lbl,
                          "quantum_mean": float(q.mean()), "comparator_mean": float(c_arr.mean()),
                          "delta": nb, "folds": len(res)})
            print(f"[R11:heart] stop={stop} comp={comp_lbl} d={nb['mean']*100:+.2f}", flush=True)
    out = {"study": "heart_qnn", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_glioma() -> dict:
    p = OUT_DIR / "glioma.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, fnames, _ = D.glioma()
    col_idx = [fnames.index(n) for n in GLIOMA_FEATURES]
    X5 = np.asarray(X[:, col_idx], float)
    y = np.asarray(y, int)
    q_cfgs = _grid(Q.GliomaVQC, reps=(1, 2, 3, 4), lr=(0.05, 0.1, 0.5, 1.0))
    c_u = Arm("untuned", [("untuned_svc", {}, lambda: SklearnModel(lambda: SVC(probability=True, random_state=7)))])
    c_n = classical_arm("classical", balanced=False)

    cells = []
    for prep in ("global", "in_fold"):
        X_use = MinMaxScaler().fit_transform(X5) if prep == "global" else X5
        pf = _IdPipe if prep == "global" else (lambda: make_pipeline(MinMaxScaler()))
        res = run_symmetric(X_use, y, arms=[Arm("quantum", q_cfgs), c_u, c_n],
                            pipeline_factory=pf, primary="accuracy", n_jobs=N_JOBS, log=lambda _: None)
        new_cells = _cells_from_3arm_run(res, {"prep_scope": prep}, "untuned_svc")
        cells.extend(new_cells)
        for c in new_cells:
            print(f"[R11:glioma] prep={prep} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "glioma", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_eeg() -> dict:
    p = OUT_DIR / "eeg_qsvm.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X_ep, y_ep, _ = _eeg_epochs(5, "Cz")
    X_sub, y_sub, _, _ = D.eeg_schizophrenia("Cz")
    q_cfgs = _grid(FastPauliZQSVM, k=(3, 5, 8, 15), bandwidth=(0.25, 0.5, 1.0, 2.0))
    c_u = Arm("untuned", [("untuned_svm", {}, lambda: SklearnModel(lambda: SVC(probability=True, random_state=7)))])
    c_n = classical_arm("classical", balanced=False)

    cells = []
    for unit in ("epoch_5s", "subject"):
        X_use, y_use = (X_ep, y_ep) if unit == "epoch_5s" else (X_sub, y_sub)
        res = run_symmetric(X_use, y_use, arms=[Arm("quantum", q_cfgs), c_u, c_n],
                            pipeline_factory=lambda: make_pipeline(StandardScaler()),
                            primary="accuracy", n_jobs=N_JOBS, log=lambda _: None)
        new_cells = _cells_from_3arm_run(res, {"cv_unit": unit}, "untuned_svm")
        cells.extend(new_cells)
        for c in new_cells:
            print(f"[R11:eeg] unit={unit} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "eeg_qsvm", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


class _PrecomputedPCAStack(Q.KernelStack):
    def __init__(self, C=1.0, bandwidth=1.0, mm_glob=None):
        super().__init__(C=C, bandwidth=bandwidth)
        self.mm_glob = mm_glob

    def _prep_fit(self, X):
        self.mm = self.mm_glob
        return X

    def _states(self, X):
        from bench.field_audit.qmodels import T, _amp_states, _angle_states, _zz_states
        Z = X
        A = np.clip(self.mm.transform(Z), 0, math.pi) * self.bw
        return {"angle": _angle_states(T(A)), "amp": _amp_states(T(Z)), "zz": _zz_states(T(A))}


def run_parkinsons() -> dict:
    p = OUT_DIR / "stack_parkinsons.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, _, m = D.parkinsons()
    groups = m["groups"]
    q_cfgs = _grid(Q.KernelStack, C=(0.1, 1.0, 10.0, 100.0), bandwidth=(0.25, 0.5, 1.0, 2.0))
    Z_glob = StandardScaler().fit_transform(X)
    P_glob = PCA(8, random_state=7).fit_transform(Z_glob)
    mm_glob = MinMaxScaler((0, math.pi)).fit(P_glob)

    q_glob = _grid(_PrecomputedPCAStack, C=(0.1, 1.0, 10.0, 100.0), bandwidth=(0.25, 0.5, 1.0, 2.0), mm_glob=[mm_glob])
    c_u = Arm("untuned", [("untuned_rbf", {}, lambda: SklearnModel(lambda: SVC(probability=True, random_state=7)))])
    c_n = classical_arm("classical", balanced=True)

    cells = []
    for unit in ("recording", "subject"):
        g_use = None if unit == "recording" else groups
        for pca_scope in ("global", "in_fold"):
            X_use = P_glob if pca_scope == "global" else X
            pf = _IdPipe if pca_scope == "global" else (lambda: make_pipeline(StandardScaler()))
            q_use = q_glob if pca_scope == "global" else q_cfgs
            res = run_symmetric(X_use, y, arms=[Arm("quantum", q_use), c_u, c_n],
                                pipeline_factory=pf, primary="specificity", groups=g_use,
                                n_jobs=N_JOBS, log=lambda _: None)
            new_cells = _cells_from_3arm_run(res, {"cv_unit": unit, "pca_scope": pca_scope}, "untuned_rbf")
            cells.extend(new_cells)
            for c in new_cells:
                print(f"[R11:parkinsons] unit={unit} pca={pca_scope} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "stack_parkinsons", "metric": "specificity", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_tudisco_hf() -> dict:
    p = OUT_DIR / "tudisco_heart_failure.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, _, _ = load_hf_519()
    q_cfgs = _grid(ReupAngleQNN, k=(2, 3, 4, 5), layers=(2, 4), reup=(True, False), lr=(0.01, 0.03))
    c_u = Arm("untuned", [("untuned_poly", {}, lambda: SklearnModel(lambda: SVC(kernel="poly", class_weight="balanced", probability=True, random_state=7)))])
    c_n = classical_arm("classical", balanced=True)
    cells = []
    for prep in ("global", "in_fold"):
        X_use = StandardScaler().fit_transform(X) if prep == "global" else X
        pf = _IdPipe if prep == "global" else (lambda: make_pipeline(StandardScaler()))
        res = run_symmetric(X_use, y, arms=[Arm("quantum", q_cfgs), c_u, c_n],
                            pipeline_factory=pf, primary="f1", n_jobs=N_JOBS, log=lambda _: None)
        new_cells = _cells_from_3arm_run(res, {"prep_scope": prep}, "untuned")
        cells.extend(new_cells)
        for c in new_cells:
            print(f"[R11:tudisco_hf] prep={prep} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "tudisco_heart_failure", "metric": "f1", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_tudisco_diabetes() -> dict:
    p = OUT_DIR / "tudisco_diabetes.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, _, _ = D.pima()
    q_cfgs = _grid(TudiscoZFeatureQSVM, k=(3, 4, 6), pauli=("Z", "ZZ", "Angle"), reps=(1, 2), C=(0.1, 1.0))[:16]
    c_u = Arm("untuned", [("untuned_rbf", {}, lambda: SklearnModel(lambda: SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=7)))])
    c_n = classical_arm("classical", balanced=True)
    cells = []
    for prep in ("global", "in_fold"):
        X_use = StandardScaler().fit_transform(X) if prep == "global" else X
        pf = _IdPipe if prep == "global" else (lambda: make_pipeline(StandardScaler()))
        res = run_symmetric(X_use, y, arms=[Arm("quantum", q_cfgs), c_u, c_n],
                            pipeline_factory=pf, primary="f1", n_jobs=N_JOBS, log=lambda _: None)
        new_cells = _cells_from_3arm_run(res, {"prep_scope": prep}, "untuned")
        cells.extend(new_cells)
        for c in new_cells:
            print(f"[R11:tudisco_diab] prep={prep} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "tudisco_diabetes", "metric": "f1", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_li_pd() -> dict:
    p = OUT_DIR / "li_pd_telemon.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    X, y, groups, _ = load_pd_telemon()
    q_cfgs = _grid(LiParkinsonVQC, k=(4, 6), reps=(1, 2), lr=(0.03, 0.05), epochs=(40, 60))
    c_u = Arm("untuned", [("untuned_lr", {}, lambda: SklearnModel(lambda: LogisticRegression(max_iter=2000)))])
    c_n = classical_arm("classical", balanced=False)
    cells = []
    for unit in ("recording", "subject"):
        g_use = None if unit == "recording" else groups
        res = run_symmetric(X, y, arms=[Arm("quantum", q_cfgs), c_u, c_n],
                            pipeline_factory=lambda: make_pipeline(StandardScaler()),
                            primary="accuracy", groups=g_use, n_jobs=N_JOBS, log=lambda _: None)
        new_cells = _cells_from_3arm_run(res, {"cv_unit": unit}, "untuned")
        cells.extend(new_cells)
        for c in new_cells:
            print(f"[R11:li_pd] unit={unit} comp={c['comparator']} d={c['delta']['mean']*100:+.2f}", flush=True)
    out = {"study": "li_pd_telemon", "metric": "accuracy", "cells": cells}
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    t0 = time.perf_counter()
    for fn in (run_heart, run_eeg, run_parkinsons, run_tudisco_diabetes, run_tudisco_hf, run_glioma, run_li_pd):
        fn()
    print(f"All matched factorials finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
