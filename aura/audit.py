"""Executable clinical QML audit harness (X4).

Re-runs any of the 10 audited clinical QML tasks under identical symmetric rules:
5x5 repeated stratified (subject-grouped when applicable) cross-validation,
strictly in-fold preprocessing, nested inner-CV classical comparator selection,
and Nadeau-Bengio dependency-corrected t-inference (df = 24).

Usage:
    python -m aura.audit --list
    python -m aura.audit --task ckd
    python -m aura.audit --task all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASKS_R6 = ("ckd", "glioma", "stack_parkinsons", "stack_pima", "heart_qnn", "eeg_qsvm")
TASKS_R7 = ("tudisco_heart_failure", "tudisco_diabetes", "li_pd_telemon", "abdulsalam_cleveland")
ALL_TASKS = TASKS_R6 + TASKS_R7


def run_task(task: str, n_jobs: int = 8) -> dict:
    if task in TASKS_R6:
        from bench.field_audit import studies as S

        st = S.STUDIES[task]
        X, y, groups, _ = st.load()
        from bench.field_audit.protocol import Arm, classical_arm, run_symmetric, verdict

        frac = st.train_fractions[0]
        arms = [Arm("quantum", st.quantum()), classical_arm("classical", balanced=st.balanced), st.named()]
        res = run_symmetric(
            X, y, arms=arms, pipeline_factory=st.pipeline,
            primary=st.primary, groups=groups, train_fraction=frac, n_jobs=n_jobs,
        )
        v = verdict(res)
        d = v["difference_quantum_minus_classical"]
        return {
            "task": task, "citation": st.citation, "primary_metric": st.primary,
            "mean_delta": d["mean"], "ci95": d["ci95"], "p_nb": d["p"],
            "verdict": v["verdict"],
        }

    if task in TASKS_R7:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.svm import SVC

        from bench.field_audit import datasets as D
        from bench.field_audit.protocol import Arm, SklearnModel, classical_arm, run_symmetric, verdict
        from bench.revision_r7.run_r7_b4_new_studies import (
            AbdulsalamClevelandQSVC,
            LiParkinsonVQC,
            ReupAngleQNN,
            TudiscoZFeatureQSVM,
            _grid,
            load_cleveland,
            load_hf_519,
            load_pd_telemon,
        )

        if task == "tudisco_heart_failure":
            X, y, g, _ = load_hf_519()
            q = _grid(ReupAngleQNN, k=(2, 3, 4, 5), layers=(2, 4), reup=(True, False), lr=(0.01, 0.03))
            c = classical_arm("classical", balanced=True)
            n = Arm("named", [("svm_poly", {}, lambda: SklearnModel(lambda: SVC(kernel="poly", class_weight="balanced", probability=True, random_state=7)))])
            pipe = lambda: make_pipeline(StandardScaler())
            metric = "f1"
        elif task == "tudisco_diabetes":
            X, y, g, _ = D.pima()
            q = _grid(TudiscoZFeatureQSVM, k=(3, 4, 6), pauli=("Z", "ZZ", "Angle"), reps=(1, 2), C=(0.1, 1.0))[:16]
            c = classical_arm("classical", balanced=True)
            n = Arm("named", [("svm_rbf", {}, lambda: SklearnModel(lambda: SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=7)))])
            pipe = lambda: make_pipeline(StandardScaler())
            metric = "f1"
        elif task == "li_pd_telemon":
            X, y, g, _ = load_pd_telemon()
            q = _grid(LiParkinsonVQC, k=(4, 6), reps=(1, 2), lr=(0.03, 0.05), epochs=(40, 60))
            c = classical_arm("classical", balanced=False)
            n = Arm("named", [("hist_gb", {}, lambda: SklearnModel(lambda: HistGradientBoostingClassifier(max_depth=4, random_state=7)))])
            pipe = lambda: make_pipeline(StandardScaler())
            metric = "accuracy"
        else:  # abdulsalam_cleveland
            X, y, g, _ = load_cleveland()
            q = _grid(AbdulsalamClevelandQSVC, pauli=("Z", "ZZ"), reps=(1, 2), C=(0.1, 1.0, 10.0), bagging=(1, 15))
            c = classical_arm("classical", balanced=False)
            n = Arm("named", [("svm_rbf", {}, lambda: SklearnModel(lambda: SVC(probability=True, random_state=7)))])
            pipe = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            metric = "accuracy"

        res = run_symmetric(X, y, arms=[Arm("quantum", q), c, n], pipeline_factory=pipe,
                            primary=metric, groups=g, n_jobs=n_jobs)
        v = verdict(res)
        d = v["difference_quantum_minus_classical"]
        return {
            "task": task, "primary_metric": metric,
            "mean_delta": d["mean"], "ci95": d["ci95"], "p_nb": d["p"],
            "verdict": v["verdict"],
        }

    raise ValueError(f"Unknown task {task!r}. Choose from {ALL_TASKS}.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AURA symmetric clinical QML audit harness")
    ap.add_argument("--task", default="ckd", choices=list(ALL_TASKS) + ["all"], help=f"Task ID or 'all': {', '.join(ALL_TASKS)}")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel CV workers")
    ap.add_argument("--list", action="store_true", help="List available audited tasks and exit")
    args = ap.parse_args(argv)

    if args.list:
        for t in ALL_TASKS:
            print(t)
        return 0

    targets = list(ALL_TASKS) if args.task == "all" else [args.task]
    out = [run_task(t, n_jobs=args.jobs) for t in targets]
    print(json.dumps(out[0] if len(out) == 1 else out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
