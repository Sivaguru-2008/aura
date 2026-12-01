"""R10-9: Classical tuning-budget sensitivity (4, 16, 64 configs) with quantum held at its audit grid.

Runs on the 4 smallest tabular tasks:
  - tudisco_heart_failure (n=299)
  - abdulsalam_cleveland (n=303)
  - ckd (n=400)
  - stack_pima (n=768)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bench.field_audit import studies as S
from bench.field_audit.protocol import (
    SEED,
    Arm,
    BalancedMLP,
    SklearnModel,
    classical_grid,
    run_symmetric,
    verdict,
)
from bench.revision_r7.run_r7_b4_new_studies import (
    AbdulsalamClevelandQSVC,
    ReupAngleQNN,
    _grid,
    load_cleveland,
    load_hf_519,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r10" / "budget_sensitivity.json"


def make_classical_grid_n(n_configs: int, seed: int = SEED, balanced: bool = False):
    if n_configs == 16:
        return [(f, p, lambda fn=fn: SklearnModel(fn)) for f, p, fn in classical_grid(seed, balanced)]
    cw = "balanced" if balanced else None
    if n_configs == 4:
        raw = [
            ("logreg", {"C": 1.0}, lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight=cw)),
            ("svm_rbf", {"C": 1.0, "gamma": "scale"}, lambda: SVC(C=1.0, gamma="scale", probability=True, class_weight=cw, random_state=seed)),
            ("random_forest", {"max_depth": None}, lambda: RandomForestClassifier(300, max_depth=None, class_weight=cw, random_state=seed, n_jobs=1)),
            ("hist_gb", {"learning_rate": 0.1}, lambda: HistGradientBoostingClassifier(learning_rate=0.1, class_weight=cw, random_state=seed)),
        ]
        return [(f, p, lambda fn=fn: SklearnModel(fn)) for f, p, fn in raw]
    if n_configs == 64:
        raw = []
        # 12 logreg
        for C in (0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0):
            raw.append(("logreg", {"C": C}, lambda C=C: LogisticRegression(C=C, max_iter=5000, class_weight=cw)))
        # 16 svm_rbf
        for C in (0.1, 1.0, 10.0, 100.0):
            for gamma in ("scale", "auto", 0.01, 0.1):
                raw.append(("svm_rbf", {"C": C, "gamma": gamma}, lambda C=C, g=gamma: SVC(C=C, gamma=g, probability=True, class_weight=cw, random_state=seed)))
        # 12 random_forest
        for n_est in (100, 300):
            for depth in (3, 5, 8, 12, 20, None):
                raw.append(("random_forest", {"n": n_est, "max_depth": depth}, lambda ne=n_est, d=depth: RandomForestClassifier(ne, max_depth=d, class_weight=cw, random_state=seed, n_jobs=1)))
        # 12 hist_gb
        for lr in (0.02, 0.05, 0.1, 0.2):
            for md in (3, 5, None):
                raw.append(("hist_gb", {"lr": lr, "max_depth": md}, lambda lr=lr, md=md: HistGradientBoostingClassifier(learning_rate=lr, max_depth=md, class_weight=cw, random_state=seed)))
        # 12 mlp
        for h in ((16,), (32,), (64,), (128,), (64, 32), (128, 64)):
            for alpha in (1e-4, 1e-2):
                if balanced:
                    raw.append(("mlp", {"hidden": h, "alpha": alpha}, lambda h=h: BalancedMLP(h, seed)))
                else:
                    raw.append(("mlp", {"hidden": h, "alpha": alpha}, lambda h=h, a=alpha: MLPClassifier(h, alpha=a, max_iter=2000, random_state=seed)))
        assert len(raw) == 64
        return [(f, p, lambda fn=fn: SklearnModel(fn)) for f, p, fn in raw]
    raise ValueError(n_configs)


def load_task(task: str):
    if task in ("ckd", "stack_pima"):
        st = S.STUDIES[task]
        X, y, g, _ = st.load()
        return X, y, g, st.quantum(), st.pipeline, st.primary, st.balanced, st.train_fractions[0]
    if task == "tudisco_heart_failure":
        X, y, g, _ = load_hf_519()
        q = _grid(ReupAngleQNN, k=(2, 3, 4, 5), layers=(2, 4), reup=(True, False), lr=(0.01, 0.03))
        return X, y, g, q, (lambda: make_pipeline(StandardScaler())), "f1", True, None
    if task == "abdulsalam_cleveland":
        X, y, g, _ = load_cleveland()
        q = _grid(AbdulsalamClevelandQSVC, pauli=("Z", "ZZ"), reps=(1, 2), C=(0.1, 1.0, 10.0), bagging=(1, 15))
        return X, y, g, q, (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler())), "accuracy", False, None
    raise ValueError(task)


def main() -> None:
    tasks = ["tudisco_heart_failure", "abdulsalam_cleveland", "ckd", "stack_pima"]
    rows = []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        X, y, g, q_configs, pipe, metric, balanced, frac = load_task(task)
        t0 = time.perf_counter()
        arms = [
            Arm("quantum", q_configs),
            Arm("classical_4", make_classical_grid_n(4, balanced=balanced)),
            Arm("classical_16", make_classical_grid_n(16, balanced=balanced)),
            Arm("classical_64", make_classical_grid_n(64, balanced=balanced)),
        ]
        res = run_symmetric(
            X, y, arms=arms,
            pipeline_factory=pipe, primary=metric, groups=g,
            train_fraction=frac, n_jobs=8, log=lambda _s: None,
        )
        elapsed = round(time.perf_counter() - t0, 1)
        for budget in (4, 16, 64):
            v = verdict(res, quantum="quantum", classical=f"classical_{budget}")
            d = v["difference_quantum_minus_classical"]
            row = {
                "task": task,
                "n": int(len(y)),
                "primary_metric": metric,
                "quantum_budget": len(q_configs),
                "classical_budget": budget,
                "mean_delta": d["mean"],
                "ci95": d["ci95"],
                "p_nb": d["p"],
                "verdict": v["verdict"],
                "runtime_s": elapsed,
            }
            rows.append(row)
            print(
                f"{task:22s} Q={len(q_configs):2d} C={budget:2d} | "
                f"delta={row['mean_delta']*100:+6.2f} pp [{row['ci95'][0]*100:+6.2f}, {row['ci95'][1]*100:+6.2f}] | "
                f"p={row['p_nb']:.4f} | {row['verdict']} ({elapsed}s)",
                flush=True,
            )
        OUT.write_text(json.dumps({
            "note": "Quantum arm held at its audit grid (16-32 configs); classical arm varied across 4, 16, 64 configs on the 4 smallest tabular tasks.",
            "results": rows,
        }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
