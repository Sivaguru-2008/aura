"""R11-5: Oracle arm, refit arm, MDE80, and Pauli-Fourier spectrum for planted-VQC conditions."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, SplineTransformer, StandardScaler

from bench.field_audit import qsim
from bench.field_audit.protocol import Arm, classical_arm, nadeau_bengio, run_symmetric, verdict
from bench.revision_r10.planted_advantage import Planted8QVQC, generate_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r11" / "planted_vqc_oracle.json"


def _true_theta(d: int = 8) -> torch.Tensor:
    torch.manual_seed(1234)
    return 1.2 * torch.randn(2 * d * 2, dtype=qsim.RDTYPE)


def _eval_vqc_score(theta: torch.Tensor, A: np.ndarray) -> np.ndarray:
    d = A.shape[1]
    with torch.no_grad():
        s = qsim.zz_feature_map(A, reps=1, entanglement="linear")
        idx = 0
        for _ in range(2):
            for q in range(d):
                s.ry(q, theta[idx])
                s.rz(q, theta[idx + 1])
                idx += 2
            for q in range(d):
                s.cx(q, (q + 1) % d)
        return s.expval_z(0).numpy()


class OracleVQC:
    """True generating VQC with fixed true parameters theta*."""

    def __init__(self, theta_star: torch.Tensor):
        self.theta_star = theta_star

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OracleVQC":
        self.mm = MinMaxScaler((-1.0, 1.0)).fit(X)
        A = np.clip(self.mm.transform(X), -1.0, 1.0)
        sc = _eval_vqc_score(self.theta_star, A)
        self.thresh = float(np.median(sc))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        A = np.clip(self.mm.transform(X), -1.0, 1.0)
        sc = _eval_vqc_score(self.theta_star, A)
        # Map score - thresh -> probability around 0.5
        return 1.0 / (1.0 + np.exp(-10.0 * (sc - self.thresh)))


class RefitFromTrueVQC:
    """VQC initialised at theta* and fine-tuned on each training fold (matching score >= median sign)."""

    def __init__(self, theta_star: torch.Tensor, lr: float = 0.02, epochs: int = 40, seed: int = 7):
        self.theta_star = theta_star
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

    def _p1_from_psi0(self, theta: torch.Tensor, psi0: torch.Tensor, n: int) -> torch.Tensor:
        s = qsim.State(psi0.clone(), n)
        idx = 0
        for _ in range(2):
            for q in range(n):
                s.ry(q, theta[idx])
                s.rz(q, theta[idx + 1])
                idx += 2
            for q in range(n):
                s.cx(q, (q + 1) % n)
        # Generating rule: y=1 when expval_z(0) >= median (~0), so p1 = (1 + expval_z(0)) / 2
        return (1.0 + s.expval_z(0)) / 2.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RefitFromTrueVQC":
        torch.set_num_threads(1)
        self.mm = MinMaxScaler((-1.0, 1.0)).fit(X)
        A = np.clip(self.mm.transform(X), -1.0, 1.0)
        with torch.no_grad():
            psi0_all = qsim.zz_feature_map(A, reps=1, entanglement="linear").psi
        yt = torch.tensor(y, dtype=qsim.RDTYPE)
        n = A.shape[1]
        theta = torch.nn.Parameter(self.theta_star.clone())
        opt = torch.optim.Adam([theta], lr=self.lr)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            ix = rng.choice(len(A), min(128, len(A)), replace=False)
            opt.zero_grad()
            p = self._p1_from_psi0(theta, psi0_all[ix], n).clamp(1e-7, 1 - 1e-7)
            loss = -(yt[ix] * torch.log(p) + (1 - yt[ix]) * torch.log(1 - p)).mean()
            loss.backward()
            opt.step()
        self.theta = theta.detach()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        A = np.clip(self.mm.transform(X), -1.0, 1.0)
        with torch.no_grad():
            psi0 = qsim.zz_feature_map(A, reps=1, entanglement="linear").psi
            return self._p1_from_psi0(self.theta, psi0, A.shape[1]).numpy()


def compute_pauli_fourier_spectrum(theta_star: torch.Tensor, d: int = 8) -> dict:
    """Compute order-1 vs order>=2 energy of the planted VQC on the Pauli-Z boolean cube {-1,+1}^d
    (exact Walsh-Hadamard transform) AND additive R^2 on continuous Gaussian inputs."""
    # 1. Exact Walsh-Hadamard spectrum on {-1, +1}^d (2^8 = 256 corners)
    corners = np.array([[(1.0 if (i >> q) & 1 else -1.0) for q in range(d)] for i in range(1 << d)])
    f_vals = _eval_vqc_score(theta_star, corners)
    # Fast Walsh-Hadamard transform
    wht = f_vals.copy()
    h = 1
    while h < len(wht):
        for i in range(0, len(wht), h * 2):
            for j in range(i, i + h):
                x, y = wht[j], wht[j + h]
                wht[j] = x + y
                wht[j + h] = x - y
        h *= 2
    wht /= len(wht)
    # Energy by Hamming weight (order 0, 1, >=2)
    energy_by_order = {}
    for idx, c in enumerate(wht):
        wt = bin(idx).count("1")
        energy_by_order[wt] = energy_by_order.get(wt, 0.0) + float(c ** 2)
    non_const = sum(v for k, v in energy_by_order.items() if k >= 1)
    e1 = energy_by_order.get(1, 0.0)
    e2_plus = sum(v for k, v in energy_by_order.items() if k >= 2)

    # 2. Continuous Gaussian inputs (n=2000): order-1 additive spline R^2 vs total variance
    rng = np.random.default_rng(42)
    X_cont = rng.normal(0.0, 1.0, size=(2000, d))
    A_cont = MinMaxScaler((-1.0, 1.0)).fit_transform(X_cont)
    f_cont = _eval_vqc_score(theta_star, A_cont)
    # Fit purely additive (order-1) spline model: sum_j g_j(x_j)
    sp = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    Z_add = np.hstack([sp.fit_transform(A_cont[:, [j]]) for j in range(d)])
    reg = Ridge(alpha=1e-2).fit(Z_add, f_cont)
    r2_add = float(reg.score(Z_add, f_cont))
    return {
        "walsh_order1_frac": float(e1 / non_const) if non_const > 0 else 0.0,
        "walsh_order2plus_frac": float(e2_plus / non_const) if non_const > 0 else 0.0,
        "walsh_energy_by_order": {str(k): float(v) for k, v in sorted(energy_by_order.items())},
        "continuous_additive_order1_r2": r2_add,
        "continuous_higher_order_frac": float(max(0.0, 1.0 - r2_add)),
    }


def main() -> None:
    t0 = time.perf_counter()
    theta_star = _true_theta(8)
    spectrum = compute_pauli_fourier_spectrum(theta_star, d=8)
    print("Planted-VQC Pauli-Fourier spectrum:", spectrum, flush=True)

    rows = []
    for n in (300, 1000):
        for noise in (0.0, 0.10, 0.20):
            X, y = generate_dataset("planted_vqc", n, noise)
            arms = [
                Arm("oracle", [("oracle_true_theta", {}, lambda th=theta_star: OracleVQC(th))]),
                Arm("refit", [("refit_from_theta", {}, lambda th=theta_star: RefitFromTrueVQC(th))]),
                classical_arm("classical", balanced=False),
            ]
            res = run_symmetric(
                X, y, arms=arms, pipeline_factory=lambda: make_pipeline(StandardScaler()),
                primary="accuracy", n_jobs=8, log=lambda _s: None,
            )
            acc_o = np.array([m["accuracy"] for m in res["per_fold"]["oracle"]])
            acc_r = np.array([m["accuracy"] for m in res["per_fold"]["refit"]])
            acc_c = np.array([m["accuracy"] for m in res["per_fold"]["classical"]])
            ntr = float(res["n_train"])
            nte = float(res["n_test"])

            nb_oc = nadeau_bengio(acc_o - acc_c, ntr, nte)
            nb_rc = nadeau_bengio(acc_r - acc_c, ntr, nte)
            se_oc = (nb_oc["ci95"][1] - nb_oc["ci95"][0]) / (2.0 * stats.t.ppf(0.975, 24))
            mde80 = float((stats.t.ppf(0.975, 24) + stats.t.ppf(0.80, 24)) * se_oc)
            gap_oc = float(nb_oc["mean"])

            if gap_oc <= mde80:
                interp = "classically_learnable_no_advantage_to_detect"
            else:
                interp = "harness_can_detect_but_vqc_training_failed"

            row = {
                "n": n,
                "d": 8,
                "noise": noise,
                "bayes_optimal_acc": float(1.0 - noise),
                "oracle_acc_mean": float(acc_o.mean()),
                "oracle_acc_sd": float(acc_o.std(ddof=1)),
                "refit_acc_mean": float(acc_r.mean()),
                "refit_acc_sd": float(acc_r.std(ddof=1)),
                "classical_acc_mean": float(acc_c.mean()),
                "classical_acc_sd": float(acc_c.std(ddof=1)),
                "oracle_minus_classical": gap_oc,
                "oracle_minus_classical_ci95": nb_oc["ci95"],
                "oracle_minus_classical_p": nb_oc["p"],
                "refit_minus_classical": float(nb_rc["mean"]),
                "refit_minus_classical_ci95": nb_rc["ci95"],
                "mde_80pct_power": mde80,
                "oracle_exceeds_mde80": bool(gap_oc > mde80),
                "interpretation": interp,
            }
            rows.append(row)
            print(
                f"n={n:4d} noise={noise:.2f} | bayes={1-noise:.3f} oracle={acc_o.mean():.3f} "
                f"refit={acc_r.mean():.3f} class={acc_c.mean():.3f} | "
                f"o-c={gap_oc*100:+5.2f} pp (MDE80={mde80*100:5.2f} pp) -> {interp}",
                flush=True,
            )

    out = {
        "spectrum": spectrum,
        "conditions": rows,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} in {out['runtime_s']}s")


if __name__ == "__main__":
    main()
