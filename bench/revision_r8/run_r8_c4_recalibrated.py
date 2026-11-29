"""Revision R8 — T9: C4 Noise-Ladder Evaluation With and Without Noisy Calibration Temperature Refitting.

Re-scores the 5,000-patient CheXpert subsample under:
  1. Classical PoE
  2. Analytic VQC (infinite shots)
  3. Ideal 1,024-shot AerSimulator (no recalibration vs noisy-calibration-refit T)
  4. IBM FakeMarrakesh noise model, 1,024 shots (no recalibration vs noisy-calibration-refit T)

Writes results/revision_r8/c4_recalibrated.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.special import softmax as sp_softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aura.ml.evaluation import v6_confirmatory as v6  # noqa: E402
from aura.services.safety.calibration import expected_calibration_error, fit_temperature  # noqa: E402
from bench.revision_r7.run_r7_c4_noise_sim import REMAP_6_TO_5, build_param_vqc  # noqa: E402
from bench.revision_r7.run_r7_chexpert_5class import (  # noqa: E402
    _encode_batch,
    _fast_forward_from_psi0,
    _ring_perm,
    _z_signs,
)

PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
R7 = ROOT / "results" / "revision_r7"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _counts_to_z(counts: dict[str, int]) -> np.ndarray:
    tot = sum(counts.values())
    z_vec = np.zeros(8, dtype=float)
    for bitstr, cnt in counts.items():
        for i in range(8):
            z_vec[i] += cnt if bitstr[-(i + 1)] == "0" else -cnt
    return z_vec / tot


def _eval_sim_z(sim, tqc, x_vec, X: np.ndarray, shots: int, label: str) -> np.ndarray:
    t_s = time.perf_counter()
    Z = np.zeros((len(X), 8), dtype=float)
    bs = 250
    for s0 in range(0, len(X), bs):
        s1 = min(s0 + bs, len(X))
        circs = [
            tqc.assign_parameters({x_vec[i]: float(X[r, i]) for i in range(8)})
            for r in range(s0, s1)
        ]
        res = sim.run(circs, shots=shots).result()
        for j in range(s1 - s0):
            Z[s0 + j] = _counts_to_z(res.get_counts(j))
        if (s0 // bs) % 4 == 0 or s1 == len(X):
            print(f"  [{label}] {s1}/{len(X)} ({time.perf_counter()-t_s:.1f}s)", flush=True)
    return Z


def _score_from_logits(logits: np.ndarray, y: np.ndarray, T: float, nll_poe: np.ndarray) -> dict:
    P = sp_softmax(logits / T, axis=1)
    nll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))
    d = nll - nll_poe
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    return {
        "temperature": float(T),
        "nll": float(nll.mean()),
        "accuracy": float((P.argmax(1) == y).mean()),
        "ece": float(expected_calibration_error(P, y)),
        "delta_nll_vs_poe": m,
        "ci95_vs_poe": [m - 1.96 * se, m + 1.96 * se],
        "p_vs_poe": float(2 * stats.norm.sf(abs(m / se))),
    }


def main(n_sub: int = 5000, shots: int = 1024) -> None:
    from qiskit import transpile
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    t0 = time.perf_counter()
    r7 = json.loads((R7 / "r7_chexpert_5class.json").read_text(encoding="utf-8"))
    c4_old = json.loads((R7 / "r7_c4_noise_sim.json").read_text(encoding="utf-8"))
    c2_q_grid = json.loads((PART5 / "C2_quantum_grid.json").read_text(encoding="utf-8"))
    c2_best = min(c2_q_grid, key=lambda r: r["best_calibration_nll"])
    L, sc, sd, lr = c2_best["config"]
    z = np.load(PART5 / c2_best["file"])
    theta, W, b = z["p0"], z["p1"], z["p2"]

    _, _, Xcal, ycal6 = v6.dev_splits("y_u0")
    Xte, yte6 = v6.test_set("y_u0")
    ycal, yte = REMAP_6_TO_5[ycal6], REMAP_6_TO_5[yte6]

    # Exact same stratified 5,000-patient subsample as R7 C4
    rng = np.random.default_rng(20261128)
    idx_list = []
    for c in range(5):
        ix = np.where(yte == c)[0]
        k = int(round(n_sub * len(ix) / len(yte)))
        idx_list.append(rng.choice(ix, k, replace=False))
    sub = np.sort(np.concatenate(idx_list))
    if len(sub) > n_sub:
        sub = sub[:n_sub]
    Xsub, ysub = Xte[sub], yte[sub]

    T_q_analytic = float(r7["C2"]["arms"]["quantum"]["temperature"])
    c2_probs = np.load(PART5 / "C2_probs_canonical.npz")
    P_poe_sub = c2_probs["probs_classical"][sub]
    P_analytic_sub = c2_probs["probs_quantum"][sub]
    nll_poe_sub = -np.log(np.clip(P_poe_sub[np.arange(len(ysub)), ysub], 1e-15, 1.0))

    qc, x_vec = build_param_vqc(8, theta, sc)
    obs = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=8) for i in range(8)]
    with torch.no_grad():
        z_ref = _fast_forward_from_psi0(_encode_batch(Xsub[:20], sc, 8), torch.tensor(theta),
                                        _ring_perm(8, "ring"), _z_signs(8)).numpy()
    for i in range(20):
        sv = Statevector(qc.assign_parameters({x_vec: Xsub[i, :8]}))
        z_sv = np.array([sv.expectation_value(o).real for o in obs])
        assert np.max(np.abs(z_sv - z_ref[i])) < 1e-12

    qc_meas = qc.copy()
    qc_meas.measure_all()
    dev_fake = FakeMarrakesh()
    nm = NoiseModel.from_backend(dev_fake)
    edges_0_7 = [list(e) for e in dev_fake.coupling_map.get_edges() if e[0] < 8 and e[1] < 8]

    tqc_ideal = transpile(qc_meas, optimization_level=3, seed_transpiler=7)
    tqc_fake = transpile(
        qc_meas, basis_gates=nm.basis_gates, coupling_map=edges_0_7,
        initial_layout=list(range(8)), optimization_level=3, seed_transpiler=7,
    )

    cache_path = PART5 / "c4_noise_z_cache.npz"
    if cache_path.exists():
        zc = np.load(cache_path)
        Z_shot_cal, Z_shot_sub = zc["Z_shot_cal"], zc["Z_shot_sub"]
        Z_fake_cal, Z_fake_sub = zc["Z_fake_cal"], zc["Z_fake_sub"]
    else:
        sim_ideal = AerSimulator(seed_simulator=7)
        Z_shot_cal = _eval_sim_z(sim_ideal, tqc_ideal, x_vec, Xcal, shots, "shot_cal")
        Z_shot_sub = _eval_sim_z(sim_ideal, tqc_ideal, x_vec, Xsub, shots, "shot_sub")
        sim_fake = AerSimulator(noise_model=nm, seed_simulator=7)
        Z_fake_cal = _eval_sim_z(sim_fake, tqc_fake, x_vec, Xcal, shots, "fake_cal")
        Z_fake_sub = _eval_sim_z(sim_fake, tqc_fake, x_vec, Xsub, shots, "fake_sub")
        np.savez_compressed(cache_path, Z_shot_cal=Z_shot_cal, Z_shot_sub=Z_shot_sub,
                            Z_fake_cal=Z_fake_cal, Z_fake_sub=Z_fake_sub)

    logits_shot_cal = Z_shot_cal @ W.T + b
    logits_shot_sub = Z_shot_sub @ W.T + b
    T_shot_recal = float(fit_temperature(logits_shot_cal, ycal))

    logits_fake_cal = Z_fake_cal @ W.T + b
    logits_fake_sub = Z_fake_sub @ W.T + b
    T_fake_recal = float(fit_temperature(logits_fake_cal, ycal))

    shot_norecal = _score_from_logits(logits_shot_sub, ysub, T_q_analytic, nll_poe_sub)
    shot_recal = _score_from_logits(logits_shot_sub, ysub, T_shot_recal, nll_poe_sub)
    fake_norecal = _score_from_logits(logits_fake_sub, ysub, T_q_analytic, nll_poe_sub)
    fake_recal = _score_from_logits(logits_fake_sub, ysub, T_fake_recal, nll_poe_sub)

    poe_ece = c4_old["poe"]["ece"]
    an_ece = c4_old["analytic"]["ece"]

    out = {
        "n_cal": int(len(Xcal)),
        "n_subsample": int(len(ysub)),
        "shots": shots,
        "backend_model": "FakeMarrakesh (physical chain q0..q7)",
        "transpiled_depth": int(tqc_fake.depth()),
        "transpiled_two_qubit_gates": int(tqc_fake.num_nonlocal_gates()),
        "poe": c4_old["poe"],
        "analytic": {**c4_old["analytic"], "temperature": T_q_analytic},
        "shot_noise_only": {
            "no_recalibration": shot_norecal,
            "recalibrated": shot_recal,
        },
        "noise_model": {
            "no_recalibration": fake_norecal,
            "recalibrated": fake_recal,
        },
        "ece_ratios": {
            "fake_norecal_over_poe": round(fake_norecal["ece"] / poe_ece, 2),
            "fake_norecal_over_analytic": round(fake_norecal["ece"] / an_ece, 2),
            "fake_recal_over_poe": round(fake_recal["ece"] / poe_ece, 2),
            "fake_recal_over_analytic": round(fake_recal["ece"] / an_ece, 2),
        },
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    p_out = OUT_DIR / "c4_recalibrated.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p_out}")
    print("FakeMarrakesh no-recal:", fake_norecal)
    print("FakeMarrakesh recal   :", fake_recal)
    print("ECE ratios:", out["ece_ratios"])


if __name__ == "__main__":
    main()
