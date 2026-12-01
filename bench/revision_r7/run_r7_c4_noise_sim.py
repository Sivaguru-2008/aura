"""Revision R7 — C4 Noise-Aware Simulation on 5,000-Patient Subsample.

Evaluates the 5-class C2 winning VQC checkpoint across a stratified 5,000-patient
subsample of the 56,534 CheXpert test cohort under three regimes:
  1. Analytic statevector (infinite shots, ideal gates)
  2. Shot-noise only (AerSimulator ideal, 1,024 shots)
  3. Realistic hardware noise (AerSimulator.from_backend(FakeMarrakesh), 1,024 shots)

Runs under E:\\AURA\\venv (which has qiskit + qiskit_aer + qiskit_ibm_runtime).
Writes results/revision_r7/r7_c4_noise_sim.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import softmax as sp_softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aura.services.safety.calibration import expected_calibration_error, fit_temperature  # noqa: E402

PART5 = ROOT / "aura" / "artifacts" / "v6_5class"
OUT_DIR = ROOT / "results" / "revision_r7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REMAP_6_TO_5 = np.array([0, 1, 2, -1, 3, 4], dtype=int)


def build_param_vqc(n_qubits: int, theta: np.ndarray, scale: float):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(np.pi * scale * x[i], i)
    for layer in range(theta.shape[0]):
        for i in range(n_qubits):
            qc.ry(float(theta[layer, i, 0]), i)
            qc.rz(float(theta[layer, i, 1]), i)
        for i in range(n_qubits):
            qc.cx(i, (i + 1) % n_qubits)
    return qc, x


def main(n_sub: int = 5000, shots: int = 1024):
    from qiskit import transpile
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    from aura.ml.evaluation import v6_confirmatory as v6

    t0 = time.perf_counter()
    r7 = json.loads((OUT_DIR / "r7_chexpert_5class.json").read_text())
    c2_q_grid = json.loads((PART5 / "C2_quantum_grid.json").read_text())
    c2_best = min(c2_q_grid, key=lambda r: r["best_calibration_nll"])
    L, sc, sd, lr = c2_best["config"]
    z = np.load(PART5 / c2_best["file"])
    theta, W, b = z["p0"], z["p1"], z["p2"]

    # Dev calibration + test set (5 classes)
    Xtr, ytr6, Xcal, ycal6 = v6.dev_splits("y_u0")
    Xte, yte6 = v6.test_set("y_u0")
    ycal, yte = REMAP_6_TO_5[ycal6], REMAP_6_TO_5[yte6]

    # Stratified 5,000-patient subsample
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

    T_q = r7["C2"]["arms"]["quantum"]["temperature"]
    c2_probs = np.load(PART5 / "C2_probs_canonical.npz")
    P_poe_sub = c2_probs["probs_classical"][sub]
    P_analytic_sub = c2_probs["probs_quantum"][sub]

    qc, x_vec = build_param_vqc(8, theta, sc)
    obs = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=8) for i in range(8)]

    # Verify exact Statevector match on first 20 patients
    max_sv_diff = 0.0
    from bench.revision_r7.run_r7_chexpert_5class import _encode_batch, _fast_forward_from_psi0, _ring_perm, _z_signs
    import torch
    with torch.no_grad():
        z_ref = _fast_forward_from_psi0(_encode_batch(Xsub[:20], sc, 8), torch.tensor(theta),
                                        _ring_perm(8, "ring"), _z_signs(8)).numpy()
    for i in range(20):
        sv = Statevector(qc.assign_parameters({x_vec: Xsub[i, :8]}))
        z_sv = np.array([sv.expectation_value(o).real for o in obs])
        max_sv_diff = max(max_sv_diff, float(np.max(np.abs(z_sv - z_ref[i]))))
    print(f"[C4] Qiskit vs torch Statevector max diff = {max_sv_diff:.2e}", flush=True)
    assert max_sv_diff < 1e-12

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

    def _counts_to_z(counts: dict[str, int]) -> np.ndarray:
        tot = sum(counts.values())
        z_vec = np.zeros(8, dtype=float)
        for bitstr, cnt in counts.items():
            # Qiskit little-endian: qubit i is bitstr[-(i+1)]
            for i in range(8):
                z_vec[i] += cnt if bitstr[-(i + 1)] == "0" else -cnt
        return z_vec / tot

    def run_sim(sim, tqc, label: str):
        t_s = time.perf_counter()
        Z_all = np.zeros((len(Xsub), 8), dtype=float)
        bs = 250
        for s0 in range(0, len(Xsub), bs):
            s1 = min(s0 + bs, len(Xsub))
            circs = [
                tqc.assign_parameters({x_vec[i]: float(Xsub[r, i]) for i in range(8)})
                for r in range(s0, s1)
            ]
            res = sim.run(circs, shots=shots).result()
            for j in range(s1 - s0):
                Z_all[s0 + j] = _counts_to_z(res.get_counts(j))
            if (s0 // bs) % 4 == 0 or s1 == len(Xsub):
                print(f"  [{label}] {s1}/{len(Xsub)} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        # Sanity check bit-ordering on analytic sign correlation
        if label == "shot_noise_only":
            mae = float(np.mean(np.abs(Z_all[:20] - z_ref)))
            corr = float(np.corrcoef(Z_all[:20].ravel(), z_ref.ravel())[0, 1])
            print(f"  [{label}] 20-patient Z MAE={mae:.4f}, corr={corr:.4f}", flush=True)
            assert mae < 0.04 and corr > 0.85, f"Bitstring endianness mismatch: mae={mae}, corr={corr}"
        logits = Z_all @ W.T + b
        P = sp_softmax(logits / T_q, axis=1)
        nll = -np.log(np.clip(P[np.arange(len(ysub)), ysub], 1e-15, 1.0))
        nll_poe = -np.log(np.clip(P_poe_sub[np.arange(len(ysub)), ysub], 1e-15, 1.0))
        d = nll - nll_poe
        m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        return {
            "regime": label, "shots": shots, "n": len(ysub),
            "wall_seconds": round(time.perf_counter() - t_s, 1),
            "nll": float(nll.mean()),
            "accuracy": float((P.argmax(1) == ysub).mean()),
            "ece": float(expected_calibration_error(P, ysub)),
            "delta_nll_vs_poe": m,
            "ci95_vs_poe": [m - 1.96 * se, m + 1.96 * se],
            "p_vs_poe": float(2 * stats.norm.sf(abs(m / se))),
        }

    # Analytic summary on exact same subsample
    nll_an = -np.log(np.clip(P_analytic_sub[np.arange(len(ysub)), ysub], 1e-15, 1.0))
    nll_poe = -np.log(np.clip(P_poe_sub[np.arange(len(ysub)), ysub], 1e-15, 1.0))
    d_an = nll_an - nll_poe
    se_an = float(d_an.std(ddof=1) / np.sqrt(len(d_an)))

    res_analytic = {
        "regime": "analytic", "shots": None, "n": len(ysub),
        "nll": float(nll_an.mean()),
        "accuracy": float((P_analytic_sub.argmax(1) == ysub).mean()),
        "ece": float(expected_calibration_error(P_analytic_sub, ysub)),
        "delta_nll_vs_poe": float(d_an.mean()),
        "ci95_vs_poe": [float(d_an.mean() - 1.96 * se_an), float(d_an.mean() + 1.96 * se_an)],
    }
    res_poe = {
        "regime": "classical_poe", "n": len(ysub),
        "nll": float(nll_poe.mean()),
        "accuracy": float((P_poe_sub.argmax(1) == ysub).mean()),
        "ece": float(expected_calibration_error(P_poe_sub, ysub)),
    }

    sim_ideal = AerSimulator(seed_simulator=7)
    res_shot = run_sim(sim_ideal, tqc_ideal, "shot_noise_only")

    sim_fake = AerSimulator(noise_model=nm, seed_simulator=7)
    res_fake = run_sim(sim_fake, tqc_fake, "FakeMarrakesh_noise")

    out = {
        "n_subsample": len(ysub), "shots": shots, "backend_model": "FakeMarrakesh (physical chain q0..q7)",
        "transpiled_depth": int(tqc_fake.depth()),
        "transpiled_two_qubit_gates": int(tqc_fake.num_nonlocal_gates()),
        "qiskit_vs_torch_max_diff": max_sv_diff,
        "poe": res_poe,
        "analytic": res_analytic,
        "shot_noise_only": res_shot,
        "noise_model": res_fake,
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "r7_c4_noise_sim.json").write_text(json.dumps(out, indent=2))
    print(f"[C4] DONE in {out['total_runtime_seconds']}s: PoE={res_poe['nll']:.4f}, "
          f"Analytic={res_analytic['nll']:.4f}, Shot={res_shot['nll']:.4f}, FakeMarrakesh={res_fake['nll']:.4f}", flush=True)


if __name__ == "__main__":
    main()
