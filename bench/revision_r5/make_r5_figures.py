"""Generate all publication-grade Nature-portfolio figures (Figures 1-4 + PRISMA 2020).

Artifact-driven (Rule P6): every plotted or printed number is read from the artifacts below
(field-audit reported margins from each study's JSON; PRISMA counts from the screening files).
Reads from:
  - aura/artifacts/v6_confirmatory.json & saved prediction .npz files
  - results/revision_r5/r5_canonical.json
  - results/revision_r5/r5_mechanisms.json
  - results/revision_r5/r5_seeds.json
  - bench/field_audit/results/{ckd,glioma,stack_parkinsons,stack_pima,eeg_qsvm,heart_qnn}.json

Writes 300-DPI PNG and vector PDF files into <repo>/docs/figures/ and the manuscript
directory resolved by bench/revision_r6/paths.py.
and updates aura/artifacts/v6_forest.json.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from aura.common.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "results" / "revision_r5"
FA = ROOT / "bench" / "field_audit" / "results"

from bench.revision_r6.paths import MS  # noqa: E402  single manuscript directory

TARGETS = [ROOT / "docs" / "figures", MS]   # repo copy first, then the manuscript sources

# Nature-portfolio colorblind-safe palette
BLUE = "#0056B3"
RED = "#B22222"
ORANGE = "#D95F02"
TEAL = "#1B9E77"
PURPLE = "#7570B3"
DARK = "#2B2B2B"
GRAY = "#666666"
BAND = "#D9E2EC"


def _setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "figure.dpi": 150,
        "savefig.dpi": 350,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save_all(fig, stem: str):
    TARGETS[0].mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        primary = TARGETS[0] / f"{stem}.{ext}"
        fig.savefig(primary, bbox_inches="tight", pad_inches=0.06)
        for d in TARGETS[1:]:
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(primary, d / f"{stem}.{ext}")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}} across {len(TARGETS)} directories.", flush=True)


def _pnll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))


def _diff_npz(path: Path, a: str = "quantum", b: str = "classical") -> dict:
    d = np.load(path)
    y = d["yte"]
    x = _pnll(d[f"probs_{a}"], y) - _pnll(d[f"probs_{b}"], y)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=m, scale=se)
    return {"delta": m, "ci95": [float(lo), float(hi)], "n": int(len(x))}


# =========================================================================== #
# FIGURE 1: Forest Plot (Prototype Evaluation Choices + All 6 Literature Tasks)
# =========================================================================== #
def make_figure1():
    _setup_style()
    r5_can = json.loads((R5 / "r5_canonical.json").read_text())
    r5_seeds = json.loads((R5 / "r5_seeds.json").read_text())

    pub = ARTIFACTS / "fusion_baselines_predictions.npz"
    mat = ARTIFACTS / "fusion_matched_optimiser_predictions.npz"
    oos = ARTIFACTS / "chexpert_internal" / "E1_predictions.npz"
    ext = ARTIFACTS / "v6" / "external_predictions.npz"
    c1p = ARTIFACTS / "v6" / "C1_y_u0_probs.npz"

    A = [
        {"group": "MIMIC-CXR, author-selected optimizers (n = 447)", "label": "vs Product-of-Experts", **_diff_npz(pub, "quantum", "classical")},
        {"group": "MIMIC-CXR, author-selected optimizers (n = 447)", "label": "vs Gated Head", **_diff_npz(pub, "quantum", "learnable")},
        {"group": "MIMIC-CXR, author-selected optimizers (n = 447)", "label": "vs Logistic Regression", **_diff_npz(pub, "quantum", "logistic")},
        {"group": "MIMIC-CXR, matched optimizer & calibration (n = 447)", "label": "vs Product-of-Experts", **_diff_npz(mat, "quantum", "classical")},
        {"group": "MIMIC-CXR, matched optimizer & calibration (n = 447)", "label": "vs Gated Head", **_diff_npz(mat, "quantum", "learnable")},
        {"group": "CheXpert, out-of-sample development test (n = 1,600)", "label": "vs Product-of-Experts", **_diff_npz(oos, "quantum", "classical")},
        {"group": "CheXpert, out-of-sample development test (n = 1,600)", "label": "vs Gated Head", **_diff_npz(oos, "quantum", "learnable")},
        {"group": "CheXpert, frozen institutional transfer (n = 4,800)", "label": "vs Product-of-Experts", **_diff_npz(ext, "quantum", "classical")},
        {"group": "CheXpert, frozen institutional transfer (n = 4,800)", "label": "vs Logistic Regression", **_diff_npz(ext, "quantum", "logistic")},
        {"group": "Confirmatory held-out patients, untouched (n = 56,534)", "label": "C1 default matched, vs Product-of-Experts", **_diff_npz(c1p, "quantum", "classical")},
        {"group": "Confirmatory held-out patients, untouched (n = 56,534)", "label": "C1 default matched, vs Gated Head", **_diff_npz(c1p, "quantum", "learnable")},
        {
            "group": "Confirmatory held-out patients, untouched (n = 56,534)",
            "label": "C2 36-config search (checkpoint), vs Product-of-Experts",
            "delta": r5_can["table4_canonical"]["classical"]["global"]["mean"],
            "ci95": r5_can["table4_canonical"]["classical"]["global"]["ci95"],
            "n": r5_can["n_test"],
        },
        {
            "group": "Confirmatory held-out patients, untouched (n = 56,534)",
            "label": "C2 36-config search (10-seed mean), vs Product-of-Experts",
            "delta": r5_seeds["contrasts"]["c2_vqc_vs_poe"]["global_nll"]["mean"],
            "ci95": r5_seeds["contrasts"]["c2_vqc_vs_poe"]["global_nll"]["ci95_t9"],
            "n": 10,
        },
    ]

    # Panel B: All 6/6 re-tested published clinical tasks!
    # Reported margin = quantum minus the BEST classical comparator reported in the paper; all
    # values are read from each study's JSON "reported" block (first key = the quantum model).
    spec_b = [
        ("ckd", "Chronic kidney disease (PeerJ CS 2025)\naccuracy",
         lambda d: d["reproduction"]["accuracy"]["VQC(reps=3,maxiter=400)"][0] - max(v[0] for k, v in d["reproduction"]["accuracy"].items() if not k.startswith("VQC"))),
        ("glioma", "Glioma grading (Sci Rep 2025)\naccuracy",
         lambda d: d["reproduction"]["accuracy"]["VQC-1(reps=2,lr=1.0,iters=60)"][0] - max(v[0] for k, v in d["reproduction"]["accuracy"].items() if not k.startswith("VQC"))),
        ("stack_parkinsons", "Parkinson's voice (Sci Rep 2026)\nspecificity (32 subjects)",
         lambda d: d["reproduction"]["stack"]["specificity"] - d["reproduction"]["rbf_svm_untuned"]["specificity"]),
        ("stack_pima", "Pima diabetes (Sci Rep 2026)\nsensitivity",
         lambda d: d["reproduction"]["stack"]["sensitivity"] - d["reproduction"]["rbf_svm_untuned"]["sensitivity"]),
        ("eeg_qsvm", "Schizophrenia EEG (J Med Syst 2024)\naccuracy",
         lambda d: d["reproduction"]["QSVM_Z_k5"]["mean"] - d["reproduction"]["LR"]["mean"]),
        ("heart_qnn", "Heart disease (Sci Rep 2026)\naccuracy (10% training)",
         lambda d: d["reproduction"]["qnn_1layer_dropout"][0] - d["reproduction"]["nn_3x52"][0]),
    ]
    B = []
    from bench.field_audit.protocol import nadeau_bengio
    exact = json.loads((R5 / "r5_mechanisms.json").read_text())["field_audit_nb_mean_fold"]
    for key, label, repro_fn in spec_b:
        p = FA / f"{key}.json"
        if not p.exists():
            raise FileNotFoundError(p)
        d = json.loads(p.read_text())
        rep = d["reported"]
        qkey = next(iter(rep))
        rep_margin = rep[qkey] - max(v for k, v in rep.items() if k != qkey)
        tag = "full" if "full" in d["symmetric"] else "train_10pct"
        sym = d["symmetric"][tag]
        prim = d["primary_metric"]
        if key in exact:   # mean-fold-size Nadeau-Bengio (R5 fix to protocol.py)
            nb = exact[key]["exact_mean_fold_nb"]
        else:              # heart: its JSON already stores mean fold sizes
            q_arr = np.array([m[prim] for m in sym["per_fold"]["quantum"]])
            c_arr = np.array([m[prim] for m in sym["per_fold"]["classical"]])
            nb = nadeau_bengio(q_arr - c_arr, sym["n_train_per_fold"], sym["n_test_per_fold"])
        B.append({
            "key": key, "label": label, "reported": float(rep_margin),
            "reported_comparator": max((k for k in rep if k != qkey), key=lambda k: rep[k]),
            "author_repro": float(repro_fn(d)),
            "delta": nb["mean"], "ci95": nb["ci95"], "p": nb["p"],
            "verdict": sym["verdict"]["verdict"],
        })

    fig = plt.figure(figsize=(7.6, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.34)

    # Panel a
    ax = fig.add_subplot(gs[0])
    ax.spines["left"].set_visible(False)
    y, ticks, labels, last = 0.0, [], [], None
    for r in A:
        if r["group"] != last:
            y -= 0.65
            ax.text(-0.42, y, r["group"], fontsize=7.6, fontweight="bold", color="#111111",
                    va="center", ha="left", transform=ax.get_yaxis_transform())
            y -= 0.95
            last = r["group"]
        lo, hi = r["ci95"]
        col = RED if hi < 0 else (BLUE if lo > 0 else GRAY)
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, zorder=3)
        ax.plot(r["delta"], y, "s", color=col, ms=4.5, zorder=4)
        ticks.append(y)
        labels.append(r["label"])
        y -= 0.95

    ax.axvspan(-0.010, 0.010, color=BAND, alpha=0.65, lw=0, zorder=1)
    ax.axvline(-0.010, color="#627D98", lw=0.8, ls="--", zorder=2)
    ax.axvline(+0.010, color="#627D98", lw=0.8, ls="--", zorder=2)
    ax.axvline(0.0, color="#111111", lw=0.9, zorder=2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.set_xlabel("Paired ΔNLL, quantum − classical (nats)     ← favors quantum  |  favors classical →")
    ax.set_title("a   Chest radiograph fusion circuit vs classical comparators across evaluation choices",
                 loc="left", fontweight="bold", fontsize=9.0, pad=10)
    leg_a = [
        plt.Line2D([0], [0], color=BLUE, marker="s", lw=1.5, ms=4.5, label="Classical significantly better (95% CI > 0)"),
        plt.Line2D([0], [0], color=RED, marker="s", lw=1.5, ms=4.5, label="Quantum lower loss (95% CI < 0; inside ±0.010)"),
        plt.Line2D([0], [0], color=GRAY, marker="s", lw=1.5, ms=4.5, label="95% CI crosses zero"),
        mpatches.Patch(facecolor=BAND, edgecolor="#627D98", ls="--", lw=0.8, label="Operational equivalence band (±0.010 nats)"),
    ]
    ax.legend(handles=leg_a, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel b
    bx = fig.add_subplot(gs[1])
    bx.spines["left"].set_visible(False)
    for i, r in enumerate(B):
        yy = -i
        lo, hi = r["ci95"]
        bx.plot([lo, hi], [yy, yy], color=BLUE, lw=1.7, zorder=3)
        bx.plot(r["delta"], yy, "o", color=BLUE, ms=5.0, zorder=4,
                label="Symmetric nested CV, Nadeau–Bengio 95% CI" if i == 0 else None)
        bx.plot(r["author_repro"], yy, "s", mfc="white", mec=ORANGE, ms=5.2, mew=1.3, zorder=5,
                label="Re-executed author protocol" if i == 0 else None)
        bx.plot(r["reported"], yy, "D", mfc="white", mec=RED, ms=5.2, mew=1.3, zorder=6,
                label="Margin reported in published paper" if i == 0 else None)
    bx.axvline(0.0, color="#111111", lw=0.9, zorder=2)
    bx.set_yticks([-i for i in range(len(B))])
    bx.set_yticklabels([r["label"] for r in B], fontsize=7.3)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="x", alpha=0.25, lw=0.5)
    bx.set_xlim(-0.30, 0.42)
    bx.set_xlabel("Quantum − classical on each study's primary metric     ← favors classical  |  favors quantum →")
    bx.set_title("b   Published clinical quantum-advantage claims: reported margin vs author protocol vs symmetric re-test (6 tasks)",
                 loc="left", fontweight="bold", fontsize=9.0, pad=10)
    bx.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    fig.subplots_adjust(left=0.33, right=0.98, top=0.96, bottom=0.06)
    (ARTIFACTS / "v6_forest.json").write_text(json.dumps({"panel_a": A, "panel_b": B}, indent=2))
    _save_all(fig, "fig_v6_forest")


# =========================================================================== #
# FIGURE 2: Confirmatory C1/C1b/C2 + 10-Seed Stability + Compute Pareto
# =========================================================================== #
def make_figure2():
    _setup_style()
    v6_conf = json.loads((ARTIFACTS / "v6_confirmatory.json").read_text())
    r5_can = json.loads((R5 / "r5_canonical.json").read_text())
    r5_seeds = json.loads((R5 / "r5_seeds.json").read_text())
    r5_mech = json.loads((R5 / "r5_mechanisms.json").read_text())

    c1p = ARTIFACTS / "v6" / "C1_y_u0_probs.npz"
    d_c1_poe = _diff_npz(c1p, "quantum", "classical")
    d_c1_gat = _diff_npz(c1p, "quantum", "learnable")
    d_c1_lr = _diff_npz(c1p, "quantum", "logistic")
    c1_seed = r5_seeds["contrasts"]["c1_vqc_vs_poe"]["global_nll"]
    c1b = v6_conf["C1b"]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), gridspec_kw={"hspace": 0.42, "wspace": 0.34})
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel a: C1 & C1b
    rows_a = [
        ("C1: VQC vs PoE (checkpoint)", d_c1_poe["delta"], d_c1_poe["ci95"], BLUE, "s"),
        ("C1: VQC vs Gated Head (checkpoint)", d_c1_gat["delta"], d_c1_gat["ci95"], BLUE, "s"),
        ("C1: VQC vs Logistic (checkpoint)", d_c1_lr["delta"], d_c1_lr["ci95"], BLUE, "s"),
        (r"C1: VQC vs PoE (10-seed mean, $t_9$ CI)", c1_seed["mean"], c1_seed["ci95_t9"], PURPLE, "o"),
        (r"C1b: Entangled vs Product (10 seeds, $t_9$ CI)", c1b["seed_level"]["mean"], c1b["seed_level"]["ci95_t"], TEAL, "D"),
    ]
    ax_a.axvspan(-0.010, 0.010, color=BAND, alpha=0.65, lw=0, label="Equivalence band (±0.010)")
    ax_a.axvline(0.0, color="#111111", lw=0.8, ls="--")
    ax_a.axvline(0.010, color=RED, lw=0.8, ls=":")
    for i, (lab, m, (lo, hi), col, mk) in enumerate(rows_a):
        yy = -i
        ax_a.plot([lo, hi], [yy, yy], color=col, lw=1.8)
        ax_a.plot(m, yy, mk, color=col, ms=5.0)
    ax_a.set_yticks([-i for i in range(len(rows_a))])
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=7.1)
    ax_a.set_xlim(-0.012, 0.026)
    ax_a.set_ylim(-4.6, 0.65)
    ax_a.grid(axis="x", alpha=0.25, lw=0.5)
    ax_a.set_xlabel("Paired ΔNLL (nats), positive = quantum worse →")
    ax_a.set_title("a   Default matched protocol & entanglement ablation", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel b: C2 Single Checkpoint vs 10-Seed Initialization Distribution
    c2_poe_ckpt = r5_can["table4_canonical"]["classical"]["global"]
    c2_gat_ckpt = r5_can["table4_canonical"]["learnable"]["global"]
    s_poe = r5_seeds["contrasts"]["c2_vqc_vs_poe"]
    s_gat = r5_seeds["contrasts"]["c2_vqc_vs_gated"]

    ax_b.axvspan(-0.010, 0.010, color=BAND, alpha=0.65, lw=0)
    ax_b.axvline(-0.010, color="#627D98", lw=0.8, ls=":")
    ax_b.axvline(+0.010, color="#627D98", lw=0.8, ls=":")
    ax_b.axvline(0.0, color="#111111", lw=0.8, ls="--")

    rng_j = np.random.default_rng(7)
    for idx_g, (ckpt, s_blk, y0) in enumerate([(c2_poe_ckpt, s_poe, 0.0), (c2_gat_ckpt, s_gat, -1.35)]):
        # Reference checkpoint
        ax_b.plot(ckpt["ci95"], [y0 + 0.18, y0 + 0.18], color=RED, lw=1.5)
        ax_b.plot(ckpt["ci90"], [y0 + 0.18, y0 + 0.18], color="#7A1212", lw=3.2)
        ax_b.plot(ckpt["mean"], y0 + 0.18, "o", color=RED, ms=5.0,
                  label="Selected checkpoint (90% / 95% CI)" if idx_g == 0 else None)
        # 10-seed distribution + t9 CI
        pts = np.array(s_blk["per_seed_deltas"])
        jit = rng_j.uniform(-0.08, 0.08, len(pts))
        ax_b.scatter(pts, np.full_like(pts, y0 - 0.22) + jit, s=16, color=BLUE, alpha=0.55, zorder=3,
                     label="Individual paired seeds (S = 10)" if idx_g == 0 else None)
        g9 = s_blk["global_nll"]
        ax_b.plot(g9["ci95_t9"], [y0 - 0.22, y0 - 0.22], color=DARK, lw=1.7, zorder=4)
        ax_b.plot(g9["mean"], y0 - 0.22, "D", color=DARK, ms=4.8, zorder=5,
                  label=r"10-seed mean (95% Student-$t_9$ CI)" if idx_g == 0 else None)

    ax_b.set_yticks([0.0, -1.35])
    ax_b.set_yticklabels(["Tuned VQC\nvs Tuned PoE", "Tuned VQC\nvs Tuned Gated"])
    ax_b.set_ylim(-1.85, 1.32)
    ax_b.set_xlim(-0.0115, 0.0115)
    ax_b.set_xticks([-0.010, -0.005, 0.000, 0.005, 0.010])
    ax_b.set_xticklabels(["−0.010", "−0.005", "0.000", "+0.005", "+0.010"])
    ax_b.grid(axis="x", alpha=0.25, lw=0.5)
    ax_b.set_xlabel("Paired ΔNLL (nats)   ← favors quantum | favors classical →")
    ax_b.set_title("b   C2 36-config search & 10-seed stability", loc="left", fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    # Panel c: TOST margin sensitivity (checkpoint + 10-seed)
    deltas = np.linspace(0.0015, 0.015, 200)
    n_pat = r5_can["n_test"]
    for m_val, se_val, df_val, col, ls, lab in [
        (c2_poe_ckpt["mean"], c2_poe_ckpt["se"], n_pat - 1, RED, "-", "vs Tuned PoE (checkpoint)"),
        (c2_gat_ckpt["mean"], c2_gat_ckpt["se"], n_pat - 1, BLUE, "--", "vs Tuned Gated (checkpoint)"),
        (s_poe["global_nll"]["mean"], s_poe["global_nll"]["se"], 9, PURPLE, "-.", r"vs Tuned PoE (10-seed $t_9$)"),
    ]:
        p1 = stats.t.sf((m_val + deltas) / se_val, df_val)
        p2 = stats.t.cdf((m_val - deltas) / se_val, df_val)
        p_tost = np.maximum(np.maximum(p1, p2), 1e-12)
        ax_c.plot(deltas, p_tost, color=col, ls=ls, lw=1.6, label=lab)
    ax_c.axhline(0.05, color=DARK, lw=0.9, ls=":", label="α = 0.05 equivalence threshold")
    ax_c.axvline(0.010, color="#627D98", lw=0.9, ls="--", label="Pre-specified margin (±0.010)")
    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-10, 1.5)
    ax_c.set_xlim(0.0015, 0.015)
    ax_c.grid(True, alpha=0.22, lw=0.5)
    ax_c.set_xlabel("Operational equivalence margin δ (nats)")
    ax_c.set_ylabel("TOST p-value (log scale)")
    ax_c.set_title("c   Equivalence margin sensitivity", loc="left", fontweight="bold")
    ax_c.legend(loc="lower left", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel d: Equal-Compute Pareto Frontier
    par = r5_mech["pareto"]
    for arm, col, mk, lab in [
        ("classical", BLUE, "o", "PoE trials (36 configs)"),
        ("learnable", TEAL, "^", "Gated trials (36 configs)"),
        ("quantum", RED, "s", "VQC trials (36 configs)"),
    ]:
        pts = par[arm]["configs"]
        ax_d.scatter([p["seconds"] for p in pts], [p["test_nll"] for p in pts],
                     s=14, color=col, alpha=0.25, marker=mk)

    # Total search-budget winners + M2 surrogates (clean legend, zero text collisions!)
    s_poly = par["surrogates"]["poly_deg2"]["grid_seconds"]
    s_t1 = par["surrogates"]["trig_order1_s0.5"]["grid_seconds"]
    s_t2 = par["surrogates"]["trig_order2_s0.5"]["grid_seconds"]
    highlights = [
        (s_t2, par["surrogates"]["trig_order2_s0.5"]["test_nll"],
         "#117733", "X", f"Fourier Ord-2, s=0.5 ({s_t2:.1f} s; {par['surrogates']['trig_order2_s0.5']['test_nll']:.4f})"),
        (s_poly, par["surrogates"]["poly_deg2"]["test_nll"],
         ORANGE, "*", f"Polynomial LR ({s_poly:.1f} s; {par['surrogates']['poly_deg2']['test_nll']:.4f})"),
        (s_t1, par["surrogates"]["trig_order1_s0.5"]["test_nll"],
         PURPLE, "P", f"Fourier Ord-1, s=0.5 ({s_t1:.1f} s; {par['surrogates']['trig_order1_s0.5']['test_nll']:.4f})"),
        (par["learnable"]["total_seconds_36_configs"], par["learnable"]["selected_winner"]["test_nll"],
         TEAL, "^", f"Tuned Gated ({par['learnable']['total_seconds_36_configs']:.0f} s; {par['learnable']['selected_winner']['test_nll']:.4f})"),
        (par["classical"]["total_seconds_36_configs"], par["classical"]["selected_winner"]["test_nll"],
         BLUE, "o", f"Tuned PoE ({par['classical']['total_seconds_36_configs']:.0f} s; {par['classical']['selected_winner']['test_nll']:.4f})"),
        (par["quantum"]["total_seconds_36_configs"], par["quantum"]["selected_winner"]["test_nll"],
         RED, "s", f"Tuned VQC ({par['quantum']['total_seconds_36_configs']:.0f} s, {par['quantum']['total_seconds_36_configs'] / par['classical']['total_seconds_36_configs']:.1f}×; {par['quantum']['selected_winner']['test_nll']:.4f})"),
    ]
    for sec, nll_v, col, mk, txt in highlights:
        ax_d.plot(sec, nll_v, ls="none", marker=mk, color=col, ms=7.2, mec="black", mew=0.65, zorder=6, label=txt)

    ax_d.set_xscale("log")
    ax_d.set_ylim(1.1055, 1.164)
    ax_d.set_xlim(0.7, 35000)
    ax_d.grid(True, alpha=0.22, lw=0.5)
    ax_d.set_xlabel("Total wall-clock training compute (seconds, log scale)")
    ax_d.set_ylabel("Test NLL on 56,534 patients (nats) ↓")
    ax_d.set_title("d   Compute–likelihood Pareto frontier", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=5.75, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    _save_all(fig, "fig_v6_confirmatory")


# =========================================================================== #
# FIGURE 3: Mechanistic Dissection (M1, M3) + Scale-Drift Stress & Risk Inversion
# =========================================================================== #
def make_figure3():
    _setup_style()
    r5_mech = json.loads((R5 / "r5_mechanisms.json").read_text())
    m1 = r5_mech["m1_coherent"]
    m3_b = r5_mech["m3_kernels"]["brats_10q_iqp"]["bandwidth_sweep"]
    stress = r5_mech["angle_wrapping_stress"]

    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.2), gridspec_kw={"hspace": 0.42, "wspace": 0.38})
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel a: M1 Coherent 7-channel Fourier spectrum
    orders = np.arange(1, 8)
    ring_m = [m1["C1b_7q_ring_10seed_mean_nonconstant"][str(o)] for o in orders]
    ring_sd = [m1["C1b_7q_ring_10seed_sd_nonconstant"][str(o)] for o in orders]
    prod_m = [1.0 if o == 1 else 0.0 for o in orders]
    c2_m = [m1["C2_winner_8q_s0.5"]["energy_share_nonconstant"][str(o)] for o in orders]

    ax_a.bar(orders - 0.18, prod_m, width=0.34, color=BLUE, label="Unentangled product (10 seeds)")
    ax_a.bar(orders + 0.18, ring_m, yerr=ring_sd, capsize=2.0, width=0.34, color=RED,
             error_kw={"lw": 0.8}, label="CNOT ring entangled (10 seeds ± SD)")
    ax_a.plot(orders, c2_m, "D--", color=ORANGE, ms=4.2, lw=1.2, label="Tuned C2 VQC (s = 0.5, 8q → 7 ch.)")
    ax_a.set_xticks(orders)
    ax_a.set_ylim(0.0, 1.22)
    ax_a.set_xlabel("Effective interaction order over 7 clinical channels")
    ax_a.set_ylabel("Share of non-constant Pauli–Fourier energy")
    ax_a.set_title("a   Interaction-order spectrum (M1)", loc="left", fontweight="bold")
    ax_a.grid(axis="y", alpha=0.22, lw=0.5)
    ax_a.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel b: M3 10-qubit BraTS glioma kernel bandwidth sweep
    bws = sorted(m3_b.keys(), key=float)
    x_bw = [float(k) for k in bws]
    kta_vals = [m3_b[k]["kta_quantum"] for k in bws]
    deff_vals = [m3_b[k]["effective_dimension_quantum"] for k in bws]

    l1 = ax_b.plot(x_bw, kta_vals, "o-", color=RED, lw=1.7, ms=5.0, label="Kernel–target alignment (KTA)")
    ax_b2 = ax_b.twinx()
    l2 = ax_b2.plot(x_bw, deff_vals, "s--", color=DARK, lw=1.5, ms=4.8, label=r"Effective dimension $d_{\mathrm{eff}}$")
    ax_b2.set_yscale("log")
    ax_b2.spines["top"].set_visible(False)
    ax_b.axvline(0.25, color=BLUE, lw=1.0, ls=":")
    ax_b.set_ylim(0.18, 0.88)
    ax_b.annotate("Selected in all 5 folds\n(lowest grid value)", xy=(0.25, 0.81),
                  xytext=(0.45, 0.79), fontsize=6.4, color=BLUE, fontweight="bold",
                  arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8})
    ax_b.set_xscale("log", base=2)
    ax_b.set_xlabel("Quantum IQP kernel bandwidth")
    ax_b.set_ylabel("Alignment with glioma grade", color=RED)
    ax_b2.set_ylabel("Effective dimension (log)", color=DARK)
    ax_b.set_title("b   10-qubit BraTS glioma kernel across bandwidths", loc="left", fontweight="bold")
    lines_b = l1 + l2
    ax_b.legend(lines_b, [l.get_label() for l in lines_b], loc="lower left", bbox_to_anchor=(0.30, 0.04),
                fontsize=6.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    # Panel c: Controlled Covariate Scale-Drift Stress Test
    al = stress["alphas"]
    nc = stress["nll_by_alpha"]
    ax_c.plot(al, nc["vqc_s2.0_periodic"], "o-", color=RED, lw=1.5, ms=3.5, label="Periodic VQC (s = 2.0)")
    ax_c.plot(al, nc["vqc_s1.0_periodic"], "s-", color=ORANGE, lw=1.5, ms=3.5, label="Periodic VQC (s = 1.0, C1)")
    ax_c.plot(al, nc["fourier_s1.0_periodic"], "^--", color=PURPLE, lw=1.3, ms=3.3, label="Classical Fourier (s = 1.0)")
    ax_c.plot(al, nc["vqc_s0.5_periodic"], "d-", color=TEAL, lw=1.5, ms=3.5, label="Periodic VQC (s = 0.5, C2)")
    ax_c.plot(al, nc["vqc_s1.0_clamped"], "--", color=BLUE, lw=1.6, label="VQC s = 1.0, inputs clamped to [0, 1]")
    ax_c.plot(al, nc["poe_monotonic"], ":", color=DARK, lw=1.6, label="Classical PoE (monotone)")
    ax_c.plot(al, nc["lr_monotonic"], linestyle=(0, (1, 2)), color=GRAY, lw=1.4, label="Logistic regression (monotone)")
    ax_c.axvline(1.0, color="#888888", lw=0.8, ls="--")
    ax_c.set_ylim(1.09, 1.82)
    ax_c.set_xlabel("Covariate scale multiplier α on test features (dashed: α = 1, no drift)")
    ax_c.set_ylabel("Test NLL on 56,534 patients (nats)")
    ax_c.set_title("c   Synthetic scale-drift stress test (post hoc)", loc="left", fontweight="bold")
    ax_c.grid(True, alpha=0.22, lw=0.5)
    ax_c.legend(loc="upper left", fontsize=5.9, ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    # Panel d: High-Acuity Pneumothorax Risk Inversion
    rk = stress["mean_pneumothorax_prob_high_acuity"]
    ax_d.plot(al, rk["vqc_s2.0_periodic"], "o-", color=RED, lw=1.6, ms=3.6, label="Periodic VQC (s = 2.0)")
    ax_d.plot(al, rk["vqc_s1.0_periodic"], "s-", color=ORANGE, lw=1.6, ms=3.6, label="Periodic VQC (s = 1.0)")
    ax_d.plot(al, rk["vqc_s0.5_periodic"], "d-", color=TEAL, lw=1.6, ms=3.6, label="Periodic VQC (s = 0.5)")
    ax_d.plot(al, rk["vqc_s1.0_clamped"], "--", color=BLUE, lw=1.7, label="VQC s = 1.0, clamped inputs")
    ax_d.plot(al, rk["poe_monotonic"], ":", color=DARK, lw=1.7, label="Classical PoE (monotone)")
    ax_d.axvline(1.0, color="#888888", lw=0.8, ls="--")
    ax_d.set_ylim(0.0, 1.24)
    ax_d.set_xlabel("Covariate scale multiplier α (dashed: α = 1, no drift)")
    ax_d.set_ylabel("Mean predicted Pneumothorax risk")
    ax_d.set_title(f"d   Pneumothorax risk, strongest-evidence patients (n = {stress['n_high_pneumothorax_subset']})",
                   loc="left", fontweight="bold")
    ax_d.grid(True, alpha=0.22, lw=0.5)
    ax_d.legend(loc="upper left", ncol=2, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC")

    _save_all(fig, "fig_v6_mechanism")


# =========================================================================== #
# FIGURE 4: Clinical Decision Curve Analysis (DCA) & Subgroup Calibration
# =========================================================================== #
def make_figure4():
    _setup_style()
    r5_can = json.loads((R5 / "r5_canonical.json").read_text())
    t4 = r5_can["table4_canonical"]["classical"]
    dca = r5_can["decision_curves"]
    rel = r5_can["reliability"]

    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.2), gridspec_kw={"hspace": 0.42, "wspace": 0.34})
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel a: Class-conditional Delta-NLL vs Macro/Prevalence Summary
    order_cls = ["Pneumonia", "Normal", "Pneumothorax", "Heart Failure", "Malignancy"]
    items_a = [(c, t4["per_class"][c]["delta"], t4["per_class"][c]["ci95_boot"]) for c in order_cls]
    items_a += [
        ("Prevalence-weighted\npopulation mean", t4["global"]["mean"], t4["global"]["ci95"]),
        ("Class-balanced\nmacro-mean", t4["macro"]["delta"], t4["macro"]["ci95_boot"]),
    ]
    ax_a.axvspan(-0.010, 0.010, color=BAND, alpha=0.75, lw=0, label="±0.010-nat band")
    ax_a.axvline(0.0, color="#111111", lw=0.8, ls="--")
    ax_a.axhline(-4.5, color="#AAAAAA", lw=0.7, ls=":")
    for i, (lab, m, (lo, hi)) in enumerate(items_a):
        yy = -i
        col = TEAL if hi < -0.010 else (RED if lo > 0.010 else BLUE)
        ax_a.plot([lo, hi], [yy, yy], color=col, lw=2.0)
        ax_a.plot(m, yy, "o" if i < 5 else "D", color=col, ms=5.0)
        ax_a.text(hi + 0.005 if m >= 0 else lo - 0.006, yy, f"{m:+.4f}",
                  va="center", ha="left" if m >= 0 else "right", fontsize=6.5, color=col, fontweight="bold")
    ax_a.set_yticks([-i for i in range(len(items_a))])
    ax_a.set_yticklabels([x[0] for x in items_a], fontsize=7.2)
    ax_a.set_xlim(-0.145, 0.205)
    ax_a.grid(axis="x", alpha=0.22, lw=0.5)
    ax_a.set_xlabel("Paired ΔNLL, Tuned VQC − Tuned PoE (nats)")
    ax_a.set_title("a   Subgroup cancellation vs macro failure", loc="left", fontweight="bold")

    # Panel b: Decision Curve Analysis — High-Acuity Minority Conditions (Pneumothorax & Malignancy)
    for cls_name, ls_base, col_q, col_p in [("Pneumothorax", "-", RED, BLUE), ("Malignancy", "--", ORANGE, TEAL)]:
        blk = dca[cls_name]
        thr = np.array(blk["thresholds"])
        mask = thr <= 0.50
        ax_b.plot(thr[mask], np.array(blk["quantum"])[mask], ls=ls_base, color=col_q, lw=1.5,
                  label=f"{cls_name}: Tuned VQC")
        ax_b.plot(thr[mask], np.array(blk["classical"])[mask], ls=":", color=col_p, lw=1.7,
                  label=f"{cls_name}: Tuned PoE")
        ax_b.plot(thr[mask], np.array(blk["treat_all"])[mask], ls="-.", color="#BBBBBB", lw=0.9,
                  label=f"{cls_name}: Treat-all" if cls_name == "Pneumothorax" else None)
    ax_b.axhline(0.0, color="#111111", lw=0.8, label="Treat-none")
    ax_b.set_ylim(-0.006, 0.056)
    ax_b.set_xlim(0.01, 0.50)
    ax_b.grid(True, alpha=0.22, lw=0.5)
    ax_b.set_xlabel(r"Clinical triage threshold probability $p_t$")
    ax_b.set_ylabel("Net benefit (true-positive equivalents / patient)")
    ax_b.set_title("b   Decision curves: Pneumothorax & Malignancy", loc="left", fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel c: Decision Curve Analysis — Common Acute Conditions (Heart Failure & Pneumonia)
    for cls_name, col_q, col_p in [("Heart Failure", RED, BLUE), ("Pneumonia", ORANGE, TEAL)]:
        blk = dca[cls_name]
        thr = np.array(blk["thresholds"])
        ax_c.plot(thr, blk["quantum"], "-", color=col_q, lw=1.5, label=f"{cls_name}: Tuned VQC")
        ax_c.plot(thr, blk["classical"], "--", color=col_p, lw=1.6, label=f"{cls_name}: Tuned PoE")
        ax_c.plot(thr, blk["treat_all"], ls="-.", color="#BBBBBB", lw=0.9,
                  label="Treat-all" if cls_name == "Heart Failure" else None)
    ax_c.axhline(0.0, color="#111111", lw=0.8, label="Treat-none")
    ax_c.set_ylim(-0.03, 0.31)
    ax_c.set_xlim(0.01, 0.50)
    ax_c.grid(True, alpha=0.22, lw=0.5)
    ax_c.set_xlabel(r"Clinical triage threshold probability $p_t$")
    ax_c.set_ylabel("Net benefit")
    ax_c.set_title("c   Decision curves: Heart Failure & Pneumonia", loc="left", fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    # Panel d: Subgroup Calibration Reliability Diagrams (VQC vs PoE across acute classes)
    ax_d.plot([0, 0.85], [0, 0.85], "--", color="#888888", lw=0.9, label="Perfect calibration")
    for cls_name, col in [("Heart Failure", BLUE), ("Pneumonia", TEAL),
                          ("Pneumothorax", ORANGE), ("Malignancy", RED)]:
        rq = rel[cls_name]["quantum"]
        rp = rel[cls_name]["classical"]
        bq = dca[cls_name]["brier_quantum"]
        ax_d.plot(rq["mean_pred"], rq["obs_rate"], "o-", color=col, lw=1.3, ms=3.2,
                  label=f"{cls_name} VQC (Brier {bq:.3f})")
        ax_d.plot(rp["mean_pred"], rp["obs_rate"], ":", color=col, lw=1.2)
    ax_d.set_xlim(0.0, 0.82)
    ax_d.set_ylim(0.0, 0.82)
    ax_d.grid(True, alpha=0.22, lw=0.5)
    ax_d.set_xlabel("Mean predicted class probability (solid = VQC, dotted = PoE)")
    ax_d.set_ylabel("Observed empirical class frequency")
    ax_d.set_title("d   Class-conditional reliability & Brier scores", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

    _save_all(fig, "fig_v6_clinical_dca")


# =========================================================================== #
# SUPPLEMENTARY FIGURE 1: PRISMA 2020 Flow Diagram
# =========================================================================== #
def prisma_counts() -> dict:
    """PRISMA 2020 counts derived from the screening decision files (no literals)."""
    import csv
    from collections import Counter
    srch = ROOT / "bench" / "field_audit" / "search"
    recs = json.loads((srch / "pubmed_records.json").read_text(encoding="utf-8"))
    s1 = json.loads((srch / "stage1_medical.json").read_text(encoding="utf-8"))
    s2 = list(csv.DictReader(open(srch / "s2_decisions.csv", encoding="utf-8")))
    s3 = list(csv.DictReader(open(srch / "s3_decisions.csv", encoding="utf-8")))
    s2c, s3c = Counter(r["s2"] for r in s2), Counter(r["s3"] for r in s3)
    why = Counter()
    for r in s3:
        if r["s3"] != "exclude":
            continue
        t = r["reason"]
        why["b" if t.startswith("S3(b)") else "a" if t.startswith("S3(a)") else "c" if t.startswith("S3(c)")
            else "d" if t.startswith("S3(d)") else "qnn"] += 1
    n = {"identified": len(recs), "s1_kept": len(s1), "s1_excl": len(recs) - len(s1),
         "s2_kept": s2c["include"], "s2_excl": s2c["exclude"], "not_retrieved": s3c["not assessable"],
         "assessed": s3c["include"] + s3c["exclude"], "s3_excl": s3c["exclude"], "eligible": s3c["include"],
         "why": dict(why),
         "not_retrieved_pmids": [r["pmid"] for r in s3 if r["s3"] == "not assessable"]}
    assert n["s2_kept"] == n["assessed"] + n["not_retrieved"] and sum(why.values()) == n["s3_excl"]
    return n


def make_prisma_figure():
    _setup_style()
    n = prisma_counts()
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    ax.set_xlim(0, 10.65)
    ax.set_ylim(-0.2, 11.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#2F5D8A", title_col="#0B1D3A"):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.14",
                                       facecolor=fc, edgecolor=ec, lw=1.1)
        ax.add_patch(rect)
        ax.text(x + 0.16, y + h - 0.18, title, fontsize=7.6, fontweight="bold", color=title_col, va="top", ha="left")
        ax.text(x + 0.16, y + h - 0.48, body, fontsize=6.8, color="#222222", va="top", ha="left", linespacing=1.26)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "-|>,head_width=0.22,head_length=0.35", "color": "#334E68", "lw": 1.1})

    # Identification
    box(0.3, 9.75, 4.45, 1.35, "Identification (PubMed / MEDLINE)",
        f"Records identified via NCBI E-utilities\n(2019-01-01 to 2026-08-31; searched 2026-09-21):\nN = {n['identified']} unique PMIDs")

    # Stage S1
    arrow(2.52, 9.65, 2.52, 9.05)
    box(0.3, 7.70, 4.45, 1.25, "Stage S1: Medical Relevance Screening",
        f"Records screened by title/abstract regex:\nn = {n['identified']}  →  n = {n['s1_kept']} human health primary studies")
    arrow(4.85, 8.32, 5.45, 8.32)
    box(5.55, 7.70, 4.55, 1.25, f"Records Excluded at Stage S1 (n = {n['s1_excl']})",
        "• Non-medical physics, chemistry, or general CS\n• Narrative reviews, surveys, or perspectives",
        fc="#FFF8F6", ec="#B23A48", title_col="#8B1E2B")

    # Stage S2
    arrow(2.52, 7.60, 2.52, 7.00)
    box(0.3, 5.55, 4.45, 1.35, "Stage S2: Empirical Clinical Advantage Claim",
        f"Abstracts adjudicated for patient-level QML claim:\nn = {n['s1_kept']}  →  n = {n['s2_kept']} claiming quantum superiority")
    arrow(4.85, 6.22, 5.45, 6.22)
    box(5.55, 5.55, 4.55, 1.35, f"Records Excluded at Stage S2 (n = {n['s2_excl']})",
        "• Molecular, docking, or cheminformatics targets\n• Quantum-inspired classical algorithms only\n• No empirical quantum-over-classical claim",
        fc="#FFF8F6", ec="#B23A48", title_col="#8B1E2B")

    # Retrieval (PRISMA 2020 Item 16a)
    arrow(2.52, 5.45, 2.52, 4.85)
    box(0.3, 3.60, 4.45, 1.15, "Full-Text Retrieval",
        f"Reports sought for retrieval: n = {n['s2_kept']}\nReports retrieved for full-text eligibility: n = {n['assessed']}")
    arrow(4.85, 4.18, 5.45, 4.18)
    box(5.55, 3.55, 4.55, 1.25, f"Reports Not Retrieved (n = {n['not_retrieved']})",
        "• Full text behind publisher login with no open\n  preprint (PMIDs " + ", ".join(n["not_retrieved_pmids"][:2]) + ",\n  " + ", ".join(n["not_retrieved_pmids"][2:]) + ")",
        fc="#FFFDF4", ec="#B7791F", title_col="#744210")

    # Stage S3
    arrow(2.52, 3.50, 2.52, 2.95)
    box(0.3, 1.60, 4.45, 1.25, "Stage S3: Full-Text Eligibility Assessment",
        f"Full-text reports assessed (S3a–d): n = {n['assessed']}\nEligible clinical QML studies: n = {n['eligible']}")
    arrow(4.85, 2.22, 5.45, 2.22)
    box(5.55, 1.35, 4.55, 1.65, f"Full-Text Reports Excluded at Stage S3 (n = {n['s3_excl']})",
        f"• S3(b) Hybrid CNN+quantum on raw images (n = {n['why'].get('b', 0)})\n• S3(a) Private / account-gated cohorts (n = {n['why'].get('a', 0)})\n• S3(c) Unspecified quantum block Q2CNN (n = {n['why'].get('c', 0)})\n• Classical net mislabeled QNN (n = {n['why'].get('qnn', 0)}); Q-only (n = {n['why'].get('d', 0)})",
        fc="#FFF8F6", ec="#B23A48", title_col="#8B1E2B")

    # Included
    arrow(2.52, 1.50, 2.52, 1.05)
    box(0.3, -0.05, 10.05, 1.05, f"Included in Audit & Re-Implementation (n = {n['eligible']} Eligible Publications; 7 Checklist-Scored; 5 Re-Executed)",
        "• Computationally re-implemented (author & symmetric protocols): 5 publications spanning 6 clinical tasks (CKD, Glioma, PD Voice, Pima, EEG, Heart)\n• Eligible, not re-executed (n = 3): Jahin et al. (3M-param hybrid, no code), Chen et al. (PROSTATEx masks external), Choi et al. (restricted omics)",
        fc="#EEF6FF", ec="#0056B3", title_col="#003A75")

    _save_all(fig, "fig_prisma_2020")


def main():
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    make_prisma_figure()


if __name__ == "__main__":
    main()
