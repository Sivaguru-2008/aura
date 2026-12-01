"""One command to reproduce the Revision R9 manuscript's numbers and package.

    python reproduce_paper.py            # rebuild R9 analyses, tables, figures, PDFs, package, and checks
    python reproduce_paper.py --full     # also re-run R7/R8 experiments end-to-end
    python reproduce_paper.py --list     # print each step and the artifact it writes
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _select_python() -> str:
    """Prefer a nearby project environment, while preserving portable fallback behavior."""
    override = os.environ.get("AURA_PYTHON")
    if override:
        return override
    if os.name == "nt":
        env_names = ("Scripts/python.exe",)
    else:
        env_names = ("bin/python",)
    candidates = [ROOT.parent / "venv", ROOT.parent / ".venv", ROOT / ".venv", ROOT / "venv"]
    for env_dir in candidates:
        for name in env_names:
            candidate = env_dir / name
            if candidate.is_file():
                check = subprocess.run(
                    [str(candidate), "-c", "import numpy, scipy, pandas, sklearn, matplotlib, pypdf, pytest"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if check.returncode == 0:
                    return str(candidate)
    return sys.executable


PY = _select_python()

QUICK = [
    ("Revision R4 audit trail check (withdrawn artifacts flagged superseded, not cited)",
     [PY, "bench/revision_r4/verify_manifest.py"], "results/revision_r4/manifest.json"),
    ("Recompute 6-class C2 TOST tails in log space from frozen predictions",
     [PY, "bench/revision_r9/recompute_tost_logspace.py"], "results/revision_r9/p_tost_logspace.json"),
    ("Audit accessible S3(b) screening-log evidence against the PRISMA summary",
     [PY, "-m", "bench.revision_r9.audit_s3b_log"], "results/revision_r9/s3b_log_audit.json"),
    ("Apply unchanged R7 regex scorer to saved QML full texts and compute method agreement",
     [PY, "-m", "bench.revision_r9.score_b3_qml_regex"], "results/revision_r9/b3_qml_regex.json + b3_manual_vs_regex.json"),
    ("R10-0c: Reconcile all 43 S3(b) hybrid-CNN exclusions across screening records",
     [PY, "-m", "bench.revision_r10.reconcile_s3b"], "results/revision_r10/s3b_reconciled.json"),
    ("R11-1: Diagnose R10 100%-explained gap accounting artifact",
     [PY, "-m", "bench.revision_r11.diagnose_gap_accounting"], "results/revision_r11/gap_accounting_diagnosis.json"),
    ("R11-2/3: Recompute corner-matched gap accounting and 3-category fidelity",
     [PY, "-m", "bench.revision_r11.compute_gap_accounting_v2"], "results/revision_r11/{gap_accounting_v2,fidelity_v2}.json"),
    ("R12-4: Compute S and E 95% CIs and descriptive decomposition flags",
     [PY, "-m", "bench.revision_r12.compute_gap_accounting_v3"], "results/revision_r12/gap_accounting_v3.json"),
    ("R13-1: Recompute Table 2 and pooled attribution from corner-matched factorials",
     [PY, "-m", "bench.revision_r13.compute_attribution_v3"], "results/revision_r13/attribution_v3.json"),
    ("R12-6: Compute like-for-like representativeness (abstract regex on both groups)",
     [PY, "-m", "bench.revision_r12.representativeness_v3"], "results/revision_r12/representativeness_v3.json"),
    ("R10-14: Compute Benjamini-Hochberg FDR across all post-hoc tests",
     [PY, "-m", "bench.revision_r10.compute_posthoc_fdr"], "results/revision_r10/posthoc_fdr.json"),
    ("Regenerate all R13 Main Tables 1-3 and Supplementary Tables 1-19 & confusion",
     [PY, "-m", "bench.revision_r13.make_r13_tables"], "<manuscript>/table*.tex, si_table*.tex"),
    ("Regenerate R11 Main Figures 1-4 and PRISMA 2020 Supplementary Figure 1",
     [PY, "-m", "bench.revision_r11.make_r11_figures"], "docs/figures/fig_r10_*.{pdf,png} + <manuscript>/"),
    ("Compile R11 manuscript/SI, render page 1, and build R11 submission package",
     [PY, "-m", "bench.revision_r11.build_r11_submission"], "<manuscript>/*.pdf + results/revision_r11/submission_package_R11.zip"),
    ("Mirror R10 submission sources into repository manuscript/ without moving other files",
     [PY, "-m", "bench.revision_r8.sync_manuscript"], "manuscript/"),
    ("Drift checks: verify LaTeX tables/prose & repository mirror against artifacts",
     [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "aura/tests/test_manuscript_tex_numbers.py",
      "aura/tests/test_doc_numbers.py"], "(test report)"),
    ("Write the R9 provenance manifest for sources, inputs, results, PDFs, and package",
     [PY, "-m", "bench.revision_r9.verify_r9_manifest"], "results/revision_r9/manifest.json"),
]

FULL = [
    ("R7 B1/B2 2^k factorials on baseline clinical QML tasks",
     [PY, "-m", "bench.revision_r7.run_r7_b1_b2_attribution"], "results/revision_r7/r7_b1_b2_attribution.json"),
    ("R7 B3 20 classical clinical-ML papers checklist evaluation",
     [PY, "-m", "bench.revision_r7.score_b3_classical_20"], "results/revision_r7/r7_b3_classical_scores.json"),
    ("R7 B4 expanded PRISMA reconciliation",
     [PY, "-m", "bench.revision_r7.reconcile_b4_prisma"], "results/revision_r7/r7_b4_prisma_summary.json"),
    ("R7 B4 Tasks 7-10 clinical QML re-execution",
     [PY, "-m", "bench.revision_r7.run_r7_b4_new_studies"], "results/revision_r7/r7_b4_new_studies.json"),
    ("R7 Merge 10-task B1/B2 meta-analysis & predictive validity",
     [PY, "-m", "bench.revision_r7.merge_b1_b2_10tasks"], "results/revision_r7/r7_b1_b2_merged_10tasks.json"),
    ("R7 5-class CheXpert sensitivity, 10-seed, multi-label BCE, Table 4, Fairness, M1/M2 & C6",
     [PY, "-m", "bench.revision_r7.run_r7_chexpert_5class"], "results/revision_r7/r7_chexpert_5class.json"),
    ("R7 B5 UCI Diabetes 130-US Hospitals EHR replication (N=63,518)",
     [PY, "-m", "bench.revision_r7.run_r7_b5_ehr_cohort"], "results/revision_r7/r7_b5_ehr_cohort.json"),
    ("R8 T5 Pooling sensitivity, standardised effect, duplicate-Pima removal & LOO",
     [PY, "-m", "bench.revision_r8.run_r8_b1_pooling_sensitivity"], "results/revision_r8/b1_pooling_sensitivity.json"),
    ("R8 T7/T8 Fairness HC3 interaction tests & 10-seed per-class macro breakdown",
     [PY, "-m", "bench.revision_r8.run_r8_fairness_and_macro"], "results/revision_r8/{fairness_interaction,r8_macro_seed_breakdown}.json"),
    ("R8 T9 C4 FakeMarrakesh noise ladder with noisy calibration temperature refitting",
     [PY, "-m", "bench.revision_r8.run_r8_c4_recalibrated"], "results/revision_r8/c4_recalibrated.json"),
    ("R8 T10 C5 pairwise-interaction sweep (s=0.5 C2-tuned & s=1.0)",
     [PY, "-m", "bench.revision_r8.run_r8_c5_s05"], "results/revision_r8/c5_s05.json"),
    ("R8 T17/T18 Fresh zero-cache M2 verification & parameter-count audit",
     [PY, "-m", "bench.revision_r8.run_r8_m2_verify"], "results/revision_r8/m2_verify.json"),
    ("R8 X1 Venue-matched Scientific Reports classical checklist sensitivity",
     [PY, "-m", "bench.revision_r8.run_r8_b3_venue_matched"], "results/revision_r8/b3_venue_matched.json"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    steps = (FULL + QUICK) if args.full else QUICK
    if args.list:
        for i, (name, cmd, out) in enumerate(steps, 1):
            print(f"{i:2d}. {name}\n    -> {out}\n    $ {' '.join(cmd[1:])}")
        return 0
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    t0 = time.time()
    for i, (name, cmd, out) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {name}", flush=True)
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"\nFAILED at step {i}: {name} (exit {r.returncode})")
            return r.returncode
    print(f"\nAll {len(steps)} steps passed in {time.time() - t0:.0f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
