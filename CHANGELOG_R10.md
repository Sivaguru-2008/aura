# AURA R10 Changelog

**Summary (including results that weakened):** In Revision R10, we implemented pre-specified reproduction-fidelity classification and full gap accounting across the 10 audited clinical QML tasks: only 5/10 tasks reproduced the published gap within $\max(3\text{ pp}, \text{CI}_{95}\text{ half-width})$, while 5/10 were not reproducible as published, prompting us to soften the title to *"Evaluation asymmetries explain apparent quantum advantage in clinical machine learning"*. Adding 95% DerSimonian–Laird prediction intervals showed that every pooled meta-analytic effect crosses zero for future individual studies (overall re-test $[-16.68, +6.21]$ pp; untuned comparator $[-10.71, +25.39]$ pp; global preprocessing $[-2.79, +2.92]$ pp; subject leakage $[-394.4, +391.6]$ pp). In the null-bias positive control, the unchanged harness recovered planted Projected Quantum Kernel advantage in 6/6 conditions ($+11.78$ to $+26.60$ pp, `SURVIVES`) and planted classical GBM advantage in 5/6 conditions (`REVERSED`), but failed to detect planted 8-qubit random-VQC advantage in 0/6 conditions (`NOT SUPPORTED`, $\Delta = -3.60$ to $+3.60$ pp) because gradient-trained VQCs failed to learn the target at $n \le 1000$. Applying Benjamini–Hochberg FDR across $m=24$ post-hoc tests attenuated 5-class C1b ($q=0.0528$) and all 17-item checklist comparisons ($q \ge 0.0515$) above 0.05, and the checklist comparison was demoted to the SI. Classical budget sensitivity (4, 16, 64 configs) on the 4 smallest tasks showed 0/12 runs favouring quantum models.

## Pre-specified Reproduction Fidelity Rule (R10-2, logged before evaluation)
- Tolerance: `|published_delta - reproduced_author_delta| <= max(3.0 percentage points, reproduced_95pct_CI_half_width)`
- Classification: *Reproduced* if within tolerance; *Not reproduced as published* otherwise.
- Causal attribution claims in the main text are restricted strictly to *Reproduced* tasks.

## Phase 0: Immediate blockers
- **R10-0a:** Escaped all unescaped `%` in numeric text (`update_r10_manuscript.py`, `make_r8_tables.py` `si_table4_body.tex`); verified full 147-word abstract renders on `results/revision_r10/page1-01.png`.
- **R10-0b:** Added `choices=list(ALL_TASKS) + ["all"]` to `aura/audit.py` `--task`; verified `python -m aura.audit --task ckd` from a fresh clone (`C:\Users\SIVAGU~1.M\AppData\Local\Temp\aura_fresh_clone_r10`):
```
$ python -m aura.audit --task ckd
  fold  1/25 quantum=0.825  classical=0.938  named=0.988  [221.6s]
...
  fold 25/25 quantum=0.775  classical=0.988  named=0.988  [200.6s]
{
  "task": "ckd",
  "citation": "PeerJ Comput Sci 2025 \u2014 VQC for chronic kidney disease",
  "primary_metric": "accuracy",
  "mean_delta": -0.09649999999999999,
  "ci95": [-0.14917765844404313, -0.043822341555956844],
  "p_nb": 0.0009149765954233426,
  "verdict": "REVERSED"
}
```
- **R10-0c:** Reconciled all 43 S3(b) exclusions in `results/revision_r10/s3b_reconciled.json`: 23 explicitly verified/full-text documented (19 original S3(b), 1 original S3(a)/(b), 3 expanded full-text-verified) + 20 expanded title/abstract-screened (`HYBRID_DEEP_RE`, frozen-backbone/code status unverified). Removed "cannot yet be verified" from Methods.

## Phases 1–7: Gap accounting, positive control, budget sensitivity, representativeness, restructuring, and capsule
- **R10-1/2/3/4:** `results/revision_r10/gap_accounting.json` — 5/10 reproduced (`stack_parkinsons` 105.2% expl., `glioma` 100.0%, `heart_qnn` 100.0%, `tudisco_heart_failure` 100.0%, `tudisco_diabetes` 100.0%), 5/10 not reproduced (`ckd`, `stack_pima`, `eeg_qsvm`, `li_pd_telemon`, `abdulsalam_cleveland`). Title updated to *"Evaluation asymmetries explain apparent quantum advantage in clinical machine learning"*.
- **R10-5/6/7:** `results/revision_r10/planted_advantage.json` — `planted_pqk` 6/6 `SURVIVES`; `planted_vqc` 0/6 `SURVIVES` (`NOT SUPPORTED`); `planted_gbm` 5/6 `REVERSED`, 1/6 `NOT SUPPORTED`.
- **R10-8/9/10:** Quantum budgets 16–32 configs vs 16 classical; `results/revision_r10/budget_sensitivity.json` (0/12 favouring quantum across 4/16/64 configs); `results/revision_r10/prediction_intervals.json` (95% DL PIs added).
- **R10-11:** `results/revision_r10/representativeness.json` — 10 re-executed tasks vs 126 non-executed S2-passed claims (Supplementary Table 16).
- **R10-12/13/14/15/16:** Box 1 retained as reporting tool; checklist comparison moved to SI Note 11; main text streamlined to 4 figures, 3 tables, 147-word abstract, ~3,300 words main text; BH FDR across 24 post-hoc tests in `results/revision_r10/posthoc_fdr.json`.
- **R10-17:** Added `Makefile` (`make reviewer-demo`) + `planted_advantage.py --demo` alongside `Dockerfile`.
