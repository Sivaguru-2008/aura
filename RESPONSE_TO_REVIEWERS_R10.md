# Response to Reviewers — Revision R10

We thank the reviewer for a rigorous, constructive critique. Below we address every major (M1–M9) and minor (m1–m6) point and report all results that became more modest or negative.

---

## Major Concerns

### M1. Gap accounting (not only pooled main effects)
- **Change:** Replaced main-text Table 1 with a complete gap-accounting table (`manuscript.tex` Table 1, `fig_r10_gap_accounting.pdf`, `results/revision_r10/gap_accounting.json`) reporting Published $\Delta$, Reproduced Author-Protocol $\Delta$, Fidelity Classification, Symmetric $\Delta$, Verdict, and **% of author-to-symmetric shift explained** by the factorial factors (plus top factor).
- **Title decision (R10-4):** Although in all 5/5 reproduced tasks the orthogonal factorial main effects explained **100.0%–105.2%** of the author-to-symmetric shift (led by comparator tuning in all 5), only 5/10 tasks reproduced the published gap within tolerance. We therefore changed the title from *"Evaluation asymmetries manufacture quantum advantage in clinical machine learning"* to ***"Evaluation asymmetries explain apparent quantum advantage in clinical machine learning"***.

### M2. Reproduction fidelity
- **Change:** Pre-specified the reproduction-fidelity tolerance in `CHANGELOG_R10.md` before evaluation: $|\Delta_{\text{pub}} - \Delta_{\text{reprod}}| \le \max(3.0\text{ pp}, \text{CI}_{95}\text{ half-width})$. Exactly **5/10 tasks** reproduced within tolerance (`stack_parkinsons`, `glioma`, `heart_qnn`, `tudisco_heart_failure`, `tudisco_diabetes`), and **5/10 tasks** were classified as **Not reproduced as published** (`ckd`, `stack_pima`, `eeg_qsvm`, `li_pd_telemon`, `abdulsalam_cleveland`). Causal attribution claims in the main text are restricted strictly to the 5 reproduced tasks (Results, Table 1).

### M3. Null-bias positive control
- **Change:** Built `bench/revision_r10/planted_advantage.py` (`results/revision_r10/planted_advantage.json`, Fig. 2b, Supplementary Table 17a) running the **unchanged** 5×5 nested CV audit harness on synthetic tabular datasets ($n \in \{300, 1000\}$, $d = 8$, label noise $\in \{0\%, 10\%, 20\%\}$):
  - **Planted Projected Quantum Kernel (Huang et al. 2021):** **6/6** conditions returned **`SURVIVES`** ($\Delta = +11.78$ to $+26.60$ pp, $p \le 7.46 \times 10^{-3}$), demonstrating the harness is not biased toward the null.
  - **Planted 8-qubit random VQC:** **0/6** returned `SURVIVES` (all 6 `NOT SUPPORTED`, $\Delta = -3.60$ to $+3.60$ pp), reported honestly in Results and Discussion: gradient-trained 8-qubit VQCs failed to learn even a VQC-generated target under 40–60 epochs at $n \le 1000$.
  - **Planted classical GBM/tree rule:** **5/6** returned **`REVERSED`** ($\Delta = -11.62$ to $-32.98$ pp) and 1/6 `NOT SUPPORTED` ($n=300$, 20% noise: $-7.20$ pp, $p=0.0621$), demonstrating symmetric sensitivity.

### M4. Tuning-budget symmetry
- **Change:** Extracted per-task quantum-arm budgets (16–32 configurations, 3-fold inner CV) alongside the 16-configuration classical budget (Supplementary Table 15a). Ran a classical budget sensitivity across 4, 16, and 64 configurations on the 4 smallest tasks (`tudisco_heart_failure`, `abdulsalam_cleveland`, `ckd`, `stack_pima`; `results/revision_r10/budget_sensitivity.json`, Supplementary Table 15b). **0/12** runs favoured quantum models ($\Delta = -1.41$ to $-11.41$ pp).

### M5. Heterogeneity and prediction intervals
- **Change:** Added **95% DerSimonian–Laird prediction intervals** ($\hat{\mu} \pm t_{k-2, 0.975}\sqrt{\text{SE}^2 + \tau^2}$) alongside every pooled CI in the Results prose, Table 2, and Fig. 2a (`results/revision_r10/prediction_intervals.json`). All prediction intervals cross zero: overall re-test $[-16.68, +6.21]$ pp; untuned comparator $[-10.71, +25.39]$ pp; global preprocessing $[-2.79, +2.92]$ pp; subject leakage $[-394.4, +391.6]$ pp.

### M6. Representativeness of the 10 tasks
- **Change:** Added Supplementary Table 16 (`results/revision_r10/representativeness.json`) comparing the 10 re-executed tasks (8 studies) against the 126 non-executed S2-passed claims (plus 3 deferred studies) on year, qubits, sample size, *Scientific Reports* share ($50.0\%$ vs $9.5\%$), and OA/data availability, with a selection-bias paragraph in Supplementary Note 11.

### M7. Checklist repositioning
- **Change:** Applied Option (b): retained Box 1 as a reporting checklist derived from the audit's failure modes, moved the classical-vs-QML comparison to Supplementary Note 11, removed it from the abstract, replaced Fig. 1c with the planted-advantage control in Fig. 2b, and added one sentence in the main text noting the modest, non-robust difference (attenuating to $q_{\text{BH}} = 0.0515$ under FDR).

### M8. Focus and 4-figure cap
- **Change:** Streamlined the main text to ~3,300 words (within the 4,500-word limit), 3 main tables, and **4 main figures**: Fig. 1 (gap accounting), Fig. 2 (attribution + prediction intervals + positive control), Fig. 3 (6-class & 5-class CheXpert + Diabetes EHR + Pareto), Fig. 4 (Pauli–Fourier spectral collapse + Fourier surrogates). Moved C4 noise, C5 sweep, 16-qubit scaling, fairness/DCA, BraTS M3, and 10-seed macro analysis to the SI with one summary sentence each in the main text.

### M9. p-values and post-hoc multiplicity
- **Change:** Removed p-values from main-text prose wherever CIs against the margin convey the result (retained in tables), labeled all post-hoc analyses "descriptive", and applied Benjamini–Hochberg FDR across all $m=24$ post-hoc tests (`results/revision_r10/posthoc_fdr.json`, Supplementary Table 17b). Under BH FDR, 5-class C1b ($q=0.0528$) and all checklist comparisons ($q \ge 0.0515$) became non-significant, while all CheXpert/EHR/Fourier/C4/16q/Age findings remained $q < 0.001$.

---

## Minor Concerns
- **m1 (Truncated abstract):** Escaped all `%` in numeric text (`update_r10_manuscript.py`, `make_r8_tables.py`); verified full 147-word abstract (no p-values, within 150-word *npj Digital Medicine* limit) renders on `results/revision_r10/page1-01.png`.
- **m2 (S3(b) reconciliation):** Reconciled all 43 S3(b) exclusions in `results/revision_r10/s3b_reconciled.json` (23 explicit/full-text + 20 expanded title/abstract regex); removed "cannot yet be verified" from Methods and updated Limitation 6.
- **m3 (CLI `--task`):** Enforced `choices=list(ALL_TASKS) + ["all"]` in `aura/audit.py`; verified `python -m aura.audit --task ckd` from a fresh clone (`REVERSED`, $\Delta = -9.65$ pp, $p=0.000915$).
- **m4 (Containerised capsule):** Added `Makefile` (`make reviewer-demo`) alongside `Dockerfile` and `planted_advantage.py --demo`; documented in Code Availability and `R10_HUMAN_TODO.md` (Code Ocean upload).
- **m5 (Fig. 1c):** Replaced with Fig. 2b (planted-advantage control); checklist details moved to SI.
- **m6 ("Pending"):** Removed resolved "pending" statements from Limitations 4–6 and Methods.
