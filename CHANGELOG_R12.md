# AURA R12 Changelog

## R12-1: Integrity Audit of R10-to-R11 Author-Protocol Changes and Timestamps
- **Git timestamp check:** The latest commit in `HEAD` is `30146f41fcebe33434092d46bb511e466a937d21` (2026-11-29 21:57:09 +0530, Revision R8). Neither the R10 tolerance rule nor the R11 sign-and-CI fidelity rule was committed to git prior to the R11 corner-matched factorial reruns (the R11 rule was logged in the uncommitted working-tree file `CHANGELOG_R11.md` on 2026-11-30 23:15:18 +0530 before running `rerun_matched_factorials.py`). Accordingly, both R10 and R11 fidelity classifications are reported side-by-side in Supplementary Table 18, and this is stated explicitly in Methods.
- **Cause of every author-protocol $\Delta$ change between R10 and R11 (relative to commit `30146f41`):**
  1. `stack_parkinsons` ($+28.20\% \to +28.98\%$, $+0.78$ pp): R10 used `bench/field_audit/results/factors_parkinsons.json` (commit `30146f41`), which fixed `KernelStack(C=1, bandwidth=1)` and used 10-fold CV $\times$ 5 seeds (50 folds); R11 reran on the headline 5-fold CV $\times$ 5 seeds (25 folds) with inner-CV selection over 16 `KernelStack` configurations.
  2. `eeg_qsvm` ($-3.67\% \to -1.45\%$, $+2.22$ pp): R10 used `factorial_eeg` in `bench/revision_r7/run_r7_b1_b2_attribution.py` (commit `30146f41`), which fixed `FastPauliZQSVM(k=5, C=1.0)`; R11 reran with inner-CV selection over 16 `FastPauliZQSVM` configurations.
  3. `glioma` ($+0.00\% \to +0.40\%$, $+0.40$ pp): R10 used `factorial_glioma` (commit `30146f41`), which fixed `GliomaVQC(reps=2, lr=1.0, iters=60)`; R11 reran with inner-CV selection over 16 `GliomaVQC` configurations.
  4. `heart_qnn` ($+1.22\% \to +1.75\%$, $+0.53$ pp): R10 used `factorial_heart` (commit `30146f41`), which fixed `HeartQNN(layers=1, dropout=True)` and subset RNG `seed*100+te[0]`; R11 reran with inner-CV selection over 16 `HeartQNN` configurations and exact headline `train_fraction=0.1` (`SEED+1000+f`).
  5. `tudisco_heart_failure` ($-11.76\% \to +1.75\%$, $+13.51$ pp): R10 used `run_factorial_tudisco("hf")` in `bench/revision_r7/run_r7_b4_new_studies.py` (commit `30146f41`), which fixed `ReupAngleQNN(k=5, layers=4, reup=True, lr=0.03, epochs=50)`; R11 reran with inner-CV selection over 16 `ReupAngleQNN` configurations.
  6. `tudisco_diabetes` ($+0.03\% \to -4.31\%$, $-4.34$ pp): R10 used `run_factorial_tudisco("pima")` (commit `30146f41`), which fixed `TudiscoZFeatureQSVM(k=6, pauli="Z", reps=2, C=1.0)`; R11 reran with inner-CV selection over 16 `TudiscoZFeatureQSVM` configurations.
  7. `li_pd_telemon` ($-8.91\% \to -3.69\%$, $+5.23$ pp): R10 used `run_factorial_li_pd()` (commit `30146f41`), which fixed `LiParkinsonVQC(k=6, reps=1, lr=0.05, epochs=40)` and `StratifiedKFold(5)`; R11 reran with inner-CV selection over 16 `LiParkinsonVQC` configurations and `RepeatedStratifiedKFold(5, 5)`.
  8. `ckd`, `stack_pima`, `abdulsalam_cleveland`: unchanged ($0.00$ pp diff).

## R12-4: Pre-Registered Definition for $S$ and $E$ Confidence Intervals (`gap_accounting_v3.json`)
- For each task, cell-level Nadeau–Bengio standard errors ($\text{df}=24$) are recovered from `ci95` via $\text{SE}_c = (\text{ci95}_1 - \text{ci95}_0) / (2\,t_{0.975,24})$.
- $\text{SE}_S = \sqrt{\text{SE}_{\text{auth}}^2 + \text{SE}_{\text{sym}}^2}$ and $\text{SE}_E = \sqrt{\sum_{j=1}^k \text{SE}_{e_j}^2 + k^2 \text{SE}_{0\dots 0}^2}$, with 95% CIs $\pm t_{0.975, 24}\,\text{SE}$.
- Any qualifying task whose 95% CI for $S$ includes 0 is flagged as `"descriptive decomposition"`.

## R12-6: Pre-Registered Like-for-Like Representativeness Definition (`representativeness_v3.json`)
- Apply the exact same title/abstract regular-expression extractors (`YEAR_RE`, `QUBIT_RE`, `N_RE`, `CODE_RE`, venue match) to **both** the 8 re-executed studies (10 tasks) and the 126 non-executed S2-passed records, while also reporting full-text-verified metadata for the 10 executed tasks separately.
