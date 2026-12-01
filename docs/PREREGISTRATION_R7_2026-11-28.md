# Revision R7 Pre-Registration & Protocol Amendment (OSF-Ready)

- **Registration Date:** 2026-11-28 (frozen before R7 confirmatory test-set evaluation on 5-class CheXpert and the 63,518-patient Diabetes EHR cohort)
- **Prior Baseline Registration:** [PREREGISTRATION_v6_2026-10-03.md](PREREGISTRATION_v6_2026-10-03.md)
- **Principal Investigator:** Sivaguru R. M. (Independent Researcher, Chennai, India)
- **Status:** Frozen protocol document ready for external OSF / Zenodo archival deposit; SHA-256 hashes of all R7 output JSONs are pinned in `results/revision_r7/manifest.json` (`reproduce_paper.py`).

## 1. Pre-Specified R7 Hypotheses & Endpoints

### 1.1 Literature Audit & Attribution (Analyses B1–B4)
- **B1 Claimed-Magnitude Inference & 3-Way Verdicts:** For every re-executed clinical QML task, we test both $H_0^{\text{zero}}: \Delta = 0$ and $H_0^{\text{pub}}: \Delta = \Delta_{\text{published}}$ using Nadeau–Bengio variance-corrected $t$-tests ($\text{df}=24$ across $5\times 5$ repeated CV) and report $80\%$-power minimum detectable effects ($\text{MDE}_{80}$). Tasks are classified into three exhaustive verdicts: `Reversed` ($95\%$ NB CI strictly $< 0$), `Claimed magnitude excluded` (CI excludes $\Delta_{\text{published}}$ or point claim refuted in $0/200$ splits), or `Inconclusive`.
- **B2 Factorial Attribution & Meta-Analysis:** Complete $2^k$ asymmetric-factor designs are executed on all 10 re-executed clinical QML tasks; factor main effects are extracted by exact orthogonal OLS and pooled via DerSimonian–Laird random-effects meta-analysis (`bench/revision_r7/merge_b1_b2_10tasks.py`).
- **B3 Checklist Validation:** Discriminant validity compares 20 consecutive open-access genuine clinical-ML prediction papers (*npj Digital Medicine* and *Scientific Reports*, 2025–2026, via Europe PMC) against the audited clinical QML studies via one-sided Mann–Whitney $U$. Predictive validity computes Spearman $\rho$ between core asymmetry-item violations and manufactured performance inflation across all 10 tasks.
- **B4 Expanded Multi-Database Search:** PubMed ($231$) expanded on `2026-11-28` across OpenAlex ($200$), arXiv ($100$), and Europe PMC ($50$) -> $581$ raw -> $518$ deduplicated -> $10$ re-executed tasks (adding Tudisco et al. Heart Failure, Tudisco et al. Pima Diabetes, Li et al. PD Telemonitoring, and Abdulsalam et al. Cleveland Heart Disease).

### 1.2 Large-Cohort Confirmatory & Sensitivity Protocol (Analyses A4, B5, C1–C6)
- **A4 5-Class Confirmatory Retraining:** Drop dead Class 3 (COPD, $0$ occurrences across DEV and FRESH splits) and rename Class 4 `Malignancy` to `Lung lesion` so all arms optimize and normalize strictly over the 5 active diagnoses (`0: Normal, 1: Pneumonia, 2: Heart Failure, 3: Lung lesion, 4: Pneumothorax`) across C1 ($y_{u0}/y_{u1}$), C1b (10-seed CNOT ablation), C2 (36 configs/arm + 10 seeds), and multi-label BCE sensitivity.
- **B5 Second Large Clinical Cohort (UCI Diabetes 130-US Hospitals EHR):** Strictly deduplicated to first encounter per unique `patient_nbr` ($71{,}518$ unique patients: $8{,}000$ development split $6{,}400/1{,}600$ with seed $7$ and 1st/99th-percentile scaling fitted on training patients only; $63{,}518$ untouched test patients) predicting 30-day hospital readmission (`<30`), using identical C2 36-config search per arm, temperature scaling, and Order-1 Fourier LR dequantization surrogate.
- **C1 Demographic Fairness & C3 Clinical Translation:** Join `Sex` and `Age` from CheXpert metadata onto the $56{,}534$ test patients; report per-diagnosis $\Delta\text{NLL}$, class-balanced macro-$\Delta\text{NLL}$, argmax sensitivities, true-positive counts, and decision-curve net-benefit differences $\Delta\text{NB}(p_t)$ alongside demographic subgroup breakdowns.
- **C4 Noise-Aware Quantum Simulation:** Stratified $5{,}000$-patient CheXpert subsample evaluated across analytic statevector, ideal $1{,}024$-shot `AerSimulator`, and `FakeMarrakesh` (`q0..q7` linear chain physical coupling and calibration noise model, $1{,}024$ shots).
- **C5 Regime Boundary Sweep:** Semi-synthetic pairwise interaction strength sweep $\lambda \in \{0, 0.25, 0.5, 1.0, 2.0, 4.0\}$ on CheXpert features comparing PoE, Gated Head, VQC ($s=0.5, 1.0$), Order-1 Fourier LR, and Order-2 Fourier LR.
- **C6 Margin Anchoring:** Quantify what $\pm 0.010$ nats corresponds to in calibration ECE ($\Delta\text{ECE}$) and clinical Heart Failure net benefit at $p_t = 0.20$.

## 2. Explicit Deviations & Post-Hoc Disclosed Items
- **Complete `v7_capacity` 8q & 16q Grid (6 configs × 4 seeds, 5 classes):** Explicitly labeled `POST-HOC` (executed after test unblinding to close the $3/6$-config, 1-seed missingness from the prior 6-class R6 run).
- **Human Second-Rater Status:** No fabricated human second-rater scores or $\kappa$ are included; the blinded packet (`docs/second_rater/send_to_rater/`) is prepared for independent human scoring.
