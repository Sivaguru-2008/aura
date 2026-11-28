# Additional File 1 — Protocol and Pre-Registration Registry

This registry documents every pre-registered and pre-specified protocol governing the analyses in *Symmetric evaluation of shallow quantum machine learning in healthcare*, along with the repository commit hashes establishing chronological precedence prior to test scoring and explicit disclosures of post-hoc analyses and protocol deviations.

## 1. Repository-Registered Protocols (Committed Prior to Execution)

| Protocol Document | Scope & Governed Analyses | Protocol Commit (UTC+05:30) | Result / Execution Commit | Blinded to Test Cohort at Deposit? |
| :--- | :--- | :--- | :--- | :--- |
| `docs/PREREGISTRATION_v6_2026-10-03.md` | **Primary 56,534-patient confirmatory trial (C1)**, 7-channel entanglement ablation (C1b), symmetric 36-configuration search (C2), $\pm 0.010$-nat TOST equivalence rule, mechanistic analyses (M1–M3), factorial dissections (F1–F3), and 17-item checklist scoring | `61e777b` (2026-10-03) | `aura/artifacts/v6_confirmatory.json`, `v6_mechanism.json`, `factors_*.json` | **Yes** — zero images or rows beyond the first 8,000 CheXpert development patients had been extracted or scored |
| `docs/PREREGISTRATION_CHEXPERT.md` | External institutional transfer from MIMIC-CXR to CheXpert ($n = 4{,}800$ test, $3{,}200$ calibration) | `fa8c2b6` (2026-08-19 13:49) | `b792212` (2026-08-19 14:08) | **Yes** |
| `docs/PREREGISTRATION_ADDENDUM_2026-10.md` | MIMIC-CXR ($n = 447$) TOST equivalence (A), patient bootstrap (B), 5 patient-disjoint re-splits (C), and 7-qubit data re-uploading ablation (D) | `3a75d19` (2026-10-02 13:36) | `d4052fb` (2026-10-02 14:01) | **C & D: Yes**; **A & B: No** (re-inference on existing $n=447$ predictions, explicitly disclosed) |
| `docs/PREREGISTRATION_ADDENDUM_2026-10b_CHEXPERT_INTERNAL.md` | Out-of-sample CheXpert development test ($n = 1{,}600$) matched-optimizer comparison (E1) and 10-seed entanglement check (E2) | `3a54488` (2026-10-02 21:06) | `76eacb7` (2026-10-02 22:03) | **Yes** |

## 2. Pre-Specified Protocols Dated in Repository Text

| Protocol Document | Scope & Governed Analyses | Status & Disclosure |
| :--- | :--- | :--- |
| `docs/FIELD_AUDIT_PROTOCOL.md` | PubMed search query (`2019-01-01` to `2026-08-31`, $N = 231$), S1–S3 screening rules, author-reproduction fidelity rule, and $5 \times 5$ nested symmetric CV protocol | Fixed 2026-09-21 prior to full-text eligibility scoring; designated *pre-specified* in the manuscript because its initial text predated git commit pinning (subsequently locked in `61e777b` for F1–F3 and Heart QNN) |
| `docs/PREREGISTRATION_QKL_BRATS2020.md` | BraTS 2020 10-qubit Quantum Kernel Learning vs RBF-SVM evaluation ($n = 369$ full and $n = 111$ encoder-held-out subjects) | Fixed 2026-09-21; main text foregrounds the stricter $n = 111$ encoder-disjoint holdout cohort to enforce Rule P3 |

## 3. Post-Hoc Revision & Upgrade Analyses (Explicitly Labeled Post-Hoc in Manuscript)

All analyses added after initial confirmatory scoring are labeled *post-hoc* in the manuscript text and tables:
1. **10-Seed Initialization Stability (`C1` and `C2`, `results/revision_r5/r5_seeds.json`):** Evaluates initialization variance across `SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]` strictly on the canonical development split (`perm[:6400]` train, `perm[6400:8000]` calibration).
2. **Class-Conditional Likelihood Decomposition, Decision Curve Analysis, and Subgroup Calibration (`Table 4`, `Figure 4`, `results/revision_r5/r5_canonical.json`):** Disaggregates confirmatory predictions across the five active clinical diagnoses, evaluating class-balanced macro-NLL TOST, Net Benefit curves, and per-class Brier/reliability profiles.
3. **Scale-Matched Fourier/Polynomial Surrogates & Covariate Scale-Drift Stress Test (`Table 3 Panel C`, `Figure 2d`, `Figure 3c–d`, `results/revision_r5/r5_mechanisms.json`):** Evaluates classical trigonometric ($s \in \{0.5, 1.0\}$) and polynomial regressions alongside periodic vs bounded quantum encodings across $\alpha \in [0.5, 2.5]$.
4. **Wider 8- and 16-Qubit Data Re-Uploading Capacity Analysis (`Table 5`, `aura/artifacts/v7/v7_capacity.json`):** Fixed in `aura/ml/evaluation/v7_capacity.py` prior to single test evaluation; records the hardware crash deviation on the 16-qubit GPU grid (3 of 6 configurations completed).
5. **Statistical Bug Remediation Log:** In Parkinson's voice subject-grouped factorial cells (`factors_parkinsons.json`), 10-fold group splitting on 8 healthy control subjects (which left 20% of folds with zero negative controls) was replaced with 5-fold `StratifiedGroupKFold` $\times$ 10 seeds (50 non-degenerate folds).
