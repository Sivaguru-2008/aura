# Independent checklist scoring: instructions

You are asked to score seven published studies against a 17-item checklist, **independently**.
Please do not look at the manuscript, its supplement, or anyone else's scores until you have returned the sheet.

## How to score
1. Read each study's methods and results (links below).
2. For every study and item, enter YES, NO or NA in `scoring_sheet.csv`, using **only** the rule written for that item below.
3. In the last column, paste the sentence (or name the section or table) that supports the score. If the paper is silent, score NO and write "not reported".
4. Return the completed CSV. Expected time: about 2 to 3 hours.

## Studies
- `parthasarathi2025`: Parthasarathi et al. 2025, PeerJ Comput Sci 11:e2789. https://doi.org/10.7717/peerj-cs.2789
- `daga2026`: Daga et al. 2026, Sci Rep 16 (Parkinson's + Pima). https://doi.org/10.1038/s41598-026-56928-1
- `aksoy2024`: Aksoy et al. 2024, J Med Syst 48:29. https://doi.org/10.1007/s10916-024-02048-0
- `akpinar2025`: Akpinar & Oduncuoglu 2025, Sci Rep 15:25935. https://doi.org/10.1038/s41598-025-97067-3
- `ghisoni2026`: Ghisoni et al. 2026, Sci Rep 16:3719. https://doi.org/10.1038/s41598-025-33825-7
- `jahin2025`: Jahin et al. 2025, Comput Biol Med 197:110976. https://doi.org/10.1016/j.compbiomed.2025.110976
- `chen2026`: Chen et al. 2026, Proc SPIE 13930:1393019 (PROSTATEx multi-parametric MRI). https://doi.org/10.1117/12.3085665

## Checklist rules

**Item 1 (Independent Calibration).** YES if predicted probabilities are calibrated separately per model arm using dedicated validation data; NO if models are evaluated using raw, unscaled logits or if only one arm is scaled.

**Item 2 (Validation-Only Calibration).** YES if calibration parameters (e.g. temperature T) are fitted strictly without test-set access; NO if test labels/features are accessed during calibration.

**Item 3 (Calibration Metrics Reported).** YES if probability calibration metrics (ECE, Brier score) are reported alongside discrimination metrics (AUROC); NO if only thresholded accuracy is reported.

**Item 4 (Matched Tuning Budget).** YES if classical baselines receive an equivalent or greater number of hyperparameter search trials across standard model families; NO if classical baselines are evaluated under default, untuned settings.

**Item 5 (Nested CV / Isolated Selection).** YES if model hyperparameters are selected via nested cross-validation or isolated validation splits; NO if hyperparameters are tuned on the test set.

**Item 6 (Competitive Nonlinear Baselines).** YES if classical comparators include standard nonlinear model families (GBDT, Random Forests, SVM-RBF, MLPs); NO if compared only against deliberately restricted linear models.

**Item 7 (Explicit Architecture Parameters).** YES if parameter counts, qubit counts, circuit depth, and optimizer stopping conditions are documented; NO if unspecified.

**Item 8 (Patient-Disjoint Partitioning).** YES if dataset partitions guarantee zero patient overlap (|S_train ∩ S_test| = 0); NO if patient records cross partition boundaries.

**Item 9 (Grouped Repeated Measures).** YES if cross-validation groups repeated measurements (temporal EEG epochs, repeated phonations) by subject identifier; NO if repeated recordings are split randomly as independent instances; N/A if dataset contains strictly one record per subject.

**Item 10 (In-Fold Feature Preprocessing).** YES if dimensionality reduction (PCA), standardization, and imputation are fitted strictly on training folds; NO if fitted on pooled data prior to partitioning.

**Item 11 (Paired Inferential Testing).** YES if superiority claims are evaluated using paired hypothesis tests or uncertainty intervals on performance differences; NO if asserted from point estimates alone.

**Item 12 (Dependency Correction).** YES if repeated cross-validation incorporates dependency corrections (e.g. Nadeau-Bengio) accounting for outer-fold data overlap; NO if conventional paired t-tests treat overlapping CV folds as independent.

**Item 13 (Multiplicity Adjustment).** YES if multiplicity corrections (Holm-Bonferroni) are applied across the family of pairwise model comparisons; NO if unadjusted.

**Item 14 (Formal Equivalence Testing).** YES if equivalence claims are substantiated via Two One-Sided Tests against a pre-specified margin; NO if equivalence is asserted from failure to reject the null.

**Item 15 (Complete Outcome Reporting).** YES if all evaluated comparator arms and negative results are disclosed; NO if unfavorable baselines are selectively omitted.

**Item 16 (Immutable Derived Artifacts).** YES if every reported metric corresponds to a public, reproducible on-disk artifact with cryptographic hashes; NO if numbers exist only in manuscript text without verifiable code checkpoints.

**Item 17 (Mechanistic Code Verification).** YES if claimed quantum physical mechanisms (e.g. entanglement) are verified through ablation experiments demonstrating causal necessity; NO if claimed without empirical mechanism testing.
