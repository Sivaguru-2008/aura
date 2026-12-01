# Letters to the authors of the re-tested studies: DRAFTS, NOT SENT

Purpose: before submission, give each group our findings and code, ask for corrections, and
report their replies (or non-replies) in the manuscript. These are drafts for the author to
review and send personally from their own address. Use the corresponding-author address printed
in each paper. Record the date sent and any reply in `docs/correspondence/REPLIES.md`; only then
add the "authors were contacted on ..." sentence to the manuscript.

Every number below is taken from `bench/field_audit/results/*.json` (updated 23 Nov 2026).

---

## Common text (adapt per letter)

Subject: Re-analysis of your [journal, year] study: findings and code shared before publication

Dear Dr [surname],

I am writing about your article "[title]" ([journal] [year]; doi:[doi]). As part of a methods
study on how claimed benefits of quantum models in clinical machine learning hold up when the
quantum and classical models receive the same care, I re-implemented your pipeline from the paper
and re-tested its central claim. I am contacting you before submission so that you can point out
anything I have misread or implemented differently, and so that your response can be reported
alongside the results.

The protocol, written before any study was run, has two arms: a reproduction arm that follows your
described protocol as closely as the paper allows (choices where the paper is silent are recorded),
and a symmetric arm in which the quantum model and a nested-selected classical comparator (logistic
regression, RBF-SVM, random forest, gradient boosting, MLP) are evaluated on identical repeated
cross-validation folds (5 x 5) with leakage-free preprocessing and the Nadeau-Bengio corrected
resampled t-test.

[STUDY-SPECIFIC PARAGRAPH]

The code, result files and protocol are public: github.com/Sivaguru-2008/aura
(`bench/field_audit/`, `docs/FIELD_AUDIT_PROTOCOL.md`). If your own code or exact splits are
available, I would gladly re-run with them and report any difference. I would be grateful for any
correction, and with your permission I will report your reply in the paper; if you prefer not to
reply, the paper will say only that the authors were contacted on [date].

With thanks and kind regards,
Sivaguru R. M.
Independent researcher, Chennai, India

---

## 1. Chronic kidney disease: Parthasarathi et al., PeerJ Comput Sci 2025;11:e2789 (doi:10.7717/peerj-cs.2789)

Following your protocol on the 13 reported LASSO features (10-fold cross-validation, preprocessing
on the full data, without the sparse-autoencoder augmentation, whose settings I could not recover
from the paper), the VQC reached 83.5% (SD 6.0) accuracy rather than the reported 99.2%, while SVM,
random forest, logistic regression and MLP reached 96.0-97.8%. Under the symmetric protocol the VQC
reached 87.7% against 97.4% for the nested-selected classical arm (difference -9.65 points, 95% CI
-14.9 to -4.4, p = 0.0009). The steps where my implementation may differ from yours are the
sparse-autoencoder augmentation (in particular, whether synthetic rows were generated before or
after the train/test split), the Kalman-filter imputation, and the VQC encoding. Could you tell me
how these were done, and whether the 99.2% was measured on a held-out set containing no augmented
rows?

## 2. Glioma grading: Akpinar & Oduncuoglu, Sci Rep 2025;15:25935 (doi:10.1038/s41598-025-97067-3)

Your 5-fold result reproduced: the VQC reached 85.6% accuracy, and the classical models reached
79.3-85.3% (SVC 85.3%). Under the symmetric protocol the VQC reached 85.6% against 85.4% for the
nested-selected classical arm (difference +0.19 points, 95% CI -1.2 to +1.6, p = 0.78), which agrees
with your own description of the VQC as comparable to XGBoost and GBM. One methodological point: the
ensemble feature selection appears to have been run on the full dataset before cross-validation.
Was feature selection repeated inside each fold, and were the classical models tuned?

## 3. Quantum-kernel stacking: Daga et al., Sci Rep 2026;16 (doi:10.1038/s41598-026-56928-1)

Your claims reproduce under your protocol (global PCA, 10-fold by recording, untuned RBF-SVM):
stacking specificity 87.5% against 60.4% on Parkinson's, and sensitivity 69.8% against 56.7% on
Pima. Under the symmetric protocol they do not: Parkinson's specificity 43.3% vs 43.0% (p = 0.98,
with subjects grouped), Pima sensitivity 69.3% vs 74.6% (p = 0.067). A pre-registered factorial
analysis then separated three differences between the protocols. On Parkinson's, refitting PCA
inside each fold left the gap in place (+29.9 points, p = 0.005), in line with your own sensitivity
analysis; grouping folds by subject alone (+3.0 points, p = 0.74) or nested selection of the
comparator alone (+0.1 points, p = 0.99) removed it. The UCI Parkinson's data contain about six
recordings per subject. On Pima the published-protocol gap was +14.8 points (p < 0.001);
refitting PCA inside each fold left it at +14.2 points, while nested selection of the comparator
alone turned it into -4.1 points (p = 0.14). Was subject grouping used anywhere in your cross-validation, and was the
RBF-SVM comparator tuned?

## 4. Schizophrenia EEG: Aksoy et al., J Med Syst 2024;48:29 (doi:10.1007/s10916-024-02048-0)

On per-recording features (one row per subject; DWT statistics on Cz), across 200 random 70/30
splits the QSVM averaged 52% and logistic regression 69%, and no split reached 100%; your paper
reports 100% for the QSVM and also for logistic regression, random forest and SVM. Under the
symmetric protocol the QSVM trailed the classical arm by 7.6 points (95% CI -23.0 to +7.8,
p = 0.32). We then tested whether epoch-level splitting could produce near-perfect accuracy:
splitting 1-, 2- or 5-second epochs at random, so that epochs from one person fall on both sides,
raised accuracy by about five points over subject-grouped splits but never above 69% for any model,
and no split reached 100%. So epoch-level leakage does not explain the published figure, and I could
not find another explanation from the paper. Your table's accuracies move in steps of 1/26, which
suggests one row per subject. Could you tell me the unit of each row in your classification table, how the wavelet features were
computed, whether PCA was fitted before the split, and the random seed?

## 5. Heart disease QNN: Ghisoni et al., Sci Rep 2026;16:3719 (doi:10.1038/s41598-025-33825-7)

Following your protocol on the 918-patient UCI corpus (70/30 split, a 10% training subset of 65
patients, 276 test patients, training stopped when the test-set cost stopped decreasing, ten
initialisations), the one-layer QNN with dropout reached 70.1% accuracy, against 76.1% for the
3x52 classical network and 75.3% for the perceptron, so I could not reproduce the low-data gap
(82.72% vs 80.51%). Differences that may matter: the encoding range and rotation axis (I used RY and
searched the range), the maximum number of epochs, and how the 10% subset was drawn. Is that reading
of your protocol correct, and could you share the exact subset or seeds? We note that your classical
search (4,480 architectures) was broader than the quantum one, and we score your study accordingly.

---

## Letters Prepared for Revision R7 Expansion Studies & Deferred Studies (Status: Drafted, Pending Dispatch)

Note: Consistent with strict reporting transparency, these letters are archived drafts ready for author dispatch; no replies are claimed until external email correspondence occurs.

### 6. Tudisco, Volpe & Turvani — Heart Failure & Pima Diabetes (`arXiv:2505.20804` / IEEE IJCNN 2025)

**To:** Antonio Tudisco, Deborah Volpe, Giovanna Turvani (Politecnico di Torino)  
**Subject:** Inquiry regarding preprocessing scope and classical comparators in your IJCNN 2025 QML healthcare benchmark  

Dear Dr. Tudisco and colleagues,  

We reproduced your Heart Failure ($n = 299$, 5-qubit re-uploading QNN) and Pima Diabetes ($n = 768$, ZFeatureMap QSVM) experiments as part of a systematic audit of evaluation asymmetries in clinical QML (*npJ Digital Medicine* revision R7). When placing your quantum architectures and nested-selected classical models (logistic regression, SVM-RBF, random forest, gradient boosting) on identical in-fold standardized 5×5 CV splits, quantum F1 trailed tuned classical models by $-10.76\%$ on Heart Failure (95% NB CI $[-21.3\%, -0.2\%]$) and $-9.16\%$ on Diabetes ($[-14.4\%, -4.0\%]$). In our factorial decomposition, replacing the fixed classical comparator with a nested-selected classical ensemble shifted the difference by $+17.4$ and $+5.7$ F1 percentage points respectively. Could you confirm your exact random train/test split seeds and classical hyperparameter tuning budgets in your public repository?

---

### 7. Li et al. — Parkinson's Telemonitoring (`Sci Rep` 16:32849, 2026)

**To:** Corresponding author, *Scientific Reports* `10.1038/s41598-026-62606-z`  
**Subject:** Question on subject-level grouping across longitudinal voice recordings in UCI Parkinson's Telemonitoring  

Dear Authors,  

Your 2026 *Scientific Reports* study evaluates a 6-qubit `EfficientSU2` VQC on the UCI Parkinson's Telemonitoring cohort ($5{,}875$ voice recordings from $42$ subjects). In our reproduction, we noticed a sharp contrast between recording-level random splits and `StratifiedGroupKFold` subject-disjoint splits across the $42$ participants: under ungrouped splits, flexible classical ensembles (XGBoost/RF) memorize participant acoustic signatures to $99.3\%$ accuracy (compared with $54.7\%$ for VQC), whereas enforcing strict subject-level holdout brings both classical ($48.2\%\text{–}53.8\%$) and quantum ($52.5\%$) models near chance ($\Delta = +0.89\%$, 95% CI $[-6.4\%, +8.2\%]$, inconclusive). Could you share how subject identifiers (`subject#`) were handled across train/test splits and any label definition details used in your pipeline?

---

### 8. Abdulsalam, Meshoul & Shaiba — UCI Cleveland Heart Disease (`IASC` 36:761–779, 2023)

**To:** Souham Meshoul, Ghada Abdulsalam, Hadil Shaiba (`sbmeshoul@pnu.edu.sa`)  
**Subject:** Question regarding train/test feature-selection scope and classical tuning in your Bagging-QSVC study  

Dear Prof. Meshoul and colleagues,  

Thank you for making your Cleveland Heart Disease notebook publicly available (`ghada000/Heart_Disease_Prediction_Using_Ensemble-Quantum_ML`). In our 5×5 symmetric nested CV re-execution across all $303$ UCI Cleveland records (`SimpleImputer` + RFE-5 + `ZZFeatureMap` Bagging-QSVC vs nested-selected classical models), Bagging-QSVC averaged $77.4\%$ vs $83.2\%$ classical ($\Delta = -6.14\%$, 95% NB CI $[-12.0\%, -0.3\%]$, $p_{\text{vs published}} = 0.00067$). Could you confirm whether RFE feature selection and MinMax scaling in your workflow were fit prior to the 80:20 train/test split and whether SVM/ANN hyperparameters were left at library defaults?

---

### 9. Short Code-Request Drafts for Deferred S3 Studies (Jahin et al. PMID 40865268, Chen et al. PMID 42046760, Choi et al. PMID 41966795)

**Subject:** Request for implementation details / exact cohort split to enable symmetric benchmark inclusion  

Dear Authors,  

We are conducting a systematic methodological audit of clinical QML claims (*npj Digital Medicine*). Your study met our full-text inclusion criteria, and we would be grateful if you could share training scripts, exact dataset split indices/preprocessing code, and hyperparameter search logs so we can evaluate your quantum architecture alongside matched, independently calibrated classical comparators under identical fold partitions. We will report all verified responses transparently in our correspondence ledger.
