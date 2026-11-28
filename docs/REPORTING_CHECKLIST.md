# Reporting Checklist Mapping — TRIPOD+AI, PRISMA 2020, and CLAIM

**Manuscript:** *Symmetric evaluation of shallow quantum machine learning in healthcare*  
**Target Journal:** *npj Digital Medicine* (Article)  
**Author:** Sivaguru R. M.

This document maps the manuscript and Supplementary Information against three established biomedical reporting guidelines appropriate to its hybrid design (pre-registered confirmatory model comparison + imaging feature pipeline + systematic literature re-implementation audit):
1. **TRIPOD+AI** — Collins, G. S. et al. *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* *BMJ* **385**, e078378 (2024). (27 main items, 52 sub-items)
2. **PRISMA 2020** — Page, M. J. et al. *The PRISMA 2020 statement: an updated guideline for reporting systematic reviews.* *BMJ* **372**, n71 (2021). (Applied to the PubMed-scoped clinical QML audit)
3. **CLAIM** — Mongan, J., Moy, L. & Kahn, C. E. Jr. *Checklist for Artificial Intelligence in Medical Imaging (CLAIM).* *Radiol. Artif. Intell.* **2**, e200029 (2020).

**Design Note:** This study is a methodological evaluation and comparative audit rather than a clinical deployment claim for a diagnostic device. No clinical deployment of any evaluated quantum or classical model is recommended.

Legend: **Reported** = fully addressed · **Partial (limitation stated)** = addressed to the extent supported by de-identified retrospective corpora, with boundary conditions stated in *Discussion — Limitations* · **N/A** = not applicable to secondary methodological evaluation.

---

## 1. TRIPOD+AI Checklist Mapping (Collins et al., *BMJ* 2024)

| Item | Guideline Requirement | Status | Manuscript / Supplement Location |
| :--- | :--- | :---: | :--- |
| **1** | Title identifies evaluation of prediction models, target domain, and study focus | Reported | Title (*Symmetric evaluation of shallow quantum machine learning in healthcare*) |
| **2** | Abstract summarizes background, methods, cohorts, results, and interpretation | Reported | Abstract ($\le 150$ words, unstructured per *npj Digital Medicine* format) |
| **3a** | Healthcare context, rationale for auditing quantum ML claims in digital health | Reported | *Introduction*, paragraphs 1–3 |
| **3b** | Intended context and role in clinical pathway | Reported | *Introduction*, paragraphs 4–5; *Discussion* (research testbed; not intended or validated for clinical use); *Limitations* #3 |
| **3c** | Health inequalities and condition-level disparities | Partial (limitation stated) | Condition-stratified disparities across rare/acute vs common diagnoses reported in *Results* (Table 4, Fig. 4); demographic fairness attributes (age/sex/race) not linked in cached feature tensors (*Limitations*) |
| **4** | Study objectives (internal audit, published-claim re-implementation, confirmatory test) | Reported | *Introduction*, paragraph 4 |
| **5a** | Sources of data and study design | Reported | *Methods — Cohorts, Deduplication, and Circuit Architecture*; Supplementary Notes 1 & 5 |
| **5b** | Study dates / dataset release versions | Reported | *Methods* (MIMIC-CXR-JPG v2.0.0, CheXpert-v1.0-Small, BraTS 2020, TCGA, UCI, MSU EEG; PubMed search window 2019-01-01 to 2026-08-31) |
| **6a** | Clinical setting and originating institutions | Reported | *Results* & *Methods* (Beth Israel Deaconess Medical Center for MIMIC-CXR; Stanford Hospital for CheXpert; multi-center TCIA/BraTS) |
| **6b** | Eligibility criteria (frontal AP/PA views, one encounter per unique subject) | Reported | *Methods — Cohorts, Deduplication, and Circuit Architecture* (confirmatory cohort properties 1–6) (`study_index = -1`, `test_one_study_per_patient.py`) |
| **6c** | Treatments received if relevant to outcome | N/A | Retrospective baseline diagnostic imaging and tabular benchmarks |
| **7** | Data preparation, deduplication, and leak-free in-fold preprocessing | Reported | *Methods* (Algorithm 1, Rules P1–P3); Supplementary Notes 1, 2 & 5 |
| **8a** | Outcome definition and derivation | Reported | *Methods — Cohorts, Deduplication, and Circuit Architecture*; Supplementary Note 2 (weighted report-NLP triage mapping; unreachable Class 3 COPD in CheXpert explicitly disclosed) |
| **8b** | Outcome assessor qualifications / automated labeler characteristics | Reported | *Results* & *Limitations* #5 (automated CheXpert NLP report labeler, Irvin et al. 2019; non-adjudicated heuristic target) |
| **8c** | Blinding of outcome assessment to predictors | Reported | Report NLP labels were derived from radiology text prior to and independently of DenseNet-121 image feature extraction |
| **9a** | Predictor definitions, channel structure, and dimensionality reduction | Reported | *Results* & *Methods* (7 DenseNet-121 finding probabilities + `prior_risk = 0.0` channel; PCA-8 and PCA-16 of 1,024-d DenseNet embeddings in Supplementary Table 6; Supplementary Note 2) |
| **9b** | Timing and measurement of predictors | Reported | Single frontal chest radiograph per unique patient encounter; tabular baseline clinical/molecular predictors in Table 1 cohorts |
| **9c** | Predictor assessor qualifications | N/A | Automated neural network embeddings and public tabular measurements |
| **10** | Sample size and statistical power / precision rationale | Reported | *Results* ($n = 447$ MIMIC-CXR, $n = 1{,}600$ / $4{,}800$ CheXpert dev/transfer, $N = 56{,}534$ untouched confirmatory CheXpert patients yielding $\text{SE} \approx 0.0005\text{--}0.0010$ nats vs $\pm 0.010$-nat equivalence margin); Supplementary Note 8 |
| **11** | Handling of missing data and uncertain radiology labels | Reported | *Results* & *Methods* (in-fold median imputation in tabular audits; pre-registered `y_u0` uncertain-as-negative primary and `y_u1` uncertain-as-positive sensitivity analyses in C1 and C2) |
| **12a** | Partitioning across training, calibration/selection, and untouched test cohorts | Reported | *Methods* (`perm[:6400]` training, `perm[6400:8000]` calibration/selection, $N = 56{,}534$ untouched test patients; $5 \times 5$ nested CV in literature audit) |
| **12b** | Feature scaling, angle encoding, and basis transformations | Reported | *Methods — Mechanistic Analyses* ($R_Y(\pi s x_i)$, classical trigonometric/polynomial surrogates M2, synthetic scale-drift stress test Fig. 3c–d) |
| **12c** | Hyperparameter tuning budgets and convergence rules | Reported | *Methods — Fusion Heads, Training and Hyperparameter Search* (matched 36-configuration search in C2; 16-configuration 3-fold inner CV in Table 1; wall-clock compute Pareto analysis in Fig. 2d; Supplementary Note 7) |
| **12d** | Clustering and institutional heterogeneity | Reported | Single-study-per-patient deduplication; subject-grouped CV (`StratifiedGroupKFold`) for repeated recordings; MIMIC-CXR $\to$ CheXpert cross-institution transfer |
| **12e** | Performance metrics (proper scoring rules, discrimination, calibration, clinical utility) | Reported | Global & class-conditional NLL, Brier score, ECE, paired $\Delta\text{ECE}$/$\Delta\text{Brier}$, 5-class Macro-AUROC, Decision Curve Analysis (Net Benefit, Fig. 4b–c; paired bootstrap ΔNB CIs, Supplementary Table 7), sensitivity/specificity/PPV/AUPRC (Supplementary Table 5) |
| **12f** | Post-hoc calibration and recalibration protocols | Reported | Separate per-model scalar temperature scaling on `perm[6400:8000]` (Rule P1); post-hoc 12-parameter vector scaling ablation (*Results*) |
| **12g** | Computation of test predictions and seed-stability inference | Reported | Frozen checkpoint evaluation + 10-seed initialization variance ($\nu = 9$ Student-$t$ TOST and $t$-calibrated hierarchical variance) |
| **13** | Class imbalance handling and macro-vs-micro evaluation | Reported | Class-prevalence vs class-balanced macro-NLL TOST (Table 4, Fig. 4a); balanced class weights in imbalanced tabular benchmarks |
| **14** | Algorithmic fairness across demographic groups | Partial (limitation stated) | Disease-acuity subgroup disparities audited thoroughly (Table 4, Fig. 4, Supplementary Table 5); demographic subgroup attributes unavailable in released feature caches (*Limitations*) |
| **15** | Output specification and decision thresholds | Reported | Calibrated 6-way posterior probabilities evaluated across continuous Net Benefit threshold probabilities $p_t \in [0.01, 0.50]$ (Fig. 4b–c) and argmax triage (Supplementary Table 5) |
| **16** | Comparison of development vs external/confirmatory cohorts | Reported | *Results* (MIMIC-CXR vs CheXpert domain shift, prior shift on unreachable COPD Class 3, scale-drift stress test) |
| **17** | Ethics and data governance | Reported | *Methods — Ethics Statement and Governance* (credentialed de-identified secondary analysis under PhysioNet DUA 1.5.0, Stanford AIMI DUA, TCIA) |
| **18a–f** | Open science: funding, competing interests, pre-registration, data & code availability | Reported | *Funding*, *Competing Interests*, *Data Availability*, *Code Availability*; `ADDITIONAL_FILE_1_PROTOCOL_REGISTRY.md` (`commit 61e777b`); `reproduce_paper.py` |
| **19** | Patient and public involvement (PPI) | Reported | *Methods — Patient and Public Involvement* (none; methodological secondary analysis of de-identified public cohorts) |
| **20–24** | Participant flow, cohort counts, model specs, subgroup & calibration results | Reported | Tables 1–5, Figures 1–4, Supplementary Fig. 1 (PRISMA 2020), Supplementary Notes 1–9, Supplementary Tables 1–5 |
| **25–27** | Interpretation, governance implications, boundary conditions, future work | Reported | *Discussion* and *Limitations* #1–#12 (#12: confirmatory vs post-hoc analyses, multiplicity) |

---

## 2. PRISMA 2020 Key Item Mapping (Literature Audit Component)

| Topic | PRISMA 2020 Item | Location |
| :--- | :---: | :--- |
| Eligibility criteria (S1 medical, S2 empirical claim, S3a–d data/feature/model/metric) | 5 | *Results*; Supplementary Note 1.1; `docs/FIELD_AUDIT_PROTOCOL.md` |
| Information sources & exact PubMed search string (`2019-01-01` to `2026-08-31`) | 6–7 | Supplementary Note 1.1; `bench/field_audit/search/pubmed_records.json` |
| Selection process & single-rater full-text verification disclosure | 8–9 | *Limitations* #10; Supplementary Note 1; `second_rater/` packet |
| Risk of asymmetric evaluation assessment (17-item checklist) | 11 | Table 1; Supplementary Note 1.2–1.3; Supplementary Table 1 (all 7 text-assessable studies incl. Chen et al.) |
| Synthesis & dependency-corrected re-implementation statistics (Nadeau–Bengio) | 13–14 | *Results*; Tables 1–2; Figure 1b; Supplementary Table 4 |
| Study selection flow (`231 -> 129 -> 41 sought -> 4 unretrieved -> 37 assessed -> 8 eligible -> 5 re-run`) | 16a–b | *Results*; Supplementary Note 1.1; Supplementary Figure 1 (`fig_prisma_2020.pdf`); `s3_decisions.csv` |

---

## 3. CLAIM Key Item Mapping (Medical Imaging Component)

| Topic | Status | Location |
| :--- | :---: | :--- |
| De-identified public imaging sources (MIMIC-CXR-JPG, CheXpert, BraTS 2020) | Reported | *Methods — Cohorts, Deduplication, and Circuit Architecture* & *Ethics Statement and Governance* |
| Image encoder provenance & strict patient-disjoint holdout | Reported | DenseNet-121 (`best_model.pt`) trained strictly on MIMIC-CXR; zero overlap with 8,000 dev and 56,534 confirmatory CheXpert patients; 111 BraTS subjects held out from MRI encoder |
| Ground-truth label definition and noise-ceiling disclosure | Reported | *Methods — Cohorts* (confirmatory cohort property 5); *Limitations* #5; Supplementary Note 2 |
| Calibration, operating-point metrics, and failure-mode analysis | Reported | Tables 3–4, Supplementary Table 6; Figure 3c–d (synthetic scale-drift stress test); Figure 4 (Decision Curve Analysis & per-class reliability); Supplementary Table 5 (sensitivity, specificity, PPV, AUROC, AUPRC, confusion matrices) |
