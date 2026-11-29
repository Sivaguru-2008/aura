# Reporting Checklist Mapping — TRIPOD+AI, PRISMA 2020, and CLAIM (Revision R7)

**Manuscript:** *Evaluation asymmetries manufacture quantum advantage in clinical machine learning*  
**Target Journal:** *npj Digital Medicine* (Article)  
**Author:** Sivaguru R. M.  
**Date:** 29 November 2026

This document maps the manuscript and Supplementary Information against three biomedical reporting guidelines appropriate to its hybrid design (PRISMA-guided systematic re-execution audit + multi-cohort clinical prediction benchmarks):
1. **TRIPOD+AI** — Collins, G. S. et al. *BMJ* **385**, e078378 (2024).
2. **PRISMA 2020** — Page, M. J. et al. *BMJ* **372**, n71 (2021).
3. **CLAIM** — Mongan, J., Moy, L. & Kahn, C. E. Jr. *Radiol. Artif. Intell.* **2**, e200029 (2020).

---

## 1. TRIPOD+AI Checklist Mapping

| Item | Guideline Requirement | Status | Manuscript / Supplement Location |
| :--- | :--- | :---: | :--- |
| **1** | Title identifies evaluation focus and domain | Reported | Title (*Evaluation asymmetries manufacture quantum advantage in clinical machine learning*) |
| **2** | Unstructured Abstract $\le 150$ words summarizing design, cohorts, results | Reported | Abstract (143 words; single $\Delta\text{NLL}$ value; clinical percentages & search costs) |
| **3a–b** | Clinical rationale, testbed disclosure, and non-deployment scope | Reported | *Introduction*; *Discussion* (audit testbed disclosure; not validated for clinical deployment) |
| **3c / 14** | Health inequalities and demographic fairness disparities | Reported | **Full C1 demographic fairness audit:** 100\% sex/age join across $N=56{,}534$ CheXpert patients (Table 4, Fig. 4b) plus per-diagnosis subgroup tradeoffs (Table 4, Fig. 4a) |
| **4** | Clear objectives: field audit ($2^k$ attribution), checklist validation, two-cohort confirmatory testing, mechanisms | Reported | *Introduction* (final paragraph) & Pre-registration `docs/PREREGISTRATION_R7_2026-11-28.md` |
| **5a–b / 6a–b** | Data sources, freeze dates, deduplication, eligibility | Reported | *Methods*; Supplementary Notes 1–2 (581 bibliographic records frozen 28 Nov 2026; MIMIC-CXR, CheXpert 5-class one-encounter-per-patient $N=56{,}534$; UCI Diabetes 130-US Hospitals deduplicated by `patient_nbr` $N=63{,}518$; 10 UCI/MSU/TCGA/BraTS cohorts) |
| **7 / 10–12** | Leak-free splits, in-fold preprocessing, tuning budgets, inference, TOST power | Reported | *Methods* (`StratifiedGroupKFold` for repeated recordings, nested inner CV, Nadeau--Bengio $\text{df}=24$, $\text{MDE}_{80}$, paired TOST sensitivity & C6 margin anchoring in Supplementary Table 2) |
| **8a–c / 9a–b** | Outcome derivation, automated labelers, predictor channels, 5-class label cleanup | Reported | *Methods* (5 active CheXpert classes dropping zero-occurrence COPD; $x_8 \equiv 0$; multi-label 5-target BCE sensitivity in Supplementary Table 5; 8 clinical EHR predictors scaled on dev only) |
| **12e–f** | Calibration, proper scoring rules, discrimination, decision curves, hardware noise | Reported | NLL, ECE, Brier, Macro-AUROC, AUPRC, per-arm temperature scaling on `perm[6400:8000]`, Decision Curve Net Benefit (Table 4, Fig. 4c, Supplementary Table 7), C4 *FakeMarrakesh* noise simulation (Supplementary Table 9, Fig. 3b) |
| **17–19** | Ethics governance, funding/COI, code availability, PPI | Reported | *Methods — Declarations, code availability, and ethical oversight*; `results/revision_r7/manifest.json`; `reproduce_paper.py` |
| **25–27** | Interpretation, regime boundaries ($\lambda$ sweep C5), limitations | Reported | *Discussion* (shallow NISQ scope, pending external second-rater $\kappa$, prototype ownership/report labels) |

---

## 2. PRISMA 2020 Mapping (Expanded Literature Audit)

| Topic | PRISMA Item | Location |
| :--- | :---: | :--- |
| Eligibility criteria (S1 medical QML, S2 clinical superiority claim, S3a–d reconstructibility) | 5 | *Methods*; Supplementary Note 1.1; `r7_b4_prisma_summary.json` |
| Multi-database search strategy (PubMed 231, OpenAlex 200, arXiv 100, Europe PMC 50; frozen 28 Nov 2026) | 6–7 | *Results* & *Methods*; Supplementary Note 1.1 |
| Screening counts ($581 \rightarrow 518 \rightarrow 309 \rightarrow 137 \rightarrow 11$ eligible $\rightarrow 8$ re-executed [10 tasks] + 3 deferred) | 16a–b | *Results*; Supplementary Fig. 1 (`fig_r7_prisma_2020.pdf`); `r7_b4_prisma_summary.json` |
| Risk of asymmetric evaluation assessment & generality test vs 20 classical papers | 11 | Fig. 1c; Supplementary Note 1.2; Supplementary Tables 1 & 10; `docs/second_rater/` (single-rater disclosure) |
| Meta-analysis & $2^k$ factorial attribution synthesis | 13–14 | *Results*; Tables 1–2; Fig. 1a–b; `r7_b1_b2_merged_10tasks.json` |
| Registration and protocol (CheXpert external validation) | 24 | `docs/PREREGISTRATION_CHEXPERT.md`; deposited in commit [`fa8c2b6`](https://github.com/Sivaguru-2008/aura/commit/fa8c2b6bcf7c1697c7eddcf399be3d9b388a9866) on 19 Aug 2026 |

---

## 3. CLAIM Key Item Mapping (Imaging & Noise Component)

| Topic | Status | Location |
| :--- | :---: | :--- |
| Patient-disjoint imaging provenance (MIMIC-CXR encoder $\rightarrow$ CheXpert $56{,}534$ test; BraTS $111$ held-out subjects) | Reported | *Methods*; Supplementary Notes 2 & 4 |
| Ground-truth acuity hierarchy (`y_u0`, `y_u1`), removal of zero-count COPD, multi-label BCE sensitivity | Reported | *Methods*; Supplementary Note 2; Supplementary Table 5 |
| Complete confusion matrices, per-class operating points, hardware noise degradation (*FakeMarrakesh*), demographic fairness | Reported | Table 4; Fig. 3b; Fig. 4; `si_confusion.tex`; Supplementary Tables 5, 7, 9 |
