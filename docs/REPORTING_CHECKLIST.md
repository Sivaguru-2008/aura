# Reporting Checklist Mapping — TRIPOD+AI, PRISMA 2020, and CLAIM (Revision R8)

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
| **2** | Unstructured Abstract $\le 200$ words summarizing design, cohorts, results | Reported | Abstract (~155 words; quantitative audit, CheXpert 6-class/5-class, Diabetes EHR, mechanisms; zero p-values) |
| **3a–b** | Clinical rationale, testbed disclosure, and non-deployment scope | Reported | *Introduction*; *Discussion* (audit testbed disclosure; not ready for clinical deployment); Box 1 (TRIPOD+AI item mapping) |
| **3c / 14** | Health inequalities and demographic fairness disparities | Reported | **Full C1 demographic fairness audit:** 100\% sex/age join across $N=56{,}534$ CheXpert patients with HC3 interaction tests (Table 4, Fig. 4b, `fairness_interaction.json`) plus per-diagnosis subgroup tradeoffs (Table 4, Fig. 4a) |
| **4** | Clear objectives: field audit ($2^k$ attribution), checklist generality, pre-registered 6-class & post-hoc 5-class/EHR tests, mechanisms | Reported | *Introduction*; *Methods — Deviations from pre-registration* (strictly distinguishing 6-class commit `61e777b` from post-hoc extensions & 28 Nov 2026 OSF record) |
| **5a–b / 6a–b** | Data sources, freeze dates, deduplication, eligibility | Reported | *Methods*; Supplementary Notes 1–2 (581 bibliographic records frozen 28 Nov 2026; CheXpert 6-class/5-class $N=56{,}534$; UCI Diabetes EHR $N=63{,}518$ test; 10 literature cohorts + BraTS $N=111$) |
| **7 / 10–12** | Leak-free splits, in-fold preprocessing, tuning budgets, inference, TOST power | Reported | *Methods* (`StratifiedGroupKFold`, nested inner CV, Nadeau--Bengio $\text{df}=24$, $\text{MDE}_{80}$, pooling sensitivities Table 1 & Supplementary Table 4b, C6 margin sensitivity Supplementary Table 2) |
| **8a–c / 9a–b** | Outcome derivation, automated labelers, predictor channels, 5-class label cleanup | Reported | *Methods* (exact `chexpert_external.py` priority map & `y_u0`/`y_u1`; 6-class pre-registered vs post-hoc 5-class; 8 EHR predictors, percentile bounds, `<30` label) |
| **12e–f** | Calibration, proper scoring rules, discrimination, decision curves, hardware noise | Reported | NLL, ECE, Brier, Macro-AUROC, AUPRC, per-arm temperature scaling on `perm[6400:8000]`, Decision Curve Net Benefit (Table 4, Fig. 4c, Supplementary Table 7), C4 *FakeMarrakesh* w/ & w/o recalibration (Supplementary Table 9, Fig. 3b) |
| **17–19** | Ethics governance, funding/COI, code availability, reproducible manifests | Reported | *Methods — Ethics, data and code availability, Author contributions*; `results/revision_r8/manifest.json`; `python -m aura.audit`; `reproduce_paper.py` |
| **25–27** | Interpretation, regime boundaries ($\lambda$ sweep C5 at $s=0.5$ and $s=1.0$), 11 explicit limitations | Reported | *Discussion* (shallow NISQ scope, pending external second-rater $\kappa$, venue/automation scoring rules, prototype ownership) |

---

## 2. PRISMA 2020 Mapping (Expanded Literature Audit)

| Topic | PRISMA Item | Location |
| :--- | :---: | :--- |
| Eligibility criteria (S1 medical QML, S2 clinical superiority claim, S3a–d reconstructibility & S3(b) provenance) | 5 | *Methods*; Supplementary Note 1.1 (`docs/FIELD_AUDIT_PROTOCOL.md`, `c72945e`); `r7_b4_prisma_summary.json` |
| Multi-database search strategy (PubMed 231, OpenAlex 200, arXiv 100, Europe PMC 50; frozen 28 Nov 2026) | 6–7 | *Results* & *Methods*; Supplementary Note 1.1 |
| Screening counts ($581 \rightarrow 518 \rightarrow 309 \rightarrow 137 \rightarrow 11$ eligible $\rightarrow 8$ re-executed [10 tasks] + 3 deferred; per-criterion S1/S2/S3 tallies) | 16a–b | *Results*; Supplementary Note 1.1; Supplementary Fig. 1 (`fig_r8_prisma_2020.pdf`); `r7_b4_prisma_summary.json` |
| Risk of asymmetric evaluation assessment & generality test (20 mixed + 10 venue-matched *Sci. Rep.* papers) | 11 | Fig. 1c; Supplementary Note 1.2; Supplementary Tables 1, 10, 11; `docs/second_rater/` (single-rater disclosure) |
| Meta-analysis, pooling sensitivities (T5), & $2^k$ factorial attribution synthesis | 13–14 | *Results*; Tables 1–2; Fig. 1a–b; `r7_b1_b2_merged_10tasks.json`; `b1_pooling_sensitivity.json` |
| Registration and protocol (CheXpert 6-class & baseline audit) | 24 | `docs/PREREGISTRATION_v6_2026-10-03.md` (`61e777b`), `docs/FIELD_AUDIT_PROTOCOL.md` (`c72945e`), `docs/PREREGISTRATION_R7_2026-11-28.md` (disclosed as during/after execution) |

---

## 3. CLAIM Key Item Mapping (Imaging & Noise Component)

| Topic | Status | Location |
| :--- | :---: | :--- |
| Patient-disjoint imaging provenance (MIMIC-CXR encoder $\rightarrow$ CheXpert $56{,}534$ test; BraTS $111$ held-out subjects) | Reported | *Methods*; Supplementary Notes 2 & 4 |
| Ground-truth acuity hierarchy (`y_u0`, `y_u1`), 6-class vs 5-class sensitivity, multi-label BCE sensitivity | Reported | *Methods*; Table 3; Supplementary Note 2; Supplementary Tables 3 & 5 |
| Complete confusion matrices, per-class operating points & 10-seed macro breakdown, hardware noise (*FakeMarrakesh* w/ recalibration), demographic fairness w/ HC3 tests | Reported | Table 4; Fig. 3b; Fig. 4; `si_confusion.tex`; Supplementary Tables 4a, 7, 9 |
