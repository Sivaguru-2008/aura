# Revision R8 — Human Action Checklist (`R8_HUMAN_TODO.md`)

Everything below requires human execution or verification prior to journal submission.

1. **Blinded second-rater scoring & Cohen's $\kappa$ (Checklist B3):**
   - Have an independent human second rater score the blinded packet in `docs/second_rater/send_to_rater/` (`INSTRUCTIONS.md`, `scoring_sheet.csv`).
   - Once returned, compute Cohen's $\kappa$ against the primary scores and update the manuscript and SI text accordingly. (Do **not** describe the checklist as "validated" until $\kappa$ is computed.)

2. **Human spot-check of automated classical checklist scores (T3):**
   - Manually spot-check a random 10-paper subsample (5 QML studies and 5 classical clinical-ML papers from `results/revision_r7/r7_b3_classical_scores.json` and `results/revision_r8/b3_venue_matched.json`) blind to automated XML regex outputs, and compute agreement between human and automated scores.

3. **Confirm all 2026 & concurrent citations against publisher records (T19):**
   - Automated API checks (`bench/revision_r8/audit_citations.py`, saved in `results/revision_r8/citation_audit.json`) resolved all 11 DOIs / arXiv IDs on Crossref and arXiv. Please manually verify the printed PDFs/landing pages for every 2026 reference and `[18]`–`[21]`, `[27]`–`[29]`:
     - **`[18]` Sokol, M., Hejda, J., Volf, P. & Kutílek, P.** *QBioBench: benchmark of quantum machine learning for peripheral biosignals on real hardware.* *Quantum Sci. Technol.* **11**, `0450a6` (2026), DOI `10.1088/2058-9565/aeb71e` — Crossref returned `resolved=True`, `article-number=0450a6`. **Human must explicitly confirm the article number `0450a6` on the IOP landing page.** Attributed claim: no quantum model outperformed matched SVM on ROC-AUC/balanced accuracy on IBM hardware under shared features and calibration.
     - **`[19]` Hashmi, M. U., Hashmi, M. A., Ali, M. & Sarwar, R.** *Do Quantum Kernels Improve Medical Image Classification? A Leakage-Controlled Benchmark Against Classical RBF-SVM.* *J. Imaging Inform. Med.* (2026), DOI `10.1007/s10278-026-02270-x` — Crossref returned `resolved=True`, abstract confirms 24/24 seed-level comparisons negative against classical, mean macro-F1 gap `-0.2230` vs fixed-default RBF-SVM.
     - **`[20]` Saad, R., Toufah, A. & El Hafidi, M. Y.** *Quantum kernels on breast data: concentration, surrogates, and two ways an advantage gets manufactured.* `arXiv:2611.32942` (2026) — arXiv API returned `resolved=True`, abstract confirms comparator choice (`+0.1736` vs RBF-SVM drops to `+0.0019` vs RF on M-SYNTH raw) and best-of-30 seed selection (`+0.0210` on BreastMNIST).
     - **`[21]` Franco, G. S., Mahlow, F., Cardoso, E. F., Bittencourt, J. A. S. & Fanchini, F.** *Responsible Quantum Machine Learning for Medical Imaging: A Fairness Audit Across Sensitive Subgroups.* `arXiv:2610.37819` (2026) — arXiv API returned `resolved=True`, abstract confirms fairness audit on DDI & CheXpert-derived embeddings, "All quantum models run in classical simulation; we claim no quantum advantage."
     - **`[23]` Daga, M., Naole, S., Parikh, D., Bommineni, K. R. & Ramu, S. P.** *Adaptive quantum kernel selection via leakage-free stacking for clinical diagnostics on NISQ hardware.* *Sci. Rep.* **16**, `26840` (2026), DOI `10.1038/s41598-026-56928-1` — Crossref `resolved=True` (added article number `26840` in R8; abstract not indexed in Crossref, verified from downloaded paper text).
     - **`[26]` Ghisoni, F., Borrotti, M. & Mariani, P.** *A large scale statistical analysis of quantum and classical neural networks in the medical domain.* *Sci. Rep.* **16**, `3719` (2026), DOI `10.1038/s41598-025-33825-7` — Crossref `resolved=True`.
     - **`[27]` Tudisco, A., Volpe, D. & Turvani, G.** *Quantum Machine Learning in Healthcare: Evaluating QNN and QSVM Models.* *IEEE IJCNN* pp. 1–8 (`10.1109/ijcnn64981.2025.11227750`) / `arXiv:2505.20804` (2025) — both arXiv and Crossref `resolved=True`.
     - **`[28]` Li, J., Rao, N. R., Kumar, C. H. N. S., Rao, G. M., Halder, P., Singh, S. & Keskin, D.** *Quantum-classical hybrid learning framework for Parkinson’s disease prediction using acoustic and clinical features.* *Sci. Rep.* **16**, `32849` (2026), DOI `10.1038/s41598-026-62606-z` — Crossref `resolved=True`.
     - **`[29]` Abdulsalam, G., Meshoul, S. & Shaiba, H.** *Explainable Heart Disease Prediction Using Ensemble-Quantum Machine Learning Approach.* *Intell. Autom. Soft Comput.* **36**, 761–779 (2023), DOI `10.32604/iasc.2023.032262` — Crossref `resolved=True`.
     - **`[31]` Chen, P., Safari, M., Barker-Clarke, R., Yang, X. & Scott, J. G.** *Prostate cancer classification using quantum machine-learning on multiparametric MRI.* *Proc. SPIE* **13930**, `1393019` (2026), DOI `10.1117/12.3085665` — Crossref `resolved=True` (`page=40` in proceedings; confirm `1393019` vs `40` on SPIE Digital Library).
     - **`[32]` Choi, J. et al.** *Performance evaluation of quantum support vector machine for COVID-19 biomarker analysis.* *Comput. Methods Programs Biomed.* **281**, `109343` (2026), DOI `10.1016/j.cmpb.2026.109343` — Crossref `resolved=True`.

4. **Send author correspondence (`docs/correspondence/LETTERS_TO_AUTHORS.md`):**
   - Review and send the prepared letters to all audited and deferred study authors from your own email address; log the dispatch dates and any replies in `docs/correspondence/REPLIES.md`.

5. **Git commit, push, and Zenodo DOI archival:**
   - Commit and push the finalized R8 repository state to GitHub (`Sivaguru-2008/aura`).
   - Mint a Zenodo DOI from that exact release commit and replace the placeholder `10.5281/zenodo.XXXXXXX` in `manuscript.tex` (Code Availability).

6. **OSF archival deposit with honest timing disclosure:**
   - Upload the OSF registration/amendment package explicitly using the honest wording: *"recorded during/after execution"*.

7. **Journal submission forms & cover letter:**
   - Complete the official *npj Digital Medicine* / Nature Portfolio Reporting Summary form.
   - Finalize suggested reviewers (no co-authors, and none of the audited QML authors).
   - Update `manuscript/COVER_LETTER_npjDM.md` to match Revision R8 numbers and disclosures.

8. **Preprint posting:**
   - Post the finalized manuscript as a preprint on arXiv / medRxiv at submission.

9. **Full human read of the final PDF:**
   - Read `submission_packages/npj_digital_medicine_R8/01_manuscript/manuscript.pdf` and `supplementary_information.pdf` end-to-end before uploading to the journal portal.
