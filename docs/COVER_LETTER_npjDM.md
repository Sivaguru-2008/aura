# Cover Letter

**Journal:** *npj Digital Medicine* (Nature Portfolio)  
**Article type:** Article  
**Title:** Evaluation asymmetries manufacture quantum advantage in clinical machine learning  
**Author:** Sivaguru R. M., Independent Researcher, Chennai, India  
**Correspondence:** sivagurumurugan1@gmail.com  
**Repository & Certified Artifacts:** https://github.com/Sivaguru-2008/aura  
**Date:** November 2026

---

Dear Editors,

I am submitting the revised manuscript **"Evaluation asymmetries manufacture quantum advantage in clinical machine learning"** for consideration as an Article in *npj Digital Medicine*.

### Why this work matters for digital health

Over the past five years, dozens of peer-reviewed clinical quantum machine learning (QML) studies have reported substantial accuracy gains over classical baselines. Yet as highlighted in *npj Digital Medicine* (Gupta et al., 2025), empirical translation in clinical AI fails when comparator baselines are tuned under unequal budgets, trained alongside global preprocessing or recording-level data leakage, or compared without calibration or uncertainty intervals. Rather than debating quantum hardware in the abstract, this study quantifies exactly how evaluation asymmetries manufacture apparent quantum advantage across published clinical QML benchmarks and tests whether shallow variational circuits retain any advantage across large, leak-free clinical cohorts.

### Summary of core findings

1. **Expanded PRISMA-Guided Literature Audit & Full $2^k$ Factorials (581 Records; 10 Re-Executed Tasks):**
   Expanding our search across PubMed (231), OpenAlex (200), arXiv (100), and Europe PMC (50) yielded 518 unique records, 137 clinical superiority candidates, and 11 eligible studies (8 re-executed end-to-end across 10 clinical prediction tasks; 3 deferred pending external author data/splits), plus an external subject-disjoint BraTS 2020 glioma MRI generalization cohort ($N = 111$ subjects). Under identical nested $5 \times 5$ cross-validation with Nadeau--Bengio dependency correction, **zero of ten tasks** retained a significant quantum advantage: four reversed significantly in favour of classical models (CKD $-9.65\%$, Heart Failure F1 $-10.76\%$, Diabetes F1 $-9.16\%$, Cleveland Heart $-6.14\%$), two excluded the published superiority margin, and four were statistically inconclusive (DerSimonian--Laird pooled $\Delta = -5.23$ percentage points, 95\% CI $-9.03$ to $-1.44$, $I^2 = 73.9\%$; 6/10 excluding the published margin). Complete $2^k$ factorials attributed **$+7.34$ percentage points** ($+2.09$ to $+12.60$) to untuned default classical comparators and **$+12.73$ points** ($+4.80$ to $+20.66$) on homogeneous repeat-recording cohorts to subject leakage.
2. **Checklist Generality & Empirical Separation Against Contemporary Clinical ML:**
   Scoring 20 consecutive open-access 2025--2026 clinical prediction papers from *npj Digital Medicine* ($n=18$) and *Scientific Reports* ($n=2$) alongside 10 QML studies confirmed clear discriminant validity ($50.3\% \pm 12.0\%$ vs $30.9\% \pm 9.9\%$, Mann--Whitney $U = 179.0$, $p = 2.63 \times 10^{-4}$; core asymmetry items $58.8\%$ vs $35.0\%$, $p = 0.00264$; 13/20 with public code repositories). Blinded external human second-rater scoring (`docs/second_rater/`) remains transparently disclosed as pending external completion.
3. **Confirmatory 5-Class CheXpert ($N = 56{,}534$) & Second EHR Replication Cohort ($N = 63{,}518$):**
   Using a clean 5-class clinical fusion prototype dropping the unreachable zero-occurrence COPD class, alongside an independent second large clinical cohort (UCI Diabetes 130-US Hospitals, $71{,}518$ deduplicated unique patients with $63{,}518$ untouched test patients), symmetric 36-configuration searches produced practical equivalence with linear baselines ($\Delta\text{NLL} = -0.00165$ nats on CheXpert, $p_{\text{TOST}} = 2.29 \times 10^{-80}$; AUROC $0.5836$ vs $0.5849$ on Diabetes EHR, $p_{\text{TOST}} = 2.00 \times 10^{-169}$) at $35.9\times$ to $41.6\times$ search cost. Classical Order-1/2 Fourier logistic surrogates fitted in seconds outperformed tuned VQCs on both cohorts.
4. **Mechanistic Boundaries, Hardware Noise, and Clinical Fairness Disparities:**
   Exact $3^8$ Pauli--Fourier transforms showed $99.5\%$ formal high-order energy collapsing to $1.64\%$ orthogonal patient-logit variance; IBM *FakeMarrakesh* device simulation across 5,000 stratified patients degraded NLL from $1.1230$ to $1.2198$ nats and tripled ECE to $0.0656$; semi-synthetic coupling sweeps delimited the quadratic regime where VQC beats PoE ($\lambda \ge 0.25$) while still losing to Attention Gating and Order-2 Fourier LR; and clinical subgroup stratification revealed opposing diagnosis shifts (Pneumothorax $-0.0907$ vs Lung lesion $+0.1050$) and age reversal ($<40$: $-0.0069$ vs $>65$: $+0.0009$).

### Author declarations
* **Originality:** Original work not under consideration elsewhere.
* **Ethics:** Secondary analysis of de-identified public cohorts and open-access literature only.
* **Competing interests & Funding:** None.
* **Data & Code Availability:** Deterministic scripts, SHA-256 manifests (`results/revision_r7/manifest.json`), and manuscript drift tests (`reproduce_paper.py`) are available at https://github.com/Sivaguru-2008/aura; per-patient MIMIC-CXR/CheXpert derivatives are not redistributed per credentialed DUAs.

Sincerely,

**Sivaguru R. M.**  
Independent Researcher, Chennai, India  
sivagurumurugan1@gmail.com
