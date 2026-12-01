# Response to Reviewers — Revision R11

We thank the reviewers for identifying the two definitional artefacts in R10 (the tautological "100% explained" gap accounting and the uninformative small-$k$ leakage prediction interval), the missing oracle arm for the planted-VQC control, and the missing Methods subsections. In Revision R11, we pre-registered every corrected definition in `CHANGELOG_R11.md` prior to computation, reran seven corner-mismatched factorials on the exact headline splits and inner-CV quantum grids, added the true-parameter VQC oracle and Pauli–Fourier spectrum, and rewrote the manuscript around the corrected results.

## Summary of Changes by Task

1. **R11-1 & R11-2 (Gap accounting diagnosis and corrected decomposition):**
   - *Diagnosis:* R10 reported 100.0% explained on 9/10 tasks (105.2% on Parkinson's Voice) for two reasons: (a) shift was computed against the factorial's own symmetric corner rather than the headline 5$\times$5 nested CV symmetric re-test, hiding corner mismatches up to $-19.28$ pp (Tudisco Heart Failure) and $-10.10$ pp (EEG); and (b) R10's main-effects-only OLS regression on $2^2$ designs absorbed the two-way interaction into the main effects, making $(\beta_1 + \beta_2) / (\Delta_{11} - \Delta_{00}) \equiv 100\%$ by algebraic identity.
   - *Correction:* We reran the seven mismatched factorials (`stack_parkinsons`, `eeg_qsvm`, `glioma`, `heart_qnn`, `tudisco_heart_failure`, `tudisco_diabetes`, `li_pd_telemon`) on the exact headline splits and inner-CV-tuned quantum grids, reducing the maximum symmetric corner mismatch across all 10 tasks from $19.28$ pp to $0.66$ pp ($0.00$ pp on all 7 rerun tasks). Fitting the full saturated model relative to the symmetric baseline, pure main effects alone accounted for $E/S = -44.2\%$ on PD Voice (where the three-way interaction of asymmetries contributed $+41.31$ pp), $109.2\%$ on Daga Diabetes, $100.0\%$ on Ghisoni Heart 10\%, and $109.4\%$ on Tudisco Heart Failure; for the 6 non-reproduced tasks, attribution is not applicable.

2. **R11-3 & R11-4 (Three-category reproduction fidelity & causal restriction):**
   - Under the pre-specified sign-and-CI rule, **3/10** tasks were *Reproduced* (PD Voice, Ghisoni Heart 10\%, Tudisco Heart Failure), **1/10** was *Direction reproduced, magnitude differs* (Daga Diabetes: $+14.84\%$ [9.82, 19.86] vs $+6.8\%$), and **6/10** were *Not reproduced (sign differs or no gap)* (CKD, EEG, Glioma, Tudisco Diabetes, Li PD Telemonitoring, Abdulsalam Cleveland).
   - *Title decision:* Although 4/10 tasks qualified for causal attribution ($|S| \ge 2$ pp), 6/10 tasks failed to reproduce the published advantage even under the original study's reconstructed protocol, and pure main effects did not explain the shift on PD Voice ($E/S = -44.2\%$). We therefore updated the title to *"Published clinical quantum advantages do not survive symmetric re-evaluation"*, which accurately reflects both the 0/10 symmetric survival rate and the 6/10 non-reproducibility rate.

3. **R11-5 & R11-6 (Planted-VQC oracle arm & Pauli–Fourier spectrum):**
   - True-parameter VQC oracles outperformed tuned classical models beyond $\text{MDE}_{80}$ in **5/6** conditions ($+19.10$ to $+30.46$ pp vs $\text{MDE}_{80}$ $13.16\text{--}23.06$ pp; $n=300$ at 20\% noise yielded $+18.13$ pp vs $\text{MDE}_{80}=18.71$ pp), and $99.41\%$ of the planted VQC's Walsh–Hadamard energy resides in interaction orders $\ge 2$. Even refitting from $\theta^*$ degraded accuracy from $0.692\text{--}0.805$ to $0.571\text{--}0.639$. Thus, the harness can detect a genuine VQC gap when present, but finite-sample gradient training failed to recover it (a VQC trainability finding).

4. **R11-7 & R11-8 (Methods subsections & $k < 4$ prediction intervals):**
   - Added dedicated Methods subsections for Reproduction fidelity, Gap accounting, Planted-advantage controls, Budget symmetry and sensitivity, Meta-analysis, and Representativeness comparison.
   - Removed the uninformative leakage prediction interval ($[-394.4, +391.6]$ pp) everywhere and enforced $k \ge 4$ for prediction intervals.

5. **R11-9 & R11-10 (Representativeness & fresh-clone CLI proof):**
   - Added a Discussion paragraph on selection bias (10 re-executed tasks over-represent *Scientific Reports* $50.0\%$ vs $9.5\%$ and public data/code, likely understating asymmetries in closed-code studies).
   - Verified `python -m aura.audit --task ckd` (727.1s, `REVERSED`, $\Delta = -10.20\%$, $p_{\text{NB}} = 0.0021$) and `planted_advantage --demo` (115.8s, `SURVIVES`, $\Delta = +17.40\%$, $p_{\text{NB}} = 0.0075$) from a fresh clone (`%TEMP%\aura_fresh_clone_r11`), fixing an `argparse` `0%` help-string format bug in `planted_advantage.py` and LaTeX `--` ligatures in `manuscript.tex`.

6. **R11-11 to R11-17 (Rewrites, internal-label removal, tables & figures):**
   - Rewrote the Abstract (147 words), Introduction, Discussion, and Limitations without internal labels (`grep` returns zero matches).
   - Updated Table 1, Table 2, Table 3, Supplementary Table 17, and added landscape Supplementary Table 18 (corners-vs-headline check + old-vs-new fidelity + saturated $S, E, I, R$).
   - Updated Main Figures 1–4 and visually inspected all rendered tables and figures.
