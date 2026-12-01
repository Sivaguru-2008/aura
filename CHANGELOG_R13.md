# AURA R13 Changelog

## R13-1: Pre-Registered Definition for Corner-Matched Table 2 & Pooled Attribution
- Per-task main effects in Table 2 are taken directly from the saturated corner-matched factorials in `results/revision_r12/gap_accounting_v3.json` (`main_effects_pure`, $\beta_j = \Delta_{e_j} - \Delta_{0\dots 0}$), so that $\sum_j \beta_j \equiv E$ in Table 1 for every task.
- Cell-level Nadeau–Bengio standard errors ($\text{df}=24$) are propagated for each pure main effect via $\text{SE}_{\beta_j} = \sqrt{\text{SE}_{e_j}^2 + \text{SE}_{0\dots 0}^2}$.
- Pooled effects across tasks (`untuned_comparator` $k=10$, `global_preprocessing` $k=7$, `subject_leakage` $k=3$, `test_set_stopping` $k=1$) are computed via DerSimonian–Laird random-effects meta-analysis, with 95% prediction intervals ($\mu_{\text{RE}} \pm t_{k-2, 0.975}\sqrt{\text{SE}_{\text{RE}}^2 + \tau^2}$) reported only for $k \ge 4$.
- The previous R7/R10 fixed-configuration marginal OLS values are retained only in Supplementary Table 12, explicitly labelled as archived fixed-config comparisons.
