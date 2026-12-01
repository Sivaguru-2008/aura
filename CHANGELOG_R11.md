# AURA R11 Changelog

**Summary of results and claims that got weaker:** In Revision R11, fixing two definitional artefacts in R10 substantially weakened the literature-attribution headline: (1) under the corrected three-category sign-and-CI fidelity rule and corner-matched factorials, **reproduced tasks dropped from 5/10 to 3/10** (plus 1/10 direction reproduced with larger magnitude, and **6/10 not reproduced**—up from 5/10—with Tudisco Diabetes flipping from Reproduced to Not reproduced and Glioma flipping from Reproduced to Not reproduced); (2) the **"100%–105% explained" claim was withdrawn** after diagnosing that R10 omitted interaction terms on $2^2$ designs (making main-effects-only $E/S = 100\%$ by algebraic identity) and hid factorial symmetric-corner mismatches up to $-19.28$ pp; under the corrected saturated model, **pure main effects accounted for $-44.2\%$ to $109.4\%$** across the 4 qualifying tasks (falling to $-44.2\%$ on Parkinson's Voice, where three-way interaction drove $+41.31$ pp, and **not applicable on 6/10 tasks**); (3) **the title was softened** to *"Published clinical quantum advantages do not survive symmetric re-evaluation"*; (4) **the leakage 95% prediction interval ($[-394.4, +391.6]$ pp) was removed** as uninformative for $k=3$; and (5) **the planted-VQC 0/6 null was narrowed to a VQC trainability finding** after true-parameter oracles beat tuned classical models beyond $\text{MDE}_{80}$ in 5/6 conditions ($+19.10$ to $+30.46$ pp).

## R11-10: Fresh-Clone CLI & Reviewer Demo Proof
Verified from a fresh clone in `%TEMP%\aura_fresh_clone_r11`:
```
$ python -m aura.audit --task ckd
  fold  1/25 quantum=0.838  classical=0.938  named=0.988  [179.1s]
  fold  2/25 quantum=0.863  classical=1.000  named=1.000  [174.6s]
  fold  3/25 quantum=0.900  classical=0.975  named=0.950  [188.5s]
  fold  4/25 quantum=0.900  classical=0.963  named=0.950  [171.1s]
  fold  5/25 quantum=0.850  classical=0.975  named=0.963  [189.2s]
  fold  6/25 quantum=0.838  classical=0.975  named=0.988  [187.5s]
  fold  7/25 quantum=0.912  classical=0.925  named=0.938  [174.8s]
  fold  8/25 quantum=0.875  classical=0.988  named=0.975  [182.3s]
  fold  9/25 quantum=0.925  classical=0.975  named=0.975  [201.0s]
  fold 10/25 quantum=0.838  classical=0.975  named=0.975  [185.2s]
  fold 11/25 quantum=0.950  classical=0.950  named=0.975  [193.1s]
  fold 12/25 quantum=0.863  classical=0.975  named=0.963  [193.7s]
  fold 13/25 quantum=0.787  classical=0.950  named=0.963  [189.1s]
  fold 14/25 quantum=0.912  classical=0.988  named=0.975  [195.5s]
  fold 15/25 quantum=0.863  classical=1.000  named=0.988  [195.8s]
  fold 16/25 quantum=0.963  classical=0.975  named=0.988  [190.0s]
  fold 17/25 quantum=0.850  classical=0.975  named=0.963  [164.8s]
  fold 18/25 quantum=0.875  classical=0.988  named=0.963  [157.7s]
  fold 19/25 quantum=0.825  classical=1.000  named=0.988  [159.9s]
  fold 20/25 quantum=0.850  classical=0.963  named=0.938  [157.0s]
# -> mean_delta=-0.102, ci95=[-0.1630, -0.0410], p_nb=0.00209, verdict=REVERSED (727.1s)
$ python -m bench.revision_r10.planted_advantage --demo
# -> kind=planted_pqk, n=300, noise=0.0, mean_delta=+0.174, ci95=[0.0511, 0.2969], p_nb=0.00746, verdict=SURVIVES (115.8s)
```

---

## Pre-Registered Definitions (Logged Before Execution)

### R11-1 & R11-2: Gap Accounting (Diagnosis and Corrected Decomposition)
- **Diagnosis of R10 "100% explained" artifact:**
  1. In R10 (`compute_gap_accounting.py`), the shift was defined using the factorial's own symmetric corner ($\Delta_{\text{fac, paper}} - \Delta_{\text{fac, sym}}$) rather than the headline 5×5 nested CV symmetric re-test ($\Delta_{\text{sym, headline}}$). Because the R7 factorials used a single fixed quantum configuration (or different splits) rather than the inner-CV-tuned quantum grid used in the headline re-test, the factorial symmetric corner diverged from the headline symmetric $\Delta$ by up to $19.28\text{ pp}$ (e.g., Tudisco Heart Failure: $-30.04\text{ pp}$ vs $-10.76\text{ pp}$).
  2. R10's `_fit_factorial_linear` fit a main-effects-only OLS model $\Delta = \beta_0 + \sum_j \beta_j A_j$ ($A_j \in \{0, 1\}$) omitting interaction terms. In any $2^2$ design (9 of the 10 tasks), omitting the two-way interaction $\beta_{12} A_1 A_2$ forces $\beta_1 + \beta_2 \equiv \Delta_{11} - \Delta_{00}$ as an algebraic identity (each main effect absorbs $\frac{1}{2}\beta_{12}$), making $(\beta_1 + \beta_2) / (\Delta_{11} - \Delta_{00}) = 100.0\%$ by mathematical tautology.
- **Corrected R11-2 Definition:**
  - **Shift $S$:** $S = \Delta_{\text{author, headline}} - \Delta_{\text{sym, headline}}$, both from the headline re-tests.
  - **Corner-matching requirement:** Any task whose factorial corners differ from the headline re-tests by $> 1.0\text{ pp}$ is rerun on the exact same data, 5×5 CV splits, preprocessing pipeline, and inner-CV-tuned quantum/classical arms as the headline re-test, so that factorial corners match headline values within Monte-Carlo/numerical tolerance ($\le 1.0\text{ pp}$).
  - **Pure main effects ($E$) and interactions ($I$):** Fit the full saturated factorial model relative to the symmetric baseline ($A_j = 0$ symmetric, $A_j = 1$ asymmetric):
    $$\Delta(A) = \Delta_{0\dots 0} + \sum_{j=1}^k \beta_j A_j + \sum_{j<l} \beta_{jl} A_j A_l + \dots$$
    where $\beta_j$ is the pure main effect of asymmetry $j$ alone (flipping $A_j$ from 0 to 1 with all other factors at 0). Then:
    - $E = \sum_{j=1}^k \beta_j$ (sum of pure main effects alone, excluding interactions),
    - $I = (\Delta_{1\dots 1} - \Delta_{0\dots 0}) - E$ (sum of all interaction terms),
    - $R = S - E - I$ (residual corner mismatch),
    - **% of $S$ explained by main effects alone** $= 100 \times E / S$.
  - **Small-shift rule:** Do not report `% explained` when $|S| < 2.0\text{ pp}$; state `"shift too small to decompose"` (`n/a`).

### R11-3: Reproduction Fidelity Rule
- A task is classified into one of three categories based on the published margin $\Delta_{\text{pub}}$ and the reproduced author-protocol margin $\Delta_{\text{auth}}$ with 95% CI $[L, U]$:
  1. **Reproduced:** $\text{sign}(\Delta_{\text{auth}}) = \text{sign}(\Delta_{\text{pub}})$ **and** $L \le \Delta_{\text{pub}} \le U$.
  2. **Direction reproduced, magnitude differs:** $\text{sign}(\Delta_{\text{auth}}) = \text{sign}(\Delta_{\text{pub}})$ **and** $\Delta_{\text{pub}} \notin [L, U]$.
  3. **Not reproduced (sign differs or no gap):** $\text{sign}(\Delta_{\text{auth}}) \ne \text{sign}(\Delta_{\text{pub}})$, or $\Delta_{\text{pub}} = 0$ with $0 \notin [L, U]$.

### R11-4: Causal Attribution Restriction
- Causal attribution language ("explain", "attributable", "accounts for") is used **only** for tasks classified as *Reproduced* or *Direction reproduced, magnitude differs* **with** $|S| \ge 2.0\text{ pp}$.
- For all other tasks: *"the published advantage did not appear under the authors' own protocol as reconstructed; attribution is not applicable."*

### R11-5: Planted-VQC Oracle Interpretation Rule
- For each planted-VQC condition ($n \in \{300, 1000\}$, label noise $\in \{0\%, 10\%, 20\%\}$), evaluate:
  - **Oracle arm:** VQC with the true generating parameters $\theta^*$, evaluated on the same CV folds.
  - **Refit arm:** VQC initialised from $\theta^*$ and fine-tuned on each training fold.
  - **Tuned classical arm:** the harness's tuned classical baseline.
- Interpretation rule:
  - If $\text{oracle} - \text{tuned classical} \le \text{MDE}_{80}$: *"the planted VQC functions were classically learnable; there was no advantage to detect"* (consistent with the Pauli–Fourier low-order spectral mechanism).
  - If $\text{oracle} - \text{tuned classical} > \text{MDE}_{80}$ but the trained VQC arm failed: *"the harness can detect the gap, but VQC training did not recover it"* (trainability finding).
  - If $\text{oracle} \gg \text{classical}$ and the harness still returned no advantage: a power or bias problem in the harness (report as limitation and soften null-bias claim).
