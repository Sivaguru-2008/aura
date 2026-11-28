# Additional File 2 — Entanglement Ablation Across Sample Sizes and Design Sweep Detail

This supplementary document records the complete per-seed progression of the 7-channel entanglement ablation from initial development cohorts ($n = 447$ MIMIC-CXR and $n = 1{,}600$ CheXpert development test) through the pre-registered confirmatory evaluation ($N = 56{,}534$ untouched CheXpert patients, Analysis C1b). Every figure below is read directly from `aura/artifacts/revision_v51.json`, `aura/artifacts/chexpert_internal.json`, and `aura/artifacts/v6_confirmatory.json`.

---

## A2.1 Methodological Evolution & Statistical Power Across Cohorts

To isolate the causal effect of two-qubit entangling gates without parameter-count or channel-padding confounding, the circular CNOT ring was ablated against an unentangled product circuit (`entangler = "none"`) across the **seven informative radiological finding channels** (`opacity`, `consolidation`, `effusion`, `cardiomegaly`, `nodule`, `hyperinflation`, `pneumothorax`), holding qubit count ($n = 7$), depth ($L = 3$), parameter count, optimizer (`Adam`), batch size (`50`), early stopping, per-arm temperature scaling, and initialization seeds (`SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]`) strictly identical.

*(Historical confounder disclosure: An earlier 8-qubit ablation included the constant `prior_risk` channel $x_8 \equiv 0$, which coupled clinical qubits to an unrotated $|0\rangle$ ancilla wire in the entangled arm but not in the product arm. Restricting both arms to the 7 active clinical channels removes that confound completely.)*

Comparing the three sequential cohorts illustrates how sample size governs statistical resolution:
1. **MIMIC-CXR in-domain test ($n = 447$, `revision_v51.json` Analysis B):** Entanglement increased test NLL in **10 of 10 seeds** ($\Delta\text{NLL} = +0.0250$ nats; patient-bootstrap 95% CI $+0.0016$ to $+0.0483$, $p = 0.036$; seed $\times$ patient bootstrap 95% CI $-0.0011$ to $+0.0522$). Under 3-layer data re-uploading (`Analysis D`, 111 parameters/arm), the penalty widened to $+0.0493$ nats (10 of 10 seeds, $p = 0.002$).
2. **CheXpert development test ($n = 1{,}600$, `chexpert_internal.json` Analysis E2):** Entanglement increased test NLL in **8 of 10 seeds**, with mean $\Delta\text{NLL} = +0.0035$ nats (patient-bootstrap 95% CI $-0.0051$ to $+0.0119$, $p = 0.41$). At $n = 1{,}600$, sampling uncertainty ($\text{SE} = 0.0043$ nats) was too wide to either detect a $\sim 0.01$-nat effect or establish equivalence within $\pm 0.010$ nats.
3. **Pre-registered confirmatory CheXpert cohort ($N = 56{,}534$, `v6_confirmatory.json` Analysis C1b):** Eliminating patient-sampling noise ($\text{SE}_{\text{patient}} \approx 0.0005$ nats) resolved the ambiguity decisively: entangled CNOT-ring circuits trailed unentangled product circuits in **9 of 10 random seeds**, with seed-level mean $\Delta\text{NLL} = \mathbf{+0.01035}$ nats (95% Student-$t_9$ CI **$[+0.00527, +0.01543]$**, $t = 4.60, \text{df} = 9, p = 0.0013$; pooled per-patient mean $+0.01037$ nats, patient-bootstrap 95% CI $[+0.00934, +0.01138]$), confirming the pre-registered reading: *"The entanglement penalty replicates on untouched patients."*

In Mechanistic Analysis M1 (*Main Text*, Figure 3a), circular CNOT entanglement places $100.0\%$ of non-constant Pauli–Fourier *coefficient energy* in interaction orders $\ge 2$ (mean order $4.34$). On the patient data, however, an orthogonal (ANOVA) decomposition assigns only $8.6\%$ of the entangled rings' logit variance to orders $\ge 2$ (10-seed mean; `results/revision_r5/r5_mechanisms.json`), so the circuits compute near-additive functions; the entanglement penalty is an empirical finding for this architecture and cohort, not a demonstrated mechanism.

---

## A2.2 Per-Seed Tables Across Cohorts

### 1. Pre-Registered Confirmatory Cohort (`CheXpert`, $N = 56{,}534$, 7 Qubits, Analysis C1b)

| Seed | Entangled Ring NLL | Unentangled Product NLL | Paired $\Delta\text{NLL}$ (Ring $-$ Product) |
|---:|---:|---:|---:|
| 7 | 1.13250 | 1.12120 | $+0.01130$ |
| 11 | 1.13384 | 1.12321 | $+0.01063$ |
| 13 | 1.13512 | 1.12188 | $+0.01324$ |
| 17 | 1.13041 | 1.11975 | $+0.01066$ |
| 19 | 1.12465 | 1.12689 | $-0.00224$ |
| 23 | 1.13690 | 1.12044 | $+0.01646$ |
| 29 | 1.13422 | 1.12290 | $+0.01132$ |
| 31 | 1.13811 | 1.11870 | $+0.01941$ |
| 37 | 1.13108 | 1.12412 | $+0.00696$ |
| 41 | 1.12977 | 1.12396 | $+0.00581$ |

*Summary (`v6_confirmatory.json`, C1b):* 10-seed mean $\Delta\text{NLL} = +0.01035$ nats ($\text{SD} = 0.00711$), 95% Student-$t_9$ CI $[+0.00527, +0.01543]$, $t = 4.60, p = 0.0013$ (entangled worse in 9/10 seeds).

### 2. MIMIC-CXR Development Test ($n = 447$, 7 Qubits, Single-Upload vs Re-Uploading, `revision_v51.json`)

| Seed | Single-Upload Ring NLL | Single-Upload Product NLL | $\Delta\text{NLL}$ (B) | Re-Upload ($L=3$) Ring NLL | Re-Upload ($L=3$) Product NLL | $\Delta\text{NLL}$ (D) |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1.2824 | 1.2785 | $+0.0039$ | 1.2634 | 1.2466 | $+0.0168$ |
| 11 | 1.2522 | 1.2171 | $+0.0351$ | 1.2292 | 1.1987 | $+0.0305$ |
| 13 | 1.2416 | 1.2069 | $+0.0347$ | 1.2484 | 1.1956 | $+0.0528$ |
| 17 | 1.2719 | 1.2455 | $+0.0264$ | 1.2652 | 1.2097 | $+0.0555$ |
| 19 | 1.2883 | 1.2253 | $+0.0630$ | 1.3148 | 1.2087 | $+0.1061$ |
| 23 | 1.2653 | 1.2612 | $+0.0041$ | 1.2750 | 1.2517 | $+0.0233$ |
| 29 | 1.2330 | 1.2128 | $+0.0202$ | 1.2433 | 1.2109 | $+0.0324$ |
| 31 | 1.2349 | 1.2195 | $+0.0154$ | 1.2462 | 1.1835 | $+0.0627$ |
| 37 | 1.2782 | 1.2562 | $+0.0220$ | 1.2976 | 1.2386 | $+0.0590$ |
| 41 | 1.2702 | 1.2450 | $+0.0252$ | 1.2658 | 1.2118 | $+0.0540$ |

### 3. CheXpert Development Out-of-Sample Test ($n = 1{,}600$, 7 Qubits, `chexpert_internal.json` E2)

| Seed | Entangled Ring NLL | Unentangled Product NLL | Paired $\Delta\text{NLL}$ |
|---:|---:|---:|---:|
| 7 | 1.1599 | 1.1490 | $+0.0109$ |
| 11 | 1.1606 | 1.1542 | $+0.0064$ |
| 13 | 1.1590 | 1.1601 | $-0.0011$ |
| 17 | 1.1538 | 1.1438 | $+0.0100$ |
| 19 | 1.1454 | 1.1543 | $-0.0089$ |
| 23 | 1.1559 | 1.1528 | $+0.0031$ |
| 29 | 1.1541 | 1.1536 | $+0.0005$ |
| 31 | 1.1586 | 1.1509 | $+0.0077$ |
| 37 | 1.1568 | 1.1522 | $+0.0046$ |
| 41 | 1.1463 | 1.1445 | $+0.0018$ |
