# AURA R9 changelog

R9 closes the checklist scoring-method confound by applying the unchanged R7 regex scorer to all 10 retrieved QML full texts and makes that method-matched comparison primary. The result is weaker than the original mixed-method comparison: for 20 classical papers, mean checklist compliance is 50.3% vs 39.6% (one-sided Mann–Whitney U=140.5, p=0.0386), compared with the prior manual-QML result of 50.3% vs 31.0% (U=179.0, p=0.000263); in the 10-paper venue-matched comparison p=0.134, and across all 12 Scientific Reports papers p=0.0866. Manual-versus-regex QML agreement is 76.5% (κ=0.536), explicitly labeled method agreement rather than inter-rater agreement. The abstract is 133 words, leads with the 6-class pre-registered result, contains no p-values, and is within the official npj Digital Medicine Article limit of 150 words ([guidelines](https://www.nature.com/npjdigitalmed/submission-guidelines/content-types)). The 6-class C2 TOST p-values now come from log-space recomputation on the frozen prediction artifact (1.88×10^-48 and <10^-100). Table 2 is reduced to six readable columns and the full task-level table is in landscape SI. S3(b) evidence remains unresolved at the paper level: the PRISMA summary totals 43 (19 exact original S3(b), 1 combined S3(a)/(b), 23 expanded), while the accessible CSV has 19 explicit S3(b) entries and no code/frozen-backbone fields; the manuscript does not claim that 43 were individually verified. GitHub push events for both preregistration commits occurred on 12 November 2026, after the 11 October 2026 run noted in the SI, so the limitation now states that git commit timestamps are the only pre-execution timing evidence. Human checks remain listed in `R9_HUMAN_TODO.md`.

## R9-1 — Checklist scoring method

- Saved full-text inputs and normalized XML for 10 QML studies; ran the unchanged R7 `score_classical_paper()` function.
- Method-matched overall compliance: 20 classical 50.3% vs QML 39.6%, U=140.5, p=0.0386; core items 58.8% vs 45.3%, U=138.5, p=0.0463.
- Ten additional venue-matched Scientific Reports: 49.2% vs 39.6%, U=65.0, p=0.134; core p=0.0630.
- All 12 Scientific Reports classical papers: 49.8% vs 39.6%, U=81.0, p=0.0866; core 60.6% vs 45.3%, U=86.0, p=0.0444.
- Manual-QML vs regex-classical comparison retained as secondary; manual-vs-regex QML agreement is 130/170 item decisions (76.47%), Cohen's κ=0.536.
- Artifacts: `results/revision_r9/b3_qml_regex.json`, `results/revision_r9/b3_manual_vs_regex.json`, `results/revision_r9/b3_qml_fulltext_manifest.json`.
- Human spot-check of five classical papers remains pending; IDs and seed are in `R9_HUMAN_TODO.md`.

## R9-2 — CNN-hybrid scope

- Changed Methods rationale to feasibility and made the fixed/frozen DenseNet-121 CheXpert fusion head distinction explicit.
- Added the requested scope limitation to the abstract and Discussion.
- Recheck artifact finds 19 exact original S3(b) labels, one combined S3(a)/(b) category, and 23 expanded S3(b) CNN cases in the PRISMA summary; CSV does not capture code or frozen-backbone status. Reconciliation remains a human follow-up.

## R9-3 — Abstract and word limit

- Counts now read four reversed, two additional margin exclusions, and four inconclusive (10 total).
- Leads with the pre-registered six-class CheXpert result, then method-matched checklist, then EHR and scope.
- 133 words; no p-values. Official Article limit: 150 words; URL above.

## R9-4 — TOST underflow

- Added log-space paired Student-t TOST recomputation from `aura/artifacts/v6/C2_probs_canonical.npz`.
- Table 3 and prose now print 1.88×10^-48 and <10^-100; remaining p-values below 10^-100 in active prose are formatted `<10^-100`.

## R9-5 — Tables

- Main Table 2 has Task, Metric, Comparator, Leakage, Preprocessing, and Stopping columns with pooled rows, set at 9 pt (`\small`).
- Full paper-cell/symmetric-cell estimates and CIs moved to landscape Supplementary Table 12.
- Fixed-width columns, shorter headings, and reduced cell padding keep all six columns inside the page. The final 170-dpi render (page 9) was visually inspected; all columns and pooled estimates are visible.

## R9-6 — Clean-clone CLI

- Paper command: `python -m aura.audit --task ckd` completed in a fresh clone (branch `revision-r6`, commit `30146f41fcebe33434092d46bb511e466a937d21`), exit 0. The ignored CKD dataset was copied into the clone. Across 25 folds, mean accuracy delta was −9.65 pp (95% CI −14.92 to −4.38), `p=0.000915`; verdict `REVERSED`.
- Captured output hashes: CKD `9A4CAC8CD72839FEE8031E0D0F6995DDA08FFFEE688595ADC2A4CFCA76C482FB`; help `E7BDCCE231FD09E7FFBF170F264754F337CF6B4B420796D5AB8771972552EC36`.

## R9-7 — TRIPOD+AI mappings

- Official BMJ checklist source was accessible. Removed unsupported `10a`–`10d` and standalone `23` from Box 1; the caption now calls remaining references illustrative rather than a validated crosswalk. The human TODO lists original claims and source-item paraphrases for final relevance review.

## R9-8 — Preregistration timestamps

- Saved author/committer dates and earliest observed GitHub push events in `results/revision_r9/prereg_timestamps.json`.
- Both pushes were 12 November 2026; the SI reports a 6-class run on 11 October 2026. No third-party pre-execution timestamp is claimed.

## R9-9 — Citation audit

- Added refs [18]–[21], [23], [27], [28], [31], exact manuscript citing sentences, IDs, and source resolution notes to `R9_HUMAN_TODO.md`.
- Sokol et al. “11, 0450a6” and DOI remain flagged for human verification.

## R9-10 — Label hierarchy

- Added hand-set Edema/Cardiomegaly weights, unvalidated clinical-acuity tie-break, and multi-label BCE macro-AUROC sensitivity to Limitations.

## R9-11 — Compute ratios

- Standardized the CheXpert phrase to 41.6× (5-class) to 92.7× (6-class) search wall-clock; EHR is 35.9× across cohorts. SI retains the fit-date/evaluator/worker-count explanation.

## R9-12 — End matter headings

- Ethics, Data availability, and Code availability remain distinct headed sections; author contributions, competing interests, funding, and acknowledgements are individually headed.

## R9-13 — Overclaim sweep

- Changed unsupported “confirmed” and “predominantly” statements; retained the required phrase “not been clinically validated” for the unvalidated label tie-break.

## R9-14 — Build and verification

- `python reproduce_paper.py` passed all 11 quick workflow steps. The runner now selects the nearby project Python environment automatically when its core scientific and PDF dependencies are present; `AURA_PYTHON` remains available as an override.
- Fixed Table 2 overflow, replaced unavailable `pdflscape` with installed `lscape`, and corrected a drift-check assertion that rejected the required negative validation caveat.
- Updated the Figure 1c caption to match the regex-scored groups and p-values shown in the panel.
- Standardized the 12-paper venue p-value to three significant digits throughout the manuscript and SI (`p=0.0866`).
- Visual review found and removed an orphan SI references heading page by placing the section after landscape Supplementary Table 12.
- Final compile: main PDF 13 pages; SI PDF 13 pages. Table 2 rendered from page 9. The R9 submission ZIP is `results/revision_r9/submission_package_R9.zip`.
