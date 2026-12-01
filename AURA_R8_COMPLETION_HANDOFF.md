# AURA Revision R8 — Completion Handoff

**Updated:** 2026-11-29 (IST)  
**Repository:** `E:\AURA\aura-main`  
**Python:** `E:\AURA\venv\Scripts\python.exe`  
**R8 commit:** `30146f4` — `Revision R8: analyses, figures, manuscript updates`

## Status at a glance

The original R8 handoff is complete for work that can be done from the repository. The second-rater κ remains pending because the score column in the rater sheet is blank. There is also a conditional R6 timing check that could not be verified because no timing/log files were found under `aura/artifacts/v6`.

Do not rerun the C5 sweep just to check its output. It is complete and took about 81 minutes. `reproduce_paper_r8.py` reruns all analyses, including C5.

## Step-by-step status against the supplied prompt

| Prompt step | Status | What is done / what remains |
|---|---|---|
| 1. T10 C5 extended sweep | **Complete** | [`results/revision_r8/c5_s05.json`](results/revision_r8/c5_s05.json) contains all six λ values (0, 0.25, 0.5, 1, 2, 4), the requested arms including `vqc_L6_s0.5`, and paired contrasts. Runtime: 4,863.4 s. At λ=2, the L6-vs-PoE 95% CI includes zero; the other five CIs exclude zero. |
| 2. T1/T2 C2 selection correction | **Complete with a methodological correction** | [`results/revision_r8/t1_selection_correction.json`](results/revision_r8/t1_selection_correction.json) records 36 configurations and the proposed 2.17 factor, but does **not** inflate the margin. Configurations were selected on development/calibration data and assessed once on the untouched test cohort (`n=56,534`), so the pre-registered ±0.010-nat margin and test-set TOST p=`2.293e-80` are retained. The correction requested in the original prompt would apply to selected validation estimates, not this independent test estimate. |
| 3. T4 preregistration reference | **Complete** | Commit `fa8c2b6` contains `docs/PREREGISTRATION_CHEXPERT.md`. The reporting checklist cites the commit. The correct PRISMA 2020 registration item is item 24 (the original prompt said item 2). The locked preregistration was not changed. |
| 4. T6 B1 heterogeneity note | **Complete** | Added the heterogeneity explanation and accuracy-only sub-pool result to `manuscript/supplementary_information.tex`. The LOO rows are in Supplementary Table 4 (`manuscript/si_table4_body.tex`), because the current Supplementary Table 2 is the equivalence-margin table. LOO means range from −6.78 to −4.45 pp; all ten intervals exclude zero. |
| 5. T11 second-rater κ | **Pending external scores** | `docs/second_rater/send_to_rater/scoring_sheet.csv` exists with 119 item rows, but every `score (YES/NO/NA)` cell is blank. No κ was fabricated. The SI contains a single-rater disclosure. Once ratings are returned, compute Cohen’s κ per item and write `results/revision_r8/b3_interrater_kappa.json`. |
| 6. T13/T14 capacity results | **Complete** | Manuscript includes the 8- vs 16-qubit comparison: VQC ΔNLL worsens from +0.0183 to +0.0251 nats, outside the ±0.010 equivalence margin. |
| 7. T20/T21 compute cost | **Complete, with conditional R6 check unavailable** | Manuscript reports the CheXpert search times: 9,014.8 s VQC vs 216.9 s PoE (41.6×); Diabetes ratio is 35.9×. No R6 timing/log files were found under `aura/artifacts/v6`, so the optional R6 ratio could not be verified. |
| 8. Figure updates | **Complete** | Updated figure-generation code and generated the R7-named figure set under `docs/figures/fig_r7_*` (including C5 L6, C4 recalibration, fairness, and LOO panels). PRISMA counts remain unchanged. Additional `fig_r8_*` copies currently exist in `docs/figures` and `manuscript`; see the post-commit working-tree note below. |
| 9. Manuscript text | **Complete, with two data-aligned differences** | Abstract and Results include the venue-matched result, B1 LOO, C4 recalibration, age interaction, and capacity results. M2 wording reports a worst NLL difference within 1.9e-10 (the artifact does not support the prompt’s `<1e-10` wording). For the 10-new-paper Sci Rep comparison, the verified core-item p is 0.0026; p≈0.0013 belongs to the separate 12-paper comparison. |
| 10. Manifest and reproduction entry point | **Complete** | Created `results/revision_r8/manifest.json` and `reproduce_paper_r8.py`. The R7 manifest was left untouched. The R8 manifest includes hashes for R8 outputs and sources. |
| 11. Git commit | **Complete for the R8 package** | Commit `30146f4` contains the R8 analyses, manuscript sources/tables, and committed `fig_r7_*` outputs. Unrelated pre-existing worktree changes were left out; do not use `git add -A`. |

## Current post-commit changes

These changes appeared in the working tree after commit `30146f4` and are **not in that commit**:

- `bench/revision_r8/make_r8_tables.py`: prints the L6 contrast to four decimal places instead of three.
- `manuscript/si_table8_body.tex`: regenerated to reflect that precision change.
- `results/revision_r8/manifest.json`: refreshed to reflect the current table-generator hash.
- `docs/figures/fig_r8_*` and `manuscript/fig_r8_*`: generated R8-named figure copies are untracked.

The broader working tree also has unrelated edits and untracked files. Review the R8-specific changes above before deciding whether to add a follow-up commit. The previous commit is still `30146f4`.

## Useful files

- C5 results: `results/revision_r8/c5_s05.json`
- R8 manifest: `results/revision_r8/manifest.json`
- Selection audit: `results/revision_r8/t1_selection_correction.json`
- R8 scripts: `bench/revision_r8/`
- Figure generator: `bench/revision_r7/make_r7_figures.py`
- Main manuscript source: `manuscript/manuscript.tex`
- Supplementary source: `manuscript/supplementary_information.tex`
- Second-rater sheet: `docs/second_rater/send_to_rater/scoring_sheet.csv`

Run modules from `E:\AURA\aura-main` with `E:\AURA\venv\Scripts\python.exe -m bench.revision_r8.<module>`. Avoid running the full reproduction entry point unless a full analysis rerun is intended.
