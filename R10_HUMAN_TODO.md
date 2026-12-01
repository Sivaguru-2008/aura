# AURA R10 Human TODO

Items requiring human verification, external submission, or author judgment before final journal upload:

1. **Two-human checklist scoring with $\kappa$ (optional, only if restoring checklist comparison to main text):**
   - In R10, Option (b) of M7 was applied: Box 1 is presented as a reporting checklist derived from the audit's failure modes, and the classical-vs-QML comparison (which attenuated to $q_{\text{BH}} = 0.0515$ under FDR and was non-significant under venue matching) was moved to Supplementary Note 11.
   - If you wish to restore the checklist comparison to the main text, complete independent two-human scoring on the 10 QML and 20/30 classical papers achieving Cohen's $\kappa \ge 0.60$, plus the 5-paper classical regex spot-checks (`R9_HUMAN_TODO.md`).

2. **Citation checks:**
   - Verify bibliographic details and DOIs for references 18--21, 23, 27, 28, and 31 (see `R9_HUMAN_TODO.md` for exact citing sentences).
   - Verify Sokol et al. (QBioBench, *Quantum Sci. Technol.* **11**, 0450a6, 2026; `doi:10.1088/2058-9565/aeb71e`).

3. **Zenodo DOI and Code Ocean capsule upload:**
   - Mint the Zenodo DOI from the final R10 git commit and insert it into Data/Code Availability.
   - Upload the `Dockerfile` + `make reviewer-demo` capsule to Code Ocean for one-click reviewer execution.

4. **Author correspondence letters:**
   - Send correspondence letters (`docs/correspondence/LETTERS_TO_AUTHORS.md`) to the three deferred S3 studies (Jahin et al. 2025, Chen et al. 2026, Choi et al. 2026) and log send/response dates.

5. **Cover letter:**
   - Update `docs/COVER_LETTER_npjDM.md` to lead with (a) the 10-task gap accounting and reproduction-fidelity audit, and (b) the null-bias positive control (`planted_advantage.py`), and include suggested reviewers with no conflicts of interest.

6. **Full read of the final PDF and SI:**
   - Read `E:\AURA\manuscript\manuscript.pdf` (10 pages) and `E:\AURA\manuscript\supplementary_information.pdf` (17 pages) end-to-end before submission.

7. **Preprint at submission:**
   - Deposit/update the preprint (medRxiv / arXiv) at submission.
