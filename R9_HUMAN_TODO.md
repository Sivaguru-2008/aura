# R9 human follow-up

## Evidence checks that require a human reviewer

- [ ] Second rater scores all 10 QML papers independently. Report inter-rater Cohen's κ separately from the completed manual-versus-regex **method agreement** (76.47%, κ=0.536; `results/revision_r9/b3_manual_vs_regex.json`).
- [ ] Manually score five classical papers to spot-check the regex scorer. Random seed recorded before scoring: `20261130`; selected PMCID IDs: PMC13714249, PMC13172494, PMC13526827, PMC13448108, PMC13542075.
- [ ] Recheck the S3(b) image/CNN exclusions against full texts and code repositories. The PRISMA summary adds 19 exact original S3(b) exclusions, one combined S3(a)/(b) case, and 23 expanded S3(b) cases (=43). The accessible CSV has 19 explicit S3(b) entries; it does not record frozen-backbone or code availability. We cannot verify how many of the 43 were frozen and had code. See `results/revision_r9/s3b_log_audit.json`.
- [ ] Human review of the 17 Box 1 TRIPOD+AI related-item references. The official BMJ checklist PDF was accessible: [TRIPOD+AI checklist, version 7 Feb 2024](https://www.bmj.com/content/suppl/2024/04/25/bmj-2023-078378.DC8/colg078378.wt1.pdf), DOI 10.1136/bmj-2023-078378. Unsupported IDs `10a`–`10d` and standalone `23` have been removed from Box 1; the remaining references are labeled illustrative, not a validated crosswalk. The source check below records the original claims and paraphrases checklist topics for human relevance review.
- [ ] Confirm each reference below against its publisher/preprint record and repair any mismatch. In particular resolve Sokol et al.'s cited volume/article number “11, 0450a6” and DOI `10.1088/2058-9565/aeb71e` before submission.
- [ ] Deposit the R9 package in Zenodo and add the DOI actually issued.
- [ ] Upload the preregistration addendum and dated analysis plan to OSF; record the public URLs.
- [ ] Review and send author correspondence letters where appropriate.
- [ ] Complete the npj Digital Medicine reporting summary.
- [ ] Complete the cover letter and suggested reviewer list.
- [ ] Decide whether to post a preprint and complete that upload if approved by the author.
- [ ] Read the final compiled manuscript and supplementary-information PDFs in full.

## Box 1 mapping source check

Source: official TRIPOD+AI Table 2, BMJ 2024;385:e078378, DOI 10.1136/bmj-2023-078378. These brief descriptions summarize the checklist language. A claimed ID not present in the table is marked **not found**; this does not imply that another mapping is approved.

| Box item | Claimed ID(s) | Source item topic, paraphrased | Check |
|---|---|---|---|
| 1 | 12e | Performance measures/plots, including discrimination, calibration, and clinical utility | ID found |
| 2 | 10c / 12e | `10c` not found; 12e covers performance measures/plots | Needs remap |
| 3 | 12e / 12f | 12e covers performance measures; 12f covers model updating/recalibration | IDs found; rationale needs review |
| 4 | 10b / 10d | Neither ID found; item 10 concerns study size | Needs remap |
| 5 | 10b | Not found; item 10 concerns study size | Needs remap |
| 6 | 10d | Not found; item 10 concerns study size | Needs remap |
| 7 | 10b | Not found; item 10 concerns study size | Needs remap |
| 8 | 7 / 10a | Item 7 covers data preprocessing/quality checks; `10a` not found | Needs remap |
| 9 | 7 / 10a | Item 7 covers preprocessing/quality checks; `10a` not found | Needs remap |
| 10 | 7 / 9b | Item 7 covers preprocessing; 9b defines predictors and measurement | IDs found; rationale needs review |
| 11 | 12a / 12d | 12a covers data use/partitioning; 12d covers heterogeneity across clusters | IDs found; rationale needs review |
| 12 | 12a | Data use/partitioning in analysis | ID found |
| 13 | 12a | Data use/partitioning in analysis | ID found; rationale needs review |
| 14 | 12a | Data use/partitioning in analysis | ID found; rationale needs review |
| 15 | 13 / 23 | 13 concerns class imbalance; standalone `23` not found (items 23a and 23b exist) | Needs remap |
| 16 | 18f | Availability of analytical code | ID found |
| 17 | 22 | Details of the full prediction model for third-party evaluation/implementation | ID found |

## Citation audit for the human

| Ref. | Title; authors | DOI / arXiv | Exact sentence in this manuscript that cites it | Link status here |
|---|---|---|---|---|
| [18] | *QBioBench: benchmark of quantum machine learning for peripheral biosignals on real hardware*; Marek Sokol, Jan Hejda, Petr Volf, Patrik Kutílek | Claimed DOI: 10.1088/2058-9565/aeb71e | “Four concurrent 2026 benchmarks echo this concern from complementary angles: Sokol et al. (QBioBench) benchmarked IBM hardware on three biosignal cohorts; Hashmi et al. reported negative gaps across all 24 leakage-controlled comparisons against fixed RBF-SVM; Saad et al. attributed breast-cancer quantum kernel gains to comparator choice and seed selection; and Franco et al. documented subgroup fairness disparities in medical imaging without claiming quantum advantage.” | Secondary records mention the citation, but the DOI/article-number combination did not resolve to a primary publisher record in this check. **Flag “11, 0450a6.”** |
| [19] | *Do Quantum Kernels Improve Medical Image Classification? A Leakage-Controlled Benchmark Against Classical RBF-SVM*; M. Usman Hashmi, M. Adnan Hashmi, Muazzam Ali, Raheem Sarwar | DOI: 10.1007/s10278-026-02270-x | Same four-benchmark sentence above (Hashmi clause). | Resolved via Springer and PubMed. |
| [20] | *Quantum kernels on breast data: concentration, surrogates, and two ways an advantage gets manufactured*; Rana Saad, Achraf Toufah, Moulay Youssef El Hafidi | arXiv:2611.32942 | Same four-benchmark sentence above (Saad clause). | Resolved at arXiv. |
| [21] | *Responsible quantum machine learning for medical imaging: a fairness audit across sensitive subgroups*; Giovanni dos Santos Franco, Felipe Mahlow, Ellison Fernando Cardoso, José Adenaldo Santos Bittencourt, Felipe Fanchini | arXiv:2610.37819 | Same four-benchmark sentence above (Franco clause). | Resolved at arXiv. |
| [23] | *Adaptive quantum kernel selection via leakage-free stacking for clinical diagnostics on NISQ hardware*; Miit Daga, Saransh Naole, Dhriti Parikh, Kundanika Reddy Bommineni, Swarna Priya Ramu | DOI: 10.1038/s41598-026-56928-1 | “Eleven eligible primary studies passed S3: three lacked released code or patient splits and remain deferred pending correspondence (Jahin et al., Chen et al., Choi et al.), leaving eight studies and ten distinct re-executed clinical QML tasks (CKD; Parkinson's voice and Pima diabetes (Daga et al.); schizophrenia EEG; TCGA glioma; heart disease 10% subset; heart failure and Pima diabetes QSVM; Parkinson's telemonitoring; Cleveland heart disease).” | Resolved at *Scientific Reports* and PubMed. |
| [27] | *Quantum Machine Learning in Healthcare: Evaluating QNN and QSVM Models*; Antonio Tudisco, Deborah Volpe, Giovanna Turvani | arXiv:2505.20804; conference DOI 10.1109/IJCNN64981.2025.11227750 | Same task-list sentence above (heart failure and Pima diabetes QSVM clause). | Resolved at arXiv and the Politecnico di Torino repository. |
| [28] | *Quantum-classical hybrid learning framework for Parkinson's disease prediction using acoustic and clinical features*; Jiahua Li, N. Rama Rao, C. H. N. Santhosh Kumar, G. Madhukar Rao, Pranto Halder, Shakti Singh, Doğan Keskin | DOI: 10.1038/s41598-026-62606-z | Same task-list sentence above (Parkinson's telemonitoring clause). | Resolved at *Scientific Reports*. |
| [31] | *Prostate Cancer Classification Using Quantum Machine Learning on Multi-parametric MRI*; Peng Chen, Mojtaba Safari, Rowan Barker-Clarke, Xiaofeng Yang, Jacob G. Scott | DOI: 10.1117/12.3085665 | “Eleven eligible primary studies passed S3: three lacked released code or patient splits and remain deferred pending correspondence (Jahin et al., Chen et al., Choi et al.), leaving eight studies and ten distinct re-executed clinical QML tasks (CKD; Parkinson's voice and Pima diabetes; schizophrenia EEG; TCGA glioma; heart disease 10% subset; heart failure and Pima diabetes QSVM; Parkinson's telemonitoring; Cleveland heart disease).” | Resolved via PubMed and PMC full text; direct DOI URL was inaccessible in this environment. |

## R9-6 clean-clone CLI record

The paper's command is `python -m aura.audit --task ckd`. It completed in a fresh local clone of branch `revision-r6` at commit `30146f41fcebe33434092d46bb511e466a937d21` (`aura_r9_clean_clone_source_20261130`) with exit code 0. The CKD run used 25 folds and returned mean VQC-minus-classical accuracy `-0.0965`, 95% CI `[-0.1492, -0.0438]`, `p_nb=0.000915`, verdict `REVERSED`. The source data directory was copied into the clone because it is git-ignored. Captured output: `results/revision_r9/audit_cli_ckd.txt`, SHA-256 `9A4CAC8CD72839FEE8031E0D0F6995DDA08FFFEE688595ADC2A4CFCA76C482FB`. CLI help: `results/revision_r9/audit_cli_help.txt`, SHA-256 `E7BDCCE231FD09E7FFBF170F264754F337CF6B4B420796D5AB8771972552EC36`. `--help` documents `--task`, `--jobs`, and `--list`; no `--dry-run` option is present.
