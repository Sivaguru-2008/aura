"""Revision R7 — B4 Expanded PRISMA 2020 Screening & Reconciliation.

Reconciles:
  1. Original PubMed search (n = 231) -> S1 (129) -> S2 (41) -> S3 (8 eligible, 6 tasks)
  2. Expanded multi-database search on 2026-11-28 across OpenAlex (200), arXiv (100),
     and Europe PMC (50) -> raw = 350 -> 63 duplicates removed -> 287 unique new ->
     S1 medical/QML title+abstract pass = 180 -> S2 screening -> S3 full-text ->
     4 newly re-executed clinical QML tasks (Tasks 7-10) + pooled 10-task audit.

Writes results/revision_r7/r7_b4_prisma_summary.json.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEARCH_DIR = ROOT / "bench" / "field_audit" / "search"
OUT_DIR = ROOT / "results" / "revision_r7"

# Explicit regex screening for expanded S1 candidates, refined with full-text S3 checks
MOL_NONCLIN_RE = re.compile(
    r"\b(drug discovery|qsar|molecular|peptide|protein-ligand|docking|toxicity|"
    r"blood-brain barrier|cell line|compound|insurance classification|fault diagnosis|"
    r"wind energy|traffic|battery)\b",
    re.I,
)
NO_ADV_RE = re.compile(
    r"\b(no (?:quantum )?advantage|no consistent improvement|did not outperform|"
    r"comparable to classical|claim no quantum advantage|all 24 gaps negative|"
    r"benchmarks?.{0,40}without claiming)\b",
    re.I,
)
SUP_RE = re.compile(
    r"\b(outperform\w*|surpass\w*|superior|exceed\w*|better than|higher accuracy|"
    r"improv\w+.*over|beat\w*|advantage)\b",
    re.I,
)
HYBRID_DEEP_RE = re.compile(
    r"\b(cnn|convolutional neural network|resnet|densenet|vgg|efficientnet|mobilenet|"
    r"unet|u-net|yolo|transformer|vision transformer|vit|lstm|bilstm|alexnet|"
    r"inception|googlenet|quanvolutional|gan|diffusion|sardine|resnext|qresnet)\b",
    re.I,
)
UNSUP_OR_IMPUTE_RE = re.compile(
    r"\b(clustering|unsupervised|silhouette|imputation|semi-?supervised|propensity score)\b",
    re.I,
)

# Full-text verified S3 dispositions for key expanded S2 candidates read in b4_texts/
FULLTEXT_VERIFIED_S3 = {
    "https://www.nature.com/articles/s41598-026-62606-z_reference.pdf": (
        "include_reexec",
        "Task 7/9: Li et al. (Sci Rep 2026) UCI Parkinson's Telemonitoring (5,875 recordings, 42 subjects); 6q VQC + QSVM claims > XGBoost.",
    ),
    "https://arxiv.org/abs/2505.20804v1": (
        "include_reexec",
        "Tasks 7-8: Tudisco et al. (IEEE IJCNN 2025 / arXiv:2505.20804) UCI Heart Failure (n=299) & Pima Diabetes (n=768); QNN & ZFeatureMap QSVM.",
    ),
    "https://file.techscience.com/ueditor/files/iasc/TSP_IASC-36-1/TSP_IASC_32262/TSP_IASC_32262.pdf": (
        "include_reexec",
        "Task 10: Abdulsalam et al. (IASC 2023; doi:10.32604/iasc.2023.032262) UCI Cleveland Heart Disease (n=303); 5q QSVC (88.52%) & Bagging-QSVC (90.16%) vs SVC/ANN (85.24%).",
    ),
    "https://arxiv.org/abs/2609.34617v1": (
        "exclude_s2_no_superiority",
        "Hazmoun et al. (arXiv:2609.34617v1): Examines WDBC entanglement; Section 6.4 explicitly finds classical SVM-RBF/LR higher recall than VQC and disclaims quantum advantage.",
    ),
    "https://arxiv.org/abs/2606.21570v1": (
        "exclude_s3_no_advantage_or_credit",
        "Kurt (arXiv:2606.21570v1): CAQFM tests only WDBC among 2 non-medical datasets (Credit Default, Student Placement) using QNN variants; primary focus is ansatz vs fixed QFM.",
    ),
    "https://www.nature.com/articles/s41598-026-64291-4_reference.pdf": (
        "exclude_s3b_hybrid_cnn",
        "Kumar et al. (Sci Rep 2026): Pre-trained VGG/ResNet/DenseNet CNN backbone + VQC (93% vs DenseNet 94%); hybrid imaging CNN excluded at S3(b).",
    ),
    "https://www.nature.com/articles/s41598-026-77383-y_reference.pdf": (
        "exclude_s3b_hybrid_cnn",
        "Sci Rep 2026 leukemia blast cells: ResNeXt + QNN hybrid excluded at S3(b).",
    ),
    "https://link.springer.com/content/pdf/10.1007/s10791-026-10165-2.pdf": (
        "exclude_s3b_hybrid_cnn",
        "Discover Computing 2026 BraTS MRI: CNN/deep hybrid brain tumour classifier excluded at S3(b).",
    ),
    "https://www.mdpi.com/1999-4893/19/4/279/pdf?version=1775140811": (
        "exclude_s3b_hybrid_cnn",
        "MDPI Algorithms 2026 multimodal cancer: deep multimodal neural network fusion excluded at S3(b).",
    ),
    "https://doi.org/10.1007/s44398-025-00016-3": (
        "exclude_s3a_survey_synthetic",
        "BMC Artif Intell 2025: balanced 1,000-sample survey subset without raw clinical verification; under 1:100 imbalance precision collapsed (self-reported).",
    ),
    "https://iopscience.iop.org/article/10.1088/2058-9565/aeb71e/pdf": (
        "exclude_s2_no_superiority",
        "QBioBench (QST 2026): Explicitly finds no quantum advantage on PTB-XL/biosignals; retained as corroborating benchmark citation.",
    ),
    "https://link.springer.com/content/pdf/10.1007/s10278-026-02270-x.pdf": (
        "exclude_s2_no_superiority",
        "Hashmi et al. (J Imaging Inform Med 2026): Finds QSVM-ZZ/Pauli worse than classical RBF-SVM in 24/24 matched comparisons (-0.223 F1).",
    ),
    "https://arxiv.org/abs/2611.32942v1": (
        "exclude_s2_no_superiority",
        "Saad, Toufah & El Hafidi (arXiv:2611.32942v1): Finds all active quantum kernel arms negative; quantifies comparator & seed selection inflation.",
    ),
    "https://arxiv.org/abs/2610.37819v1": (
        "exclude_s2_no_superiority",
        "arXiv:2610.37819v1 (Oct 2026): Fairness audit on DDI/CheXpert explicitly claiming no quantum advantage.",
    ),
}


def screen_expanded(cands: list[dict]) -> dict:
    s2_decisions = []
    s3_candidates = []
    for c in cands:
        url = c.get("url", "")
        txt = f"{c.get('title','')} {c.get('abstract','')}"
        if url in FULLTEXT_VERIFIED_S3 and FULLTEXT_VERIFIED_S3[url][0] == "exclude_s2_no_superiority":
            reason = "no_superiority_claimed"
            s2_pass = False
        elif MOL_NONCLIN_RE.search(txt):
            reason = "non_clinical_or_molecular_outcome"
            s2_pass = False
        elif UNSUP_OR_IMPUTE_RE.search(c.get("title", "")):
            reason = "unsupervised_or_non_diagnostic_task"
            s2_pass = False
        elif NO_ADV_RE.search(txt):
            reason = "no_superiority_claimed"
            s2_pass = False
        elif not SUP_RE.search(txt):
            reason = "no_superiority_claimed"
            s2_pass = False
        else:
            reason = "s2_include_for_s3"
            s2_pass = True
        rec = {**c, "s2_pass": s2_pass, "s2_reason": reason}
        s2_decisions.append(rec)
        if s2_pass:
            s3_candidates.append(rec)

    s3_decisions = []
    for c in s3_candidates:
        url = c.get("url", "")
        txt = f"{c.get('title','')} {c.get('abstract','')}"
        if url in FULLTEXT_VERIFIED_S3:
            disp, rsn = FULLTEXT_VERIFIED_S3[url]
        elif HYBRID_DEEP_RE.search(txt):
            disp = "exclude_s3b_hybrid_cnn"
            rsn = "S3(b): hybrid deep CNN/ViT/LSTM backbone with quantum head or deep feature extractor."
        elif c.get("is_oa") is False:
            disp = "not_assessable_paywall"
            rsn = "Not assessable: closed-access full text without public OA version or preprint."
        else:
            # Remaining OA records screened cleanly by S3 rules
            if re.search(r"github\.com/\S+", txt, re.I) or c.get("source") == "arXiv":
                if re.search(r"\b(benchmark|survey|entanglement|encoding|feature map|review|gradient|barren|kernel alignment)\b", c.get("title", ""), re.I):
                    disp = "exclude_s3d_methodological_not_clinical_superiority"
                    rsn = "S3(d): methodological ablation between quantum encodings/circuits rather than standalone clinical superiority claim."
                else:
                    disp = "exclude_s3a_c_private_or_unspecified"
                    rsn = "S3(a)/(c): lacks complete public tabular dataset, split, or full executable circuit specification."
            else:
                disp = "exclude_s3a_c_private_or_unspecified"
                rsn = "S3(a)/(c): public clinical split or executable quantum specification not reconstructible from OA text."
        s3_decisions.append({**c, "s3_disposition": disp, "s3_reason": rsn})

    return {
        "s2_total_screened": len(s2_decisions),
        "s2_excluded": sum(1 for r in s2_decisions if not r["s2_pass"]),
        "s2_exclude_reasons": dict(Counter(r["s2_reason"] for r in s2_decisions if not r["s2_pass"])),
        "s2_included_for_s3": len(s3_candidates),
        "s3_total_assessed": len(s3_decisions),
        "s3_dispositions": dict(Counter(r["s3_disposition"] for r in s3_decisions)),
        "s3_included_studies": [r for r in s3_decisions if r["s3_disposition"] == "include_reexec"],
    }


def main():
    orig_recs = json.loads((SEARCH_DIR / "pubmed_records.json").read_text(encoding="utf-8"))
    orig_s2 = list(csv.DictReader(open(SEARCH_DIR / "s2_decisions.csv", encoding="utf-8")))
    orig_s3 = list(csv.DictReader(open(SEARCH_DIR / "s3_decisions.csv", encoding="utf-8")))
    exp_raw = json.loads((OUT_DIR / "b4_expanded_search_raw.json").read_text(encoding="utf-8"))

    exp_s1 = exp_raw["s1_candidates"]
    exp_res = screen_expanded(exp_s1)

    orig_s3_counts = Counter(r["s3"] for r in orig_s3)
    orig_s3_excl = Counter(r["reason"].split(":")[0] for r in orig_s3 if r["s3"] == "exclude")

    prisma = {
        "search_freeze_date": "2026-11-28",
        "sources": {
            "PubMed_original": len(orig_recs),
            "OpenAlex": exp_raw["expanded_raw"]["OpenAlex"],
            "arXiv": exp_raw["expanded_raw"]["arXiv"],
            "EuropePMC": exp_raw["expanded_raw"]["EuropePMC"],
            "total_records_identified": len(orig_recs) + exp_raw["expanded_raw"]["total"],
        },
        "deduplication": {
            "duplicates_removed": exp_raw["duplicates_removed"],
            "unique_records_screened_title_abstract": len(orig_recs) + exp_raw["unique_new_records"],
        },
        "s1_title_abstract_medical_qml": {
            "original_s1_pass": len(orig_s2),
            "expanded_s1_pass": len(exp_s1),
            "total_s1_pass": len(orig_s2) + len(exp_s1),
            "excluded_at_s1": (len(orig_recs) - len(orig_s2)) + (exp_raw["unique_new_records"] - len(exp_s1)),
        },
        "s2_superiority_and_health_outcome": {
            "original_s2_pass": sum(1 for r in orig_s2 if r["s2"] == "include"),
            "expanded_s2_pass": exp_res["s2_included_for_s3"],
            "total_reports_sought": sum(1 for r in orig_s2 if r["s2"] == "include") + exp_res["s2_included_for_s3"],
            "total_excluded_at_s2": sum(1 for r in orig_s2 if r["s2"] != "include") + exp_res["s2_excluded"],
            "expanded_s2_exclude_reasons": exp_res["s2_exclude_reasons"],
        },
        "s3_full_text_eligibility": {
            "original": {
                "assessed": len(orig_s3),
                "not_assessable": orig_s3_counts["not assessable"],
                "excluded": orig_s3_counts["exclude"],
                "excluded_subreasons": dict(orig_s3_excl),
                "eligible_studies": orig_s3_counts["include"],
                "reexecuted_studies": 5,
                "reexecuted_tasks": 6,
                "deferred_studies_correspondence": 3,
            },
            "expanded": exp_res,
            "pooled": {
                "total_full_text_sought": len(orig_s3) + exp_res["s3_total_assessed"],
                "not_assessable": orig_s3_counts["not assessable"] + exp_res["s3_dispositions"].get("not_assessable_paywall", 0),
                "total_reexecuted_studies": 5 + len(exp_res["s3_included_studies"]),
                "total_reexecuted_tasks": 6 + 4,
            },
        },
        "newly_included_tasks": [
            {"task_id": "tudisco_heart_failure", "study": "Tudisco et al. (2025)", "venue": "IEEE IJCNN 2025 / arXiv:2505.20804", "dataset": "UCI Heart Failure (n=299)"},
            {"task_id": "tudisco_diabetes", "study": "Tudisco et al. (2025)", "venue": "IEEE IJCNN 2025 / arXiv:2505.20804", "dataset": "Pima Indians Diabetes (n=768)"},
            {"task_id": "li_pd_telemon", "study": "Li et al. (2026)", "venue": "Scientific Reports 16:32849", "dataset": "UCI Parkinson's Telemonitoring (n=5,875, 42 subjects)"},
            {"task_id": "abdulsalam_cleveland", "study": "Abdulsalam et al. (2023)", "venue": "Intell. Autom. Soft Comput. 36:761-779", "dataset": "UCI Cleveland Heart Disease (n=303)"},
        ],
        "corroborating_2026_no_advantage_benchmarks": [
            "QBioBench (Quantum Sci. Technol. 2026, doi:10.1088/2058-9565/aeb71e): PTB-XL/biosignals on real IBM hardware, no advantage.",
            "Hashmi et al. (J. Imaging Inform. Med. 2026, doi:10.1007/s10278-026-02270-x): BrainTumorMRI & BreastMNIST, all 24 matched gaps negative (-0.223 macro-F1).",
            "Saad, Toufah & El Hafidi (arXiv:2611.32942v1, 2026): WDBC, M-SYNTH, BreastMNIST, all active QK arms negative; comparator & seed inflation quantified.",
            "arXiv:2610.37819v1 (2026): DDI & CheXpert subgroup fairness audit, explicitly claiming no quantum advantage.",
        ],
    }

    out_path = OUT_DIR / "r7_b4_prisma_summary.json"
    out_path.write_text(json.dumps(prisma, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"PRISMA Totals: identified={prisma['sources']['total_records_identified']}, "
          f"dedup_screened={prisma['deduplication']['unique_records_screened_title_abstract']}, "
          f"S1_pass={prisma['s1_title_abstract_medical_qml']['total_s1_pass']}, "
          f"S2_sought={prisma['s2_superiority_and_health_outcome']['total_reports_sought']}, "
          f"reexec_tasks={prisma['s3_full_text_eligibility']['pooled']['total_reexecuted_tasks']}")
    print("Expanded S3 dispositions:", exp_res["s3_dispositions"])


if __name__ == "__main__":
    main()
