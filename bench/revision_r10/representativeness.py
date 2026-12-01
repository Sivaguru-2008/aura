"""R10-11: Representativeness comparison of the 10 re-executed tasks vs remaining S2-passed claims."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from bench.revision_r7 import reconcile_b4_prisma as r7p

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT = ROOT / "results" / "revision_r10" / "representativeness.json"

QUBIT_RE = re.compile(r"\b(\d{1,2})\s*-?\s*qubits?\b", re.I)
N_RE = re.compile(r"\b(?:n\s*=\s*|samples?\s*of\s*|patients?\s*\(?n\s*=\s*|dataset\s+of\s+)(\d{2,6})\b", re.I)
YEAR_RE = re.compile(r"\b(20[12]\d)\b")

# Exact metadata for the 10 re-executed tasks (from R7/R8/R9 artifacts)
REEXEC_META = [
    {"task": "ckd", "study": "Parthasarathi et al.", "year": 2025, "venue": "Scientific Reports", "qubits": 4, "n": 400, "claimed_margin_pp": 2.9, "public_data": True},
    {"task": "stack_parkinsons", "study": "Daga et al. (PD)", "year": 2025, "venue": "Scientific Reports", "qubits": 10, "n": 195, "claimed_margin_pp": 22.8, "public_data": True},
    {"task": "stack_pima", "study": "Daga et al. (Pima)", "year": 2025, "venue": "Scientific Reports", "qubits": 8, "n": 768, "claimed_margin_pp": 6.8, "public_data": True},
    {"task": "eeg_qsvm", "study": "Aksoy & Cattan", "year": 2024, "venue": "Frontiers in Human Neuroscience", "qubits": 10, "n": 1044, "claimed_margin_pp": 0.0, "public_data": True},
    {"task": "glioma", "study": "Akpinar & Oduncuoglu", "year": 2025, "venue": "Scientific Reports", "qubits": 5, "n": 839, "claimed_margin_pp": -1.0, "public_data": True},
    {"task": "heart_qnn", "study": "Ghisoni et al.", "year": 2024, "venue": "Quantum Machine Intelligence", "qubits": 11, "n": 1025, "claimed_margin_pp": 2.21, "public_data": True},
    {"task": "tudisco_heart_failure", "study": "Tudisco et al. (HF)", "year": 2025, "venue": "IEEE IJCNN / arXiv", "qubits": 5, "n": 299, "claimed_margin_pp": 2.0, "public_data": True},
    {"task": "tudisco_diabetes", "study": "Tudisco et al. (Diabetes)", "year": 2025, "venue": "IEEE IJCNN / arXiv", "qubits": 6, "n": 768, "claimed_margin_pp": 0.8, "public_data": True},
    {"task": "li_pd_telemon", "study": "Li et al.", "year": 2026, "venue": "Scientific Reports", "qubits": 6, "n": 5875, "claimed_margin_pp": 1.2, "public_data": True},
    {"task": "abdulsalam_cleveland", "study": "Abdulsalam et al.", "year": 2023, "venue": "Intelligent Automation & Soft Computing", "qubits": 5, "n": 303, "claimed_margin_pp": 4.92, "public_data": True},
]


def _summary_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n_with_data": 0, "median": None, "iqr": None, "min": None, "max": None}
    arr = np.array(vals, float)
    return {
        "n_with_data": int(len(arr)),
        "median": float(np.median(arr)),
        "iqr": [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))],
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    orig_s3 = list(csv.DictReader((ROOT / "bench/field_audit/search/s3_decisions.csv").open(encoding="utf-8-sig")))
    pm = json.loads((ROOT / "bench/field_audit/search/pubmed_records.json").read_text(encoding="utf-8"))
    exp_raw = json.loads((R7 / "b4_expanded_search_raw.json").read_text(encoding="utf-8"))

    # Reconstruct all 137 S2-passed claims (41 original + 96 expanded)
    non_exec = []
    for r in orig_s3:
        if r["s3"] == "include":
            continue  # covered in REEXEC_META (original 5 studies / 6 tasks)
        rec = pm.get(r["pmid"], {})
        txt = f"{rec.get('title', '')} {rec.get('abstract', '')} {r.get('reason', '')}"
        yr_m = YEAR_RE.search(str(rec.get("pubdate", "") or rec.get("year", "")))
        q_m = QUBIT_RE.search(txt)
        n_m = N_RE.search(txt)
        non_exec.append({
            "source": "PubMed_original",
            "id": r["pmid"],
            "venue": rec.get("journal", ""),
            "year": int(yr_m.group(1)) if yr_m else None,
            "qubits": int(q_m.group(1)) if q_m else None,
            "n": int(n_m.group(1)) if n_m else None,
            "is_oa": None,
            "disposition": r["s3"],
        })

    for c in exp_raw["s1_candidates"]:
        url = c.get("url", "")
        txt = f"{c.get('title', '')} {c.get('abstract', '')}"
        if url in r7p.FULLTEXT_VERIFIED_S3 and r7p.FULLTEXT_VERIFIED_S3[url][0] == "exclude_s2_no_superiority":
            continue
        if r7p.MOL_NONCLIN_RE.search(txt) or r7p.UNSUP_OR_IMPUTE_RE.search(c.get("title", "")):
            continue
        if r7p.NO_ADV_RE.search(txt) or not r7p.SUP_RE.search(txt):
            continue
        if url in r7p.FULLTEXT_VERIFIED_S3 and r7p.FULLTEXT_VERIFIED_S3[url][0] == "include_reexec":
            continue  # covered in REEXEC_META (expanded 3 studies / 4 tasks)
        yr_m = YEAR_RE.search(str(c.get("date", "")))
        q_m = QUBIT_RE.search(txt)
        n_m = N_RE.search(txt)
        non_exec.append({
            "source": c.get("source", ""),
            "id": c.get("id", ""),
            "venue": c.get("venue", ""),
            "year": int(yr_m.group(1)) if yr_m else None,
            "qubits": int(q_m.group(1)) if q_m else None,
            "n": int(n_m.group(1)) if n_m else None,
            "is_oa": c.get("is_oa"),
            "disposition": "excluded_or_not_assessable",
        })

    reexec_summary = {
        "n_tasks": len(REEXEC_META),
        "n_studies": 8,
        "year": _summary_stats([r["year"] for r in REEXEC_META]),
        "qubits": _summary_stats([r["qubits"] for r in REEXEC_META]),
        "sample_size": _summary_stats([r["n"] for r in REEXEC_META]),
        "claimed_margin_pp": _summary_stats([r["claimed_margin_pp"] for r in REEXEC_META]),
        "scirep_pct": 100.0 * sum(1 for r in REEXEC_META if "Scientific Reports" in r["venue"]) / len(REEXEC_META),
        "public_data_pct": 100.0,
    }
    non_exec_summary = {
        "n_records": len(non_exec),
        "year": _summary_stats([r["year"] for r in non_exec if r["year"] is not None]),
        "qubits": _summary_stats([r["qubits"] for r in non_exec if r["qubits"] is not None]),
        "sample_size": _summary_stats([r["n"] for r in non_exec if r["n"] is not None]),
        "scirep_pct": 100.0 * sum(1 for r in non_exec if "scientific reports" in str(r["venue"] or "").lower()) / max(len(non_exec), 1),
        "oa_available_pct": 100.0 * sum(1 for r in non_exec if r["is_oa"] is True) / max(sum(1 for r in non_exec if r["is_oa"] is not None), 1),
    }

    out = {
        "reexecuted_10_tasks": reexec_summary,
        "non_executed_s2_passed": non_exec_summary,
        "tasks_detail": REEXEC_META,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Re-executed:", json.dumps(reexec_summary, indent=2))
    print("Non-executed S2-passed:", json.dumps(non_exec_summary, indent=2))


if __name__ == "__main__":
    main()
