"""R11-9: Representativeness comparison of the 10 re-executed tasks vs remaining S2-passed claims."""
from __future__ import annotations

import json
import re
from pathlib import Path

from bench.revision_r10.representativeness import (
    N_RE,
    QUBIT_RE,
    REEXEC_META,
    YEAR_RE,
    _summary_stats,
)
from bench.revision_r7 import reconcile_b4_prisma as r7p
import csv

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT = ROOT / "results" / "revision_r11" / "representativeness.json"

CODE_RE = re.compile(r"(github\.com|gitlab\.com|zenodo|code\s+is\s+available|open-source|available\s+at\s+https?://)", re.I)

# Code availability for the 8 re-executed studies (10 tasks)
CODE_AVAIL = {
    "ckd": False,
    "stack_parkinsons": False,
    "stack_pima": False,
    "eeg_qsvm": False,
    "glioma": False,
    "heart_qnn": True,
    "tudisco_heart_failure": False,
    "tudisco_diabetes": False,
    "li_pd_telemon": False,
    "abdulsalam_cleveland": False,
}


def main() -> None:
    orig_s3 = list(csv.DictReader((ROOT / "bench/field_audit/search/s3_decisions.csv").open(encoding="utf-8-sig")))
    pm = json.loads((ROOT / "bench/field_audit/search/pubmed_records.json").read_text(encoding="utf-8"))
    exp_raw = json.loads((R7 / "b4_expanded_search_raw.json").read_text(encoding="utf-8"))

    non_exec = []
    for r in orig_s3:
        if r["s3"] == "include":
            continue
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
            "code_hint": bool(CODE_RE.search(txt)),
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
            continue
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
            "code_hint": bool(CODE_RE.search(txt)),
            "disposition": "excluded_or_not_assessable",
        })

    reexec_rows = [{**r, "public_code": CODE_AVAIL[r["task"]]} for r in REEXEC_META]
    reexec_summary = {
        "n_tasks": len(reexec_rows),
        "n_studies": 8,
        "year": _summary_stats([r["year"] for r in reexec_rows]),
        "qubits": _summary_stats([r["qubits"] for r in reexec_rows]),
        "sample_size": _summary_stats([r["n"] for r in reexec_rows]),
        "claimed_margin_pp": _summary_stats([r["claimed_margin_pp"] for r in reexec_rows]),
        "scirep_pct": 100.0 * sum(1 for r in reexec_rows if "Scientific Reports" in r["venue"]) / len(reexec_rows),
        "public_data_pct": 100.0,
        "public_code_pct": 100.0 * sum(1 for r in reexec_rows if r["public_code"]) / len(reexec_rows),
    }
    non_exec_summary = {
        "n_records": len(non_exec),
        "year": _summary_stats([r["year"] for r in non_exec if r["year"] is not None]),
        "qubits": _summary_stats([r["qubits"] for r in non_exec if r["qubits"] is not None]),
        "sample_size": _summary_stats([r["n"] for r in non_exec if r["n"] is not None]),
        "scirep_pct": 100.0 * sum(1 for r in non_exec if "scientific reports" in str(r["venue"] or "").lower()) / max(len(non_exec), 1),
        "oa_available_pct": 100.0 * sum(1 for r in non_exec if r["is_oa"] is True) / max(sum(1 for r in non_exec if r["is_oa"] is not None), 1),
        "code_hint_pct": 100.0 * sum(1 for r in non_exec if r["code_hint"]) / max(len(non_exec), 1),
    }

    out = {
        "reexecuted_10_tasks": reexec_summary,
        "non_executed_s2_passed": non_exec_summary,
        "tasks_detail": reexec_rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}: reexec={reexec_summary['n_tasks']} tasks, non_exec={non_exec_summary['n_records']} records")
    print(f"  Public code: reexec={reexec_summary['public_code_pct']:.1f}%, non_exec_hint={non_exec_summary['code_hint_pct']:.1f}%")


if __name__ == "__main__":
    main()
