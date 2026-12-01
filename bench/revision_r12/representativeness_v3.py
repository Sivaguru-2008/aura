"""R12-6: Like-for-like representativeness (title/abstract regex on BOTH executed and non-executed)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from bench.revision_r10.representativeness import (
    N_RE,
    QUBIT_RE,
    REEXEC_META,
    YEAR_RE,
    _summary_stats,
)
from bench.revision_r11.representativeness_v2 import CODE_AVAIL, CODE_RE
from bench.revision_r7 import reconcile_b4_prisma as r7p

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT = ROOT / "results" / "revision_r12" / "representativeness_v3.json"


def main() -> None:
    orig_s3 = list(csv.DictReader((ROOT / "bench/field_audit/search/s3_decisions.csv").open(encoding="utf-8-sig")))
    pm = json.loads((ROOT / "bench/field_audit/search/pubmed_records.json").read_text(encoding="utf-8"))
    exp_raw = json.loads((R7 / "b4_expanded_search_raw.json").read_text(encoding="utf-8"))

    exec_abs = []
    non_exec = []

    for r in orig_s3:
        rec = pm.get(r["pmid"], {})
        txt = f"{rec.get('title', '')} {rec.get('abstract', '')}"
        yr_m = YEAR_RE.search(str(rec.get("pubdate", "") or rec.get("year", "")))
        q_m = QUBIT_RE.search(txt)
        n_m = N_RE.search(txt)
        entry = {
            "source": "PubMed_original",
            "id": r["pmid"],
            "venue": rec.get("journal", ""),
            "year": int(yr_m.group(1)) if yr_m else None,
            "qubits": int(q_m.group(1)) if q_m else None,
            "n": int(n_m.group(1)) if n_m else None,
            "is_oa": None,
            "code_hint": bool(CODE_RE.search(txt)),
        }
        if r["s3"] == "include":
            exec_abs.append(entry)
        else:
            non_exec.append(entry)

    for c in exp_raw["s1_candidates"]:
        url = c.get("url", "")
        txt = f"{c.get('title', '')} {c.get('abstract', '')}"
        if url in r7p.FULLTEXT_VERIFIED_S3 and r7p.FULLTEXT_VERIFIED_S3[url][0] == "exclude_s2_no_superiority":
            continue
        if r7p.MOL_NONCLIN_RE.search(txt) or r7p.UNSUP_OR_IMPUTE_RE.search(c.get("title", "")):
            continue
        if r7p.NO_ADV_RE.search(txt) or not r7p.SUP_RE.search(txt):
            continue
        yr_m = YEAR_RE.search(str(c.get("date", "")))
        q_m = QUBIT_RE.search(txt)
        n_m = N_RE.search(txt)
        entry = {
            "source": c.get("source", ""),
            "id": c.get("id", ""),
            "venue": c.get("venue", ""),
            "year": int(yr_m.group(1)) if yr_m else None,
            "qubits": int(q_m.group(1)) if q_m else None,
            "n": int(n_m.group(1)) if n_m else None,
            "is_oa": c.get("is_oa"),
            "code_hint": bool(CODE_RE.search(txt)),
        }
        if url in r7p.FULLTEXT_VERIFIED_S3 and r7p.FULLTEXT_VERIFIED_S3[url][0] == "include_reexec":
            exec_abs.append(entry)
        else:
            non_exec.append(entry)

    def _summarize(items: list[dict], is_exec: bool) -> dict:
        return {
            "n_records": len(items),
            "year": _summary_stats([r["year"] for r in items if r["year"] is not None]),
            "qubits": _summary_stats([r["qubits"] for r in items if r["qubits"] is not None]),
            "sample_size": _summary_stats([r["n"] for r in items if r["n"] is not None]),
            "scirep_pct": 100.0 * sum(1 for r in items if "scientific reports" in str(r["venue"] or "").lower()) / max(len(items), 1),
            "oa_available_pct": (100.0 * sum(1 for r in items if r["is_oa"] is True) / max(sum(1 for r in items if r["is_oa"] is not None), 1)) if any(r["is_oa"] is not None for r in items) else None,
            "code_hint_pct": 100.0 * sum(1 for r in items if r["code_hint"]) / max(len(items), 1),
        }

    reexec_ft = [{**r, "public_code": CODE_AVAIL[r["task"]]} for r in REEXEC_META]
    out = {
        "method": "Like-for-like title/abstract regex applied identically to both executed (8 studies) and non-executed (126 S2-passed) records, alongside full-text-verified metadata for the 10 executed tasks.",
        "reexecuted_abstract_regex_8_studies": _summarize(exec_abs, True),
        "non_executed_abstract_regex_126_records": _summarize(non_exec, False),
        "reexecuted_fulltext_10_tasks": {
            "n_tasks": len(reexec_ft),
            "year": _summary_stats([r["year"] for r in reexec_ft]),
            "qubits": _summary_stats([r["qubits"] for r in reexec_ft]),
            "sample_size": _summary_stats([r["n"] for r in reexec_ft]),
            "claimed_margin_pp": _summary_stats([r["claimed_margin_pp"] for r in reexec_ft]),
            "scirep_pct": 100.0 * sum(1 for r in reexec_ft if "Scientific Reports" in r["venue"]) / len(reexec_ft),
            "public_data_pct": 100.0,
            "public_code_pct": 100.0 * sum(1 for r in reexec_ft if r["public_code"]) / len(reexec_ft),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Executed (abstract regex, n=8):", out["reexecuted_abstract_regex_8_studies"])
    print("Non-executed (abstract regex, n=126):", out["non_executed_abstract_regex_126_records"])


if __name__ == "__main__":
    main()
