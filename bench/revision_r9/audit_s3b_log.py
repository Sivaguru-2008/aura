"""Quantify the available S3(b) screening-log evidence without imputing status."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    decisions = list(csv.DictReader((ROOT / "bench/field_audit/search/s3_decisions.csv").open(encoding="utf-8-sig")))
    summary = json.loads((ROOT / "results/revision_r7/r7_b4_prisma_summary.json").read_text(encoding="utf-8"))
    explicit = [r for r in decisions if r["reason"].lower().startswith("s3(b)")]
    original_reasons = summary["s3_full_text_eligibility"]["original"]["excluded_subreasons"]
    expanded_reasons = summary["s3_full_text_eligibility"]["expanded"]["s3_dispositions"]
    original_s3b = original_reasons.get("S3(b)", 0)
    combined_s3a_s3b = original_reasons.get("S3(a)/(b)", 0)
    expanded_s3b = expanded_reasons.get("exclude_s3b_hybrid_cnn", 0)
    claimed = original_s3b + combined_s3a_s3b + expanded_s3b
    out = {
        "source_csv": "bench/field_audit/search/s3_decisions.csv",
        "source_prisma_summary": "results/revision_r7/r7_b4_prisma_summary.json",
        "decision_rows": len(decisions),
        "explicit_s3b_rows": len(explicit),
        "prisma_reported_s3b_exclusions": claimed,
        "unreconciled_rows": claimed - len(explicit),
        "prisma_original_exact_s3b": original_s3b,
        "prisma_original_combined_s3a_s3b": combined_s3a_s3b,
        "prisma_expanded_s3b_hybrid_cnn": expanded_s3b,
        "frozen_backbone_status_recorded": False,
        "code_availability_recorded": False,
        "count_of_frozen_backbone_and_code_available_exclusions": None,
        "explicit_s3b_records": [{"pmid": r["pmid"], "reason": r["reason"]} for r in explicit],
        "interpretation": "The accessible CSV does not support verifying end-to-end status or code availability for the reported 43 exclusions.",
        "summary_excerpt": summary,
    }
    out_path = ROOT / "results/revision_r9/s3b_log_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("decision_rows", "explicit_s3b_rows", "prisma_reported_s3b_exclusions", "prisma_original_exact_s3b", "prisma_original_combined_s3a_s3b", "prisma_expanded_s3b_hybrid_cnn", "unreconciled_rows", "frozen_backbone_status_recorded", "code_availability_recorded")}, indent=2))


if __name__ == "__main__":
    main()
