"""R10-0c: Reconcile all S3(b) hybrid-CNN/deep exclusions from screening records."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from bench.revision_r7.reconcile_b4_prisma import FULLTEXT_VERIFIED_S3, screen_expanded

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r10" / "s3b_reconciled.json"


def main() -> None:
    orig_s3 = list(
        csv.DictReader((ROOT / "bench/field_audit/search/s3_decisions.csv").open(encoding="utf-8-sig"))
    )
    exp_raw = json.loads(
        (ROOT / "results/revision_r7/b4_expanded_search_raw.json").read_text(encoding="utf-8")
    )
    # Re-run screen_expanded logic and capture full s3_decisions
    from bench.revision_r7 import reconcile_b4_prisma as r7p

    s1_cands = exp_raw["s1_candidates"]
    s2_pass = []
    for c in s1_cands:
        url = c.get("url", "")
        txt = f"{c.get('title', '')} {c.get('abstract', '')}"
        if url in FULLTEXT_VERIFIED_S3 and FULLTEXT_VERIFIED_S3[url][0] == "exclude_s2_no_superiority":
            ok = False
        elif r7p.MOL_NONCLIN_RE.search(txt) or r7p.UNSUP_OR_IMPUTE_RE.search(c.get("title", "")):
            ok = False
        elif r7p.NO_ADV_RE.search(txt) or not r7p.SUP_RE.search(txt):
            ok = False
        else:
            ok = True
        if ok:
            s2_pass.append(c)

    orig_pure = [
        {"source": "PubMed_original", "pmid": r["pmid"], "category": "S3(b)", "reason": r["reason"]}
        for r in orig_s3
        if r["reason"].startswith("S3(b):")
    ]
    orig_comb = [
        {"source": "PubMed_original", "pmid": r["pmid"], "category": "S3(a)/(b)", "reason": r["reason"]}
        for r in orig_s3
        if r["reason"].startswith("S3(a)/(b):")
    ]

    exp_ft = []
    exp_regex = []
    for c in s2_pass:
        url = c.get("url", "")
        txt = f"{c.get('title', '')} {c.get('abstract', '')}"
        if url in FULLTEXT_VERIFIED_S3:
            disp, rsn = FULLTEXT_VERIFIED_S3[url]
            if disp == "exclude_s3b_hybrid_cnn":
                exp_ft.append({
                    "source": c.get("source", ""),
                    "id": c.get("id", ""),
                    "doi": c.get("doi", ""),
                    "title": c.get("title", ""),
                    "url": url,
                    "category": "expanded_fulltext_verified_s3b",
                    "reason": rsn,
                })
        elif r7p.HYBRID_DEEP_RE.search(txt):
            exp_regex.append({
                "source": c.get("source", ""),
                "id": c.get("id", ""),
                "doi": c.get("doi", ""),
                "title": c.get("title", ""),
                "url": url,
                "category": "expanded_title_abstract_regex_s3b",
                "reason": "S3(b): title/abstract matched HYBRID_DEEP_RE; full-text frozen-backbone/code status not recorded.",
            })

    all_records = orig_pure + orig_comb + exp_ft + exp_regex
    summary = {
        "original_pure_s3b": len(orig_pure),
        "original_combined_s3a_s3b": len(orig_comb),
        "expanded_fulltext_verified_s3b": len(exp_ft),
        "expanded_title_abstract_regex_s3b": len(exp_regex),
        "explicitly_verified_or_fulltext_s3b": len(orig_pure) + len(orig_comb) + len(exp_ft),
        "unverified_title_abstract_only_s3b": len(exp_regex),
        "total_s3b_exclusions": len(all_records),
        "frozen_backbone_status_recorded": False,
        "code_availability_recorded": False,
        "records": all_records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
