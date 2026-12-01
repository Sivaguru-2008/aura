"""Apply the unchanged R7 regex checklist scorer to ten QML full texts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from bench.revision_r7 import score_b3_classical_20 as scorer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r9"
XML = OUT / "b3_qml_regex_xml"
MANUAL_SCORES = ROOT / "results" / "revision_r7" / "r7_b3_classical_scores.json"
R8_VENUE = ROOT / "results" / "revision_r8" / "b3_venue_matched.json"


def summarize(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "mean_pct": float(a.mean()), "sd_pct": float(a.std(ddof=1)),
            "median_pct": float(np.median(a))}


def comparison(classical: list[dict], qml: list[dict]) -> dict:
    c = np.array([r["pct_yes"] for r in classical], dtype=float)
    q = np.array([r["pct_yes"] for r in qml], dtype=float)
    cc = np.array([r["core_asymmetry_pct"] for r in classical], dtype=float)
    qc = np.array([r["core_asymmetry_pct"] for r in qml], dtype=float)
    u, p = stats.mannwhitneyu(c, q, alternative="greater")
    uc, pc = stats.mannwhitneyu(cc, qc, alternative="greater")
    return {"classical": summarize(c.tolist()), "qml": summarize(q.tolist()),
            "mannwhitney_u_total": float(u), "p_total_one_sided": float(p),
            "classical_core_mean_pct": float(cc.mean()), "qml_core_mean_pct": float(qc.mean()),
            "mannwhitney_u_core": float(uc), "p_core_one_sided": float(pc)}


def main() -> None:
    old = json.loads(MANUAL_SCORES.read_text(encoding="utf-8"))
    manual = old["qml_studies"]
    source_manifest = json.loads((OUT / "b3_qml_fulltext_manifest.json").read_text(encoding="utf-8"))
    source_by_study = {r["study"]: r for r in source_manifest["sources"]}
    scorer.XML_DIR = XML  # same scorer function; only its input directory changes
    regex = []
    for m in manual:
        source = source_by_study[m["study"]]
        slug = re.sub(r"[^a-z0-9]+", "_", m["study"].lower()).strip("_")
        scored = scorer.score_classical_paper({"pmcid": slug, "journal": "QML", "year": "", "title": m["study"]})
        scored.update({"study": m["study"], "source_url": source["source_url"],
                       "source_sha256": source["source_sha256"],
                       "normalized_full_text": source["normalized_full_text"]})
        regex.append(scored)

    classical = old["classical_papers"]
    venue = json.loads(R8_VENUE.read_text(encoding="utf-8"))
    scirep = [r for r in classical if "Scientific Reports" in r["journal"]]
    scirep += venue["new_scirep_papers"]
    matched = {
        "all_20_classical_vs_10_qml": comparison(classical, regex),
        "10_venue_matched_scientific_reports_vs_10_qml": comparison(venue["new_scirep_papers"], regex),
        "all_12_scientific_reports_classical_vs_10_qml": comparison(scirep, regex),
    }
    (OUT / "b3_qml_regex.json").write_text(json.dumps({
        "description": "Method-matched regex scoring: unchanged R7 score_classical_paper applied to ten QML full texts.",
        "scorer_source": "bench/revision_r7/score_b3_classical_20.py (function unchanged)",
        "qml_studies": regex, "method_matched_comparisons": matched,
        "scirep_classical_paper_count": len(scirep),
        "manual_classical_comparison_secondary": comparison(classical, manual),
    }, indent=2) + "\n", encoding="utf-8")

    agreements = []
    m_flat, r_flat = [], []
    for m, r in zip(manual, regex):
        for i in range(1, 18):
            a, b = m["items"][str(i)], r["items"][i]
            agreements.append({"study": m["study"], "item": i, "manual": a, "regex": b, "agree": a == b})
            m_flat.append(a); r_flat.append(b)
    per_item = {}
    for i in range(1, 18):
        rows = [a for a in agreements if a["item"] == i]
        per_item[str(i)] = {"agreement_n": sum(x["agree"] for x in rows), "n": len(rows),
                            "agreement_pct": 100 * sum(x["agree"] for x in rows) / len(rows)}
    agreement = sum(x["agree"] for x in agreements) / len(agreements)
    (OUT / "b3_manual_vs_regex.json").write_text(json.dumps({
        "label": "method agreement, not inter-rater agreement",
        "manual_scoring_source": "results/revision_r7/r7_b3_classical_scores.json",
        "regex_scoring_source": "results/revision_r9/b3_qml_regex.json",
        "items_including_na_as_category": True,
        "overall": {"agreement_n": sum(x["agree"] for x in agreements), "n": len(agreements),
                    "agreement_pct": 100 * agreement,
                    "cohen_kappa": float(cohen_kappa_score(m_flat, r_flat, labels=["YES", "NO", "NA"]))},
        "per_item": per_item, "per_paper": [
            {"study": m["study"], "manual_pct": m["pct_yes"], "regex_pct": r["pct_yes"],
             "manual_n_yes": m["n_yes"], "regex_n_yes": r["n_yes"]}
            for m, r in zip(manual, regex)
        ], "judgments": agreements,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(matched, indent=2))
    print(json.dumps(json.loads((OUT / "b3_manual_vs_regex.json").read_text())["overall"], indent=2))


if __name__ == "__main__":
    main()
