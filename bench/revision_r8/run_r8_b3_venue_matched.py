"""Revision R8 — T3 Optional / X1: Venue-Matched Classical Clinical-ML Comparison (Scientific Reports).

Fetches 10 additional open-access clinical prediction papers (2025-2026) from Scientific Reports
via Europe PMC XML (disjoint from the initial 20-paper B3 set), scores them with the exact
17-item automated rule set in score_b3_classical_20.py, and compares against the 10 QML studies
(mostly Sci Rep / PeerJ CS / J Med Syst / IASC).

Writes results/revision_r8/b3_venue_matched.json.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path

import numpy as np
from scipy import stats

from bench.revision_r7.run_r7_b3_classical_generality import (
    CLINICAL_TITLE_RE,
    NONCLINICAL_RE,
    _fetch,
    extract_sections,
)
from bench.revision_r7.score_b3_classical_20 import score_classical_paper

ROOT = Path(__file__).resolve().parents[2]
R7 = ROOT / "results" / "revision_r7"
OUT_DIR = ROOT / "results" / "revision_r8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def search_scirep_classical(exclude_pmcids: set[str], limit: int = 80) -> list[dict]:
    q = (
        '(JOURNAL:"Sci Rep" OR JOURNAL:"Scientific Reports") '
        'AND (clinical OR patient OR diagnosis OR mortality OR prognosis) '
        'AND ("deep learning" OR "neural network" OR "xgboost" OR "random forest" OR "machine learning") '
        'AND ("baseline" OR "outperform" OR "outperformed" OR "compared") '
        'AND NOT ("quantum") '
        'AND OPEN_ACCESS:Y AND FIRST_PDATE:[2025-01-01 TO 2026-10-31]'
    )
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={urllib.parse.quote(q)}&resultType=core&pageSize={limit}&format=json"
    )
    data = json.loads(_fetch(url))
    out = []
    for r in (data.get("resultList") or {}).get("result", []):
        pmcid = r.get("pmcid")
        if not pmcid or pmcid in exclude_pmcids:
            continue
        title = r.get("title") or ""
        if re.search(r"\b(review|survey|perspective|protocol|comment|editorial|benchmarking)\b", title, re.I):
            continue
        if not CLINICAL_TITLE_RE.search(title) or NONCLINICAL_RE.search(title):
            continue
        out.append({
            "pmcid": pmcid,
            "pmid": str(r.get("pmid") or ""),
            "doi": r.get("doi") or "",
            "journal": r.get("journalTitle") or "Scientific Reports",
            "year": str(r.get("pubYear") or ""),
            "title": title,
            "abstract": r.get("abstractText") or "",
        })
    return out


def main() -> None:
    b3_20 = json.loads((R7 / "r7_b3_classical_scores.json").read_text(encoding="utf-8"))
    existing = {p["pmcid"] for p in b3_20["classical_papers"]}
    existing_scirep = [p for p in b3_20["classical_papers"] if "sci" in p["journal"].lower()]

    cands = search_scirep_classical(existing)
    selected = []
    for p in cands:
        try:
            sec = extract_sections(p["pmcid"])
            if sec["n_chars"] > 12000:
                if sec["journal_xml"]:
                    p["journal"] = sec["journal_xml"]
                if "scientific reports" not in p["journal"].lower() and "sci rep" not in p["journal"].lower():
                    continue
                p["extract"] = sec
                selected.append(p)
                print(f"[SciRep +{len(selected):2d}] {p['pmcid']} ({p['year']}) {p['title'][:65]}", flush=True)
        except Exception as e:
            print(f"skip {p['pmcid']}: {e}", flush=True)
        if len(selected) == 10:
            break

    assert len(selected) == 10, f"Expected 10 Sci Rep papers, got {len(selected)}"
    (OUT_DIR / "b3_scirep_10papers_extracts.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    sc_new = [score_classical_paper(p) for p in selected]
    sc_all12 = existing_scirep + sc_new
    qml_scores = b3_20["qml_studies"]
    qml_scirep = [q for q in qml_scores if q["study"] in (
        "Daga et al. (2026)", "Akpinar & Oduncuoglu (2025)", "Ghisoni et al. (2026)", "Li et al. (2026)"
    )]

    def _compare(cl_list, qm_list, label):
        cp = np.array([r["pct_yes"] for r in cl_list])
        qp = np.array([r["pct_yes"] for r in qm_list])
        cc = np.array([r["core_asymmetry_pct"] for r in cl_list])
        qc = np.array([r["core_asymmetry_pct"] for r in qm_list])
        u_tot, p_tot = stats.mannwhitneyu(cp, qp, alternative="greater")
        u_core, p_core = stats.mannwhitneyu(cc, qc, alternative="greater")
        return {
            "label": label,
            "n_classical": len(cl_list),
            "n_qml": len(qm_list),
            "classical_mean_pct": round(float(cp.mean()), 1),
            "classical_sd_pct": round(float(cp.std(ddof=1)), 1),
            "classical_median_pct": round(float(np.median(cp)), 1),
            "classical_core_mean_pct": round(float(cc.mean()), 1),
            "classical_public_code_count": int(sum(1 for r in cl_list if r["has_public_code_repo"])),
            "qml_mean_pct": round(float(qp.mean()), 1),
            "qml_sd_pct": round(float(qp.std(ddof=1)), 1),
            "qml_core_mean_pct": round(float(qc.mean()), 1),
            "mannwhitney_u_total": float(u_tot),
            "p_total_onesided": float(p_tot),
            "mannwhitney_u_core": float(u_core),
            "p_core_onesided": float(p_core),
        }

    out = {
        "description": "Venue-matched sensitivity analysis: 10 additional Scientific Reports clinical-ML papers (and all 12 Sci Rep classical vs QML).",
        "scirep_new_10_vs_qml_10": _compare(sc_new, qml_scores, "10 new Sci Rep classical vs 10 QML"),
        "scirep_all_12_vs_qml_10": _compare(sc_all12, qml_scores, "All 12 Sci Rep classical vs 10 QML"),
        "scirep_all_12_vs_scirep_qml_4": _compare(sc_all12, qml_scirep, "All 12 Sci Rep classical vs 4 Sci Rep QML"),
        "npj_18_vs_scirep_12": _compare(
            [p for p in b3_20["classical_papers"] if "npj" in p["journal"].lower()],
            sc_all12,
            "18 npj DM classical vs 12 Sci Rep classical",
        ),
        "new_scirep_papers": sc_new,
    }
    p_out = OUT_DIR / "b3_venue_matched.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p_out}")
    for k in ("scirep_new_10_vs_qml_10", "scirep_all_12_vs_qml_10", "scirep_all_12_vs_scirep_qml_4"):
        c = out[k]
        print(f"  {c['label']}: Cl={c['classical_mean_pct']}% vs QML={c['qml_mean_pct']}% (U={c['mannwhitney_u_total']}, p={c['p_total_onesided']:.4g}) | Core Cl={c['classical_core_mean_pct']}% vs QML={c['qml_core_mean_pct']}% (p={c['p_core_onesided']:.4g})")


if __name__ == "__main__":
    main()
