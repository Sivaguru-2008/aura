"""Revision R7 — B4 Literature Search Expansion (OpenAlex / IEEE+Scopus-indexed, Europe PMC, arXiv).

Queries OpenAlex, Europe PMC, and arXiv on 2026-11-28 (frozen expansion date)
for clinical QML classification/diagnosis/prediction studies not in the original
231 PubMed records, deduplicates by DOI/title/PMID, and screens candidates.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEARCH_DIR = ROOT / "bench" / "field_audit" / "search"
OUT_DIR = ROOT / "results" / "revision_r7"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MED_RE = re.compile(
    r"\b(patient|patients|clinical|hospital|diagnos\w+|prognos\w+|medical|disease|cancer|"
    r"tumor|tumour|radiograph|chest x-?ray|mri|ct scan|ecg|eeg|diabetes|heart|cardiac|"
    r"stroke|kidney|parkinson|alzheimer|glioma|pneumonia|sepsis|mortality|icu|ehr|"
    r"electronic health|pathology|mammogra|dermatolog|ophthalmolog|covid|lesion)\b",
    re.I,
)
REV_RE = re.compile(r"\b(review|survey|perspective|systematic review|meta-analysis|editorial)\b", re.I)
QML_RE = re.compile(
    r"\b(quantum machine learning|variational quantum|quantum support vector|qsvm|"
    r"quantum kernel|quantum neural network|qnn|vqc|quanvolution)\b",
    re.I,
)


def _fetch_json(url: str) -> dict:
    import time
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AURA-Audit/1.0 (mailto:sivagurumurugan1@gmail.com)"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                return {}
            time.sleep(3 * (attempt + 1))
    return {}


def _fetch_text(url: str) -> str:
    import time
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AURA-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt == 3:
                return ""
            time.sleep(4 * (attempt + 1))
    return ""


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def load_existing():
    recs = json.loads((SEARCH_DIR / "pubmed_records.json").read_text(encoding="utf-8"))
    pmids = set()
    dois = set()
    titles = set()
    if isinstance(recs, dict):
        items = list(recs.values())
    else:
        items = recs
    for r in items:
        if r.get("pmid"):
            pmids.add(str(r["pmid"]))
        if r.get("doi"):
            dois.add(r["doi"].lower().replace("https://doi.org/", ""))
        if r.get("title"):
            titles.add(_norm_title(r["title"]))
    return pmids, dois, titles, len(items)


def query_arxiv() -> list[dict]:
    q = (
        '(abs:"quantum machine learning" OR abs:"variational quantum classifier" OR '
        'abs:"quantum support vector" OR abs:"quantum kernel" OR abs:"quantum neural network") '
        'AND (abs:clinical OR abs:medical OR abs:patient OR abs:diagnosis OR abs:disease) '
        'AND (cat:quant-ph OR cat:q-bio* OR cat:cs.LG)'
    )
    url = f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(q)}&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending"
    xml_txt = _fetch_text(url)
    if not xml_txt:
        return []
    root = ET.fromstring(xml_txt)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        aid = e.findtext("a:id", "", ns).split("/abs/")[-1]
        title = " ".join((e.findtext("a:title", "", ns) or "").split())
        abstract = " ".join((e.findtext("a:summary", "", ns) or "").split())
        pub = (e.findtext("a:published", "", ns) or "")[:10]
        doi_el = e.find("{http://arxiv.org/schemas/atom}doi")
        doi = doi_el.text.lower() if doi_el is not None and doi_el.text else ""
        cats = [c.attrib.get("term", "") for c in e.findall("a:category", ns)]
        out.append({
            "source": "arXiv",
            "id": aid,
            "doi": doi,
            "title": title,
            "abstract": abstract,
            "date": pub,
            "venue": ",".join(cats[:3]),
            "url": f"https://arxiv.org/abs/{aid}",
        })
    return out


def query_openalex() -> list[dict]:
    # OpenAlex indexes IEEE Xplore, Scopus-covered journals, PubMed, arXiv, etc.
    out = []
    for term in (
        "variational quantum classifier clinical diagnosis",
        "quantum support vector machine medical classification",
        "quantum kernel clinical prediction",
        "quantum neural network medical diagnosis",
    ):
        url = (
            "https://api.openalex.org/works?"
            f"search={urllib.parse.quote(term)}"
            "&filter=from_publication_date:2019-01-01,to_publication_date:2026-11-28,type:article"
            "&per-page=50"
        )
        data = _fetch_json(url)
        for w in data.get("results", []):
            title = w.get("title") or ""
            doi = (w.get("doi") or "").lower().replace("https://doi.org/", "")
            inv = w.get("abstract_inverted_index") or {}
            abstract = ""
            if inv:
                pos = []
                for tok, idxs in inv.items():
                    for ix in idxs:
                        pos.append((ix, tok))
                pos.sort()
                abstract = " ".join(tok for _, tok in pos)
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            pmid = ((w.get("ids") or {}).get("pmid") or "").split("/")[-1]
            oa_url = (w.get("open_access") or {}).get("oa_url") or w.get("doi") or ""
            out.append({
                "source": "OpenAlex",
                "id": w.get("id", "").split("/")[-1],
                "pmid": pmid,
                "doi": doi,
                "title": title,
                "abstract": abstract,
                "date": w.get("publication_date") or str(w.get("publication_year") or ""),
                "venue": src,
                "is_oa": bool((w.get("open_access") or {}).get("is_oa")),
                "url": oa_url,
            })
    return out


def query_europepmc() -> list[dict]:
    q = (
        '("quantum machine learning" OR "variational quantum classifier" OR '
        '"quantum support vector" OR "quantum kernel" OR "quantum neural network") '
        'AND (classification OR diagnosis OR prediction) '
        'AND (SRC:PPR OR SRC:MED) AND FIRST_PDATE:[2019-01-01 TO 2026-11-28]'
    )
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={urllib.parse.quote(q)}&resultType=core&pageSize=50&format=json"
    )
    data = _fetch_json(url)
    out = []
    for r in (data.get("resultList") or {}).get("result", []):
        out.append({
            "source": f"EuropePMC({r.get('source','')})",
            "id": r.get("id", ""),
            "pmid": str(r.get("pmid") or ""),
            "pmcid": str(r.get("pmcid") or ""),
            "doi": (r.get("doi") or "").lower(),
            "title": r.get("title") or "",
            "abstract": r.get("abstractText") or "",
            "date": r.get("firstPublicationDate") or "",
            "venue": r.get("journalTitle") or r.get("bookOrReportDetails", {}).get("publisher", ""),
            "is_oa": r.get("isOpenAccess") == "Y",
            "url": f"https://europepmc.org/article/{r.get('source','')}/{r.get('id','')}",
        })
    return out


def main():
    pmids, dois, titles, n_orig = load_existing()
    arx = query_arxiv()
    oax = query_openalex()
    epmc = query_europepmc()

    raw_total = len(arx) + len(oax) + len(epmc)
    seen_d, seen_t = set(dois), set(titles)
    unique_new = []
    dup_count = 0
    for rec in oax + epmc + arx:
        d = rec.get("doi", "").strip().lower()
        t = _norm_title(rec.get("title", ""))
        pm = str(rec.get("pmid") or "").strip()
        if (pm and pm in pmids) or (d and d in seen_d) or (t and t in seen_t):
            dup_count += 1
            continue
        if d:
            seen_d.add(d)
        if t:
            seen_t.add(t)
        txt = f"{rec.get('title','')} {rec.get('abstract','')}"
        s1_pass = bool(MED_RE.search(txt) and QML_RE.search(txt) and not REV_RE.search(rec.get("title", "")))
        rec["s1_pass"] = s1_pass
        unique_new.append(rec)

    s1_candidates = [r for r in unique_new if r["s1_pass"]]
    summary = {
        "search_date": "2026-11-28",
        "original_pubmed_records": n_orig,
        "expanded_raw": {"arXiv": len(arx), "OpenAlex": len(oax), "EuropePMC": len(epmc), "total": raw_total},
        "duplicates_removed": dup_count,
        "unique_new_records": len(unique_new),
        "unique_new_s1_medical_qml": len(s1_candidates),
        "s1_candidates": s1_candidates,
    }
    out_file = OUT_DIR / "b4_expanded_search_raw.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Orig PubMed={n_orig} | Raw new={raw_total} (arXiv={len(arx)}, OpenAlex={len(oax)}, EPMC={len(epmc)}) "
          f"| Dups={dup_count} | Unique new={len(unique_new)} | S1 pass={len(s1_candidates)}")
    for i, c in enumerate(s1_candidates[:30], 1):
        print(f"  [{i:2d}] ({c['source']} | {c['date']} | OA={c.get('is_oa')}) {c['title'][:95]} | {c['venue'][:30]}")


if __name__ == "__main__":
    main()
