"""Revision R8 — T19 Citation Audit helper (queries Crossref and arXiv APIs)."""
from __future__ import annotations

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r8" / "citation_audit.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

REFS = [
    ("qbiobench2026 [18]", "doi", "10.1088/2058-9565/aeb71e"),
    ("hashmi2026 [19]", "doi", "10.1007/s10278-026-02270-x"),
    ("saad2026 [20]", "arxiv", "2611.32942"),
    ("fairness2026 [21]", "arxiv", "2610.37819"),
    ("daga2026 [23]", "doi", "10.1038/s41598-026-56928-1"),
    ("ghisoni2026 [26]", "doi", "10.1038/s41598-025-33825-7"),
    ("tudisco2025 [27]", "arxiv", "2505.20804"),
    ("tudisco2025_doi [27]", "doi", "10.1109/ijcnn64981.2025.11227750"),
    ("li2026 [28]", "doi", "10.1038/s41598-026-62606-z"),
    ("abdulsalam2023 [29]", "doi", "10.32604/iasc.2023.032262"),
    ("chen2026 [31]", "doi", "10.1117/12.3085665"),
    ("choi2026 [32]", "doi", "10.1016/j.cmpb.2026.109343"),
]


def main() -> None:
    out = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for label, kind, ident in REFS:
        try:
            if kind == "doi":
                url = f"https://api.crossref.org/works/{ident}"
                req = urllib.request.Request(url, headers={"User-Agent": "AURA/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    d = json.loads(r.read().decode())["message"]
                authors = [
                    f"{a.get('family', '')}, {a.get('given', '')}"
                    for a in (d.get("author") or [])
                ]
                out.append({
                    "label": label,
                    "kind": kind,
                    "id": ident,
                    "resolved": True,
                    "title": (d.get("title") or [""])[0],
                    "authors": authors,
                    "container": (d.get("container-title") or [""])[0],
                    "volume": d.get("volume"),
                    "page_or_article": d.get("article-number") or d.get("page"),
                    "year": (d.get("published") or {}).get("date-parts", [[None]])[0][0],
                    "abstract": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", d.get("abstract") or "")).strip(),
                })
            else:
                url = f"https://export.arxiv.org/api/query?id_list={ident}"
                req = urllib.request.Request(url, headers={"User-Agent": "AURA/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    xml = r.read().decode()
                root = ET.fromstring(xml)
                entry = root.find("atom:entry", ns)
                if entry is None:
                    out.append({"label": label, "kind": kind, "id": ident, "resolved": False})
                else:
                    t = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns)).strip()
                    aus = [a.findtext("atom:name", "", ns).strip() for a in entry.findall("atom:author", ns)]
                    ab = re.sub(r"\s+", " ", entry.findtext("atom:summary", "", ns)).strip()
                    out.append({
                        "label": label,
                        "kind": kind,
                        "id": ident,
                        "resolved": bool(aus),
                        "title": t,
                        "authors": aus,
                        "published": entry.findtext("atom:published", "", ns),
                        "abstract": ab,
                    })
        except Exception as e:
            out.append({"label": label, "kind": kind, "id": ident, "resolved": False, "error": str(e)})
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in out:
        print(f"{r['label']:22s} resolved={str(r.get('resolved')):5s} | art={r.get('page_or_article','-')} | authors={r.get('authors', [])} | title={r.get('title','')[:60]}")


if __name__ == "__main__":
    main()
