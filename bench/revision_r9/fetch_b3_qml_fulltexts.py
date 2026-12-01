"""Fetch and normalize the ten QML full texts for the R9 regex re-score."""
from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from lxml import etree, html
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "revision_r9" / "b3_qml_fulltext_inputs"
XML = ROOT / "results" / "revision_r9" / "b3_qml_regex_xml"
SOURCES = {
    "Parthasarathi et al. (2025)": ("bioc", "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC12190610/unicode"),
    "Daga et al. (2026)": ("pdf", "https://www.nature.com/articles/s41598-026-56928-1.pdf"),
    "Aksoy & Cattan (2024)": ("bioc", "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC10914922/unicode"),
    "Akpinar & Oduncuoglu (2025)": ("bioc", "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC12271389/unicode"),
    "Ghisoni et al. (2026)": ("bioc", "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC12852685/unicode"),
    "Jahin et al. (2025)": ("html", "https://arxiv.org/html/2410.07446v4"),
    "Chen et al. (2026)": ("html", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13110830/?report=xml"),
    "Tudisco et al. (2025)": ("html", "https://arxiv.org/html/2505.20804v1"),
    "Li et al. (2026)": ("pdf", "https://www.nature.com/articles/s41598-026-62606-z.pdf"),
    "Abdulsalam et al. (2023)": ("html", "https://www.techscience.com/iasc/v36n1/50016/html"),
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract(kind: str, content: bytes) -> str:
    if kind == "pdf":
        reader = PdfReader(io.BytesIO(content))
        return _clean(" ".join(page.extract_text() or "" for page in reader.pages))
    if kind == "bioc":
        docs = json.loads(content)
        return _clean(" ".join(
            p.get("text", "")
            for collection in docs
            for document in collection.get("documents", [])
            for p in document.get("passages", [])
        ))
    root = html.fromstring(content)
    for node in root.xpath("//script|//style|//nav|//footer|//header|//noscript"):
        node.drop_tree()
    candidates = root.xpath("//*[@id='article-body' or @id='body' or contains(@class,'c-article-body') or contains(@class,'article-content')]")
    target = max(candidates, key=lambda n: len(n.text_content()), default=root)
    return _clean(target.text_content())


def _fetch(item: tuple[str, tuple[str, str]]) -> dict:
    study, (kind, url) = item
    slug = re.sub(r"[^a-z0-9]+", "_", study.lower()).strip("_")
    cached = RAW / "PMC12852685.json" if study.startswith("Ghisoni") else None
    if cached and cached.exists():
        content = cached.read_bytes()
    else:
        response = requests.get(url, timeout=45, headers={"User-Agent": "AURA-R9-reproducibility/1.0"})
        response.raise_for_status()
        content = response.content
    text = _extract(kind, content)
    if len(text) < 6000:
        raise ValueError(f"Full-text extraction too short for {study}: {len(text)} characters")
    ext = "pdf" if kind == "pdf" else ("json" if kind == "bioc" else "html")
    raw_path = RAW / f"{slug}.{ext}"
    xml_path = XML / f"{slug}.xml"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(content)
    article = etree.Element("article")
    etree.SubElement(article, "body").text = text
    xml_path.write_bytes(etree.tostring(article, encoding="utf-8", xml_declaration=True))
    return {
        "study": study,
        "source_url": url,
        "source_kind": kind,
        "raw_input": raw_path.relative_to(ROOT).as_posix(),
        "normalized_full_text": xml_path.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "source_bytes": len(content),
        "full_text_characters": len(text),
    }


def main() -> None:
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(_fetch, item): item[0] for item in SOURCES.items()}
        for future in futures:
            study = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(f"fetched {study}: {record['full_text_characters']} text characters", flush=True)
            except Exception as exc:
                errors.append({"study": study, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED {study}: {errors[-1]['error']}", flush=True)
    out = {"sources": records, "errors": errors}
    (ROOT / "results" / "revision_r9").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "revision_r9" / "b3_qml_fulltext_manifest.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise SystemExit(f"Could not retrieve {len(errors)} of {len(SOURCES)} QML full texts")


if __name__ == "__main__":
    main()
