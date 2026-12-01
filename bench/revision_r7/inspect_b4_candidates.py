"""Download and extract clean text from open-access B4 clinical QML candidate papers."""
from __future__ import annotations

import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r7" / "b4_texts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = False
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip = False
        elif tag in ("p", "h1", "h2", "h3", "h4", "li", "tr", "div"):
            self.chunks.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.chunks.append(data)


URLS = {
    "bmc_lung_2025": "https://link.springer.com/article/10.1186/s44398-025-00016-3",
    "scirep_pd_2026": "https://www.nature.com/articles/s41598-026-62606-z",
    "qst_qbiobench_2026": "https://iopscience.iop.org/article/10.1088/2058-9565/aeb71e",
    "scirep_alz_2026": "https://www.nature.com/articles/s41598-026-64291-4",
    "scirep_leuk_2026": "https://www.nature.com/articles/s41598-026-77383-y",
    "discover_brain_2026": "https://link.springer.com/article/10.1007/s10791-026-10165-2",
    "mdpi_multimodal_2026": "https://www.mdpi.com/1999-4893/19/4/279",
    "mdpi_vqe_biomarker_2025": "https://www.mdpi.com/2075-1680/15/1/23",
}


def main():
    for name, url in URLS.items():
        p = OUT_DIR / f"{name}.txt"
        if not p.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                html = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", errors="ignore")
                par = _TextExtractor()
                par.feed(html)
                txt = re.sub(r"[ \t]+", " ", "".join(par.chunks))
                txt = re.sub(r"\n{2,}", "\n", txt)
                p.write_text(txt, encoding="utf-8")
            except Exception as e:
                print(f"FAIL {name}: {e}")
                continue
        txt = p.read_text(encoding="utf-8")
        # Print dataset/methods/results snippet
        ds = re.findall(r".{0,100}(?:dataset|UCI|Kaggle|TCGA|CheXpert|PTB-XL|github\.com|qubit|feature map|accuracy|AUROC).{0,140}", txt, re.I)
        print(f"=== {name} ({len(txt)} chars) ===")
        for line in ds[:8]:
            print("  ", line.strip()[:180])


if __name__ == "__main__":
    main()
