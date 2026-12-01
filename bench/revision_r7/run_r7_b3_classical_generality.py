"""Revision R7 — B3 Checklist Generality Test on 20 Classical Clinical-ML Papers.

Fetches 20 genuine clinical prediction papers from npj Digital Medicine and
Scientific Reports (2024-2026) via Europe PMC, retrieves full-text XML, extracts
checklist-relevant sections, and produces strict 17-item scoring.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r7"
XML_DIR = OUT_DIR / "b3_classical_xml"
XML_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_TITLE_RE = re.compile(
    r"\b(patient|patients|clinical|hospital|diagnos\w+|prognos\w+|mortality|survival|"
    r"readmission|cancer|tumor|tumour|carcinoma|retinopathy|thyroid|lung|cardiac|heart|"
    r"diabetes|sepsis|stroke|alzheimer|parkinson|eeg|ecg|mri|ultrasound|radiograph|ct|"
    r"disease|lesion|malignancy|pneumonia|icu|ehr|triage)\b",
    re.I,
)
NONCLINICAL_RE = re.compile(
    r"\b(strata|mining|coal|concrete|seismic|traffic|battery|solar|wind turbine|"
    r"crop|soil|geological|bridge|pavement|fault diagnosis|pharmacology)\b",
    re.I,
)


def _fetch(url: str, retries: int = 3) -> str:
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AURA-Audit/1.0 (mailto:sivagurumurugan1@gmail.com)"})
            with urllib.request.urlopen(req, timeout=35) as r:
                return r.read().decode("utf-8", errors="ignore")
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(2 * (a + 1))
    return ""


def search_classical_papers(limit: int = 80) -> list[dict]:
    q = (
        '(JOURNAL:"npj digital medicine" OR JOURNAL:"NPJ Digit Med" OR JOURNAL:"Sci Rep") '
        'AND (clinical OR patient OR diagnosis OR mortality OR prognosis) '
        'AND ("attention" OR "transformer" OR "deep learning" OR "neural network" OR "xgboost") '
        'AND ("baseline" OR "outperform" OR "outperformed") '
        'AND NOT ("quantum") '
        'AND OPEN_ACCESS:Y AND FIRST_PDATE:[2024-01-01 TO 2026-10-31]'
    )
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={urllib.parse.quote(q)}&resultType=core&pageSize={limit}&format=json"
    )
    data = json.loads(_fetch(url))
    out = []
    for r in (data.get("resultList") or {}).get("result", []):
        pmcid = r.get("pmcid")
        if not pmcid:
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
            "journal": r.get("journalTitle") or "",
            "year": r.get("pubYear") or "",
            "title": title,
            "abstract": r.get("abstractText") or "",
        })
    return out


def extract_sections(pmcid: str) -> dict:
    xml_path = XML_DIR / f"{pmcid}.xml"
    if not xml_path.exists():
        txt = _fetch(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
        xml_path.write_text(txt, encoding="utf-8")
    else:
        txt = xml_path.read_text(encoding="utf-8")
    root = ET.fromstring(txt)
    full_text = " ".join(root.itertext())
    full_clean = re.sub(r"\s+", " ", full_text)

    # Extract key text sections / evidence flags
    def has(pat):
        return bool(re.search(pat, full_clean, re.I))

    kws = {
        "calibration": r"calibrat\w+|brier|temperature scaling|platt|ece|expected calibration|reliability curve|decision curve",
        "tuning": r"hyperparameter|grid search|random search|optuna|bayesian optimization|hyper-parameter",
        "baselines": r"baseline|logistic regression|random forest|xgboost|lightgbm|catboost|svm|mlp|gradient boosting|resnet|densenet",
        "splitting": r"patient-?disjoint|patient-?level|subject-?level|groupkfold|split|leakage|cross-validation|imput\w+|smote|oversampl|pca|feature selection",
        "inference": r"confidence interval|paired|delong|mcnemar|wilcoxon|t-test|bootstrap|bonferroni|holm|benjamini|tost|equivalence",
        "artifacts": r"github\.com|gitlab|zenodo|osf\.io|huggingface|code availability|data availability|publicly available",
        "ablation": r"ablation|without attention|ablate",
    }
    passages = {}
    for k, pat in kws.items():
        matches = []
        for m in re.finditer(pat, full_clean, re.I):
            s = max(0, m.start() - 160)
            e = min(len(full_clean), m.end() + 220)
            matches.append(full_clean[s:e])
            if len(matches) >= 4:
                break
        passages[k] = matches

    # Also detect journal from XML front matter if empty
    jtitle = ""
    jt_el = root.find(".//journal-title")
    if jt_el is not None and jt_el.text:
        jtitle = jt_el.text.strip()

    return {
        "n_chars": len(full_clean),
        "journal_xml": jtitle,
        "flags": {
            "mentions_calibration": has(r"calibrat\w+|brier|temperature scaling|platt|ece|reliability"),
            "mentions_temp_or_platt": has(r"temperature scaling|platt scaling|isotonic"),
            "mentions_tuning": has(r"hyperparameter|grid search|random search|optuna|bayesian optimization"),
            "mentions_baseline_tuning": has(r"(tun\w+|grid search|optuna).{0,80}(baseline|logistic|random forest|xgboost|svm|resnet|comparator)|(baseline|logistic|random forest|xgboost|svm).{0,80}(tun\w+|grid search|optuna)"),
            "mentions_patient_split": has(r"patient-?(level|disjoint|wise|split)|subject-?(level|disjoint|wise|split)|groupkfold"),
            "mentions_smote_or_pre": has(r"smote|oversampl"),
            "mentions_paired_test": has(r"delong|mcnemar|wilcoxon|paired t-?test|bootstrap.{0,40}(diff|ci|interval)|95%\s*ci"),
            "mentions_multiplicity": has(r"bonferroni|holm|benjamini|fdr|false discovery|multiplicity"),
            "mentions_tost": has(r"tost|two one-sided|equivalence test"),
            "mentions_code_repo": has(r"github\.com|gitlab\.com|zenodo\.org|osf\.io|figshare"),
            "mentions_ablation": has(r"\bablation\b"),
        },
        "passages": passages,
    }


def main():
    papers = search_classical_papers()
    selected = []
    for p in papers:
        try:
            sec = extract_sections(p["pmcid"])
            if sec["n_chars"] > 12000:
                if not p["journal"] and sec["journal_xml"]:
                    p["journal"] = sec["journal_xml"]
                p["extract"] = sec
                selected.append(p)
                print(f"[{len(selected):2d}] {p['pmcid']} ({p['journal'][:20]}, {p['year']}) {p['title'][:70]}")
        except Exception as e:
            print(f"skip {p['pmcid']}: {e}")
        if len(selected) == 20:
            break
    out_file = OUT_DIR / "b3_classical_20papers_extracts.json"
    out_file.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(f"Saved {len(selected)} clinical classical extracts -> {out_file}")


if __name__ == "__main__":
    main()
