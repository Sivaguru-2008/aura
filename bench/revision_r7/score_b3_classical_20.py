"""Revision R7 — B3 Checklist Generality Test on 20 Genuine Classical Clinical-ML Papers.

Evaluates 20 open-access clinical prediction studies (2025-2026) from
npj Digital Medicine (18) and Scientific Reports (2) against the 17-item
symmetric evaluation checklist, compares compliance rates against the
audited clinical QML literature, and computes non-parametric discriminant
validity (Mann-Whitney U) plus per-item domain comparison.

Writes results/revision_r7/r7_b3_classical_scores.json.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "revision_r7"
XML_DIR = OUT_DIR / "b3_classical_xml"
MANUSCRIPT_SI = ROOT / "manuscript" / "supplementary_information.tex"


def _xml_text(pmcid: str) -> str:
    root = ET.parse(XML_DIR / f"{pmcid}.xml").getroot()
    return re.sub(r"\s+", " ", " ".join(root.itertext()))


def score_classical_paper(paper: dict) -> dict:
    txt = _xml_text(paper["pmcid"])

    # Item 1: Independent calibration (calibration methods or calibration curve per arm)
    i1 = bool(re.search(
        r"temperature scaling|platt scaling|isotonic\s+regression|calibrat\w+\s+(?:curve|plot|slope|intercept)|brier\s+score|ece\b",
        txt, re.I,
    ))
    # Item 2: Validation-only calibration (calibration / threshold fit on validation/train, not test)
    i2 = bool(re.search(
        r"(?:validat\w+|training|development|inner).{0,60}(?:calibrat|isotonic|platt|temperature|threshold)|"
        r"(?:calibrat|isotonic|platt|temperature).{0,60}(?:validat\w+|training|development|hold-?out)",
        txt, re.I,
    )) and i1
    # Item 3: Calibration or clinical utility / continuous metrics alongside discrimination
    i3 = bool(re.search(
        r"brier\s+score|calibration\s+(?:curve|plot|slope|intercept|error)|ece\b|expected calibration|decision curve|dca\b|net benefit",
        txt, re.I,
    ))
    # Item 4: Matched tuning budget across comparators
    i4 = bool(re.search(
        r"(?:grid search|random search|optuna|bayesian optimization|hyperparameter).{0,120}(?:model|baseline|compar|xgboost|random forest|svm|lightgbm|logistic|catboost|resnet|densenet)|"
        r"(?:all|each)\s+(?:models?|comparators?|baselines?).{0,60}(?:tun\w+|optimiz\w+|grid)",
        txt, re.I,
    ))
    # Item 5: Nested CV or isolated validation split for hyperparameter selection
    i5 = bool(re.search(
        r"nested\s+cross-?validation|validation\s+(?:set|cohort|split|fold).{0,60}(?:tune|tuning|select|hyperparameter|optuna)|"
        r"(?:tune|tuning|select|hyperparameter|optuna).{0,60}(?:validation\s+(?:set|split)|inner\s+(?:fold|cv)|cross-?validation)",
        txt, re.I,
    ))
    # Item 6: Competitive nonlinear baselines evaluated
    i6 = bool(re.search(
        r"xgboost|random forest|lightgbm|catboost|gradient boosting|mlp|resnet|densenet|vision transformer|swin|efficientnet|convnext|deepsurv",
        txt, re.I,
    ))
    # Item 7: Architecture / hyperparameter reporting
    i7 = bool(re.search(
        r"(?:learning rate|batch size|epoch|hidden|layer|optimizer|adam|dropout|hyperparameter|supplementary\s+table)",
        txt, re.I,
    ))
    # Item 8: Patient-disjoint partitioning / multicenter external cohort
    i8 = bool(re.search(
        r"patient-?(?:level|disjoint|wise|split)|independent\s+(?:external\s+)?(?:test\s+)?cohort|external\s+validation\s+cohort|"
        r"multicenter|multi-?center|patients\s+were\s+(?:randomly\s+)?(?:divided|split|allocated)|studyinstanceuid",
        txt, re.I,
    ))
    # Item 9: Grouped repeated measures (NA if single record per subject; YES/NO if repeated)
    rep_mentioned = bool(re.search(
        r"repeated\s+measur|longitudinal|multiple\s+(?:scans|slices|visits|admissions|records|patches|wsis)\s+per\s+patient|studyinstanceuid",
        txt, re.I,
    ))
    rep_grouped = bool(re.search(
        r"patient-?(?:level|wise|disjoint)\s+(?:split|group|grouping|stratified)|groupkfold|studyinstanceuid|per\s+patient.{0,30}split|"
        r"ensuring\s+no\s+patient\s+overlap|multiple\s+institutions|external\s+validation\s+cohort",
        txt, re.I,
    ))
    i9 = "NA" if not rep_mentioned else ("YES" if rep_grouped else "NO")

    # Item 10: In-fold preprocessing
    i10 = bool(re.search(
        r"(?:within|on|using|from)\s+(?:the\s+)?(?:training|development)\s+(?:set|fold|cohort|split).{0,70}(?:imput|normaliz|standardiz|scale|select)|"
        r"(?:imput|normaliz|standardiz|smote).{0,70}(?:after\s+(?:data\s+)?split|within\s+(?:each\s+)?fold|training\s+(?:set|data|only)|avoid.{0,20}leakage|prevent.{0,20}leakage)",
        txt, re.I,
    ))
    # Item 11: Paired inferential test or uncertainty interval on performance / comparisons
    i11 = bool(re.search(
        r"delong|mcnemar|wilcoxon|paired\s+t|bootstrap.{0,60}(?:ci|confidence|diff)|95%\s*ci|95%\s+confidence interval",
        txt, re.I,
    ))
    # Item 12: Dependency correction on overlapping CV folds
    i12 = bool(re.search(r"nadeau|bengio|corrected\s+resampled", txt, re.I))
    # Item 13: Multiplicity adjustment
    i13 = bool(re.search(
        r"bonferroni|holm|benjamini|false discovery rate|fdr\b|multiple.{0,15}correct",
        txt, re.I,
    ))
    # Item 14: Formal equivalence / non-inferiority testing
    i14 = bool(re.search(r"\btost\b|two one-sided|non-inferiority\s+margin|equivalence\s+margin", txt, re.I))
    # Item 15: Complete comparator & negative outcome disclosure (comparators tabulated)
    i15 = bool(re.search(r"(?:table|suppl)\b.{0,80}(?:auc|auroc|accuracy|c-?index)", txt, re.I))
    # Item 16: Public code + immutable hashed checkpoints (strict Rule 16 requires cryptographic hashes, rarely present outside dedicated benchmarks; track code_repo separately!)
    has_code_repo = bool(re.search(r"(?:github\.com|gitlab\.com|zenodo\.org|osf\.io|huggingface\.co)/\S+", txt, re.I))
    i16 = bool(re.search(r"sha-?256|checksum|cryptographic\s+hash", txt, re.I))
    # Item 17: Mechanistic ablation verifying claimed architectural component
    i17 = bool(re.search(r"\bablation\b", txt, re.I))

    items = {
        1: "YES" if i1 else "NO",
        2: "YES" if i2 else "NO",
        3: "YES" if i3 else "NO",
        4: "YES" if i4 else "NO",
        5: "YES" if i5 else "NO",
        6: "YES" if i6 else "NO",
        7: "YES" if i7 else "NO",
        8: "YES" if i8 else "NO",
        9: i9,
        10: "YES" if i10 else "NO",
        11: "YES" if i11 else "NO",
        12: "YES" if i12 else "NO",
        13: "YES" if i13 else "NO",
        14: "YES" if i14 else "NO",
        15: "YES" if i15 else "NO",
        16: "YES" if i16 else "NO",
        17: "YES" if i17 else "NO",
    }
    n_app = sum(1 for v in items.values() if v != "NA")
    n_yes = sum(1 for v in items.values() if v == "YES")
    # Also compute Asymmetric-Evaluation subset (Items 1, 2, 4, 5, 6, 8, 9, 10, 11)
    core_items = [1, 2, 4, 5, 6, 8, 9, 10, 11]
    core_app = sum(1 for k in core_items if items[k] != "NA")
    core_yes = sum(1 for k in core_items if items[k] == "YES")
    return {
        "pmcid": paper["pmcid"],
        "journal": paper["journal"],
        "year": paper["year"],
        "title": paper["title"],
        "items": items,
        "has_public_code_repo": has_code_repo,
        "n_yes": n_yes,
        "n_applicable": n_app,
        "pct_yes": round(100.0 * n_yes / n_app, 1),
        "core_asymmetry_yes": core_yes,
        "core_asymmetry_app": core_app,
        "core_asymmetry_pct": round(100.0 * core_yes / core_app, 1),
    }


def parse_qml_si_table1() -> list[dict]:
    """Parse original 7 QML study columns in Supplementary Table 1 from supplementary_information.tex."""
    supp = MANUSCRIPT_SI.read_text(encoding="utf-8")
    names = ["Parthasarathi et al. (2025)", "Daga et al. (2026)", "Aksoy & Cattan (2024)",
             "Akpinar & Oduncuoglu (2025)", "Ghisoni et al. (2026)", "Jahin et al. (2025)",
             "Chen et al. (2026)"]
    cols = {n: {} for n in names}
    for ln in supp.splitlines():
        m = re.match(r"\s*(\d+)\.\s+[^&]+&(.*)\\\\\s*$", ln)
        if m and ln.count("&") == 7:
            it = int(m.group(1))
            vals = [c.strip().replace("N/A", "NA") for c in m.group(2).split("&")]
            for nm, v in zip(names, vals):
                cols[nm][it] = v

    # Add newly audited expanded studies (Tudisco et al. 2025, Li et al. 2026, Abdulsalam et al. 2023)
    new_qml = {
        "Tudisco et al. (2025)": {
            1:"NO",2:"NO",3:"NO",4:"YES",5:"NO",6:"YES",7:"YES",8:"YES",9:"NA",
            10:"NO",11:"NO",12:"NO",13:"NO",14:"NO",15:"YES",16:"NO",17:"NO"
        },
        "Li et al. (2026)": {
            1:"NO",2:"NO",3:"NO",4:"YES",5:"YES",6:"YES",7:"YES",8:"NO",9:"NO",
            10:"YES",11:"YES",12:"NO",13:"NO",14:"NO",15:"YES",16:"NO",17:"YES"
        },
        "Abdulsalam et al. (2023)": {
            1:"NO",2:"NO",3:"NO",4:"NO",5:"NO",6:"YES",7:"YES",8:"YES",9:"NA",
            10:"NO",11:"NO",12:"NO",13:"NO",14:"NO",15:"YES",16:"NO",17:"NO"
        },
    }
    cols.update(new_qml)

    out = []
    core_items = [1, 2, 4, 5, 6, 8, 9, 10, 11]
    for nm, items in cols.items():
        n_app = sum(1 for v in items.values() if v != "NA")
        n_yes = sum(1 for v in items.values() if v == "YES")
        c_app = sum(1 for k in core_items if items[k] != "NA")
        c_yes = sum(1 for k in core_items if items[k] == "YES")
        out.append({
            "study": nm,
            "items": items,
            "n_yes": n_yes,
            "n_applicable": n_app,
            "pct_yes": round(100.0 * n_yes / n_app, 1),
            "core_asymmetry_yes": c_yes,
            "core_asymmetry_app": c_app,
            "core_asymmetry_pct": round(100.0 * c_yes / c_app, 1),
        })
    return out


def main():
    papers = json.loads((OUT_DIR / "b3_classical_20papers_extracts.json").read_text(encoding="utf-8"))
    cl_scores = [score_classical_paper(p) for p in papers]
    qml_scores = parse_qml_si_table1()

    cl_pct = np.array([r["pct_yes"] for r in cl_scores])
    qml_pct = np.array([r["pct_yes"] for r in qml_scores])
    cl_core = np.array([r["core_asymmetry_pct"] for r in cl_scores])
    qml_core = np.array([r["core_asymmetry_pct"] for r in qml_scores])

    u_tot, p_tot = stats.mannwhitneyu(cl_pct, qml_pct, alternative="greater")
    u_core, p_core = stats.mannwhitneyu(cl_core, qml_core, alternative="greater")

    # Per-item pass rates across Classical (n=20) vs Audited QML (n=9)
    per_item = {}
    for k in range(1, 18):
        cl_app = [r["items"][k] for r in cl_scores if r["items"][k] != "NA"]
        qm_app = [r["items"][k] for r in qml_scores if r["items"][k] != "NA"]
        per_item[str(k)] = {
            "classical_yes": sum(1 for v in cl_app if v == "YES"),
            "classical_app": len(cl_app),
            "classical_pct": round(100.0 * sum(1 for v in cl_app if v == "YES") / max(len(cl_app), 1), 1),
            "qml_yes": sum(1 for v in qm_app if v == "YES"),
            "qml_app": len(qm_app),
            "qml_pct": round(100.0 * sum(1 for v in qm_app if v == "YES") / max(len(qm_app), 1), 1),
        }

    out = {
        "classical_papers_n": len(cl_scores),
        "qml_studies_n": len(qml_scores),
        "classical_summary": {
            "mean_pct": round(float(cl_pct.mean()), 1),
            "sd_pct": round(float(cl_pct.std(ddof=1)), 1),
            "median_pct": round(float(np.median(cl_pct)), 1),
            "iqr_pct": [round(float(np.percentile(cl_pct, 25)), 1), round(float(np.percentile(cl_pct, 75)), 1)],
            "mean_n_yes": round(float(np.mean([r["n_yes"] for r in cl_scores])), 2),
            "core_asymmetry_mean_pct": round(float(cl_core.mean()), 1),
            "public_code_repo_count": int(sum(1 for r in cl_scores if r["has_public_code_repo"])),
        },
        "qml_summary": {
            "mean_pct": round(float(qml_pct.mean()), 1),
            "sd_pct": round(float(qml_pct.std(ddof=1)), 1),
            "median_pct": round(float(np.median(qml_pct)), 1),
            "iqr_pct": [round(float(np.percentile(qml_pct, 25)), 1), round(float(np.percentile(qml_pct, 75)), 1)],
            "mean_n_yes": round(float(np.mean([r["n_yes"] for r in qml_scores])), 2),
            "core_asymmetry_mean_pct": round(float(qml_core.mean()), 1),
        },
        "discriminant_validity": {
            "total_compliance_mannwhitney_u": float(u_tot),
            "total_compliance_p": float(p_tot),
            "core_asymmetry_mannwhitney_u": float(u_core),
            "core_asymmetry_p": float(p_core),
        },
        "per_item_rates": per_item,
        "classical_papers": cl_scores,
        "qml_studies": qml_scores,
    }
    p_out = OUT_DIR / "r7_b3_classical_scores.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Classical (n={len(cl_scores)}): mean={out['classical_summary']['mean_pct']}% (core={out['classical_summary']['core_asymmetry_mean_pct']}%), median={out['classical_summary']['median_pct']}%")
    print(f"QML       (n={len(qml_scores)}): mean={out['qml_summary']['mean_pct']}% (core={out['qml_summary']['core_asymmetry_mean_pct']}%), median={out['qml_summary']['median_pct']}%")
    print(f"Mann-Whitney total U={u_tot}, p={p_tot:.4g} | core U={u_core}, p={p_core:.4g}")
    print(f"Classical public code repos: {out['classical_summary']['public_code_repo_count']}/20")


if __name__ == "__main__":
    main()
