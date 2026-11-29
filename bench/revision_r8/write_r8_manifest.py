"""Write the Revision R8 SHA-256 manifest without changing earlier manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
R8 = ROOT / "results" / "revision_r8"
ARTIFACTS = (
    "b1_pooling_sensitivity.json",
    "r8_macro_seed_breakdown.json",
    "fairness_interaction.json",
    "m2_verify.json",
    "citation_audit.json",
    "b3_scirep_10papers_extracts.json",
    "b3_venue_matched.json",
    "c4_recalibrated.json",
    "c5_s05.json",
    "t1_selection_correction.json",
)
TABLES = (
    "table1_body.tex", "table2_body.tex", "table3_body.tex", "table4_body.tex",
    "si_table1_body.tex", "si_table2_body.tex", "si_table3_body.tex", "si_table4_body.tex",
    "si_table5_body.tex", "si_table6_body.tex", "si_table7_body.tex", "si_table8_body.tex",
    "si_table8_note.tex", "si_table9_body.tex", "si_table10_body.tex", "si_table11_body.tex",
    "si_confusion.tex",
)
FIGURES = (
    "fig_r7_attribution", "fig_r7_confirmatory", "fig_r7_mechanisms",
    "fig_r7_clinical_fairness", "fig_r7_prisma_2020",
)


def _digest(path: Path) -> dict[str, str | int]:
    """Return SHA-256 and size for one file."""
    raw = path.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def main() -> None:
    """Record verified R8 outputs and their generating source files."""
    absent = [name for name in ARTIFACTS if not (R8 / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Missing R8 artifacts: {', '.join(absent)}")

    artifact_hashes = {f"results/revision_r8/{name}": _digest(R8 / name) for name in ARTIFACTS}
    package_files = [ROOT / "manuscript" / name for name in TABLES]
    package_files += [ROOT / "docs" / "figures" / f"{stem}.{ext}" for stem in FIGURES for ext in ("pdf", "png")]
    missing_package = [str(path.relative_to(ROOT)) for path in package_files if not path.is_file()]
    if missing_package:
        raise FileNotFoundError(f"Missing generated submission artifacts: {', '.join(missing_package)}")
    artifact_hashes.update({str(path.relative_to(ROOT)).replace("\\", "/"): _digest(path) for path in package_files})
    source_paths = sorted((ROOT / "bench" / "revision_r8").glob("*.py"))
    source_paths += [ROOT / "bench" / "revision_r7" / "make_r7_figures.py"]
    source_paths += [ROOT / "bench" / "revision_r8" / "sync_r8_artifacts.py"]
    source_paths += [ROOT / "reproduce_paper_r8.py"]
    source_paths += [ROOT / "aura" / "audit.py"]
    scripts = {
        str(path.relative_to(ROOT)).replace("\\", "/"): _digest(path)
        for path in source_paths if path.is_file()
    }
    payload = {
        "description": "SHA-256 provenance manifest for Revision R8 outputs",
        "artifacts": artifact_hashes,
        "scripts_and_sources": scripts,
    }
    (R8 / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {R8 / 'manifest.json'}")


if __name__ == "__main__":
    main()
