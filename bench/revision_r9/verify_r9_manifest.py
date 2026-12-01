"""Build a SHA-256 manifest for every R9 input, source, and submission output."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r9"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    fulltexts = json.loads((OUT / "b3_qml_fulltext_manifest.json").read_text(encoding="utf-8"))["sources"]
    sources = [
        "bench/revision_r9/recompute_tost_logspace.py", "bench/revision_r9/audit_s3b_log.py",
        "bench/revision_r9/fetch_b3_qml_fulltexts.py", "bench/revision_r9/score_b3_qml_regex.py",
        "bench/revision_r9/update_r9_manuscript.py", "bench/revision_r9/build_submission.py",
        "bench/revision_r9/verify_r9_manifest.py", "bench/revision_r7/score_b3_classical_20.py",
        "bench/revision_r8/make_r8_tables.py", "bench/revision_r8/make_r8_figures.py",
        "bench/revision_r8/sync_manuscript.py", "reproduce_paper.py",
        "aura/artifacts/v6/C2_probs_canonical.npz", "results/revision_r7/r7_b3_classical_scores.json",
        "results/revision_r8/b3_venue_matched.json", "results/revision_r7/r7_b4_prisma_summary.json",
        "bench/field_audit/search/s3_decisions.csv", "R9_HUMAN_TODO.md", "CHANGELOG_R9.md",
        "E:/AURA/manuscript/manuscript.tex", "E:/AURA/manuscript/supplementary_information.tex",
    ]
    artifacts = [
        "results/revision_r9/p_tost_logspace.json", "results/revision_r9/b3_qml_fulltext_manifest.json",
        "results/revision_r9/b3_qml_regex.json", "results/revision_r9/b3_manual_vs_regex.json",
        "results/revision_r9/s3b_log_audit.json", "results/revision_r9/prereg_timestamps.json",
    ]
    artifacts += [p.as_posix() for p in (ROOT / "results/revision_r9/b3_qml_fulltext_inputs").glob("*")]
    artifacts += [p.as_posix() for p in (ROOT / "results/revision_r9/b3_qml_regex_xml").glob("*.xml")]
    outputs = [
        "table1_body.tex", "table2_body.tex", "table3_body.tex", "table4_body.tex",
        "si_table1_body.tex", "si_table2_body.tex", "si_table3_body.tex", "si_table4_body.tex",
        "si_table5_body.tex", "si_table6_body.tex", "si_table7_body.tex", "si_table8_body.tex",
        "si_table8_note.tex", "si_table9_body.tex", "si_table10_body.tex", "si_table11_body.tex",
        "si_table12_body.tex", "si_confusion.tex", "manuscript.tex", "supplementary_information.tex",
        "manuscript.pdf", "supplementary_information.pdf",
    ]
    for name in outputs:
        path = ROOT / "manuscript" / name
        if not path.exists():
            path = Path("E:/AURA/manuscript") / name
        artifacts.append(str(path))
    artifacts += [f"manuscript/{f}.{e}" for f in ("fig_r8_attribution", "fig_r8_confirmatory", "fig_r8_mechanisms", "fig_r8_clinical_fairness", "fig_r8_prisma_2020") for e in ("pdf", "png")]
    artifacts += ["results/revision_r9/submission_package_R9.zip"]
    missing = [rel for rel in sources + artifacts if not Path(rel).exists()]
    if missing:
        raise SystemExit("R9 manifest cannot be written; missing: " + ", ".join(missing))
    manifest = {
        "description": "R9 input/source/output SHA-256 provenance manifest",
        "sources": {rel: {"sha256": sha(Path(rel)), "bytes": Path(rel).stat().st_size} for rel in sources},
        "artifacts": {rel: {"sha256": sha(Path(rel)), "bytes": Path(rel).stat().st_size} for rel in artifacts},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'manifest.json'} with {len(sources)} sources and {len(artifacts)} artifacts.")


if __name__ == "__main__":
    main()
