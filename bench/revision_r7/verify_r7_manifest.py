"""SHA-256 manifest builder & verifier for every Revision R7 artifact and source script."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "revision_r7" / "manifest.json"

ARTIFACTS_TO_PIN = [
    "results/revision_r7/r7_b1_b2_attribution.json",
    "results/revision_r7/r7_b1_b2_merged_10tasks.json",
    "results/revision_r7/r7_b3_classical_scores.json",
    "results/revision_r7/r7_b4_new_studies.json",
    "results/revision_r7/r7_b4_prisma_summary.json",
    "results/revision_r7/r7_b5_ehr_cohort.json",
    "results/revision_r7/r7_c4_noise_sim.json",
    "results/revision_r7/r7_c5_regime_sweep.json",
    "results/revision_r7/r7_chexpert_5class.json",
    "results/revision_r5/r5_mechanisms.json",
    "aura/artifacts/v6/C2_probs_canonical.npz",
    "aura/artifacts/brain/qkl_brats2020_official_heldout111.json",
    "bench/field_audit/search/pubmed_records.json",
    "bench/field_audit/search/stage1_medical.json",
    "bench/field_audit/search/s2_decisions.csv",
    "bench/field_audit/search/s3_decisions.csv",
]

SCRIPTS_TO_PIN = [
    "bench/revision_r7/run_r7_b1_b2_attribution.py",
    "bench/revision_r7/score_b3_classical_20.py",
    "bench/revision_r7/reconcile_b4_prisma.py",
    "bench/revision_r7/run_r7_b4_new_studies.py",
    "bench/revision_r7/merge_b1_b2_10tasks.py",
    "bench/revision_r7/run_r7_b5_ehr_cohort.py",
    "bench/revision_r7/run_r7_c4_noise_sim.py",
    "bench/revision_r7/run_r7_c5_regime_sweep.py",
    "bench/revision_r7/run_r7_chexpert_5class.py",
    "bench/revision_r7/make_r7_tables.py",
    "bench/revision_r7/make_r7_figures.py",
    "bench/revision_r6/sync_manuscript.py",
    "aura/tests/test_manuscript_tex_numbers.py",
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_manifest() -> int:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    artifacts = list(ARTIFACTS_TO_PIN)
    if (ROOT / "results/revision_r7/r7_c2_v7_capacity.json").exists():
        artifacts.append("results/revision_r7/r7_c2_v7_capacity.json")
    missing = [rel for rel in artifacts + SCRIPTS_TO_PIN if not (ROOT / rel).exists()]
    if missing:
        print("Cannot build manifest — missing files:\n  " + "\n  ".join(missing))
        return 1
    data = {
        "description": "Immutable SHA-256 provenance manifest for Revision R7 submission",
        "artifacts": {rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
                      for rel in artifacts},
        "scripts_and_sources": {rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
                                for rel in SCRIPTS_TO_PIN},
    }
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST} pinning {len(artifacts)} artifacts and {len(SCRIPTS_TO_PIN)} sources.")
    return 0


def verify_manifest() -> int:
    if not MANIFEST.exists():
        print(f"MISSING MANIFEST: {MANIFEST}")
        return 1
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    for group in ("artifacts", "scripts_and_sources"):
        for rel, expected in data[group].items():
            p = ROOT / rel
            if not p.exists():
                errors.append(f"MISSING: {rel}")
                continue
            actual = _sha256(p)
            if actual != expected["sha256"]:
                errors.append(f"HASH MISMATCH: {rel} (expected {expected['sha256'][:12]}..., got {actual[:12]}...)")
    if errors:
        print("R7 MANIFEST VERIFICATION FAILED:\n  " + "\n  ".join(errors))
        return 1
    n_tot = len(data["artifacts"]) + len(data["scripts_and_sources"])
    print(f"R7 manifest OK: {n_tot} files matched SHA-256 ({MANIFEST}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(build_manifest() if "--write" in sys.argv else verify_manifest())
