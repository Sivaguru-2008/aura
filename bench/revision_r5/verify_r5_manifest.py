"""SHA-256 manifest builder & verifier for every artifact the R6 manuscript cites (Rule P6).

The manifest lives in results/revision_r6/manifest.json (supersedes the never-written R5 one).
Manuscript sources are not pinned here: they change at every edit and are checked number by
number by aura/tests/test_manuscript_tex_numbers.py instead.

    python bench/revision_r5/verify_r5_manifest.py --write   # build/update the manifest
    python bench/revision_r5/verify_r5_manifest.py           # verify every artifact & script exists
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "revision_r6" / "manifest.json"

ARTIFACTS_TO_PIN = [
    "aura/artifacts/v6_confirmatory.json",
    "aura/artifacts/v6_mechanism.json",
    "aura/artifacts/v6_forest.json",
    "aura/artifacts/chexpert_external.json",
    "aura/artifacts/chexpert_internal.json",
    "aura/artifacts/fusion_matched_optimiser.json",
    "aura/artifacts/nonlinear_control.json",
    "aura/artifacts/revision_v51.json",
    "aura/artifacts/v7/v7_capacity.json",
    "aura/artifacts/brain/qkl_brats2020_official_heldout111.json",
    "bench/field_audit/results/ckd.json",
    "bench/field_audit/results/glioma.json",
    "bench/field_audit/results/stack_parkinsons.json",
    "bench/field_audit/results/stack_pima.json",
    "bench/field_audit/results/eeg_qsvm.json",
    "bench/field_audit/results/heart_qnn.json",
    "bench/field_audit/results/factors_parkinsons.json",
    "bench/field_audit/results/factors_pima.json",
    "bench/field_audit/results/factors_eeg.json",
    "results/revision_r5/r5_canonical.json",
    "results/revision_r5/r5_mechanisms.json",
    "results/revision_r5/r5_seeds.json",
    "results/revision_r6/r6_fixes.json",
    "aura/artifacts/v6/C2_probs_canonical.npz",
    "bench/field_audit/search/pubmed_records.json",
    "bench/field_audit/search/stage1_medical.json",
    "bench/field_audit/search/s2_decisions.csv",
    "bench/field_audit/search/s3_decisions.csv",
]

SCRIPTS_TO_PIN = [
    "bench/revision_r5/run_r5_canonical.py",
    "bench/revision_r5/run_r5_mechanisms_and_stress.py",
    "bench/revision_r5/run_r5_seeds.py",
    "bench/revision_r5/make_r5_figures.py",
    "bench/revision_r6/run_r6_fixes.py",
    "bench/revision_r6/make_r6_tables.py",
    "bench/revision_r6/make_table2.py",
    "bench/revision_r6/make_table5.py",
    "aura/tests/test_manuscript_tex_numbers.py",
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_manifest() -> int:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    missing = [rel for rel in ARTIFACTS_TO_PIN + SCRIPTS_TO_PIN if not (ROOT / rel).exists()]
    if missing:
        print("Cannot build manifest — missing files:\n  " + "\n  ".join(missing))
        return 1
    data = {
        "description": "Immutable SHA-256 provenance manifest for npj Digital Medicine submission (Rule P6)",
        "artifacts": {rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
                      for rel in ARTIFACTS_TO_PIN},
        "scripts_and_sources": {rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
                                for rel in SCRIPTS_TO_PIN},
    }
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST} pinning {len(ARTIFACTS_TO_PIN)} artifacts and {len(SCRIPTS_TO_PIN)} sources.")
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
        print("MANIFEST VERIFICATION FAILED:\n  " + "\n  ".join(errors))
        return 1
    print(f"[PASS] Verified SHA-256 integrity of {len(data['artifacts'])} artifacts and "
          f"{len(data['scripts_and_sources'])} sources/scripts.")
    return 0


if __name__ == "__main__":
    sys.exit(build_manifest() if "--write" in sys.argv else verify_manifest())
