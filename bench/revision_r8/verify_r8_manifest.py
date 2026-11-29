"""SHA-256 manifest builder & verifier for every Revision R8 artifact and source script."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "revision_r8" / "manifest.json"

ARTIFACTS_TO_PIN = [
    "results/revision_r8/b1_pooling_sensitivity.json",
    "results/revision_r8/fairness_interaction.json",
    "results/revision_r8/r8_macro_seed_breakdown.json",
    "results/revision_r8/c4_recalibrated.json",
    "results/revision_r8/c5_s05.json",
    "results/revision_r8/m2_verify.json",
    "results/revision_r8/b3_venue_matched.json",
    "results/revision_r8/citation_audit.json",
    "results/revision_r7/r7_b1_b2_attribution.json",
    "results/revision_r7/r7_b1_b2_merged_10tasks.json",
    "results/revision_r7/r7_b3_classical_scores.json",
    "results/revision_r7/r7_b4_new_studies.json",
    "results/revision_r7/r7_b4_prisma_summary.json",
    "results/revision_r7/r7_b5_ehr_cohort.json",
    "results/revision_r7/r7_c2_v7_capacity.json",
    "results/revision_r7/r7_c4_noise_sim.json",
    "results/revision_r7/r7_c5_regime_sweep.json",
    "results/revision_r7/r7_chexpert_5class.json",
    "results/revision_r5/r5_mechanisms.json",
    "aura/artifacts/v6_confirmatory.json",
    "aura/artifacts/v6/C2_probs_canonical.npz",
    "aura/artifacts/v6_5class/C2_probs_canonical.npz",
    "aura/artifacts/brain/qkl_brats2020_official_heldout111.json",
    "bench/field_audit/search/pubmed_records.json",
    "bench/field_audit/search/stage1_medical.json",
    "bench/field_audit/search/s2_decisions.csv",
    "bench/field_audit/search/s3_decisions.csv",
]

SCRIPTS_TO_PIN = [
    "bench/revision_r8/run_r8_b1_pooling_sensitivity.py",
    "bench/revision_r8/run_r8_fairness_and_macro.py",
    "bench/revision_r8/run_r8_c4_recalibrated.py",
    "bench/revision_r8/run_r8_c5_s05.py",
    "bench/revision_r8/run_r8_m2_verify.py",
    "bench/revision_r8/run_r8_b3_venue_matched.py",
    "bench/revision_r8/make_r8_tables.py",
    "bench/revision_r8/make_r8_figures.py",
    "bench/revision_r8/sync_manuscript.py",
    "aura/audit.py",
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
        "description": "Immutable SHA-256 provenance manifest for Revision R8 submission",
        "artifacts": {
            rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in ARTIFACTS_TO_PIN
        },
        "scripts_and_sources": {
            rel: {"sha256": _sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in SCRIPTS_TO_PIN
        },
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
        print("R8 MANIFEST VERIFICATION FAILED:\n  " + "\n  ".join(errors))
        return 1
    n_tot = len(data["artifacts"]) + len(data["scripts_and_sources"])
    print(f"R8 manifest OK: {n_tot} files matched SHA-256 ({MANIFEST}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(build_manifest() if "--write" in sys.argv else verify_manifest())
