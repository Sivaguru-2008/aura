"""Reproduce the Revision R8 analyses from the repository root."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODULES = (
    "bench.revision_r8.run_r8_b1_pooling_sensitivity",
    "bench.revision_r8.run_r8_fairness_and_macro",
    "bench.revision_r8.run_r8_m2_verify",
    "bench.revision_r8.audit_citations",
    "bench.revision_r8.run_r8_b3_venue_matched",
    "bench.revision_r8.run_r8_c4_recalibrated",
    "bench.revision_r8.run_r8_c5_s05",
    "bench.revision_r8.run_r8_t1_selection_correction",
)
FINALIZERS = (
    "bench.revision_r8.make_r8_tables",
    "bench.revision_r7.make_r7_figures",
    "bench.revision_r8.sync_r8_artifacts",
    "bench.revision_r8.write_r8_manifest",
)


def main() -> int:
    """Run each R8 analysis in a stable order and stop at the first failure."""
    for module in (*MODULES, *FINALIZERS):
        print(f"\n=== {module} ===", flush=True)
        completed = subprocess.run(
            [sys.executable, "-m", module],
            cwd=ROOT,
            check=False,
        )
        if completed.returncode:
            print(f"Stopped after {module} (exit {completed.returncode}).", file=sys.stderr)
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
