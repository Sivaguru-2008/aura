"""Run the heart-QNN re-test (Ghisoni et al., PMID 41513819) at the 10% training fraction.

The paper's headline claim is at 10% of the training data (82.72% vs 80.51%). The full study
definition also runs 30% and 50%; those are skipped here for compute (11-qubit QNN, 16-config
grid, 25 outer folds). Same protocol, grid and seeds as studies.STUDIES["heart_qnn"].
Usage (from aura-main):  python -m bench.field_audit.run_heart_10pct [n_jobs]
"""
import dataclasses
import sys

from . import studies

st = studies.STUDIES["heart_qnn"]
studies.STUDIES["heart_qnn"] = dataclasses.replace(st, train_fractions=(0.1,))
studies.run("heart_qnn", n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
