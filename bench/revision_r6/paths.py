"""Single source of truth for where the manuscript sources live.

Resolution order: $AURA_MANUSCRIPT_DIR; else the sibling ``../manuscript`` directory of the
repository (the author's working tree, which holds manuscript.tex); else ``<repo>/manuscript``
(the in-repo mirror that ships with the public repository).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def manuscript_dir() -> Path:
    env = os.environ.get("AURA_MANUSCRIPT_DIR")
    if env:
        return Path(env)
    sib = ROOT.parent / "manuscript"
    if (sib / "manuscript.tex").exists():
        return sib
    return ROOT / "manuscript"


MS = manuscript_dir()
MIRROR = ROOT / "manuscript"
