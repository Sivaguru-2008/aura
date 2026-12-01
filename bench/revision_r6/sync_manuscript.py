"""Mirror the submission sources into the repository (single source of truth, Rule P6).

The author edits the manuscript in the directory resolved by bench/revision_r6/paths.py (MS).
This copies every submission source, generated table body and figure into <repo>/manuscript so
the public repository builds the same paper; aura/tests/test_manuscript_tex_numbers.py checks the
two are byte-identical. Files in the mirror that are not submission sources are moved, never
deleted, into <repo>/manuscript/_superseded/.

    python -m bench.revision_r6.sync_manuscript
"""
from __future__ import annotations

import shutil

from bench.revision_r6.paths import MIRROR, MS

SOURCES = [
    "manuscript.tex", "supplementary_information.tex",
    "table1_body.tex", "table2_body.tex", "table3_body.tex", "table4_body.tex",
    "si_table1_body.tex", "si_table2_body.tex", "si_table3_body.tex",
    "si_table5_body.tex", "si_table6_body.tex", "si_table7_body.tex",
    "si_table8_body.tex", "si_table8_note.tex", "si_table9_body.tex",
    "si_table10_body.tex", "si_confusion.tex",
]
FIGS = ["fig_r7_attribution", "fig_r7_confirmatory", "fig_r7_mechanisms", "fig_r7_clinical_fairness", "fig_r7_prisma_2020"]
KEEP = set(SOURCES) | {f"{s}.{e}" for s in FIGS for e in ("pdf", "png")} | {"manuscript.pdf",
                                                                           "supplementary_information.pdf"}


def main() -> int:
    if MS.resolve() == MIRROR.resolve():
        print("Manuscript directory is the mirror; nothing to sync.")
        return 0
    MIRROR.mkdir(exist_ok=True)
    old = MIRROR / "_superseded"
    for p in MIRROR.iterdir():
        if p.is_file() and p.name not in KEEP:
            old.mkdir(exist_ok=True)
            shutil.move(str(p), str(old / p.name))
            print(f"moved stale {p.name} -> _superseded/")
    n = 0
    for name in KEEP:
        src = MS / name
        if src.exists():
            shutil.copy2(src, MIRROR / name)
            n += 1
    print(f"Mirrored {n} files {MS} -> {MIRROR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
