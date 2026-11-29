"""Copy the R8 manuscript sources and figures into the in-repository mirror.

Unlike the broad legacy sync helper, this copies only named R8 submission
artifacts and never moves or removes unrelated files.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from bench.revision_r6.paths import MS, MIRROR


SOURCES = (
    "manuscript.tex",
    "supplementary_information.tex",
    "table1_body.tex",
    "table2_body.tex",
    "table3_body.tex",
    "table4_body.tex",
    "si_table1_body.tex",
    "si_table2_body.tex",
    "si_table3_body.tex",
    "si_table4_body.tex",
    "si_table5_body.tex",
    "si_table6_body.tex",
    "si_table7_body.tex",
    "si_table8_body.tex",
    "si_table8_note.tex",
    "si_table9_body.tex",
    "si_table10_body.tex",
    "si_table11_body.tex",
    "si_confusion.tex",
)
FIGURES = (
    "fig_r7_attribution",
    "fig_r7_confirmatory",
    "fig_r7_mechanisms",
    "fig_r7_clinical_fairness",
    "fig_r7_prisma_2020",
)


def main() -> int:
    """Copy available R8 sources and generated figures into the mirror."""
    if MS.resolve() == MIRROR.resolve():
        print("Manuscript source and mirror are the same directory.")
        return 0

    missing = [name for name in SOURCES if not (MS / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing generated manuscript sources: {', '.join(missing)}")

    MIRROR.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        shutil.copy2(MS / name, MIRROR / name)
    for stem in FIGURES:
        for extension in ("pdf", "png"):
            source = MS / f"{stem}.{extension}"
            if source.is_file():
                shutil.copy2(source, MIRROR / source.name)
    print(f"Copied R8 manuscript sources and figures into {MIRROR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
