"""Mirror submission sources without relocating unrelated existing files."""
from __future__ import annotations

import shutil

from bench.revision_r6.paths import MIRROR, MS

SOURCES = [
    "manuscript.tex", "supplementary_information.tex",
    "table1_body.tex", "table2_body.tex", "table3_body.tex", "table4_body.tex",
    "si_table1_body.tex", "si_table2_body.tex", "si_table3_body.tex", "si_table4_body.tex",
    "si_table5_body.tex", "si_table6_body.tex", "si_table7_body.tex",
    "si_table8_body.tex", "si_table8_note.tex", "si_table9_body.tex",
    "si_table10_body.tex", "si_table11_body.tex", "si_table12_body.tex",
    "si_table13_body.tex", "si_table14_body.tex", "si_table15_body.tex",
    "si_table16_body.tex", "si_table17_body.tex", "si_table18_body.tex", "si_table19_body.tex", "si_confusion.tex",
]
FIGS = [
    "fig_r8_attribution", "fig_r8_confirmatory", "fig_r8_mechanisms",
    "fig_r8_clinical_fairness", "fig_r8_prisma_2020",
    "fig_r10_gap_accounting", "fig_r10_attribution_and_control",
    "fig_r10_confirmatory", "fig_r10_mechanism", "fig_r10_prisma_2020",
]
KEEP = set(SOURCES) | {f"{s}.{e}" for s in FIGS for e in ("pdf", "png")} | {
    "manuscript.pdf", "supplementary_information.pdf"
}


def main() -> int:
    if MS.resolve() == MIRROR.resolve():
        print("Manuscript directory is the mirror; nothing to sync.")
        return 0
    MIRROR.mkdir(exist_ok=True)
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
