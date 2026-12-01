"""Compile R10 manuscript/SI, render page 1 + Table 1/2, and assemble submission_package_R10.zip."""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from pypdf import PdfReader

from bench.revision_r6.paths import MS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r10"
FIGURES = [
    "fig_r10_gap_accounting",
    "fig_r10_attribution_and_control",
    "fig_r10_confirmatory",
    "fig_r10_mechanism",
    "fig_r8_mechanisms",
    "fig_r8_clinical_fairness",
    "fig_r8_prisma_2020",
]


def compile_tex(name: str) -> Path:
    exe = shutil.which("pdflatex")
    if not exe:
        raise RuntimeError("pdflatex is not available on PATH")
    tex = MS / name
    for n in (1, 2, 3):
        result = subprocess.run(
            [exe, "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=MS, text=True, capture_output=True,
        )
        (OUT / f"{tex.stem}_pdflatex_pass{n}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"pdflatex failed for {name} on pass {n}; see results/revision_r10/{tex.stem}_pdflatex_pass{n}.log")
    return MS / f"{tex.stem}.pdf"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    main_pdf = compile_tex("manuscript.tex")
    si_pdf = compile_tex("supplementary_information.tex")
    reader = PdfReader(str(main_pdf))

    render = shutil.which("pdftoppm")
    if not render:
        raise RuntimeError("pdftoppm is not available on PATH")

    # Render page 1 to verify full abstract
    p1_prefix = OUT / "page1"
    subprocess.run([render, "-f", "1", "-l", "1", "-r", "170", "-png", str(main_pdf), str(p1_prefix)],
                   check=True, capture_output=True)

    package = OUT / "submission_package_R10.zip"
    sources = [MS / "manuscript.tex", MS / "supplementary_information.tex"]
    sources += sorted(MS.glob("table*_body.tex")) + sorted(MS.glob("si_table*_body.tex")) + sorted(MS.glob("si_confusion.tex"))
    sources += [MS / f"{f}.pdf" for f in FIGURES if (MS / f"{f}.pdf").exists()]
    sources += [MS / "manuscript.pdf", MS / "supplementary_information.pdf"]
    for extra in ("R10_HUMAN_TODO.md", "CHANGELOG_R10.md", "RESPONSE_TO_REVIEWERS_R10.md"):
        if (ROOT / extra).exists():
            sources.append(ROOT / extra)
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sources:
            zf.write(path, Path("AURA_R10") / path.name)
    print(f"Main PDF: {main_pdf} ({len(reader.pages)} pages)")
    print(f"SI PDF: {si_pdf} ({len(PdfReader(str(si_pdf)).pages)} pages)")
    print(f"Package: {package} ({package.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
