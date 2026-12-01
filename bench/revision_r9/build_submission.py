"""Compile R9 manuscript/SI, render Table 2, and assemble a separate R9 zip."""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from pypdf import PdfReader

from bench.revision_r6.paths import MS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_r9"
FIGURES = ["fig_r8_attribution", "fig_r8_confirmatory", "fig_r8_mechanisms", "fig_r8_clinical_fairness", "fig_r8_prisma_2020"]


def compile_tex(name: str) -> Path:
    exe = shutil.which("pdflatex")
    if not exe:
        raise RuntimeError("pdflatex is not available on PATH")
    tex = MS / name
    for n in (1, 2, 3):
        result = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex.name],
                                cwd=MS, text=True, capture_output=True)
        (OUT / f"{tex.stem}_pdflatex_pass{n}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"pdflatex failed for {name} on pass {n}; see results/revision_r9/{tex.stem}_pdflatex_pass{n}.log")
    return MS / f"{tex.stem}.pdf"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    main_pdf = compile_tex("manuscript.tex")
    si_pdf = compile_tex("supplementary_information.tex")
    page_hits = []
    reader = PdfReader(str(main_pdf))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if "Simplified attribution effects across ten re-executed clinical QML tasks" in text:
            page_hits.append(i)
    if not page_hits:
        raise RuntimeError("Could not locate the simplified Table 2 caption in the compiled manuscript")
    page = page_hits[0]
    render = shutil.which("pdftoppm")
    if not render:
        raise RuntimeError("pdftoppm is not available on PATH for the requested visual check")
    prefix = OUT / "table2_page"
    result = subprocess.run([render, "-f", str(page), "-l", str(page), "-r", "170", "-png", str(main_pdf), str(prefix)],
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"pdftoppm failed while rendering Table 2 page: {result.stderr[-1000:]}")
    rendered = list(OUT.glob("table2_page-*.png"))
    if not rendered:
        raise RuntimeError("Table 2 PNG was not produced")

    package = OUT / "submission_package_R9.zip"
    sources = [MS / "manuscript.tex", MS / "supplementary_information.tex"]
    sources += sorted(MS.glob("table*_body.tex")) + sorted(MS.glob("si_table*_body.tex")) + sorted(MS.glob("si_confusion.tex"))
    sources += [MS / f"{f}.pdf" for f in FIGURES]
    sources += [MS / "manuscript.pdf", MS / "supplementary_information.pdf"]
    sources += [ROOT / "R9_HUMAN_TODO.md", ROOT / "CHANGELOG_R9.md"]
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        raise RuntimeError("Cannot build R9 package; missing: " + ", ".join(missing))
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sources:
            zf.write(path, Path("AURA_R9") / path.name)
    print(f"Main PDF: {main_pdf} ({len(reader.pages)} pages)")
    print(f"SI PDF: {si_pdf} ({len(PdfReader(str(si_pdf)).pages)} pages)")
    print(f"Table 2 page: {page}; rendered {rendered[0]}")
    print(f"Package: {package} ({package.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
