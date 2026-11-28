"""Build the blinded second-rater packet from the supplement's checklist rules and table."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).parent
supp = (HERE.parent / "supplementary_information.tex").read_text(encoding="utf-8")

items = re.findall(r"\\item \\textbf\{Item (\d+) \(([^)]*)\):\} (.*)", supp)
assert len(items) == 17, len(items)

STUDIES = [
    ("parthasarathi2025", "Parthasarathi et al. 2025, PeerJ Comput Sci 11:e2789", "https://doi.org/10.7717/peerj-cs.2789"),
    ("daga2026", "Daga et al. 2026, Sci Rep 16 (Parkinson's + Pima)", "https://doi.org/10.1038/s41598-026-56928-1"),
    ("aksoy2024", "Aksoy et al. 2024, J Med Syst 48:29", "https://doi.org/10.1007/s10916-024-02048-0"),
    ("akpinar2025", "Akpinar & Oduncuoglu 2025, Sci Rep 15:25935", "https://doi.org/10.1038/s41598-025-97067-3"),
    ("ghisoni2026", "Ghisoni et al. 2026, Sci Rep 16:3719", "https://doi.org/10.1038/s41598-025-33825-7"),
    ("jahin2025", "Jahin et al. 2025, Comput Biol Med 197:110976", "https://doi.org/10.1016/j.compbiomed.2025.110976"),
]


def plain(s: str) -> str:
    s = re.sub(r"\$([^$]*)\$", lambda m: m.group(1), s)
    s = s.replace(r"\cap", "∩").replace(r"\text{", "").replace(r"\textbf{", "")
    s = s.replace("--", "-").replace("{", "").replace("}", "").replace("\\", "")
    return s.strip()


out = HERE / "send_to_rater"
out.mkdir(exist_ok=True)
with open(out / "scoring_sheet.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["study_id", "item", "score (YES/NO/NA)", "quote or section supporting the score"])
    for sid, _, _ in STUDIES:
        for n, _, _ in items:
            w.writerow([sid, n, "", ""])

lines = [
    "# Independent checklist scoring: instructions", "",
    "You are asked to score six published studies against a 17-item checklist, **independently**.",
    "Please do not look at the manuscript, its supplement, or anyone else's scores until you have returned the sheet.", "",
    "## How to score",
    "1. Read each study's methods and results (links below).",
    "2. For every study and item, enter YES, NO or NA in `scoring_sheet.csv`, using **only** the rule written for that item below.",
    "3. In the last column, paste the sentence (or name the section or table) that supports the score. If the paper is silent, score NO and write \"not reported\".",
    "4. Return the completed CSV. Expected time: about 2 to 3 hours.", "",
    "## Studies",
    *[f"- `{sid}`: {cit}. {url}" for sid, cit, url in STUDIES], "",
    "## Checklist rules", "",
    *[f"**Item {n} ({name}).** {plain(rule)}\n" for n, name, rule in items],
]
(out / "INSTRUCTIONS.md").write_text("\n".join(lines), encoding="utf-8")

rows = {}
for line in supp.splitlines():
    m = re.match(r"\s*(\d+)\. [^&]+&(.*)\\\\\s*$", line)
    if m and line.count("&") == 6 and 1 <= int(m.group(1)) <= 17:
        rows[int(m.group(1))] = [c.strip() for c in m.group(2).split("&")]
assert len(rows) == 17, sorted(rows)
priv = HERE / "keep_private"
priv.mkdir(exist_ok=True)
with open(priv / "first_rater_scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["study_id", "item", "score"])
    for j, (sid, _, _) in enumerate(STUDIES):
        for n in range(1, 18):
            w.writerow([sid, n, rows[n][j].replace("N/A", "NA")])
print(f"packet built: {len(items)} items x {len(STUDIES)} studies")
