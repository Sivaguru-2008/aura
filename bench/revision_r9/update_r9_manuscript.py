"""Apply artifact-backed R9 prose updates to the authoritative manuscript and SI."""
from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

from bench.revision_r6.paths import MS

ROOT = Path(__file__).resolve().parents[2]
R9 = ROOT / "results" / "revision_r9"


def pct(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    new, n = re.subn(pattern, lambda _m: replacement, text, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError(f"Expected one match for {label}, found {n}")
    return new


def standardize_pvalues(text: str) -> str:
    pattern = re.compile(r"(?P<prefix>\bp(?:_\{(?:[^{}]|\{[^{}]*\})*\})?\s*=\s*)(?P<value>\d+(?:\.\d+)?(?:\s*\\times\s*10\^\{-?\d+\})?)")

    def convert(match: re.Match[str]) -> str:
        value = match.group("value")
        sci = re.fullmatch(r"([\d.]+)\s*\\times\s*10\^\{(-?\d+)\}", value)
        number = Decimal(sci.group(1)) * (Decimal(10) ** int(sci.group(2))) if sci else Decimal(value)
        if number < Decimal("1e-100"):
            return match.group("prefix") + "< 10^{-100}"
        normalized = f"{number:.2E}"
        mantissa, exponent = normalized.split("E")
        return match.group("prefix") + rf"{mantissa} \times 10^{{{int(exponent)}}}"

    return pattern.sub(convert, text)


def main() -> None:
    score = json.loads((R9 / "b3_qml_regex.json").read_text(encoding="utf-8"))
    agreement = json.loads((R9 / "b3_manual_vs_regex.json").read_text(encoding="utf-8"))
    cmp = score["method_matched_comparisons"]
    all20 = cmp["all_20_classical_vs_10_qml"]
    venue10 = cmp["10_venue_matched_scientific_reports_vs_10_qml"]
    venue12 = cmp["all_12_scientific_reports_classical_vs_10_qml"]
    agree = agreement["overall"]

    abstract = (
        "Among ten re-executed clinical quantum machine-learning tasks, four reversed in favour of classical models, "
        "two more excluded the claimed margin, and four were inconclusive. Untuned classical comparators inflated "
        "quantum-minus-classical differences by 7.34 percentage points; subject leakage was model-dependent. "
        f"With the same regex scorer, classical papers scored {pct(all20['classical']['mean_pct'])}\\% versus "
        f"{pct(all20['qml']['mean_pct'])}\\% for quantum machine-learning papers. In the pre-registered 6-class CheXpert analysis, default VQC "
        "was worse than PoE by 0.0205 nats, while tuned VQC was equivalent (−0.0026 nats); a post-hoc 5-class "
        "sensitivity analysis agreed. On Diabetes EHR, tuned VQC and PoE had similar AUROC (0.5836 vs 0.5849), "
        "while Fourier surrogates performed better. The audit excludes end-to-end hybrid CNN–quantum studies; "
        "conclusions apply to tabular and frozen-feature QML. Symmetric evaluation helps distinguish apparent "
        "gains from evaluation choices and model capacity."
    )
    manuscript = (MS / "manuscript.tex").read_text(encoding="utf-8")
    manuscript = replace_once(manuscript, r"\\begin\{abstract\}.*?\\end\{abstract\}",
                              "\\begin{abstract}\n" + abstract + "\n\\end{abstract}", "abstract")

    checklist = (
        "\\subsection*{Checklist generality}\n"
        "The original comparison used manual QML scores and regex-scored classical papers, so its scoring method was confounded with study group. "
        "We therefore applied the unchanged R7 regex scorer to the full texts of all ten QML studies; this method-matched analysis is primary (Fig.~1c; Supplementary Tables~1, 10--12). "
        f"Across 20 classical papers and 10 QML studies, mean compliance was {pct(all20['classical']['mean_pct'])}\\% "
        f"(SD {pct(all20['classical']['sd_pct'])}\\%, median {pct(all20['classical']['median_pct'])}\\%) and "
        f"{pct(all20['qml']['mean_pct'])}\\% (SD {pct(all20['qml']['sd_pct'])}\\%, median {pct(all20['qml']['median_pct'])}\\%), respectively "
        f"(one-sided Mann--Whitney $U={all20['mannwhitney_u_total']:.1f}$, $p={all20['p_total_one_sided']:.4f}$). "
        f"For the nine core asymmetry items, means were {pct(all20['classical_core_mean_pct'])}\\% vs {pct(all20['qml_core_mean_pct'])}\\% "
        f"($U={all20['mannwhitney_u_core']:.1f}$, $p={all20['p_core_one_sided']:.4f}$). The secondary mixed-method comparison, "
        f"retaining manual QML scores, was {pct(score['manual_classical_comparison_secondary']['classical']['mean_pct'])}\\% vs "
        f"{pct(score['manual_classical_comparison_secondary']['qml']['mean_pct'])}\\% "
        f"($U={score['manual_classical_comparison_secondary']['mannwhitney_u_total']:.1f}$, "
        f"$p={score['manual_classical_comparison_secondary']['p_total_one_sided']:.3g}$). Manual and regex QML item labels "
        f"agreed on {agree['agreement_n']}/{agree['n']} judgments ({pct(agree['agreement_pct'])}\\%; Cohen's $\\kappa={agree['cohen_kappa']:.3f}$); this is method agreement, not inter-rater agreement. "
        f"A venue-matched analysis of ten additional \\textit{{Scientific Reports}} papers gave {pct(venue10['classical']['mean_pct'])}\\% vs "
        f"{pct(venue10['qml']['mean_pct'])}\\% overall ($U={venue10['mannwhitney_u_total']:.1f}$, $p={venue10['p_total_one_sided']:.4f}$) and "
        f"{pct(venue10['classical_core_mean_pct'])}\\% vs {pct(venue10['qml_core_mean_pct'])}\\% on core items "
        f"($p={venue10['p_core_one_sided']:.4f}$). Across all 12 \\textit{{Scientific Reports}} classical papers, overall means were "
        f"{pct(venue12['classical']['mean_pct'])}\\% vs {pct(venue12['qml']['mean_pct'])}\\% "
        f"($U={venue12['mannwhitney_u_total']:.1f}$, $p={venue12['p_total_one_sided']:.4f}$), while the core-item comparison was "
        f"{pct(venue12['classical_core_mean_pct'])}\\% vs {pct(venue12['qml_core_mean_pct'])}\\% "
        f"($p={venue12['p_core_one_sided']:.4f}$). Thus, the overall-score result weakens and is not significant for either venue-matched comparison. "
        "Predictive validity across the ten re-executed QML tasks was null ($\\rho=+0.234$, $p=0.515$, $k=10$, underpowered). "
        "Independent human second-rater scoring and five-paper classical regex spot-checks remain pending (\\texttt{R9\\_HUMAN\\_TODO.md})."
    )
    manuscript = replace_once(manuscript, r"\\subsection\*\{Checklist generality\}.*?(?=\\subsection\*\{Pre-registered)", checklist + "\n\n", "main checklist results")

    # Ensure the discussion presents the current primary, method-matched result.
    manuscript = manuscript.replace(
        "First, the 17-item symmetric checklist (Box~1) separates standard clinical-ML methodology from typical QML evaluations ($p = 2.64 \\times 10^{-4}$; venue-matched \\textit{Scientific Reports} $p = 7.20 \\times 10^{-4}$)",
        f"First, the 17-item checklist comparison is smaller after matching the regex scoring method (20-paper $p={all20['p_total_one_sided']:.4f}$); overall-score differences were not significant in the 10-paper or 12-paper \\textit{{Scientific Reports}} comparisons ($p={venue10['p_total_one_sided']:.4f}$ and $p={venue12['p_total_one_sided']:.4f}$)"
    )
    manuscript = manuscript.replace(
        "$p=8.70 \\times 10^{-2}$",
        f"$p={venue12['p_total_one_sided']:.4f}$",
    )
    manuscript = manuscript.replace("Three practical lessons follow", "Three practical lessons follow")

    # Add explicit scope, scoring-method, label hierarchy, and timing limitations.
    limitation = (
        "Fourteen limitations bound these conclusions. (1) All experiments examine shallow NISQ-scale simulated circuits (3 to 16 qubits), with hardware evaluated via the \\textit{FakeMarrakesh} noise model rather than live QPU execution. "
        "(2) Only the 6-class CheXpert C1/C2 comparisons (commit \\texttt{61e777b}) were strictly pre-registered prior to execution; all R7/R8 extensions are post hoc, and the OSF plan dated 28 November 2026 was recorded during/after execution. "
        "(3) The descriptive 10-task pooled effect ($-5.23$ pts) combines heterogeneous metrics and includes Pima diabetes twice; restricted to accuracy-only tasks ($k=6$), its CI crosses zero ($-3.83$ pts). "
        "(4) The original QML and classical groups were scored by different methods; the method-matched regex analysis addresses this confound, but agreement between manual and regex QML scores was 76.5\\% ($\\kappa=0.536$), and independent human second-rater scoring remains pending. "
        "(5) Venue matching weakened the checklist overall-score result: the 10-paper and 12-paper \\textit{Scientific Reports} comparisons were not significant. Five-paper human spot-checks of classical regex scores remain pending. "
        "(6) The audit does not cover end-to-end hybrid CNN--quantum architectures, the most common clinical QML design (43 reports excluded at S3(b)); conclusions apply to tabular and frozen-feature QML. The accessible screening log records 19 explicit S3(b) entries and does not establish frozen-backbone or code status for all 43 reports; the per-report reconciliation remains pending. "
        "(7) Pre-registration timing is evidenced by git commit timestamps only; no third-party timestamp was deposited before execution. "
        "(8) On Diabetes EHR, AUROC clustered near $0.58$ across all arms; equivalence between weakly predictive models provides limited evidence of architectural parity. "
        "(9) CheXpert targets derive from automated radiology-report NLP labels rather than adjudicated clinical outcomes. (10) CheXpert precision reflects a single institution (Stanford Hospital). "
        "(11) Post-hoc 8- vs 16-qubit PCA capacity comparisons used 4 seeds rather than 10. (12) Three eligible S3 studies lacked public splits or code and remain deferred pending author correspondence. "
        "(13) The CheXpert 5-class mapping uses hand-set weights (including Edema 0.7 and Cardiomegaly 0.5) and a clinical-acuity tie-break that has not been clinically validated; the multi-label BCE sensitivity (macro AUROC PoE 0.7821, VQC 0.7805) indicates that the conclusions do not depend on this mapping. "
        "(14) The CheXpert fusion prototype was constructed by the author specifically as a transparent audit instrument."
    )
    manuscript, n_lim = re.subn(r"(?:Eleven|Fourteen) limitations bound these conclusions\..*?(?=\n\n\\section\*\{Methods\})", lambda _m: limitation, manuscript, count=1, flags=re.S)
    if n_lim != 1:
        raise RuntimeError(f"Expected one Limitations paragraph, found {n_lim}")

    # Replace the older S3(b) rationale with feasibility and log-evidence caveat.
    manuscript = manuscript.replace(
        "The S3(b) feasibility rationale is that end-to-end CNN–quantum training, especially when code is unavailable, prevents holding a shared feature extractor fixed across arms. In the CheXpert testbed, DenseNet-121 is frozen and identical across all arms, so only the fusion head differs. The PRISMA summary reports 43 S3(b) exclusions, while the accessible screening CSV contains 19 explicit S3(b) labels and does not record frozen-backbone or code status; per-report verification remains pending (\\texttt{R9\\_HUMAN\\_TODO.md}).",
        "The S3(b) exclusion is based on feasibility: end-to-end CNN--quantum training, especially where code is unavailable, prevents holding a shared image feature extractor fixed across arms. In the CheXpert testbed, DenseNet-121 is frozen and identical across all arms, so only the fusion head differs. The PRISMA summary reports 43 S3(b) exclusions; the accessible screening CSV contains 19 explicit S3(b) labels and does not record frozen-backbone or code status, so the count of frozen-backbone/code-available exclusions cannot yet be verified (\\texttt{R9\\_HUMAN\\_TODO.md})."
    )

    # Check p-value and compute wording globally in the prose source.
    manuscript = manuscript.replace("$p_{\\text{TOST}} = 1.59 \\times 10^{-116}$", "$p_{\\text{TOST}} < 10^{-100}$")
    manuscript = manuscript.replace("$p_{\\text{TOST}} = 2.00 \\times 10^{-169}$", "$p_{\\text{TOST}} < 10^{-100}$")
    manuscript = manuscript.replace("$p = 1.23 \\times 10^{-126}$", "$p < 10^{-100}$")
    manuscript = manuscript.replace("36\\times to 93\\times", "35.9--92.7\\times across cohorts")
    manuscript = manuscript.replace("HC3-robust interaction tests confirmed", "HC3-robust interaction tests showed")
    manuscript = standardize_pvalues(manuscript)
    # Keep the figure caption synchronized with the method-matched results shown in panel 1c.
    caption_markers = (
        r"\textbf{c}, 17-item checklist compliance",
        r"\textbf{c}, Checklist compliance after common regex scoring",
    )
    caption_start = next((marker for marker in caption_markers if marker in manuscript), None)
    if caption_start:
        start = manuscript.index(caption_start)
        end = manuscript.index("}\n\\end{figure}", start)
        new_caption = (
            r"\textbf{c}, Checklist compliance after common regex scoring across 10 QML papers (39.6\%), "
            r"10 venue-matched \textit{Scientific Reports} papers (49.2\%), all 12 \textit{Scientific Reports} papers (49.8\%), "
            r"and 20 classical papers (50.3\%); one-sided total-score comparisons of the classical groups with QML gave "
            r"$p=0.134$, $p=0.0866$, and $p=0.0386$, respectively. Points show individual studies and bars show mean with SD."
        )
        manuscript = manuscript[:start] + new_caption + manuscript[end:]
    (MS / "manuscript.tex").write_text(manuscript, encoding="utf-8")

    si_path = MS / "supplementary_information.tex"
    si = si_path.read_text(encoding="utf-8")
    si_text = (
        "For the primary method-matched comparison, the unchanged R7 regex scorer was applied to all ten QML full texts. "
        f"Mean overall checklist compliance was {pct(all20['classical']['mean_pct'])}\\% for the 20 classical papers and {pct(all20['qml']['mean_pct'])}\\% for QML "
        f"($U={all20['mannwhitney_u_total']:.1f}$, one-sided $p={all20['p_total_one_sided']:.4f}$); for the nine core items, means were "
        f"{pct(all20['classical_core_mean_pct'])}\\% and {pct(all20['qml_core_mean_pct'])}\\% ($U={all20['mannwhitney_u_core']:.1f}$, $p={all20['p_core_one_sided']:.4f}$). "
        f"In the secondary mixed-method comparison, manual QML scores were {pct(score['manual_classical_comparison_secondary']['qml']['mean_pct'])}\\% vs regex classical {pct(score['manual_classical_comparison_secondary']['classical']['mean_pct'])}\\% "
        f"($U={score['manual_classical_comparison_secondary']['mannwhitney_u_total']:.1f}$, $p={score['manual_classical_comparison_secondary']['p_total_one_sided']:.3g}$). "
        f"Manual and regex QML labels agreed on {agree['agreement_n']}/{agree['n']} item judgments ({pct(agree['agreement_pct'])}\\%, Cohen's $\\kappa={agree['cohen_kappa']:.3f}$); this is method agreement, not inter-rater agreement. "
        f"For the ten-paper venue-matched comparison, overall scores were {pct(venue10['classical']['mean_pct'])}\\% vs {pct(venue10['qml']['mean_pct'])}\\% ($p={venue10['p_total_one_sided']:.4f}$); across all 12 \\textit{{Scientific Reports}} papers they were {pct(venue12['classical']['mean_pct'])}\\% vs {pct(venue12['qml']['mean_pct'])}\\% ($p={venue12['p_total_one_sided']:.4f}$). "
        "Neither venue-matched overall-score comparison was significant, so the earlier mixed-method gap is attenuated when scoring method is held constant. Human inter-rater scoring and classical-paper spot-checks remain pending."
    )
    si = replace_once(si, r"\\subsection\{Checklist Generality, Scoring Provenance, and Venue-Matched Sensitivity\}.*?(?=\\begin\{table\}\[!htb\])", "\\subsection{Checklist Generality, Scoring Provenance, and Venue-Matched Sensitivity}\n" + si_text + "\n\n", "SI checklist narrative")
    si = si.replace(
        "The S3(b) criterion (fixed in \\path{docs/FIELD_AUDIT_PROTOCOL.md} before full-text reading) restricts the audit to tabular or reproducible feature-vector inputs so the quantum circuit itself can be simulated cleanly; hybrid deep CNN pipelines test a multi-million-parameter vision backbone with a small quantum head and require an end-to-end imaging ablation.",
        "The S3(b) exclusion is based on feasibility: end-to-end CNN--quantum training, especially where code is unavailable, prevents holding a shared image feature extractor fixed across arms. In the CheXpert testbed, DenseNet-121 is frozen and identical across all arms, so only the fusion head differs. The PRISMA summary reports 43 S3(b) exclusions; the accessible screening CSV contains 19 explicit S3(b) labels and does not record frozen-backbone or code status, so their per-report status remains unresolved."
    )
    si = si.replace("QML studies predominantly in", "QML studies mainly in")
    si = si.replace("confirmed exact agreement with prior 6-class M2 values", "showed exact agreement with prior 6-class M2 values")
    si = si.replace("$35.9\\times$).", "$35.9\\times$); the reported search wall-clock range is 41.6$\\times$ (5-class) to 92.7$\\times$ (6-class).")
    si = si.replace("\\path{results/revision_r8/manifest.json}", "\\path{results/revision_r9/manifest.json}")
    si = si.replace("regenerates all R8 main/SI tables and figures", "regenerates all R9 main/SI tables and figures")
    si = standardize_pvalues(si)
    si_path.write_text(si, encoding="utf-8")

    tokens = re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", re.sub(r"\\[A-Za-z]+", " ", abstract))
    if len(tokens) > 150:
        raise RuntimeError(f"Abstract has {len(tokens)} words; limit is 150")
    print(f"Updated {MS}; abstract words: {len(tokens)}")


if __name__ == "__main__":
    main()
