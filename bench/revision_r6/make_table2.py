"""Generate Table 2 (factorial analyses F1-F3) directly from the result files.

Every number in the table comes from bench/field_audit/results/factors_*.json; nothing is
typed by hand. Writes table2_body.tex, which manuscript.tex \\input{}s.
"""
import json
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
RES = ROOT / "bench" / "field_audit" / "results"
OUT = MS / "table2_body.tex"

LABEL = {
    ("global", "recording", "untuned_rbf"): r"\textbf{Published protocol:} global PCA, recording-level folds, untuned RBF-SVM",
    ("in_fold", "recording", "untuned_rbf"): r"Fix PCA only (in-fold PCA)",
    ("global", "subject", "untuned_rbf"): r"Fix fold unit only (subject-grouped folds)",
    ("global", "recording", "nested_selected"): r"Fix comparator only (nested-selected classical model)",
    ("in_fold", "subject", "nested_selected"): r"\textbf{All three fixed}",
    ("in_fold", "recording", "nested_selected"): r"\textbf{Both fixed:} in-fold PCA, nested-selected comparator",
}


TIMES = r" $\times$ "


def pct(x):
    if abs(100 * x) < 0.05:
        return ("$-$0.05" if x < 0 else "+0.05") if abs(100 * x) >= 0.005 else "0.0"
    return f"{100 * x:+.1f}".replace("-", "$-$")


def cell_row(c, name=''):
    d = c["delta"]
    lo, hi = d["ci95"]
    p = d["p"]
    ptxt = f"$p = {p:.3g}$" if p >= 0.001 else r"$p < 0.001$"
    verdict = ("comparator better" if hi < 0 else "gap present" if lo > 0 else "no detectable gap")
    label = LABEL[(c['pca_scope'], c['cv_unit'], c['comparator'])]
    if name == 'pima':
        label = label.replace(', recording-level folds', '')
    if name == 'parkinsons' and c['cv_unit'] == 'subject':
        label += r"\textsuperscript{\dag}"
    return (f"{label} & "
            f"{100 * c['quantum_mean']:.1f} vs {100 * c['comparator_mean']:.1f} & "
            f"{pct(d['mean'])} ({pct(lo)} to {pct(hi)}) & {ptxt} & {verdict} \\\\")


def factorial(name, title, metric, order, suffix=""):
    d = json.loads((RES / f"factors_{name}.json").read_text(encoding="utf-8"))
    cells = {(c["pca_scope"], c["cv_unit"], c["comparator"]): c for c in d["cells"]}
    rows = [rf"\multicolumn{{5}}{{l}}{{\textbf{{{title}}} --- {metric}, quantum minus comparator, {d['outer'].replace(' x ', TIMES)}{suffix}}} \\"]
    rows += [cell_row(cells[k], name) for k in order if k in cells]
    return rows


def eeg():
    d = json.loads((RES / "factors_eeg.json").read_text(encoding="utf-8"))
    rows = [r"\multicolumn{5}{l}{\textbf{Schizophrenia EEG} (Aksoy et al.) --- accuracy, 200 random 70/30 splits; epoch-level vs subject-grouped} \\"]
    rows.append(r"\textit{Epoch length, model} & \textit{Accuracy: epoch vs subject split (\%)} & \textit{Splits reaching 100\%} & & \\")
    for length, b in sorted(d["by_epoch_length"].items(), key=lambda kv: int(kv[0].rstrip("s"))):
        a, s = b["epoch_random"], b["subject_grouped"]
        for m in ("QSVM_Z_k5", "LR"):
            name = "QSVM ($k=5$)" if m.startswith("QSVM") else "Logistic regression"
            rows.append(
                f"{length} epochs ({b['epochs_per_subject']}/subject), {name} & "
                f"{100 * a[m]['mean']:.1f} (epoch) vs {100 * s[m]['mean']:.1f} (subject) & "
                f"{100 * a[m]['share_100pct']:.1f}\\% vs {100 * s[m]['share_100pct']:.1f}\\% of splits at 100\\% & & "
                f"{'leakage sufficient' if b['reading'][m] else 'not sufficient'} \\\\")
    return rows


F1 = [("global", "recording", "untuned_rbf"), ("in_fold", "recording", "untuned_rbf"),
      ("global", "subject", "untuned_rbf"), ("global", "recording", "nested_selected"),
      ("in_fold", "subject", "nested_selected")]
F2 = [("global", "recording", "untuned_rbf"), ("in_fold", "recording", "untuned_rbf"),
      ("global", "recording", "nested_selected"), ("in_fold", "recording", "nested_selected")]

lines = [r"\begin{tabular}{p{6.2cm} c c c p{2.4cm}}", r"\toprule",
         r"\textbf{Cell} & \textbf{Quantum vs comparator (\%)} & \textbf{$\Delta$ (95\% CI)} & \textbf{$p$} & \textbf{Reading} \\",
         r"\midrule"]
lines += factorial("parkinsons", "Parkinson's voice (Daga et al.)", "specificity", F1,
                   r" (recording-level cells); subject-grouped cells\textsuperscript{\dag}: 5-fold $\times$ 10 seeds")
lines += [r"\midrule"] + factorial("pima", "Pima diabetes (Daga et al.)", "sensitivity", F2)
if (RES / "factors_eeg.json").exists():
    lines += [r"\midrule"] + eeg()
lines += [r"\bottomrule", r"\end{tabular}"]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUT.read_text(encoding="utf-8"))
