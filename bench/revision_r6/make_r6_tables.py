"""Generate the Supplementary tables that previously had no artifact source (Rule P6).

Every number is read from results/revision_r6/r6_fixes.json or results/revision_r5/r5_mechanisms.json.
Writes into the manuscript directory (bench/revision_r6/paths.py):
  si_table5_body.tex   operating points per condition (Supplementary Table 5)
  si_confusion.tex     argmax confusion matrices VQC / PoE
  si_table7_body.tex   Decision-curve ΔNB with paired bootstrap CIs (Supplementary Table 7)
  si_table8_body.tex   semi-synthetic positive controls T1/T2a/T2b (Supplementary Table 8)

    python -m bench.revision_r6.make_r6_tables
"""
from __future__ import annotations

import json

from bench.revision_r6.paths import MS, ROOT

R6 = json.loads((ROOT / "results" / "revision_r6" / "r6_fixes.json").read_text())
R5M = json.loads((ROOT / "results" / "revision_r5" / "r5_mechanisms.json").read_text())


def sg(x, nd=4):
    t = f"{x:+.{nd}f}"
    if float(t) == 0:
        t = f"{0:.{nd}f}"
    return t.replace("-", "$-$")


def table5():
    op = R6["operating_points"]
    arms = [("quantum", "Tuned VQC"), ("classical", "Tuned PoE"), ("learnable", "Tuned Gated Head")]
    keys = ["sensitivity", "specificity", "ppv", "auroc", "auprc"]
    rows = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r"\textbf{Condition \& Prevalence} & \textbf{Model} & \textbf{Sensitivity} & \textbf{Specificity} & "
            r"\textbf{PPV} & \textbf{AUROC} & \textbf{AUPRC} \\", r"\midrule"]
    for i, c in enumerate(op["classes_order"]):
        r = op["per_class"][c]
        best = {k: max(r[a][k] for a, _ in arms) for k in keys}
        for j, (a, lab) in enumerate(arms):
            first = (rf"\textbf{{{c}}} ($n = {r['n']:,}$, {100 * r['prevalence']:.2f}\%)" if j == 0 else "")
            cells = [(rf"\textbf{{{r[a][k]:.4f}}}" if r[a][k] == best[k] else f"{r[a][k]:.4f}") for k in keys]
            rows.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        if i < len(op["classes_order"]) - 1:
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table5_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def confusion():
    op = R6["operating_points"]

    def mat(m):
        body = r" \\ ".join(" & ".join(f"{v:,}" for v in row) for row in m)
        return r"\begin{pmatrix}" + body + r"\end{pmatrix}"
    hf = op["per_class"]["Heart Failure"]
    txt = (r"\textbf{Argmax confusion matrices ($N = 56{,}534$; rows true, columns predicted; ordered "
           + ", ".join(op["classes_order"]) + r"):}" "\n"
           r"\[" "\n" r"C_{\text{VQC}} = " + mat(op["confusion"]["quantum"]) + r", \qquad "
           r"C_{\text{PoE}} = " + mat(op["confusion"]["classical"]) + r"." "\n" r"\]" "\n"
           rf"Under unweighted argmax assignment, PoE correctly assigns {op['hf_additional_tp_poe_minus_vqc']:,} more "
           rf"Heart Failure cases than VQC ({hf['classical']['tp']:,} vs {hf['quantum']['tp']:,}; sensitivity "
           rf"{100 * hf['classical']['sensitivity']:.2f}\% vs {100 * hf['quantum']['sensitivity']:.2f}\%), "
           rf"and the two models assign the same top-1 class to {100 * op['top1_agreement_vqc_poe']:.2f}\% of patients." "\n")
    (MS / "si_confusion.tex").write_text(txt, encoding="utf-8")


def table7():
    d = R6["dca_paired_bootstrap"]["per_class"]
    rows = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r"\textbf{Condition} & \textbf{$\Delta$NB at $p_t = 0.05$} & \textbf{$\Delta$NB at $p_t = 0.10$} & "
            r"\textbf{$\Delta$NB at $p_t = 0.20$} & \textbf{Largest $|\Delta$NB$|$ ($p_t$)} & "
            r"\textbf{Thresholds with CI $\not\ni 0$} \\", r"\midrule"]
    for c in ("Pneumothorax", "Malignancy", "Heart Failure", "Pneumonia", "Normal"):
        v = d[c]

        def cell(k):
            a = v[k]
            return f"{sg(a['dNB'])} [{sg(a['ci95'][0])}, {sg(a['ci95'][1])}]"
        pos = sum(1 for x in v["dNB_where_ci_excludes_zero"] if x > 0)
        neg = v["n_thresholds_ci_excludes_zero"] - pos
        rows.append(f"{c} & {cell('at_0.05')} & {cell('at_0.10')} & {cell('at_0.20')} & "
                    f"{sg(v['dNB_at_max'])} ({v['threshold_at_max']:.2f}) & "
                    f"{v['n_thresholds_ci_excludes_zero']}/{v['n_thresholds']} ({pos} VQC, {neg} PoE) \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "si_table7_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def table8():
    nc = R5M["nonlinear_control_full"]["targets"]
    arms = [("logistic", "LR"), ("classical", "PoE"), ("learnable", "Gated"), ("quantum", "VQC")]
    rows = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r"\textbf{Target} & \textbf{Linear / interaction ceiling} & \textbf{NLL: LR} & \textbf{PoE} & "
            r"\textbf{Gated} & \textbf{VQC} & \textbf{Accuracy: LR / PoE / Gated / VQC} \\", r"\midrule"]
    for key, lab in (("T1_clinical_linear", "T1 additive rule"), ("T2a_conjunctive", "T2a conjunctive"),
                     ("T2b_pairwise", "T2b pairwise")):
        t = nc[key]
        b = t["backends"]
        best = min(b[a]["nll"] for a, _ in arms)
        nll = [(rf"\textbf{{{b[a]['nll']:.4f}}}" if b[a]["nll"] == best else f"{b[a]['nll']:.4f}") for a, _ in arms]
        acc = " / ".join(f"{b[a]['accuracy']:.4f}" for a, _ in arms)
        ce = t["ceilings"]
        rows.append(f"{lab} & {ce['linear_ceiling']:.4f} / {ce['interaction_ceiling']:.4f} & "
                    + " & ".join(nll) + f" & {acc} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    absent = sorted({c for t in nc.values() for c in t.get("classes_absent_from_a_split", [])})
    note = (r"Bold: lowest NLL. MIMIC-CXR test set $n = "
            + str(nc["T2b_pairwise"]["backends"]["quantum"]["n"])
            + r"$; matched optimizer, independent temperature scaling. Classes absent from at least one split: "
            + (", ".join(absent) if absent else "none") + ".")
    (MS / "si_table8_body.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (MS / "si_table8_note.tex").write_text(note + "\n", encoding="utf-8")


if __name__ == "__main__":
    table5()
    confusion()
    table7()
    table8()
    print("wrote si_table5_body, si_confusion, si_table7_body, si_table8_body/note ->", MS)
