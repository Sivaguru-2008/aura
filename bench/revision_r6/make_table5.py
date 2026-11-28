"""Generate Table 5 (post-hoc capacity analysis) from aura/artifacts/v7/v7_capacity.json."""
import json
from pathlib import Path

from bench.revision_r6.paths import MS, ROOT
RES = ROOT / "aura" / "artifacts" / "v7" / "v7_capacity.json"
OUT = MS / "table5_body.tex"
d = json.loads(RES.read_text(encoding="utf-8"))
A, C, S = d["arms"], d["contrasts"], d["seed_robustness"]

NAME = {"lr": "Logistic regression", "mlp": "MLP (1 hidden layer)", "vqc": "VQC, data re-uploading"}


def cfg(arm, c):
    if arm == "lr":
        return f"wd {c['wd']:g}"
    if arm == "mlp":
        return f"{c['h']} units, wd {c['wd']:g}"
    return f"$L={c['L']}$, $s={c['s']:g}$"


def signed(x, nd=4):
    return f"{x:+.{nd}f}".replace("-", "$-$")


rows = [r"\begin{tabular}{l l c c c c c c}", r"\toprule",
        r"\textbf{Features} & \textbf{Model (selected config)} & \textbf{Params} & \textbf{NLL} & "
        r"\textbf{NLL, 4 seeds} & \textbf{Acc.} & \textbf{AUROC} & \textbf{ECE} \\", r"\midrule"]
for k in (8, 16):
    for arm in ("lr", "mlp", "vqc"):
        a, s = A[f"k{k}_{arm}"], S[f"k{k}_{arm}"]
        qubits = f" ({k} qubits)" if arm == "vqc" else ""
        seeds = (f"{s['test_nll_mean']:.4f} $\\pm$ {s['test_nll_sd']:.4f}"
                 if s.get("test_nll_sd") is not None else r"-- (1 seed)\textsuperscript{\dag}")
        rows.append(f"PCA-{k} & {NAME[arm]}{qubits}, {cfg(arm, a['cfg'])} & {a['n_params']} & "
                    f"{a['nll']:.4f} & {seeds} & "
                    f"{a['accuracy']:.4f} & {a['macro_auroc']:.4f} & {a['ece']:.4f} \\\\")
    rows.append(r"\addlinespace")
rows.append(r"\multicolumn{8}{l}{\textit{Context (not part of the matched comparison):}} \\")
for key, lab in (("ctx_f8_lr", "v6 evidence (8 channels)"), ("ctx_e1024_lr", "Full embedding (1,024-d)")):
    a = A[key]
    rows.append(f"{lab} & Logistic regression & {a['n_params']} & {a['nll']:.4f} & -- & "
                f"{a['accuracy']:.4f} & {a['macro_auroc']:.4f} & {a['ece']:.4f} \\\\")
rows += [r"\midrule",
         r"\textbf{Contrast} & \textbf{Paired $\Delta$NLL (95\% CI)} & \multicolumn{2}{c}{\textbf{TOST $p$ ($\pm$0.010)}} & "
         r"\multicolumn{4}{c}{\textbf{Class-balanced $\Delta$NLL (95\% bootstrap CI)}} \\", r"\midrule"]
for k in (8, 16):
    for ref in ("lr", "mlp"):
        c = C[f"k{k}_vqc_minus_{ref}"]
        lo, hi = c["ci95"]
        mlo, mhi = c["macro_ci95"]
        tost = ("$>0.99$" if c["p_tost"] >= 0.995
                else f"{c['p_tost']:.2g}" if c["p_tost"] >= 1e-4 else "$<10^{-4}$")
        rows.append(f"PCA-{k}: VQC $-$ {NAME[ref].split(' (')[0]} & {signed(c['delta_nll'])} "
                    f"({signed(lo)} to {signed(hi)}) & \\multicolumn{{2}}{{c}}{{{tost}}} & "
                    f"\\multicolumn{{4}}{{c}}{{{signed(c['macro_delta_nll'])} ({signed(mlo)} to {signed(mhi)})}} \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
note = ""
if d.get("deviations", {}).get("k16_vqc"):
    dv = d["deviations"]["k16_vqc"]
    note = (r"\textsuperscript{\dag}16-qubit circuit: "
            f"{dv['configs_run']} of {dv['configs_planned']} planned configurations and no extra seeds, "
            r"because sustained GPU load repeatedly crashed the computer; decided before the test set was scored.")
OUT.with_name("table5_note.tex").write_text(note + "\n", encoding="utf-8")
OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(OUT.read_text(encoding="utf-8"))
