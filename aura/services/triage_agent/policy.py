"""Hard rules the planner cannot override.

The LLM plans; this module decides what it is *allowed* to conclude:

* **Urgency floor** — a triage level computed from measured values only. The planner
  may raise urgency, never lower it below the floor.
* **Human review** — set by rule. The agent orders a worklist; it never clears a case
  and it has no tool that signs a report.
* **Required steps** — the case summary (which carries the safety and assurance
  verdicts) must be read before ``finish``, and a supplied clinical note must be applied
  to a chest case. A planner that tries to finish early has the missing steps run for it,
  and the trace records that the policy, not the model, ran them.
* **Number grounding** — every number in the planner's summary must appear in some tool
  result. An ungrounded number means the model made it up; the summary is then replaced
  by a deterministic one built from the tool results, and the violation is recorded.
"""
from __future__ import annotations

import re
from typing import Any

LEVELS = ["ROUTINE", "PRIORITY", "URGENT"]

# Thresholds. Each is a clinical-triage convention, not a fitted value, and is shown
# alongside the decision it drives.
BRAIN_TUMOUR_URGENT_CM3 = 10.0     # whole-tumour burden that warrants a same-day read
CHEST_POSITIVE_P = 0.5             # calibrated top-diagnosis probability treated as positive
URGENT_CHEST_FINDINGS = {"pneumothorax"}
URGENT_CHEST_DX = {"pneumothorax_dx"}
PRIORITY_CHEST_DX = {"malignancy", "pneumonia", "heart_failure"}


def level_max(a: str, b: str) -> str:
    return a if LEVELS.index(a) >= LEVELS.index(b) else b


def urgency_floor(summary: dict) -> dict:
    """The minimum triage level the measured evidence supports, with reasons."""
    level, reasons, review = "ROUTINE", [], False

    def bump(to: str, why: str) -> None:
        nonlocal level
        level = level_max(level, to)
        reasons.append(f"{to}: {why}")

    if summary.get("modality") == "brain_mri":
        vols = summary.get("tumour_volumes_cm3") or {}
        wt = float(vols.get("whole_tumor") or 0.0)
        if wt >= BRAIN_TUMOUR_URGENT_CM3:
            bump("URGENT", f"segmentation measured a {wt:.1f} cm³ whole-tumour volume "
                           f"(≥ {BRAIN_TUMOUR_URGENT_CM3:.0f} cm³)")
        elif wt > 0:
            bump("PRIORITY", f"segmentation measured a {wt:.1f} cm³ lesion")
        if summary.get("heads_disagree"):
            review = True
            bump("PRIORITY", "the presence head reports no tumour but segmentation labelled "
                             + ", ".join(summary.get("segmentation_found") or []))
        if summary.get("presence_head_says_tumour"):
            review = True
            bump("PRIORITY", f"presence head reports tumour (top diagnosis "
                             f"{summary.get('top_diagnosis')})")
        if summary.get("abstained"):
            review = True
            bump("PRIORITY", "the brain engine abstained — the study cannot be cleared automatically")
    else:
        for f in summary.get("findings") or []:
            if f.get("finding") in URGENT_CHEST_FINDINGS and f.get("present"):
                review = True
                bump("URGENT", f"{f['finding']} flagged present (p={f['probability']})")
        top, p = summary.get("top_diagnosis"), float(summary.get("top_probability") or 0.0)
        if top in URGENT_CHEST_DX and p >= CHEST_POSITIVE_P:
            bump("URGENT", f"top diagnosis {top} at p={p}")
        elif top in PRIORITY_CHEST_DX and p >= CHEST_POSITIVE_P:
            bump("PRIORITY", f"top diagnosis {top} at p={p}")
        if "malignancy" in (summary.get("conformal_set") or []):
            bump("PRIORITY", "malignancy is inside the 90% conformal set — cannot be excluded")

    a = summary.get("assurance") or {}
    if a.get("requires_human_review"):
        review = True
        bump("PRIORITY", f"decision assurance verdict {a.get('verdict')}")
    if a.get("is_out_of_distribution"):
        review = True
        bump("PRIORITY", "study is out of the training distribution")
    if summary.get("safety_state") == "FAILED":
        review = True
        bump("PRIORITY", "safety controller FAILED")
    if not reasons:
        reasons.append("ROUTINE: no measured finding or safety check raised the level")
    return {"level": level, "reasons": reasons, "human_review_required": review}


def required_steps(summary: dict | None, has_note: bool) -> list[tuple[str, str]]:
    """(tool, why) pairs that must have run before ``finish`` is accepted."""
    req = [("get_case_summary", "the safety and assurance verdicts must be read before triage")]
    if has_note and (summary is None or summary.get("modality") == "chest_xray"):
        req.append(("add_clinical_context", "a clinical note was supplied and must be applied"))
    return req


# --------------------------------------------------------------------------- #
# Number grounding
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"(?<![A-Za-z0-9_-])(\d+(?:\.\d+)?)\s*(%?)")


def _collect_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        out.update({v, round(v, 1), round(v, 2), round(v, 3)})
        if 0.0 <= v <= 1.0:                       # probabilities are quoted as percentages
            out.update({round(v * 100), round(v * 100, 1)})
        return
    if isinstance(obj, str):
        for m in _NUM.finditer(obj):
            v = float(m.group(1))
            out.update({v, round(v, 1), round(v)})
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)


def ungrounded_numbers(text: str, tool_results: list[Any]) -> list[str]:
    """Numbers in *text* that no tool result supports (small integers 0-10 are exempt:
    counts, list positions, "3 tests")."""
    allowed: set[float] = set()
    for r in tool_results:
        _collect_numbers(r, allowed)
    bad = []
    for m in _NUM.finditer(text):
        v = float(m.group(1))
        if v <= 10 and m.group(2) != "%" and v == int(v):
            continue
        cands = {v, round(v, 1), round(v, 2), round(v)}
        if not any(c in allowed for c in cands):
            # tolerate rounding to the nearest whole percent / one decimal
            if not any(abs(v - a) <= (0.5 if m.group(2) == "%" or v > 1 else 0.005)
                       for a in allowed):
                bad.append(m.group(0).strip())
    return bad


def deterministic_summary(summary: dict, floor: dict, extras: dict[str, Any]) -> str:
    """A summary assembled only from tool results — the fallback when the planner's
    prose is unavailable or fails grounding."""
    parts: list[str] = []
    if summary.get("modality") == "brain_mri":
        vols = summary.get("tumour_volumes_cm3") or {}
        parts.append(f"Brain MRI. Presence head top result: {summary.get('top_label')} "
                     f"(p={summary.get('top_probability')}).")
        if vols.get("whole_tumor"):
            parts.append(f"Segmentation measured whole tumour {vols.get('whole_tumor')} cm³, "
                         f"core {vols.get('tumor_core')} cm³, enhancing "
                         f"{vols.get('enhancing_tumor')} cm³.")
        if summary.get("heads_disagree"):
            parts.append("The two model heads disagree, so this study must not be treated as negative.")
    else:
        dif = ", ".join(f"{d['diagnosis']} {round(d['probability'] * 100)}%"
                        for d in (summary.get("differential") or [])[:3])
        parts.append(f"Chest X-ray. Calibrated differential: {dif}.")
        present = [f["finding"] for f in summary.get("findings") or [] if f.get("present")]
        if present:
            parts.append("Findings flagged present: " + ", ".join(present) + ".")
        ctx = extras.get("add_clinical_context")
        if ctx:
            parts.append(f"After the clinical note, the top diagnosis is "
                         f"{ctx['top_after']['diagnosis']} "
                         f"({round(ctx['top_after']['probability'] * 100)}%).")
        loc = extras.get("locate_findings")
        if loc and loc.get("location"):
            parts.append(f"Strongest activation ({loc['finding']}): {loc['location']}.")
    a = summary.get("assurance") or {}
    if a.get("verdict"):
        parts.append(f"Assurance verdict: {a['verdict']}.")
    parts.append("Triage basis: " + "; ".join(floor["reasons"]) + ".")
    return " ".join(parts)
