"""The triage agent's tools.

Every tool is a thin client over AURA's own public HTTP API, called through the
same authentication middleware a clinician's browser goes through. The agent has no
privileged access to the case store, the models or the calibration: it can only do
what a signed-in user can do, and it cannot sign a report (``/report/sign`` is not a
tool).

Each tool returns a compact, JSON-serialisable dict built only from values the API
returned. Nothing here invents a number; a field the API did not return is omitted
or reported as ``None``.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

import httpx


class ToolError(Exception):
    """A tool could not complete. The message is shown to the planner verbatim."""


# --------------------------------------------------------------------------- #
# Tool specs handed to the LLM (Ollama / OpenAI function-calling format).
# --------------------------------------------------------------------------- #
_CASE_ID = {"case_id": {"type": "string", "description": "The case id, e.g. CASE-UPLOAD-4"}}

TOOL_SPECS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "get_case_summary",
        "description": "Read the analysed case: modality, calibrated diagnosis probabilities, "
                       "conformal set, imaging findings, tumour volumes (MRI), and the safety / "
                       "decision-assurance verdict with its reasons. Always call this first.",
        "parameters": {"type": "object", "properties": _CASE_ID, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "add_clinical_context",
        "description": "Chest X-ray only. Add facts taken from the clinical note and re-run the "
                       "clinical reasoning, returning how the diagnosis probabilities moved. Only "
                       "set a field the note actually states.",
        "parameters": {"type": "object", "properties": {
            **_CASE_ID,
            "fever": {"type": "boolean"},
            "smoker": {"type": "boolean"},
            "productive_cough": {"type": "boolean"},
            "elevated_crp": {"type": "boolean", "description": "CRP raised / inflammatory markers up"},
            "high_bnp": {"type": "boolean", "description": "BNP / NT-proBNP raised"},
            "prior_cancer": {"type": "boolean"},
            "immunocompromised": {"type": "boolean"},
            "prior_cardiopathy": {"type": "boolean", "description": "known heart failure / cardiac disease"},
            "age_band": {"type": "string", "enum": ["18-40", "40-65", "65+"]},
        }, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "locate_findings",
        "description": "Chest X-ray only. Where on the image the strongest finding sits, from the "
                       "Grad-CAM++ activation geometry.",
        "parameters": {"type": "object", "properties": _CASE_ID, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "consult_specialists",
        "description": "Ask the specialist panel (radiology, pulmonology, cardiology, ...) for their "
                       "opinions; each opinion carries the model's measured confidence.",
        "parameters": {"type": "object", "properties": _CASE_ID, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "recommend_next_test",
        "description": "The next tests ranked by expected information gain (bits) — what would most "
                       "reduce diagnostic uncertainty.",
        "parameters": {"type": "object", "properties": _CASE_ID, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "find_similar_cases",
        "description": "Previously seen cases whose image embedding is closest to this one.",
        "parameters": {"type": "object", "properties": _CASE_ID, "required": ["case_id"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End the run with a triage decision for the radiologist's worklist. Every "
                       "number in the summary must come from a tool result.",
        "parameters": {"type": "object", "properties": {
            "triage_level": {"type": "string", "enum": ["ROUTINE", "PRIORITY", "URGENT"]},
            "summary": {"type": "string", "description": "3-5 sentences for the radiologist."},
            "next_action": {"type": "string", "description": "The single most useful next step."},
        }, "required": ["triage_level", "summary"]}}},
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]

DX_LABEL = {
    "normal": "No acute finding", "pneumonia": "Pneumonia", "heart_failure": "Congestive heart failure",
    "copd": "COPD", "malignancy": "Suspicious pulmonary malignancy", "pneumothorax_dx": "Pneumothorax",
    "brain_tumor": "Brain tumour", "glioma": "Glioma", "meningioma": "Meningioma", "stroke": "Stroke",
    "hemorrhage_dx": "Intracranial haemorrhage", "normal_brain": "No tumour detected",
}


def _r(x: Any, n: int = 3) -> Any:
    return round(float(x), n) if isinstance(x, (int, float)) else x


def _is_brain(case: dict) -> bool:
    fb = ((case.get("fusion") or {}).get("backend") or "")
    return str(case.get("study_id", "")).startswith("STU-MR") or fb == "brain-vision-presence-head"


class AuraTools:
    """Executes tool calls against the AURA API on behalf of one agent run."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._handlers: dict[str, Callable[..., Awaitable[dict]]] = {
            "get_case_summary": self.get_case_summary,
            "add_clinical_context": self.add_clinical_context,
            "locate_findings": self.locate_findings,
            "consult_specialists": self.consult_specialists,
            "recommend_next_test": self.recommend_next_test,
            "find_similar_cases": self.find_similar_cases,
        }

    async def call(self, name: str, args: dict) -> dict:
        h = self._handlers.get(name)
        if h is None:
            raise ToolError(f"unknown tool {name!r}")
        return await h(**args)

    # ------------------------------------------------------------------ http
    async def _get(self, path: str) -> dict:
        r = await self.client.get(path)
        if r.status_code >= 400:
            raise ToolError(f"GET {path} -> HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    async def _post(self, path: str, **kw) -> dict:
        r = await self.client.post(path, **kw)
        if r.status_code >= 400:
            raise ToolError(f"POST {path} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    # ------------------------------------------------------------ analyse
    async def analyze_study(self, files: list[tuple[str, bytes]],
                            declared_modality: str | None = None) -> dict:
        """Upload the study through the modality router. Run by the controller, not the LLM."""
        params = {"declared_modality": declared_modality} if declared_modality else None
        if len(files) == 1:
            payload = {"file": (files[0][0], files[0][1])}
        else:
            payload = [("files", (n, b)) for n, b in files]
        r = await self.client.post("/v1/studies/analyze", files=payload, params=params,
                                   timeout=600)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code >= 400 or "result" not in body:
            reason = body.get("reason") or body.get("error") or r.text[:200]
            return {"ok": False, "http_status": r.status_code, "reason": reason,
                    "error": body.get("error")}
        res, routing = body["result"], body.get("routing") or {}
        return {
            "ok": True,
            "case_id": res.get("case_id"),
            "modality": routing.get("modality"),
            "engine": res.get("engine"),
            "routing_confidence": routing.get("confidence"),
            "status": res.get("status"),
            "abstained": (res.get("payload") or {}).get("abstained"),
            "analysis_seconds": (res.get("payload") or {}).get("analysis_seconds"),
        }

    # ------------------------------------------------------------ summary
    async def get_case_summary(self, case_id: str) -> dict:
        c = await self._get(f"/v1/cases/{case_id}")
        s = c.get("safety") or {}
        preds = sorted(s.get("predictions") or [], key=lambda p: -p.get("probability", 0))
        out: dict[str, Any] = {
            "case_id": case_id,
            "modality": "brain_mri" if _is_brain(c) else "chest_xray",
            "state": c.get("state"),
            "top_diagnosis": s.get("top"),
            "top_label": DX_LABEL.get(s.get("top"), s.get("top")),
            "top_probability": _r(s.get("top_probability")),
            "differential": [{"diagnosis": p["diagnosis"], "probability": _r(p["probability"])}
                             for p in preds[:4]],
            "conformal_set": s.get("conformal_set"),
            "conformal_coverage": s.get("conformal_coverage"),
            "findings": [{"finding": f["finding"], "probability": _r(f["probability"]),
                          "present": f.get("present")}
                         for f in ((c.get("vision") or {}).get("findings") or [])],
        }
        da = c.get("decision_assurance")
        if da:
            out["assurance"] = {
                "verdict": da.get("verdict"),
                "requires_human_review": da.get("requires_human_review"),
                "is_out_of_distribution": da.get("is_ood"),
                "reasons": da.get("reasons"),
                "mitigations": da.get("mitigations"),
            }
        sc = c.get("safety_controller")
        if sc:
            out["safety_state"] = sc.get("state")
        if _is_brain(c):
            vols = c.get("volumes") or {}
            out["tumour_volumes_cm3"] = {k: _r((v or {}).get("volume_mm3", 0) / 1000.0, 1)
                                         for k, v in vols.items()}
            seg_present = [f["finding"] for f in out["findings"] if f.get("present")]
            no_tumour = s.get("top") == "normal_brain"
            out["presence_head_says_tumour"] = not no_tumour
            out["segmentation_found"] = seg_present
            out["heads_disagree"] = bool(no_tumour and seg_present)
            out["abstained"] = c.get("state") == "abstained"
        imp = (c.get("report") or {}).get("impression_text")
        if imp:
            out["model_impression"] = imp.replace("### CLINICAL IMPRESSION\n", "")[:600]
        return out

    # ----------------------------------------------------- clinical context
    async def add_clinical_context(self, case_id: str, **facts: Any) -> dict:
        before = await self.get_case_summary(case_id)
        if before["modality"] != "chest_xray":
            raise ToolError("add_clinical_context only applies to chest X-ray cases; the brain "
                            "engine has no clinical-reasoning stage.")
        allowed = {"fever", "smoker", "productive_cough", "elevated_crp", "high_bnp",
                   "prior_cancer", "immunocompromised", "prior_cardiopathy", "age_band"}
        priors = {k: v for k, v in facts.items() if k in allowed and v is not None}
        if not priors:
            raise ToolError("no clinical facts supplied")
        if "productive_cough" in priors:      # the recompute endpoint calls it "cough"
            priors["cough"] = priors.pop("productive_cough")
        await self._post(f"/v1/cases/{case_id}/recompute", json={"priors": priors})
        after = await self.get_case_summary(case_id)
        b = {d["diagnosis"]: d["probability"] for d in before["differential"]}
        a = {d["diagnosis"]: d["probability"] for d in after["differential"]}
        return {
            "applied": priors,
            "top_before": {"diagnosis": before["top_diagnosis"], "probability": before["top_probability"]},
            "top_after": {"diagnosis": after["top_diagnosis"], "probability": after["top_probability"]},
            "shifts": {dx: {"before": b.get(dx), "after": a.get(dx)} for dx in sorted(set(a) | set(b))},
            "conformal_set_after": after["conformal_set"],
            "assurance_after": (after.get("assurance") or {}).get("verdict"),
        }

    # ------------------------------------------------------------ location
    async def locate_findings(self, case_id: str) -> dict:
        g = await self._get(f"/v1/cases/{case_id}/geometry")
        regions = g.get("regions") or []
        out: dict[str, Any] = {"finding": g.get("finding"), "probability": _r(g.get("probability")),
                               "method": g.get("method"), "region_count": len(regions)}
        if regions:
            r0, c0, r1, c1 = regions[0]["bbox"]
            cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
            vert = "upper" if cy < 0.4 else "lower" if cy > 0.6 else "mid"
            horiz = ("image-left (patient's right on a PA film)" if cx < 0.4 else
                     "image-right (patient's left on a PA film)" if cx > 0.6 else "central")
            out["location"] = f"{vert} zone, {horiz}"
            out["bbox_normalized"] = [_r(v) for v in (r0, c0, r1, c1)]
            out["area_fraction"] = _r((r1 - r0) * (c1 - c0))
        return out

    # ---------------------------------------------------------- specialists
    async def consult_specialists(self, case_id: str) -> dict:
        d = await self._get(f"/v1/cases/{case_id}/discussion")
        return {
            "opinions": [{"specialist": o["specialist"], "opinion": o["opinion"][:300],
                          "confidence": _r(o.get("confidence")),
                          "confidence_basis": o.get("confidence_basis")}
                         for o in d.get("opinions", [])],
            "consensus": d.get("consensus"),
        }

    # ------------------------------------------------------------ next test
    async def recommend_next_test(self, case_id: str) -> dict:
        c = await self._get(f"/v1/cases/{case_id}")
        recs = c.get("recommendations") or []
        if not recs:
            return {"recommendations": [], "note": "the engine produced no test recommendations "
                                                    "for this case"}
        recs = sorted(recs, key=lambda r: -(r.get("expected_info_gain") or 0))[:3]
        return {"recommendations": [{"test": r.get("display"),
                                     "expected_info_gain_bits": _r(r.get("expected_info_gain")),
                                     "cost_tier": r.get("cost_tier"), "risk_tier": r.get("risk_tier"),
                                     "rationale": (r.get("rationale") or "")[:200]} for r in recs]}

    # -------------------------------------------------------------- similar
    async def find_similar_cases(self, case_id: str) -> dict:
        d = await self._get(f"/v1/cases/{case_id}/similar")
        sims = d.get("similar") or []
        return {"count": len(sims), "similar": sims[:3]}
