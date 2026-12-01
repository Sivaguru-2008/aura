"""Planners: the local LLM (Ollama tool calling) and a fixed rule-based fallback.

Both return one decision at a time: ``{"tool": name, "args": {...}, "thought": str}``.
The rule planner exists so a run never fails because the LLM is unavailable; a run
records which planner made each decision.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .tools import TOOL_SPECS

OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
AGENT_MODEL = os.environ.get("AURA_AGENT_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = """You are the AURA Triage Agent, working for a hospital radiology department.
A study has been uploaded and analysed by AURA's validated imaging models. Your job is to
investigate the case with your tools and then place it on the radiologist's worklist at the
right urgency with a short, factual summary.

Rules:
- Call get_case_summary first.
- If a clinical note is given and the study is a chest X-ray, call add_clinical_context with
  ONLY the facts the note states.
- Use the other tools when they would change or support the triage decision.
- You never diagnose on your own and never sign anything; a radiologist reads every case.
- Every number you write must be copied from a tool result. Do not estimate.
- Finish by calling finish(triage_level, summary, next_action). Be concise (3-5 sentences).
"""


class PlannerUnavailable(Exception):
    pass


class LLMPlanner:
    name = "llm"

    def __init__(self, model: str = AGENT_MODEL, base_url: str = OLLAMA_BASE,
                 timeout: float = 120.0):
        self.model, self.base_url, self.timeout = model, base_url, timeout
        self.label = f"{model} (local, Ollama)"

    async def available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                r = await c.get(f"{self.base_url}/api/tags")
                names = [m.get("name", "") for m in r.json().get("models", [])]
                return any(n == self.model or n.startswith(self.model + ":") for n in names)
        except Exception:
            return False

    async def next(self, messages: list[dict]) -> dict:
        payload = {"model": self.model, "messages": messages, "tools": TOOL_SPECS,
                   "stream": False, "options": {"temperature": 0.1, "num_ctx": 8192}}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.post(f"{self.base_url}/api/chat", json=payload)
                r.raise_for_status()
                msg = r.json().get("message", {})
        except Exception as e:                                  # noqa: BLE001
            raise PlannerUnavailable(f"{type(e).__name__}: {e}") from e
        calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()
        if not calls:
            calls = _calls_from_text(content)
        if not calls:
            return {"tool": None, "args": {}, "thought": content, "raw": msg}
        fn = calls[0].get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        return {"tool": fn.get("name"), "args": args, "thought": content, "raw": msg}


def _calls_from_text(text: str) -> list[dict]:
    """Small models sometimes print the call as JSON instead of using tool_calls."""
    m = re.search(r"\{.*\"name\"\s*:\s*\"(\w+)\".*\}", text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
        return [{"function": {"name": obj["name"], "arguments": obj.get("arguments", {})}}]
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Rule planner
# --------------------------------------------------------------------------- #
_NOTE_RULES: list[tuple[str, str]] = [
    (r"\bfebrile\b|\bfever\b|\bpyrexi", "fever"),
    (r"\bsmok", "smoker"),
    (r"productive cough|\bsputum\b", "productive_cough"),
    (r"\bcrp\b.*(raised|high|elevated|↑)|(raised|high|elevated) crp", "elevated_crp"),
    (r"\bbnp\b.*(raised|high|elevated|↑)|(raised|high|elevated) (nt-pro)?bnp", "high_bnp"),
    (r"history of (\w+ )?cancer|prior (\w+ )?cancer|\bcarcinoma\b|\bmalignancy\b", "prior_cancer"),
    (r"immunocompromis|immunosuppress|chemotherapy|\bhiv\b|transplant", "immunocompromised"),
    (r"heart failure|\bchf\b|cardiomyopathy|known cardiac", "prior_cardiopathy"),
]


def facts_from_note(note: str) -> dict[str, Any]:
    """Keyword extraction used only by the rule planner. Negations ("no fever",
    "non-smoker") are not set — an unstated fact is left unset, never set False."""
    t = note.lower()
    facts: dict[str, Any] = {}
    for pat, key in _NOTE_RULES:
        for m in re.finditer(pat, t):
            pre = t[max(0, m.start() - 12):m.start()]
            if re.search(r"\b(no|non|denies|without|not)\b[\s-]*$", pre) or "non-" in pre[-5:]:
                continue
            facts[key] = True
            break
    age = re.search(r"\b(\d{2})\s*(?:y(?:ears?)?(?:/o|o| old)?|-year-old|yo)\b", t)
    if age:
        a = int(age.group(1))
        facts["age_band"] = "65+" if a >= 65 else "40-65" if a >= 40 else "18-40"
    return facts


class RulePlanner:
    """Fixed investigation order. Used when the LLM is unavailable or misbehaves."""
    name = "rule"
    label = "rule-based fallback planner"

    def plan(self, case_id: str, modality: str | None, note: str | None,
             done: set[str]) -> dict:
        chest = modality != "brain_mri"
        order: list[tuple[str, dict]] = [("get_case_summary", {"case_id": case_id})]
        if chest and note:
            f = facts_from_note(note)
            if f:
                order.append(("add_clinical_context", {"case_id": case_id, **f}))
        if chest:
            order.append(("locate_findings", {"case_id": case_id}))
        order += [("consult_specialists", {"case_id": case_id}),
                  ("recommend_next_test", {"case_id": case_id})]
        for tool, args in order:
            if tool not in done:
                return {"tool": tool, "args": args, "thought": f"Fixed plan: {tool}."}
        return {"tool": "finish", "args": {}, "thought": "Fixed plan complete."}
