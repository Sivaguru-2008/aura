"""Triage agent: policy rules and the control loop, with a scripted LLM and fake tools."""
from __future__ import annotations

import asyncio

from aura.services.triage_agent import policy
from aura.services.triage_agent.planner import facts_from_note
from aura.services.triage_agent.runner import AgentRun, TriageAgent

BRAIN_DISAGREE = {
    "case_id": "CASE-MR-5", "modality": "brain_mri", "top_diagnosis": "normal_brain",
    "top_label": "No tumour detected", "top_probability": 0.832,
    "findings": [{"finding": "mass_lesion", "probability": 0.961, "present": True},
                 {"finding": "edema", "probability": 0.944, "present": True}],
    "tumour_volumes_cm3": {"whole_tumor": 139.9, "tumor_core": 52.2, "enhancing_tumor": 26.2},
    "presence_head_says_tumour": False, "segmentation_found": ["mass_lesion", "edema"],
    "heads_disagree": True, "abstained": False,
}
CHEST = {
    "case_id": "CASE-UPLOAD-4", "modality": "chest_xray", "top_diagnosis": "heart_failure",
    "top_label": "Congestive heart failure", "top_probability": 0.634,
    "differential": [{"diagnosis": "heart_failure", "probability": 0.634},
                     {"diagnosis": "pneumonia", "probability": 0.168}],
    "conformal_set": ["pneumonia", "heart_failure", "malignancy"],
    "findings": [{"finding": "cardiomegaly", "probability": 0.445, "present": True},
                 {"finding": "pneumothorax", "probability": 0.032, "present": False}],
    "assurance": {"verdict": "REVIEW_REQUIRED", "requires_human_review": True,
                  "is_out_of_distribution": False},
    "safety_state": "WARNING",
}


# ----------------------------------------------------------------- policy
def test_brain_disagreement_is_urgent_even_though_top_dx_is_normal():
    f = policy.urgency_floor(BRAIN_DISAGREE)
    assert f["level"] == "URGENT"
    assert f["human_review_required"]


def test_present_pneumothorax_is_urgent():
    s = {**CHEST, "findings": [{"finding": "pneumothorax", "probability": 0.7, "present": True}]}
    assert policy.urgency_floor(s)["level"] == "URGENT"


def test_clean_chest_is_routine():
    s = {"modality": "chest_xray", "top_diagnosis": "normal", "top_probability": 0.9,
         "conformal_set": ["normal"], "findings": [], "assurance": {"verdict": "COMMIT"}}
    f = policy.urgency_floor(s)
    assert f["level"] == "ROUTINE" and not f["human_review_required"]


def test_grounding_flags_invented_numbers_only():
    tools = [CHEST]
    assert policy.ungrounded_numbers("Heart failure at 63% with cardiomegaly 0.445.", tools) == []
    assert policy.ungrounded_numbers("Ejection fraction is 35%.", tools) == ["35%"]


def test_note_extraction_respects_negation():
    f = facts_from_note("72-year-old, known heart failure, BNP raised, no fever, non-smoker.")
    assert f.get("high_bnp") and f.get("prior_cardiopathy") and f["age_band"] == "65+"
    assert "fever" not in f and "smoker" not in f


# ------------------------------------------------------------- the loop
class FakeTools:
    def __init__(self, summary):
        self.summary, self.calls = summary, []

    async def analyze_study(self, files, declared_modality=None):
        return {"ok": True, "case_id": self.summary["case_id"], "modality": self.summary["modality"],
                "engine": "x"}

    async def call(self, name, args):
        self.calls.append(name)
        if name == "get_case_summary":
            return self.summary
        if name == "add_clinical_context":
            return {"applied": args, "top_before": {"diagnosis": "heart_failure", "probability": 0.634},
                    "top_after": {"diagnosis": "heart_failure", "probability": 0.81}}
        return {"ok": True}


class ScriptedLLM:
    label = "scripted"

    def __init__(self, decisions):
        self.decisions = list(decisions)

    async def available(self):
        return True

    async def next(self, messages):
        tool, args = self.decisions.pop(0)
        return {"tool": tool, "args": args, "thought": ""}


def _run(summary, decisions, note=None):
    tools = FakeTools(summary)
    agent = TriageAgent(tools, llm=ScriptedLLM(decisions))
    run = AgentRun(run_id="RUN-t", created_at="now", clinical_note=note)
    asyncio.run(agent.run(run, [("x.png", b"")]))
    return run, tools


def test_policy_raises_a_model_that_under_triages():
    run, _ = _run(BRAIN_DISAGREE, [
        ("get_case_summary", {"case_id": "WRONG-ID"}),
        ("finish", {"triage_level": "ROUTINE", "summary": "Normal brain, 83% confident."}),
    ])
    assert run.status == "completed"
    assert run.triage["level"] == "URGENT" and run.triage["overridden_by_policy"]
    # the planner never picks the case: its wrong id was replaced
    assert all(s.args.get("case_id") == "CASE-MR-5" for s in run.steps if s.tool == "get_case_summary")


def test_invented_number_voids_the_model_summary():
    run, _ = _run(CHEST, [
        ("get_case_summary", {}),
        ("finish", {"triage_level": "PRIORITY", "summary": "Heart failure, ejection fraction 35%."}),
    ])
    assert run.triage["summary_source"] == "policy"
    assert "35%" in run.triage["grounding"]["ungrounded_numbers"]


def test_numbers_from_the_clinical_note_are_grounded():
    run, _ = _run(CHEST, [
        ("get_case_summary", {}),
        ("add_clinical_context", {"high_bnp": True}),
        ("finish", {"triage_level": "PRIORITY", "summary": "78-year-old; heart failure 81%."}),
    ], note="78-year-old, BNP raised.")
    assert run.triage["summary_source"] == "llm", run.triage["grounding"]


def test_finish_refused_until_note_applied():
    note = "BNP raised, known heart failure."
    run, tools = _run(CHEST, [
        ("get_case_summary", {}),
        ("finish", {"triage_level": "PRIORITY", "summary": "x"}),          # refused
        ("add_clinical_context", {"high_bnp": True, "prior_cardiopathy": True}),
        ("finish", {"triage_level": "PRIORITY", "summary": "Heart failure 81% after the note."}),
    ], note=note)
    assert "add_clinical_context" in tools.calls
    assert any(s.kind == "policy" and s.tool == "finish" for s in run.steps)
    assert run.triage["summary_source"] == "llm"


def test_llm_unavailable_falls_back_to_rule_planner():
    class Down(ScriptedLLM):
        async def available(self):
            return False
    tools = FakeTools(CHEST)
    agent = TriageAgent(tools, llm=Down([]))
    run = AgentRun(run_id="RUN-t", created_at="now", clinical_note="fever, productive cough")
    asyncio.run(agent.run(run, [("x.png", b"")]))
    assert run.status == "completed" and run.planner.startswith("rule")
    assert "add_clinical_context" in tools.calls
    assert run.triage["level"] == "PRIORITY"
