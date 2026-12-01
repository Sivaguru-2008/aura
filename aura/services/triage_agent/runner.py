"""The agent loop: analyse → plan/act until finish → policy checks → triage decision."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import policy
from .planner import SYSTEM_PROMPT, LLMPlanner, PlannerUnavailable, RulePlanner
from .tools import TOOL_NAMES, AuraTools, ToolError

MAX_STEPS = 9


@dataclass
class Step:
    index: int
    kind: str                     # analyze | tool | finish | policy | planner
    decided_by: str               # controller | llm | rule | policy
    tool: str | None = None
    args: dict = field(default_factory=dict)
    thought: str = ""
    result: Any = None
    error: str | None = None
    ms: float = 0.0


@dataclass
class AgentRun:
    run_id: str
    created_at: str
    status: str = "running"       # running | completed | failed
    filenames: list[str] = field(default_factory=list)
    clinical_note: str | None = None
    case_id: str | None = None
    modality: str | None = None
    planner: str = ""
    steps: list[Step] = field(default_factory=list)
    triage: dict | None = None
    error: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class RunStore:
    """In-memory index of runs, persisted one JSON file per run."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._runs: dict[str, AgentRun] = {}

    def new(self, filenames: list[str], note: str | None) -> AgentRun:
        run = AgentRun(run_id="RUN-" + uuid.uuid4().hex[:10],
                       created_at=datetime.now(timezone.utc).isoformat(),
                       filenames=filenames, clinical_note=note)
        self._runs[run.run_id] = run
        return run

    def save(self, run: AgentRun) -> None:
        (self.root / f"{run.run_id}.json").write_text(json.dumps(run.to_dict(), default=str),
                                                     encoding="utf-8")

    def get(self, run_id: str) -> dict | None:
        if run_id in self._runs:
            return self._runs[run_id].to_dict()
        p = self.root / f"{run_id}.json"
        if p.exists() and p.parent == self.root:
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def list(self, limit: int = 30) -> list[dict]:
        files = sorted(self.root.glob("RUN-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in files[:limit]:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append({k: d.get(k) for k in ("run_id", "created_at", "status", "case_id",
                                               "modality", "planner", "filenames")}
                       | {"triage_level": (d.get("triage") or {}).get("level")})
        return out


class TriageAgent:
    def __init__(self, tools: AuraTools, llm: LLMPlanner | None = None,
                 rule: RulePlanner | None = None, on_update=None):
        self.tools = tools
        self.llm = llm if llm is not None else LLMPlanner()
        self.rule = rule or RulePlanner()
        self.on_update = on_update or (lambda run: None)

    # ---------------------------------------------------------------- helpers
    def _add(self, run: AgentRun, **kw) -> Step:
        st = Step(index=len(run.steps) + 1, **kw)
        run.steps.append(st)
        self.on_update(run)
        return st

    async def _exec(self, run: AgentRun, tool: str, args: dict, decided_by: str,
                    thought: str = "") -> Step:
        args = dict(args or {})
        if tool != "finish":
            args["case_id"] = run.case_id        # the planner never chooses which case
        t0 = time.perf_counter()
        st = self._add(run, kind="tool" if decided_by != "policy" else "policy",
                       decided_by=decided_by, tool=tool, args=args, thought=thought)
        try:
            st.result = await self.tools.call(tool, args)
        except ToolError as e:
            st.error = str(e)
        except Exception as e:                    # noqa: BLE001
            st.error = f"{type(e).__name__}: {e}"
        st.ms = round((time.perf_counter() - t0) * 1000, 1)
        self.on_update(run)
        return st

    def _done(self, run: AgentRun) -> set[str]:
        return {s.tool for s in run.steps if s.tool and s.result is not None and not s.error}

    def _results(self, run: AgentRun) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s in run.steps:
            if s.tool and s.result is not None and not s.error:
                out[s.tool] = s.result
        return out

    # ------------------------------------------------------------------- run
    async def run(self, run: AgentRun, files: list[tuple[str, bytes]],
                  declared_modality: str | None = None) -> AgentRun:
        try:
            await self._run(run, files, declared_modality)
        except Exception as e:                    # noqa: BLE001
            run.status, run.error = "failed", f"{type(e).__name__}: {e}"
        run.finished_at = datetime.now(timezone.utc).isoformat()
        self.on_update(run)
        return run

    async def _run(self, run: AgentRun, files, declared_modality) -> None:
        t0 = time.perf_counter()
        st = self._add(run, kind="analyze", decided_by="controller", tool="analyze_study",
                       args={"files": [n for n, _ in files],
                             "declared_modality": declared_modality},
                       thought="Route the upload to the right imaging engine and analyse it.")
        st.result = await self.tools.analyze_study(files, declared_modality)
        st.ms = round((time.perf_counter() - t0) * 1000, 1)
        if not st.result.get("ok"):
            st.error = st.result.get("reason") or "analysis failed"
            run.status = "completed"
            run.triage = {
                "level": "PRIORITY", "llm_level": None,
                "floor": {"level": "PRIORITY", "human_review_required": True,
                          "reasons": [f"PRIORITY: AURA could not analyse this upload ({st.error}); "
                                      "a human must look at it"]},
                "human_review_required": True,
                "summary": f"AURA rejected or could not analyse the upload: {st.error}. "
                           "No automated reading exists for this study.",
                "summary_source": "policy", "next_action": "Manual review of the upload.",
                "grounding": {"checked": False},
            }
            return
        run.case_id, run.modality = st.result["case_id"], st.result.get("modality")
        self.on_update(run)

        use_llm = await self.llm.available()
        run.planner = self.llm.label if use_llm else self.rule.label
        self._add(run, kind="planner", decided_by="controller",
                  thought=(f"Planner: {run.planner}." if use_llm else
                           "Local LLM unavailable — using the rule-based planner."))

        llm_finish: dict | None = None
        if use_llm:
            llm_finish = await self._llm_loop(run)
            if llm_finish is None:
                run.planner += " → rule fallback"
        if llm_finish is None:
            await self._rule_loop(run)

        # Policy: required steps the planner skipped.
        summary0 = self._results(run).get("get_case_summary")
        for tool, why in policy.required_steps(summary0, bool(run.clinical_note)):
            if tool not in self._done(run):
                args = {}
                if tool == "add_clinical_context":
                    from .planner import facts_from_note
                    args = facts_from_note(run.clinical_note or "")
                    if not args:
                        continue
                await self._exec(run, tool, args, "policy", thought=f"Required: {why}.")

        await self._finalize(run, llm_finish)
        run.status = "completed"

    # -------------------------------------------------------------- LLM loop
    async def _llm_loop(self, run: AgentRun) -> dict | None:
        note = run.clinical_note or "(none)"
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Case {run.case_id} ({run.modality}) has been analysed.\n"
                                        f"Clinical note: {note}\nInvestigate and triage it."},
        ]
        nudged = finish_retry = False
        seen: set[str] = set()
        for _ in range(MAX_STEPS):
            try:
                d = await self.llm.next(messages)
            except PlannerUnavailable as e:
                self._add(run, kind="planner", decided_by="controller",
                          error=str(e), thought="LLM call failed — switching to the rule planner.")
                return None
            tool, args, thought = d["tool"], d["args"] or {}, d.get("thought", "")
            if tool is None:
                if nudged:
                    self._add(run, kind="planner", decided_by="controller",
                              thought="LLM stopped calling tools — switching to the rule planner.")
                    return None
                nudged = True
                messages += [{"role": "assistant", "content": thought},
                             {"role": "user", "content": "Call one of your tools, or finish."}]
                continue
            if tool not in TOOL_NAMES:
                messages += [{"role": "assistant", "content": thought},
                             {"role": "user", "content": f"There is no tool called {tool}."}]
                continue
            if tool == "finish":
                missing = [t for t, _ in policy.required_steps(
                    self._results(run).get("get_case_summary"), bool(run.clinical_note))
                    if t not in self._done(run)]
                if missing and not finish_retry:
                    finish_retry = True
                    self._add(run, kind="policy", decided_by="policy", tool="finish",
                              args=args, thought=f"Finish refused: {', '.join(missing)} not run yet.")
                    messages += [{"role": "assistant", "content": thought,
                                  "tool_calls": [{"function": {"name": tool, "arguments": args}}]},
                                 {"role": "tool", "tool_name": "finish",
                                  "content": f"Refused: you must call {', '.join(missing)} first."}]
                    continue
                self._add(run, kind="finish", decided_by="llm", tool="finish", args=args,
                          thought=thought)
                return args
            key = tool + json.dumps(args, sort_keys=True)
            if key in seen:
                messages += [{"role": "assistant", "content": thought,
                              "tool_calls": [{"function": {"name": tool, "arguments": args}}]},
                             {"role": "tool", "tool_name": tool,
                              "content": "Already done — the result is above. Choose another "
                                         "tool or finish."}]
                continue
            seen.add(key)
            st = await self._exec(run, tool, args, "llm", thought=thought)
            content = json.dumps(st.result, default=str) if st.error is None else f"ERROR: {st.error}"
            messages += [{"role": "assistant", "content": thought,
                          "tool_calls": [{"function": {"name": tool, "arguments": st.args}}]},
                         {"role": "tool", "tool_name": tool, "content": content[:6000]}]
        self._add(run, kind="planner", decided_by="controller",
                  thought=f"Step budget ({MAX_STEPS}) reached without finish.")
        return {}

    # ------------------------------------------------------------- rule loop
    async def _rule_loop(self, run: AgentRun) -> None:
        for _ in range(MAX_STEPS):
            attempted = {s.tool for s in run.steps if s.tool}   # a failed tool is not retried
            d = self.rule.plan(run.case_id, run.modality, run.clinical_note, attempted)
            if d["tool"] == "finish":
                return
            st = await self._exec(run, d["tool"], d["args"], "rule", thought=d["thought"])
            if st.error and d["tool"] == "get_case_summary":
                raise RuntimeError(f"case summary unavailable: {st.error}")

    # -------------------------------------------------------------- finalize
    async def _finalize(self, run: AgentRun, llm_finish: dict | None) -> None:
        # Re-read the case: clinical context may have changed it since the first summary.
        fresh = await self._exec(run, "get_case_summary", {}, "policy",
                                 thought="Final check: re-read the case before deciding urgency.")
        if fresh.error:
            raise RuntimeError(f"final case read failed: {fresh.error}")
        summary = fresh.result
        floor = policy.urgency_floor(summary)
        results = self._results(run)

        llm_level = (llm_finish or {}).get("triage_level")
        llm_level = llm_level if llm_level in policy.LEVELS else None
        level = policy.level_max(llm_level or "ROUTINE", floor["level"])

        text = ((llm_finish or {}).get("summary") or "").strip()
        # Numbers may come from a tool result or from the clinician's own note (an age, a
        # lab value) — nowhere else.
        tool_outputs = [s.result for s in run.steps if s.result is not None]
        if run.clinical_note:
            tool_outputs.append(run.clinical_note)
        grounding: dict[str, Any] = {"checked": bool(text)}
        source = "llm"
        if text:
            bad = policy.ungrounded_numbers(text, tool_outputs)
            grounding["ungrounded_numbers"] = bad
            if bad:
                source = "policy"
                text = policy.deterministic_summary(summary, floor, results)
                grounding["action"] = "planner summary replaced: it contained numbers no tool returned"
        else:
            source = "policy"
            text = policy.deterministic_summary(summary, floor, results)

        next_action = ((llm_finish or {}).get("next_action") or "").strip()
        if not next_action:
            recs = (results.get("recommend_next_test") or {}).get("recommendations") or []
            next_action = (recs[0]["test"] if recs else
                           "Radiologist read" if floor["human_review_required"] else "")

        overridden = llm_level is not None and level != llm_level
        run.triage = {
            "level": level,
            "llm_level": llm_level,
            "floor": floor,
            "overridden_by_policy": overridden,
            "human_review_required": floor["human_review_required"],
            "summary": text,
            "summary_source": source,
            "next_action": next_action,
            "grounding": grounding,
            "case_id": run.case_id,
            "top_diagnosis": summary.get("top_diagnosis"),
            "top_probability": summary.get("top_probability"),
        }
        self._add(run, kind="policy", decided_by="policy", tool="triage_decision",
                  thought=(f"Policy raised {llm_level} → {level}." if overridden else
                           f"Triage {level}."),
                  result={"level": level, "floor": floor["level"], "llm_level": llm_level})


async def run_in_background(agent: TriageAgent, run: AgentRun, files, declared_modality):
    return asyncio.create_task(agent.run(run, files, declared_modality))
