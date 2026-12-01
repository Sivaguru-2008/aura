"""Triage agent API.

POST /v1/agent/runs           upload a study (+ optional clinical note) → starts a run
GET  /v1/agent/runs/{run_id}  the run's live trace and, when done, its triage decision
GET  /v1/agent/runs           recent runs

The agent calls this same app in-process through ``httpx.ASGITransport`` with the
caller's own credentials, so it passes through the same authentication, upload
validation and audit logging as any other client.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from aura.common.config import DB_PATH, get_settings
from aura.services.triage_agent import AuraTools, RunStore, TriageAgent

router = APIRouter()
_store: RunStore | None = None
_tasks: set[asyncio.Task] = set()
MAX_FILES = 4


def runs() -> RunStore:
    global _store
    if _store is None:
        _store = RunStore(Path(DB_PATH).parent / "agent_runs")
    return _store


def _forwarded_headers(request: Request) -> dict[str, str]:
    h = {}
    for k in ("authorization", "cookie", "x-aura-token"):
        if k in request.headers:
            h[k] = request.headers[k]
    return h


@router.post("/v1/agent/runs", status_code=202)
async def start_run(request: Request,
                    files: list[UploadFile] = File(...),
                    clinical_note: str | None = Form(None),
                    declared_modality: str | None = Form(None)):
    from ..security import read_capped, validate_upload_name

    if not files or len(files) > MAX_FILES:
        raise HTTPException(400, f"upload 1 to {MAX_FILES} files (one radiograph, or the four "
                                 "MRI sequences)")
    if declared_modality not in (None, "", "chest_xray", "brain_mri"):
        raise HTTPException(400, "declared_modality must be chest_xray or brain_mri")
    max_bytes = int(get_settings().max_upload_mb * 1024 * 1024)
    payload: list[tuple[str, bytes]] = []
    for f in files:
        validate_upload_name(f.filename, f.content_type)
        payload.append((f.filename or "upload", await read_capped(f, max_bytes)))
    note = (clinical_note or "").strip()[:2000] or None
    if declared_modality in (None, "") and len(payload) > 1:
        declared_modality = "brain_mri"          # multi-file NIfTI cannot be pixel-detected

    store = runs()
    run = store.new([n for n, _ in payload], note)
    store.save(run)

    app = request.app
    headers = _forwarded_headers(request)

    async def _go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://aura.local",
                                     headers=headers, timeout=600) as client:
            agent = TriageAgent(AuraTools(client), on_update=store.save)
            await agent.run(run, payload, declared_modality or None)
        try:
            from ..app import store as case_store
            case_store().audit("agent.triage", "case", run.case_id or run.run_id,
                               actor="aura-triage-agent",
                               detail={"run_id": run.run_id, "status": run.status,
                                       "planner": run.planner,
                                       "level": (run.triage or {}).get("level"),
                                       "llm_level": (run.triage or {}).get("llm_level"),
                                       "summary_source": (run.triage or {}).get("summary_source")})
        except Exception as e:                     # noqa: BLE001
            print(f"[agent] audit write failed for {run.run_id}: {e!r}")

    task = asyncio.create_task(_go())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"run_id": run.run_id, "status": run.status}


@router.get("/v1/agent/runs/{run_id}")
def get_run(run_id: str):
    if not run_id.startswith("RUN-") or not run_id[4:].isalnum():
        raise HTTPException(404, "run not found")
    d = runs().get(run_id)
    if d is None:
        raise HTTPException(404, "run not found")
    return d


@router.get("/v1/agent/runs")
def list_runs(limit: int = 30):
    return {"runs": runs().list(min(max(limit, 1), 200))}
