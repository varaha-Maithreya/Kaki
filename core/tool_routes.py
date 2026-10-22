"""
HTTP API for the tool layer: what Kaki can do, actions waiting for approval, and notifications.

    GET  /api/tools                         tools, MCP server status, auto-approve rules, pending actions
    GET  /api/tools/pending                 actions waiting for the person's approval
    POST /api/tools/pending/{id}/approve    run it (exactly the arguments shown), returns the result
    POST /api/tools/pending/{id}/deny       drop it
    GET  /api/notifications                 fired reminders and approved-action results (cleared on read)

Approving here is the only way a queued action runs: the approval comes from a person clicking in
the app on this machine, never from the model and never from voice. Like every /api route, these
refuse foreign Host headers and cross-origin writes (see core/settings_routes.local_only).
"""

import re

from fastapi import APIRouter, Depends, HTTPException

from core.engine import engine
from core.settings_routes import local_only

PENDING_ID_RE = re.compile(r"^[0-9a-f]{10}$")

router = APIRouter(prefix="/api", dependencies=[Depends(local_only)])


def _check_id(pending_id: str):
    if not PENDING_ID_RE.match(pending_id or ""):
        raise HTTPException(status_code=422, detail="Invalid request id")


@router.get("/tools")
def list_tools():
    return engine.tool_status()


@router.get("/tools/pending")
def pending():
    return {"pending": [a.public() for a in engine.approvals.pending()]}


@router.post("/tools/pending/{pending_id}/approve")
def approve(pending_id: str):
    _check_id(pending_id)
    result = engine.approve(pending_id)
    if not result.tool:
        raise HTTPException(status_code=404, detail=result.content)
    return {"ok": result.ok, "tool": result.tool, "result": result.content[:4000]}


@router.post("/tools/pending/{pending_id}/deny")
def deny(pending_id: str):
    _check_id(pending_id)
    if not engine.deny(pending_id):
        raise HTTPException(status_code=404, detail="That request has expired or was already handled.")
    return {"ok": True}


@router.get("/notifications")
def notifications():
    return {"notifications": engine.take_notifications()}
