"""
HTTP + SSE API behind Kaki Mission Control (/dashboard.html):

    GET  /api/mission/state                 full live snapshot (emotion, drives, browser, terminals, events, convs)
    GET  /api/mission/stream                live SSE stream of tool, terminal, browser, and conversation events
    GET  /api/mission/browser/frame         latest JPEG viewport frame from Kaki's Playwright browser
    POST /api/mission/browser/close         close the active browser session cleanly
    GET  /api/mission/terminals             list running and recent laptop_shell runs
    POST /api/mission/terminals/{id}/kill   terminate a running laptop_shell process group
    GET  /api/mission/conversations         today's persisted conversations
"""

import asyncio
import datetime
import json
import queue
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from core.engine import engine
from core.settings_routes import local_only
from core.telemetry import telemetry

router = APIRouter(prefix="/api/mission", dependencies=[Depends(local_only)])


def _compute_usage(inner_obj) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "calls_today": 0,
        "tokens_today": 0,
        "tokens_in_today": 0,
        "tokens_out_today": 0,
        "tts_seconds_today": 0.0,
        "usd_today": 0.0,
        "tokens_per_day": None,
        "usd_per_day": None,
        "pressure": 0.0,
        "calls_7d": 0,
        "tokens_7d": 0,
        "usd_7d": 0.0,
    }
    if inner_obj is None:
        return out
    try:
        drives = inner_obj.drives
        budget = drives.budget()
        out["tokens_per_day"] = budget.tokens_per_day
        out["usd_per_day"] = budget.usd_per_day
        out["pressure"] = round(float(drives.pressure()), 3)
        meter = drives.meter
        with meter._lock:
            events = list(meter.events)
        midnight = datetime.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        today = [e for e in events if e[0] >= midnight]
        tin = sum(float(e[2]) for e in today)
        tout = sum(float(e[3]) for e in today)
        tok = sum(float(e[1]) for e in today)
        tts = sum(float(e[4]) for e in today)
        usd = tin / 1000.0 * float(budget.usd_per_1k_input) + tout / 1000.0 * float(budget.usd_per_1k_output)

        tin7 = sum(float(e[2]) for e in events)
        tout7 = sum(float(e[3]) for e in events)
        tok7 = sum(float(e[1]) for e in events)
        usd7 = tin7 / 1000.0 * float(budget.usd_per_1k_input) + tout7 / 1000.0 * float(budget.usd_per_1k_output)

        out.update(
            {
                "calls_today": len(today),
                "tokens_today": round(tok),
                "tokens_in_today": round(tin),
                "tokens_out_today": round(tout),
                "tts_seconds_today": round(tts, 1),
                "usd_today": round(usd, 4),
                "calls_7d": len(events),
                "tokens_7d": round(tok7),
                "usd_7d": round(usd7, 4),
            }
        )
    except Exception:
        pass
    return out


def _emotion_snapshot() -> Dict[str, Any]:
    affect: Dict[str, Any] = {"valence": 0.1, "arousal": -0.2, "anticipation": 0.0}
    emotions: Dict[str, float] = {}
    personality: Dict[str, float] = {"extraversion": 0.5, "neuroticism": 0.5}
    inner: Dict[str, Any] = {}
    urges = []
    usage: Dict[str, Any] = _compute_usage(None)
    memory_count = 0

    try:
        engine._affect()
    except Exception:
        pass

    body = getattr(engine, "_body", None)
    if body is not None:
        try:
            raw = body.get_affect() or {}
            affect["valence"] = round(float(raw.get("valence", 0.1)), 3)
            affect["arousal"] = round(float(raw.get("arousal", -0.2)), 3)
            if hasattr(body, "_anticipation_now"):
                affect["anticipation"] = round(float(body._anticipation_now()), 3)
        except Exception:
            pass

    mind = getattr(engine, "_mind", None)
    if mind is not None:
        try:
            raw_em = mind.get_active_emotions() or {}
            emotions = {k: round(float(v), 3) for k, v in raw_em.items()}
            p = getattr(mind, "personality", None)
            if p is not None:
                personality = {
                    "extraversion": round(float(getattr(p, "extraversion", 0.5)), 2),
                    "neuroticism": round(float(getattr(p, "neuroticism", 0.5)), 2),
                }
        except Exception:
            pass

    try:
        inner_obj = engine.inner_life()
        if inner_obj is not None:
            inner = inner_obj.snapshot() or {}
            urges = list(inner_obj.urges() or [])
            usage = _compute_usage(inner_obj)
    except Exception:
        inner = {}
        urges = []

    hook = getattr(engine, "_memory_hook", None)
    if hook is None:
        try:
            hook = engine.memory_hook()
        except Exception:
            hook = None
    if hook is not None:
        try:
            mem = getattr(hook, "memory", None)
            if mem is not None and hasattr(mem, "traces"):
                memory_count = len(mem.traces)
            elif hasattr(hook, "traces"):
                memory_count = len(hook.traces)
        except Exception:
            memory_count = 0

    return {
        "affect": affect,
        "emotions": emotions,
        "personality": personality,
        "inner": inner,
        "urges": urges,
        "usage": usage,
        "memory_count": memory_count,
    }


def _source_label(session_id: str) -> str:
    sid = str(session_id or "")
    if sid == "dashboard" or sid.startswith("dash_"):
        return "Laptop"
    if len(sid) == 32 and all(c in "0123456789abcdefABCDEF" for c in sid):
        return "Phone"
    return "Web"


def _attach_sources(rows):
    return [dict(r, source=_source_label(r.get("session_id", ""))) for r in (rows or ())]


@router.get("/state")
def mission_state():
    from core import identity
    from tools.browser import laptop_browser
    from tools.laptop import laptop_processes
    from tools.phone import phone_bridge

    _, browser_meta = laptop_browser.get_live_frame(refresh=False)
    return {
        "agent_name": identity.get_agent_name(),
        "date": datetime.datetime.now().strftime("%Y-%m-%d"),
        "status": engine.status(),
        "phone": phone_bridge.status(),
        "emotion": _emotion_snapshot(),
        "browser": browser_meta,
        "terminals": laptop_processes.list_all(),
        "events": telemetry.recent_events(60),
        "conversations": _attach_sources(telemetry.conversations_today(80)),
    }


@router.get("/stream")
async def mission_stream(request: Request):
    sub = telemetry.subscribe()

    async def event_gen():
        try:
            yield f"data: {json.dumps({'kind': 'hello', 'ts': datetime.datetime.now().timestamp()})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.to_thread(sub.get, True, 10.0)
                    yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            raise
        finally:
            telemetry.unsubscribe(sub)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/browser/frame")
def mission_browser_frame(refresh: int = 0):
    from tools.browser import laptop_browser

    frame, meta = laptop_browser.get_live_frame(refresh=bool(refresh))
    if not frame:
        return Response(status_code=204)
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Browser-URL": (meta.get("url") or "")[:200],
        },
    )


@router.post("/browser/close")
async def mission_browser_close():
    from tools.browser import laptop_browser

    msg = await asyncio.to_thread(laptop_browser.close)
    return {"ok": True, "message": msg}


@router.post("/browser/click")
async def mission_browser_click(request: Request):
    from tools.browser import laptop_browser
    from tools.registry import ToolError

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(body, dict) or "x" not in body or "y" not in body:
        raise HTTPException(status_code=400, detail="x and y coordinates are required")
    try:
        x = float(body["x"])
        y = float(body["y"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="x and y must be numbers")
    try:
        meta = await asyncio.to_thread(laptop_browser.human_click, x, y)
    except ToolError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "browser": meta}


@router.post("/browser/type")
async def mission_browser_type(request: Request):
    from tools.browser import laptop_browser
    from tools.registry import ToolError

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object expected")
    text = str(body.get("text") or "")
    submit = bool(body.get("submit", False))
    key = str(body.get("key") or "")
    try:
        meta = await asyncio.to_thread(laptop_browser.human_type, text, submit, key)
    except ToolError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "browser": meta}


@router.get("/terminals")
def mission_terminals():
    from tools.laptop import laptop_processes

    return {"terminals": laptop_processes.list_all()}


@router.post("/terminals/{proc_id}/kill")
def mission_terminal_kill(proc_id: str):
    from tools.laptop import laptop_processes

    res = laptop_processes.kill(proc_id)
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=res.get("error", "Process not found"))
    return res


@router.get("/conversations")
def mission_conversations():
    return {
        "date": datetime.datetime.now().strftime("%Y-%m-%d"),
        "conversations": _attach_sources(telemetry.conversations_today(100)),
    }


@router.post("/chat/reset")
def mission_chat_reset():
    brain = getattr(engine, "brain", None)
    if brain is not None and hasattr(brain, "reset_owner_session"):
        brain.reset_owner_session()
    telemetry.emit("chat_reset")
    return {"ok": True}


# Mounted separately at /api/agenos (protected by local_only) so phone/laptop reach AgenOS via Kaki.
agenos_router = APIRouter(prefix="/api/agenos", dependencies=[Depends(local_only)])


@agenos_router.api_route("/{subpath:path}", methods=["GET", "POST"])
async def agenos_proxy(subpath: str, request: Request):
    from tools.agenos import agenos_request
    from tools.registry import ToolError

    clean = (subpath or "").strip().lstrip("/")
    if not clean or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid AgenOS path")
    body = None
    if request.method == "POST":
        try:
            body = await request.json()
        except Exception:
            body = {}
    # Allow explicit unauthenticated testing against /gate/probe to demonstrate Horizon silent drops.
    inject_horizon = clean != "gate/probe"
    try:
        code, data = await asyncio.to_thread(
            agenos_request, request.method, "/" + clean, body, inject_horizon, 10.0
        )
    except ToolError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=code, content=data)
