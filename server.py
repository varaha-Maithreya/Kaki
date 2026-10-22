import asyncio
import base64
import json
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import plugins
from core.config import get_env, load_env
from core.engine import engine
from core.people import SESSION_ID_RE, PersonError  # noqa: F401  (SESSION_ID_RE stays importable from here)
from core.settings_routes import router as settings_router, untrusted_reason

load_env()

MAX_TEXT_CHARS = 1000

# The GPU can only do one reply at a time; queueing beyond this is refused instead of piling up.
_reply_slots = asyncio.Semaphore(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Starts the brain immediately and the voice model in the background, so the server (and the
    # GUI) come up instantly instead of blocking on a multi-GB model load. core/engine.py owns
    # everything that can change live from Settings: which brain answers, and where the voice runs.
    print("Starting Kaki...")
    engine.start()
    print(f"Ready. Brain: {engine.settings.brain_provider or '(not configured)'} - "
          f"Voice: {engine.settings.voice['mode']}")
    yield
    engine.shutdown()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

# Pages may embed only what the optional enterprise package declares (its CRM app); nothing otherwise.
_FRAME_SRC = " ".join(plugins.frame_sources()) or "'none'"


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "microphone=(self)"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; media-src 'self' blob:; connect-src 'self'; "
        f"frame-src {_FRAME_SRC}"
    )
    return response


@app.middleware("http")
async def local_only_guard(request: Request, call_next):
    """
    The API has no login (it binds to loopback by default), so it must not trust a Host header
    that could route here via DNS rebinding, nor a write request whose Origin says another site.
    Static files (the UI itself) are exempt: a fresh tab has no meaningful Origin to check yet.
    """
    if request.url.path.startswith("/api/"):
        reason = untrusted_reason(request)
        if reason:
            return JSONResponse({"detail": reason}, status_code=403)
    return await call_next(request)


app.include_router(settings_router)

from core.people_routes import router as people_router  # noqa: E402
app.include_router(people_router)

# Optional routers other components add without touching this file: each is mounted if present,
# so a public clone without that component still starts cleanly.
for _module, _attr in (
    ("core.persona_routes", "router"),   # Voice Studio: persona + voice cloning
    ("core.chat_routes", "router"),      # Text chat channel (no TTS)
    ("core.tool_routes", "router"),      # Tool layer: approvals for actions, notifications
):
    try:
        _mod = __import__(_module, fromlist=[_attr])
        app.include_router(getattr(_mod, _attr))
    except ImportError:
        pass


class ChatRequest(BaseModel):
    """
    text, and which conversation it belongs to. Without person fields this is the owner talking (the
    personal-assistant setup, unchanged). A server that fronts many people sends who the caller is, as
    verified by the integrator: either `contact` ({"phone"|"email"|"customer_id": ..., "name": ...}) or the
    opaque `person_id` of someone created earlier. Both need the X-Kaki-Integrator-Key header. The
    session belongs to that person from then on. See core/people.py.
    """
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    session_id: Optional[str] = Field(default=None, max_length=64)
    person_id: Optional[str] = Field(default=None, max_length=64)
    contact: Optional[dict] = None


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/stream_chat")
async def stream_chat(req: ChatRequest, request: Request):
    try:
        person, session_id = engine.people.authorize(request.headers, person_id=req.person_id,
                                                     contact=req.contact, session_id=req.session_id)
    except PersonError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty text")
    pipeline = engine.pipeline
    if pipeline.brain is None:
        detail = engine.brain_error[0] if engine.brain_error else "No brain is configured yet"
        raise HTTPException(status_code=503, detail=detail)
    if _reply_slots.locked():
        raise HTTPException(status_code=429, detail="Busy, try again shortly")

    cancel = threading.Event()

    async def sse_generator():
        async with _reply_slots:
            events = pipeline.stream_reply(text, session_id, cancel)
            try:
                async for ev in events:
                    if await request.is_disconnected():
                        break
                    if ev["type"] == "audio":
                        yield _sse({
                            "type": "audio",
                            "sample_rate": ev["sample_rate"],
                            "pcm": base64.b64encode(ev["pcm"]).decode("ascii"),
                        })
                    else:
                        yield _sse(ev)
                yield _sse({"type": "done"})
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # Log details server-side only; don't leak internals to the client.
                print(f"[stream_chat] error: {e!r}")
                yield _sse({"type": "error", "message": "Generation failed"})
            finally:
                cancel.set()
                await events.aclose()

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static UI only. Generated audio is streamed inline; nothing is written to a public directory.
# Kept last: it mounts "/" and would otherwise shadow any router registered after it.
app.mount("/", StaticFiles(directory="ui", html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    # Loopback by default: the mic UI and unauthenticated API must not be exposed to the LAN.
    uvicorn.run(app, host=get_env("KAKI_HOST", "127.0.0.1"), port=int(get_env("KAKI_PORT", "8000")))
