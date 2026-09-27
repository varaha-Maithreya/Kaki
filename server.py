import asyncio
import base64
import json
import re
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.config import get_env, load_env

load_env()

MAX_TEXT_CHARS = 1000
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

pipeline = None
# The GPU can only do one reply at a time; queueing beyond this is refused instead of piling up.
_reply_slots = asyncio.Semaphore(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    from audio.pipeline import CSMPipeline  # heavy import (torch); keep out of module import time

    print("Initializing Jasmine CSMPipeline...")
    pipeline = await asyncio.to_thread(CSMPipeline, device=get_env("JASMINE_DEVICE", "cuda"))
    print("Pipeline Ready.")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "microphone=(self)"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; media-src 'self' blob:; connect-src 'self'"
    )
    return response


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    session_id: str = "default-session"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/stream_chat")
async def stream_chat(req: ChatRequest, request: Request):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready")
    if not SESSION_ID_RE.match(req.session_id):
        raise HTTPException(status_code=422, detail="Invalid session_id")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty text")
    if _reply_slots.locked():
        raise HTTPException(status_code=429, detail="Busy, try again shortly")

    cancel = threading.Event()

    async def sse_generator():
        async with _reply_slots:
            events = pipeline.stream_reply(text, req.session_id, cancel)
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
app.mount("/", StaticFiles(directory="ui", html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    # Loopback by default: the mic UI and unauthenticated API must not be exposed to the LAN.
    uvicorn.run(app, host=get_env("JASMINE_HOST", "127.0.0.1"), port=int(get_env("JASMINE_PORT", "8000")))
