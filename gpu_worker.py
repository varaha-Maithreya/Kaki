"""
Kaki GPU worker: runs the CSM-1B voice model on any NVIDIA GPU and streams speech over HTTP.

Put it wherever the GPU is (a cloud GPU on RunPod / Vast.ai / Lambda, a gaming PC, a home server),
then paste the address and token it prints into Kaki > Settings > Voice > Cloud GPU. The app itself
can then run on any laptop, even one without a GPU.

    python gpu_worker.py                  # 0.0.0.0:8001, prints the address + token to paste
    bash scripts/start_worker.sh          # same, but installs everything first (fresh cloud box)

Environment:
    KAKI_WORKER_TOKEN   shared secret; generated and saved to .worker_token when unset
    KAKI_WORKER_HOST    default 0.0.0.0     KAKI_WORKER_PORT  default 8001
    KAKI_DEVICE         cuda / mps / cpu (auto-detected: NVIDIA GPU > Apple Silicon > CPU)
    HF_TOKEN               to download sesame/csm-1b

API (every /v1 route needs `Authorization: Bearer <token>`):
    GET  /v1/info          readiness, GPU name, VRAM
    POST /v1/tts/stream    {"text"} -> NDJSON lines: {"type":"audio","pcm":<b64 int16 mono 24 kHz>}
                           ... then {"type":"done"} or {"type":"error","message"}.
                           Closing the connection cancels synthesis (barge-in).
    POST /v1/voice         {"audio_b64","text"} sets the reference voice; {"reset":true} restores the default
"""

import asyncio
import base64
import concurrent.futures
import hmac
import json
import os
import secrets
import socket
import tempfile
import threading
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.config import get_env, load_env

load_env()

VERSION = 1
MAX_TEXT_CHARS = 1000
_ROOT = os.path.dirname(os.path.abspath(__file__))
_TOKEN_FILE = os.path.join(_ROOT, ".worker_token")

state = {"status": "starting", "detail": "", "hint": "", "tts": None}
_gpu = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="csm")
_slots = asyncio.Semaphore(4)       # a couple of sentences may queue behind the one being spoken


def _load_or_create_token() -> str:
    token = get_env("KAKI_WORKER_TOKEN", "").strip()
    if token:
        return token
    if os.path.isfile(_TOKEN_FILE):
        with open(_TOKEN_FILE, "r", encoding="utf-8") as f:
            token = f.read().strip()
        if token:
            return token
    token = "jw_" + secrets.token_urlsafe(24)
    with open(_TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(token)
    try:
        os.chmod(_TOKEN_FILE, 0o600)
    except OSError:
        pass
    return token


TOKEN = _load_or_create_token()


def _load_model():
    from audio.tts_backends import LocalTTS, TTSError, default_device

    def progress(msg):
        state["detail"] = msg
        print(f"[worker] {msg}")

    state["status"] = "loading"
    device = get_env("KAKI_DEVICE") or default_device()
    print(f"[worker] Using device: {device}")
    try:
        tts = LocalTTS(device=device, progress=progress)
    except TTSError as e:
        state.update(status="error", detail=str(e), hint=e.hint)
        print(f"[worker] ERROR: {e}\n         {e.hint}")
        return
    except Exception as e:  # keep the process up so /v1/info can report the problem
        state.update(status="error", detail=f"The voice model failed to load: {e!r}"[:300], hint="See the worker console.")
        print(f"[worker] ERROR loading model: {e!r}")
        return
    state.update(status="ready", detail="", hint="", tts=tts)
    print("[worker] Voice model ready. Waiting for Kaki to connect...")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load in the background so /v1/info answers (with "loading") while the model downloads.
    threading.Thread(target=_load_model, daemon=True, name="load-csm").start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def require_token(request: Request):
    header = request.headers.get("authorization", "")
    given = header[7:].strip() if header[:7].lower() == "bearer " else ""
    if not hmac.compare_digest(given.encode(), TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Bad or missing worker token")


def _ready_tts():
    tts = state["tts"]
    if tts is None:
        raise HTTPException(status_code=503, detail=state["detail"] or "Voice model is loading")
    return tts


@app.get("/", response_class=PlainTextResponse)
def root():
    return (f"Kaki GPU worker is running ({state['status']}).\n"
            "Paste this page's address and the token from the worker console into\n"
            "Kaki > Settings > Voice > Cloud GPU.\n")


@app.get("/v1/info", dependencies=[Depends(require_token)])
def info():
    out = {"worker": "kaki-gpu-worker", "version": VERSION, "status": state["status"],
           "ready": state["status"] == "ready", "detail": state["detail"], "hint": state["hint"]}
    tts = state["tts"]
    if tts is not None:
        out.update(tts.info())
        out["custom_voice"] = tts.voice is not None and not tts.voice[0].startswith(os.path.join(_ROOT, "persona"))
    else:
        from audio.tts_backends import detect_gpus
        gpus = detect_gpus()
        if gpus:
            out.update(gpu=gpus[0]["name"], vram_gb=gpus[0]["vram_gb"])
    return out


def _ndjson_audio(work, cancel: threading.Event):
    """
    Run `work(emit, cancel)` on the GPU thread and stream its PCM as NDJSON. Closing the connection
    sets `cancel`, which stops generation at the next codec frame.
    """
    loop = asyncio.get_running_loop()

    async def gen():
        async with _slots:
            q: asyncio.Queue = asyncio.Queue()
            end = object()
            job = loop.run_in_executor(_gpu, work, lambda b: loop.call_soon_threadsafe(q.put_nowait, b), cancel)
            job.add_done_callback(lambda _f: loop.call_soon_threadsafe(q.put_nowait, end))
            try:
                while True:
                    pcm = await q.get()
                    if pcm is end:
                        break
                    yield json.dumps({"type": "audio", "sample_rate": 24000,
                                      "pcm": base64.b64encode(pcm).decode("ascii")}) + "\n"
                try:
                    await job
                    yield json.dumps({"type": "done"}) + "\n"
                except Exception as e:
                    print(f"[worker] synthesis error: {e!r}")
                    yield json.dumps({"type": "error", "message": "synthesis failed"}) + "\n"
            finally:
                cancel.set()          # client went away (barge-in) or we finished: stop the GPU work

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _save_clip(audio_b64: str, dest: str = None) -> tuple:
    """Decode an uploaded reference clip to a WAV on disk. -> (path, seconds). Raises HTTPException."""
    try:
        data = base64.b64decode(audio_b64, validate=True)
    except ValueError:
        raise HTTPException(status_code=422, detail="audio_b64 is not valid base64")
    if not data or len(data) > 16 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Voice clip must be between 1 byte and 16 MB")

    import soundfile as sf
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="kaki_voice_")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    try:
        info = sf.info(path)
    except Exception:
        os.unlink(path)
        raise HTTPException(status_code=415, detail="That file isn't a readable audio clip (use WAV)")
    if info.duration < 1.0:
        os.unlink(path)
        raise HTTPException(status_code=422, detail="Voice clip is shorter than a second")
    if dest:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.replace(path, dest)
        path = dest
    return path, info.duration


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


@app.post("/v1/tts/stream", dependencies=[Depends(require_token)])
async def tts_stream(req: SpeakRequest):
    tts = _ready_tts()
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty text")
    return _ndjson_audio(lambda emit, cancel: tts.synthesize_stream(text, emit, cancel), threading.Event())


class PreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200)
    audio_b64: str = Field(min_length=1, max_length=22_000_000)
    ref_text: str = Field(default="", max_length=2000)


@app.post("/v1/tts/preview", dependencies=[Depends(require_token)])
async def tts_preview(req: PreviewRequest):
    """Speak a short line in another voice without changing the live one."""
    tts = _ready_tts()
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty text")
    path, _ = _save_clip(req.audio_b64)

    def work(emit, cancel):
        try:
            tts.preview(text, path, req.ref_text.strip() or None, emit, cancel)
        finally:
            os.unlink(path)

    return _ndjson_audio(work, threading.Event())


class VoiceRequest(BaseModel):
    audio_b64: str = Field(default="", max_length=22_000_000)
    text: str = Field(default="", max_length=2000)
    reset: bool = False


@app.post("/v1/voice", dependencies=[Depends(require_token)])
async def set_voice(req: VoiceRequest):
    tts = _ready_tts()
    loop = asyncio.get_running_loop()
    if req.reset:
        await loop.run_in_executor(_gpu, tts.set_voice, None, None)
        return {"ok": True, "voice": "default"}
    # Kept on disk (the persona prefill reads it) under a fixed name, replacing the previous upload.
    path, seconds = _save_clip(req.audio_b64, os.path.join(_ROOT, "data", "worker_voice.wav"))
    await loop.run_in_executor(_gpu, tts.set_voice, path, req.text.strip() or None)
    return {"ok": True, "voice": "custom", "seconds": round(seconds, 1)}


def _public_urls(port: int):
    urls = []
    if os.environ.get("RUNPOD_POD_ID"):
        urls.append(("RunPod", f"https://{os.environ['RUNPOD_POD_ID']}-{port}.proxy.runpod.net"))
    vast_port = os.environ.get(f"VAST_TCP_PORT_{port}")
    if os.environ.get("PUBLIC_IPADDR") and vast_port:
        urls.append(("Vast.ai", f"http://{os.environ['PUBLIC_IPADDR']}:{vast_port}"))
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))           # no packet is sent; this just picks the LAN interface
            urls.append(("Same Wi-Fi / LAN", f"http://{s.getsockname()[0]}:{port}"))
    except OSError:
        pass
    urls.append(("This machine", f"http://127.0.0.1:{port}"))
    return urls


if __name__ == "__main__":
    import uvicorn

    host = get_env("KAKI_WORKER_HOST", "0.0.0.0")
    port = int(get_env("KAKI_WORKER_PORT", "8001"))
    bar = "=" * 68
    print(f"\n{bar}\n  Kaki GPU worker\n{bar}")
    print("  Paste ONE of these addresses into Kaki > Settings > Voice > Cloud GPU:")
    for label, url in _public_urls(port):
        print(f"    {label:<18} {url}")
    print(f"\n  Worker token:  {TOKEN}\n")
    print("  Keep the token secret: anyone with it can use this GPU.")
    print("  Tip: prefer an https:// address (RunPod proxy, Cloudflare tunnel) over plain http.")
    print(f"{bar}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
