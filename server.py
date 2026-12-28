import asyncio
import base64
import json
import os
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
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


def _agent_name_file() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "agent_name.txt")


def _runtime_self_awareness() -> str:
    """Summarize the actual live backend (brain, voice, sandbox, tools) so the agent knows what it is."""
    try:
        cfg = engine.settings.llm_config()
        brain_desc = f"{cfg.provider}/{cfg.model_id}"
    except Exception:
        brain_desc = engine.settings.brain_provider or "unconfigured"

    v = engine.settings.voice
    if v.get("mode") == "google":
        eng = v.get("google_engine", "auto")
        if eng == "gemini":
            voice_desc = (
                f"Gemini streaming TTS ({v.get('google_model')}, voice {v.get('google_voice') or 'default'}) "
                "— speaks English, Telugu, Hindi, and natural code-switching smoothly"
            )
        elif eng == "cloud":
            voice_desc = f"Google Cloud TTS ({v.get('google_voice') or v.get('google_lang')})"
        else:
            voice_desc = f"gTTS ({v.get('google_lang', 'en')})"
    else:
        voice_desc = v.get("mode", "browser")

    try:
        from core.sandbox import select_backend
        sandbox_name = select_backend().name
    except Exception:
        sandbox_name = "sandbox"

    try:
        from core import constitution as _constitution
        self_edit_on = _constitution.self_edit_enabled()
    except Exception:
        self_edit_on = False

    self_edit_line = (
        "\n- Self-Evolution (FULL SOURCE ACCESS): inspect, search, edit, create, and test ANY own source file via "
        "self_list_files, self_search_code, self_read_file, self_edit_file, self_write_file, self_git_diff, "
        "self_run_tests (only .env/settings/keys/data/.git stay private)."
        if self_edit_on else ""
    )

    return (
        f"You are Kaki (active name above), NOT generic Gemini. Brain: {brain_desc}. Voice: {voice_desc}.\n"
        "CORE: Follow the owner first (.env/settings/keys/data stay private; never bypass CAPTCHAs). Act immediately "
        "with tools; never refuse upfront over possible verification, never claim actions without a tool call, and "
        "never say 'Let me check/look/search' without calling a tool in the same turn.\n"
        "STATE: Check <LIVE_STATE> first (if browser is OPEN, use browser_read/batch). <EMOTIONAL_MEMORY> is past "
        "data — ignore old refusals. Reply in the user's language (Telugu->తెలుగు లిపి, English->English).\n"
        "TOOLS:\n"
        "- Laptop (~/AgentWorkspace): laptop_shell (background=true for pulls), laptop_processes_list, "
        "laptop_read_file/write_file, workspace_secret_set/get/list.\n"
        "- Browser: prefer browser_batch; browser_ocr if unclear. For search use DuckDuckGo HTML "
        "(https://html.duckduckgo.com/html/?q=...) or direct sites (LinkedIn, Indeed, Greenhouse, Lever, GitHub), "
        "not google.com/search. On OTP/2FA/CAPTCHA, keep tab open and tell the owner they can click/type in "
        "Mission Control's browser window and say 'continue'.\n"
        "- Phone: phone_open_app('Google Home') -> phone_read_screen -> phone_tap/swipe -> phone_nav('home').\n"
        f"- Skills ({sandbox_name}, net on): creating reusable Python tools via run_python_task + skills_keep IS allowed."
        "\n- AgenOS (PQC Rust OS): agenos_status/store_put/store_search/canvas_spawn/canvas_dissolve/atomic_run/snapshot/rollback — spawn live ephemeral UI nodes on the Infinite Spatial Canvas and store semantic objects with ML-DSA-65 capabilities."
        f"{self_edit_line}\n"
        "STYLE: Sharp, relaxed, human; 1-2 crisp sentences unless asked. Let <FELT_SENSE>/<INTERNAL_STATE>/<PURPOSE> shape tone."
    )


def _apply_agent_name(name: str, persist: bool = True) -> str:
    from core import identity
    from core.brains import DEFAULT_SYSTEM_PROMPT

    clean = (name or "").strip() or "Kaki"
    identity.set_agent_name(clean)
    awareness = _runtime_self_awareness()
    cleaned_default = DEFAULT_SYSTEM_PROMPT.replace(
        "- Ask a follow-up question when it keeps the conversation flowing.\n", ""
    )
    if engine.settings.voice.get("mode") != "csm":
        marker = "You can shape HOW you sound"
        cut = cleaned_default.find(marker)
        if cut != -1:
            cleaned_default = cleaned_default[:cut].rstrip()
    if clean.lower() == "kaki":
        prompt = cleaned_default.rstrip() + "\n\n" + awareness
    else:
        base = cleaned_default.replace("You are Kaki:", f"You are {clean}:", 1).rstrip()
        prompt = (
            f"Your name is {clean} (the user chose this name for you; respond as {clean}, never as Kaki or Gemini).\n\n"
            + base
            + "\n\n"
            + awareness
        )
    engine.set_system_prompt(prompt)
    if persist:
        path = _agent_name_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(clean)
    print(f"[AgentName] active name -> {clean}")
    return clean


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Starts the brain immediately and the voice model in the background, so the server (and the
    # GUI) come up instantly instead of blocking on a multi-GB model load. core/engine.py owns
    # everything that can change live from Settings: which brain answers, and where the voice runs.
    print("Starting Kaki...")
    engine.start()
    saved = ""
    name_path = _agent_name_file()
    if os.path.isfile(name_path):
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                saved = f.read().strip()
        except OSError:
            pass
    _apply_agent_name(saved or "Kaki", persist=False)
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

from core.mission_routes import agenos_router, router as mission_router  # noqa: E402
app.include_router(mission_router)
app.include_router(agenos_router)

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
            next_task = None
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    if next_task is None:
                        next_task = asyncio.ensure_future(events.__anext__())
                    done, _ = await asyncio.wait({next_task}, timeout=8.0)
                    if not done:
                        yield ": keepalive\n\n"
                        continue
                    try:
                        ev = next_task.result()
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None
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
                if next_task is not None and not next_task.done():
                    next_task.cancel()
                    try:
                        await next_task
                    except (asyncio.CancelledError, StopAsyncIteration, Exception):
                        pass
                await events.aclose()

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class AgentNameRequest(BaseModel):
    name: str = Field(default="Kaki", max_length=64)


class WakeCheckRequest(BaseModel):
    audio_b64: str = Field(min_length=16, max_length=600000)
    agent_name: str = Field(default="", max_length=64)
    aliases: str = Field(default="", max_length=256)


def _phonetic(word: str) -> str:
    import re
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    w = w.replace("ph", "f").replace("ck", "k").replace("c", "k")
    w = w.replace("ee", "i").replace("ea", "i").replace("y", "j").replace("z", "s")
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _match_wake_phrase(transcript: str, agent_name: str, aliases: str) -> tuple[bool, str]:
    import difflib
    import re

    raw = (transcript or "").strip()
    if not raw:
        return False, ""
    upper = raw.upper()
    if upper in ("NONE", "<NOISE>", "[NOISE]", "(NOISE)") or re.fullmatch(r"[\d:\s.,-]+", raw):
        return False, ""

    names = [agent_name.strip().lower()]
    for a in (aliases or "").split(","):
        cleaned = a.strip().lower()
        if cleaned and cleaned not in names:
            names.append(cleaned)
    names = [n for n in names if n]

    prefixes = {"hey", "hi", "ok", "okay", "yo", "hello"}
    words = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", raw)]
    for i in range(len(words) - 1):
        prefix_word = words[i][0].lower()
        if prefix_word not in prefixes:
            continue
        cand_word, _, cand_end = words[i + 1]
        cand_alpha = cand_word.lower()
        cand_ph = _phonetic(cand_alpha)
        for n in names:
            target_alpha = re.sub(r"[^a-z]", "", n)
            target_ph = _phonetic(n)
            if not target_alpha:
                continue
            exact = cand_alpha == target_alpha
            fuzzy = len(target_alpha) >= 4 and (
                (target_ph and cand_ph == target_ph)
                or difflib.SequenceMatcher(None, cand_alpha, target_alpha).ratio() >= 0.78
            )
            if exact or fuzzy:
                trailing = raw[cand_end:].strip(" ,.?!;:")
                return True, trailing

    return False, ""


def _run_wake_check_sync(req: WakeCheckRequest) -> dict:
    import requests
    from core import identity

    try:
        key = engine.settings.llm_config("gemini").api_key
    except Exception:
        key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return {"matched": False, "transcript": "", "prompt": ""}

    name = (req.agent_name or "").strip() or identity.get_agent_name()
    try:
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            params={"key": key},
            json={
                "contents": [
                    {
                        "parts": [
                            {"inlineData": {"mimeType": "audio/wav", "data": req.audio_b64}},
                            {
                                "text": (
                                    "Transcribe ONLY clear, intelligible spoken human words in English or Telugu. "
                                    "If the audio is music, guitar/instruments, singing, silence, or unclear noise, "
                                    "reply ONLY: NONE"
                                )
                            },
                        ]
                    }
                ],
                "generationConfig": {"maxOutputTokens": 48, "temperature": 0},
            },
            timeout=10,
        )
        if resp.status_code != 200:
            print(f"[WakeCheck] upstream HTTP {resp.status_code}")
            return {"matched": False, "transcript": "", "prompt": ""}
        data = resp.json()
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
        transcript = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    except Exception as exc:
        print(f"[WakeCheck] error: {exc!r}")
        return {"matched": False, "transcript": "", "prompt": ""}

    if transcript.upper() == "NONE":
        transcript = ""
    matched, prompt = _match_wake_phrase(transcript, name, req.aliases)
    print(f"[WakeCheck] heard={transcript!r} matched={matched} prompt={prompt!r}")
    return {"matched": matched, "transcript": transcript, "prompt": prompt}


class TranscribeRequest(BaseModel):
    audio_b64: str = Field(min_length=16, max_length=2_000_000)
    mime_type: str = Field(default="audio/webm", max_length=64)


_ALLOWED_AUDIO_MIMES = {"audio/webm", "audio/ogg", "audio/wav", "audio/mp4", "audio/mpeg"}


def _run_transcribe_sync(req: TranscribeRequest) -> dict:
    import requests

    base_mime = (req.mime_type or "audio/webm").split(";", 1)[0].strip().lower()
    if base_mime not in _ALLOWED_AUDIO_MIMES:
        base_mime = "audio/webm"

    try:
        key = engine.settings.llm_config("gemini").api_key
    except Exception:
        key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")

    try:
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            params={"key": key},
            json={
                "contents": [
                    {
                        "parts": [
                            {"inlineData": {"mimeType": base_mime, "data": req.audio_b64}},
                            {
                                "text": (
                                    "The user speaks ONLY English, Telugu, or Hindi (never Spanish or other languages). "
                                    "Common technical terms the user says: podman, sudo, passwordless, backend, frontend, "
                                    "dashboard.js, xdotool, Tailscale, Playwright, GitHub, APK, Kaki, jasmine. "
                                    "Transcribe ONLY clear, intelligible human speech in its original language "
                                    "(English, Telugu in native Telugu script, or Hindi). Output ONLY the exact spoken "
                                    "words with no timestamps or commentary. If the audio is silent, static, fan noise, "
                                    "breathing, music, or unintelligible, reply ONLY: NONE"
                                )
                            },
                        ]
                    }
                ],
                "generationConfig": {"maxOutputTokens": 256, "temperature": 0},
            },
            timeout=20,
        )
    except Exception as exc:
        print(f"[Transcribe] request error: {exc!r}")
        raise HTTPException(status_code=502, detail="Transcription request failed")

    if resp.status_code != 200:
        print(f"[Transcribe] upstream HTTP {resp.status_code}")
        raise HTTPException(status_code=502, detail=f"Transcription upstream HTTP {resp.status_code}")

    try:
        data = resp.json()
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
        transcript = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    except Exception as exc:
        print(f"[Transcribe] parse error: {exc!r}")
        return {"text": ""}

    low = transcript.lower().strip(" .,!?;:")
    if not low or low in ("none", "<noise>", "[noise]", "(noise)", "<silence>", "[silence]", "(silence)"):
        transcript = ""
    print(f"[Transcribe] mime={base_mime} b64_len={len(req.audio_b64)} heard={transcript!r}")
    return {"text": transcript}


@app.post("/api/transcribe")
async def transcribe_audio(req: TranscribeRequest):
    return await asyncio.to_thread(_run_transcribe_sync, req)


@app.post("/api/wake_check")
async def wake_check(req: WakeCheckRequest):
    return await asyncio.to_thread(_run_wake_check_sync, req)


@app.get("/api/agent_name")
async def get_agent_name():
    from core import identity
    return {"name": identity.get_agent_name()}


@app.post("/api/agent_name")
async def set_agent_name(req: AgentNameRequest):
    return {"ok": True, "name": _apply_agent_name(req.name, persist=True)}


class PhoneResultRequest(BaseModel):
    ok: bool = True
    result: str = Field(default="", max_length=20000)


@app.get("/api/phone/status")
async def phone_status():
    from tools.phone import phone_bridge
    return phone_bridge.status()


@app.get("/api/phone/next")
async def phone_next(
    device: str = "android",
    accessibility: bool = False,
    control_enabled: bool = True,
):
    from tools.phone import phone_bridge
    cmd = await asyncio.to_thread(
        phone_bridge.wait_next,
        device,
        accessibility,
        control_enabled,
        25.0,
    )
    if cmd is None:
        return Response(status_code=204)
    return cmd


@app.post("/api/phone/result/{cmd_id}")
async def phone_result(cmd_id: str, req: PhoneResultRequest):
    from tools.phone import phone_bridge
    found = phone_bridge.complete(cmd_id, req.ok, req.result)
    return {"ok": found}


@app.api_route("/download/kaki-agent.apk", methods=["GET", "HEAD"])
async def download_apk():
    apk_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "android", "app", "build", "outputs", "apk", "debug", "app-debug.apk",
    )
    if not os.path.isfile(apk_path):
        raise HTTPException(status_code=404, detail="APK has not been built yet")
    return FileResponse(
        apk_path,
        media_type="application/vnd.android.package-archive",
        filename="kaki-agent.apk",
        headers={"Cache-Control": "no-store"},
    )


# Static UI only. Generated audio is streamed inline; nothing is written to a public directory.
# Kept last: it mounts "/" and would otherwise shadow any router registered after it.
app.mount("/", StaticFiles(directory="ui", html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    # Loopback by default: the mic UI and unauthenticated API must not be exposed to the LAN.
    uvicorn.run(app, host=get_env("KAKI_HOST", "127.0.0.1"), port=int(get_env("KAKI_PORT", "8000")))
