"""
HTTP API for Kaki Studio (ui/studio.html): personas, uploaded sources, voices, plan.

Mounted by server.py with app.include_router(router). All routes live under /api/studio.

The Studio authors personas; two different systems speak them. The voice (a reference clip) goes
to the local engine (core/engine.py), which keeps it across backend switches and only applies a
change between replies. The personality (name, traits, rules, learned material) is owned by the
CRM agent, not this app — see core/persona_bridge.py for why and for the seam that will carry it
there once the CRM side exists.

Security: the API is for the local UI only. Every route checks the Host header (DNS rebinding),
and every write needs the X-Kaki-Studio header, which a cross-site page can't send without a
CORS preflight that this server never grants. Paid features answer 402.
"""

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from core import entitlements, persona_bridge, personas, sources, voices
from core.config import get_env
from core.entitlements import PaymentRequired
from core.studio_fs import Conflict, NotFound, StudioError

MAX_IMPORT_BYTES = 25 * 1024 * 1024
MAX_PREVIEW_CHARS = 200
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


def _host_only(host: str) -> str:
    """'localhost:8000' -> 'localhost', '[::1]:8000' -> '[::1]'."""
    host = (host or "").strip().lower()
    if host.startswith("["):
        return host[: host.find("]") + 1] if "]" in host else host
    return host.rsplit(":", 1)[0]


def _allowed_hosts() -> set:
    extra = {h.strip().lower() for h in (get_env("KAKI_ALLOWED_HOSTS") or "").split(",") if h.strip()}
    bind = (get_env("KAKI_HOST") or "").strip().lower()
    return _LOCAL_HOSTS | extra | ({bind} if bind and bind not in ("0.0.0.0", "::") else set())


def _guard(request: Request):
    host_header = request.headers.get("host", "")
    if _host_only(host_header) not in _allowed_hosts():
        raise HTTPException(403, "Studio is only available on this machine.")
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if request.headers.get("x-kaki-studio") != "1":
            raise HTTPException(403, "Missing Studio header.")
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc.lower() != host_header.lower():
            raise HTTPException(403, "Cross-origin request refused.")


router = APIRouter(prefix="/api/studio", dependencies=[Depends(_guard)])


@contextmanager
def _errors():
    try:
        yield
    except PaymentRequired as e:
        raise HTTPException(402, {"message": str(e), "feature": e.feature})
    except NotFound as e:
        raise HTTPException(404, str(e))
    except Conflict as e:
        raise HTTPException(409, str(e))
    except StudioError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- engine bridge

_applied = {"persona_id": None, "version": None, "voice_id": None, "live": False,
            "personality_synced": True, "note": None}
_applied_key = None
_apply_lock = threading.Lock()


def _engine():
    try:
        from core.engine import engine
        return engine
    except ImportError:
        return None


def _voice_ready(eng) -> bool:
    return eng is not None and getattr(eng, "tts", None) is not None


def apply_active(force: bool = False) -> dict:
    """
    Push the active persona's voice to the engine, and its personality to the brain (currently a
    stub — see core/persona_bridge.py). No-op when nothing changed.
    """
    global _applied_key
    with _apply_lock:
        pid = personas.active_id()
        record = personas.get(pid)
        note = None
        try:
            voice = voices.resolve(record["voice_id"])
        except (PaymentRequired, StudioError) as e:
            voice = None
            note = f"{e} Speaking with Kaki's voice for now."
        brief = personas.build_brief(pid)
        voice_id = voice["id"] if voice else "kaki"
        key = (pid, record["version"], voice_id, hashlib.sha256((brief or "").encode()).hexdigest())

        eng = _engine()
        if eng is None:
            _applied.update(persona_id=pid, version=record["version"], voice_id=voice_id, live=False,
                            personality_synced=brief is None,
                            note="Saved. Its voice goes live once the voice engine (core/engine.py) is installed.")
            return dict(_applied)
        if key != _applied_key or force:
            # "kaki" means the engine's own default seed, exactly as before the Studio existed.
            path = voice["audio_path"] if voice and voice["id"] != "kaki" else None
            eng.set_voice(path, voice["transcript"] if path else None, when_idle=True)
            personality = persona_bridge.push_persona(pid if brief else None, record, brief)
            if not personality["synced"] and personality["note"]:
                note = f"{note} {personality['note']}" if note else personality["note"]
            _applied_key = key
        else:
            personality = {"synced": brief is None}
        _applied.update(persona_id=pid, version=record["version"], voice_id=voice_id, live=True,
                        personality_synced=personality["synced"], note=note)
        return dict(_applied)


def _refresh(pid: Optional[str] = None):
    if pid is None or pid == personas.active_id():
        try:
            apply_active()
        except Exception as e:  # never fail the user's save because the engine hiccuped
            print(f"[studio] couldn't apply the active persona: {e!r}")


# Restore the saved persona after a restart. The engine stores it until its backends are built.
try:
    apply_active()
except Exception as _e:
    print(f"[studio] active persona not applied at startup: {_e!r}")


# ---------------------------------------------------------------- models

class PersonaIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: Optional[str] = Field(None, max_length=200)
    tagline: Optional[str] = Field(None, max_length=500)
    description: Optional[str] = Field(None, max_length=20000)
    greeting: Optional[str] = Field(None, max_length=1000)
    language: Optional[str] = Field(None, max_length=100)
    traits: Optional[dict] = None
    rules: Optional[dict] = None
    voice_id: Optional[str] = Field(None, max_length=64)
    hue: Optional[int] = None
    draft: Optional[bool] = None
    base_version: Optional[int] = None


class SourcePatch(BaseModel):
    kind: Optional[str] = Field(None, max_length=20)
    speaker: Optional[str] = Field(None, max_length=60)


class PreviewIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PREVIEW_CHARS)


class ConsentIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class LicenseIn(BaseModel):
    token: str = Field(min_length=1, max_length=entitlements.MAX_TOKEN_CHARS)


def _fields(body: PersonaIn) -> dict:
    return body.model_dump(exclude_none=True, exclude={"base_version"})


# ---------------------------------------------------------------- overview

@router.get("/state")
def state():
    with _errors():
        eng = _engine()
        return {
            "active": next(p for p in personas.list_personas() if p["active"]),
            "applied": dict(_applied),
            "engine": {"installed": eng is not None, "ready": _voice_ready(eng),
                       "busy": bool(eng and getattr(eng, "busy", False)),
                       "voice": dict(getattr(eng, "voice_state", None) or {}),
                       "previews": bool(eng and hasattr(eng, "synthesize"))},
            "plan": entitlements.current_plan(),
        }


# ---------------------------------------------------------------- personas

@router.get("/personas")
def list_personas():
    with _errors():
        return {"personas": personas.list_personas(), "traits": personas.TRAITS}


@router.post("/personas")
def create_persona(body: PersonaIn):
    with _errors():
        return personas.create(_fields(body), draft=bool(body.draft))


@router.post("/personas/import")
def import_persona(file: UploadFile = File(...)):
    with _errors():
        data = file.file.read(MAX_IMPORT_BYTES + 1)
        if len(data) > MAX_IMPORT_BYTES:
            raise StudioError("That export is too large.")
        try:
            bundle = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise StudioError("That file isn't a Kaki persona export.")
        return personas.import_bundle(bundle)


@router.get("/personas/{pid}")
def get_persona(pid: str):
    with _errors():
        return personas.get(pid)


@router.put("/personas/{pid}")
def update_persona(pid: str, body: PersonaIn):
    with _errors():
        result = personas.update(pid, _fields(body), body.base_version)
    _refresh(pid)
    return result


@router.delete("/personas/{pid}")
def delete_persona(pid: str):
    with _errors():
        was_active = personas.active_id() == pid
        personas.delete(pid)
    if was_active:
        _refresh()
    return {"ok": True}


@router.post("/personas/{pid}/duplicate")
def duplicate_persona(pid: str):
    with _errors():
        return personas.duplicate(pid)


@router.post("/personas/{pid}/activate")
def activate_persona(pid: str):
    with _errors():
        record = personas.get(pid)
        voices.resolve(record["voice_id"])  # a locked or missing voice is a clear error, not a silent swap
        personas.set_active(pid)
        applied = apply_active()
        eng = _engine()
        return {"active": pid, "applied": applied, "busy": bool(eng and getattr(eng, "busy", False))}


@router.post("/personas/{pid}/reset")
def reset_persona(pid: str):
    with _errors():
        result = personas.reset(pid)
    _refresh(pid)
    return result


@router.get("/personas/{pid}/history")
def persona_history(pid: str):
    with _errors():
        return {"versions": personas.history(pid)}


@router.post("/personas/{pid}/history/{version}/restore")
def restore_version(pid: str, version: int):
    with _errors():
        result = personas.restore(pid, version)
    _refresh(pid)
    return result


@router.get("/personas/{pid}/brief")
def persona_brief(pid: str):
    with _errors():
        brief = personas.build_brief(pid)
        return {"brief": brief, "native": brief is None, "chars": len(brief or ""), "limit": personas.MAX_BRIEF_CHARS}


@router.get("/personas/{pid}/export")
def export_persona(pid: str):
    with _errors():
        bundle = personas.export_bundle(pid)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", bundle["persona"]["name"]).strip("-")[:40] or "persona"
    return JSONResponse(bundle, headers={"Content-Disposition": f'attachment; filename="{slug}.kaki-persona.json"'})


# ---------------------------------------------------------------- sources

@router.post("/personas/{pid}/sources")
def add_sources(pid: str, files: list[UploadFile] = File(...)):
    added, errors = [], []
    with _errors():
        personas.get(pid)
        for f in files[: personas.MAX_SOURCES]:
            try:
                data = f.file.read(sources.MAX_FILE_BYTES + 1)
                added.append(personas.add_source(pid, f.filename or "upload.txt", data))
            except StudioError as e:
                errors.append({"filename": f.filename, "message": str(e)})
    if added:
        _refresh(pid)
    return {"added": added, "errors": errors}


@router.patch("/personas/{pid}/sources/{sid}")
def patch_source(pid: str, sid: str, body: SourcePatch):
    with _errors():
        result = personas.update_source(pid, sid, body.kind, body.speaker)
    _refresh(pid)
    return result


@router.delete("/personas/{pid}/sources/{sid}")
def delete_source(pid: str, sid: str):
    with _errors():
        personas.delete_source(pid, sid)
    _refresh(pid)
    return {"ok": True}


# ---------------------------------------------------------------- voices

@router.get("/voices")
def list_voices():
    with _errors():
        plan = entitlements.current_plan()
        cloned = voices.cloned_voices()
        return {
            "stock": [voices.public(v) for v in voices.stock_voices()],
            "cloned": [voices.public(v) for v in cloned],
            "clone": {"allowed": entitlements.VOICE_CLONE in plan["features"], "used": len(cloned),
                      "limit": plan["cloned_voices"], "plan": plan["label"],
                      "statement": voices.CONSENT_STATEMENT},
        }


@router.get("/voices/{vid}/sample")
def voice_sample(vid: str):
    with _errors():
        voice = voices.get(vid)
        if not voice["available"]:
            raise NotFound("This voice hasn't been generated yet.")
    return FileResponse(voice["audio_path"], media_type="audio/wav", headers={"Cache-Control": "no-store"})


_preview_lock = threading.Lock()


@router.post("/voices/{vid}/preview")
def preview_voice(vid: str, body: PreviewIn):
    """Speak one line in a voice without changing the live voice (engine.synthesize, local or remote GPU)."""
    with _errors():
        voice = voices.resolve(vid)
    eng = _engine()
    synth = getattr(eng, "synthesize", None)
    if synth is None:
        raise HTTPException(503, "Live previews need the voice engine. Play the sample instead.")
    if getattr(eng, "busy", False):
        raise HTTPException(409, "Kaki is mid-reply. Try the preview again in a moment.")
    if not _preview_lock.acquire(blocking=False):
        raise HTTPException(429, "Another preview is still rendering.")
    try:
        import numpy as np

        pcm, rate = synth(body.text.strip(), voice["audio_path"], voice["transcript"])
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        return Response(voices.wav_bytes(audio, rate), media_type="audio/wav", headers={"Cache-Control": "no-store"})
    except Exception as e:
        if type(e).__name__ == "TTSError":  # written for end users, with a hint on how to fix it
            raise HTTPException(503, " ".join(filter(None, [str(e), getattr(e, "hint", "")])))
        print(f"[studio] preview failed: {e!r}")
        raise HTTPException(502, "The preview couldn't be rendered. Play the sample instead.")
    finally:
        _preview_lock.release()


@router.post("/voices/consent")
def consent_challenge(body: ConsentIn):
    with _errors():
        entitlements.require(entitlements.VOICE_CLONE)
        return voices.consent_challenge(body.name)


@router.post("/voices/clone")
def clone_voice(
    audio: UploadFile = File(...),
    name: str = Form(..., max_length=100),
    method: str = Form(..., max_length=10),
    consent_name: str = Form(..., max_length=120),
    consent_confirmed: bool = Form(False),
    transcript: str = Form("", max_length=2000),
    challenge_id: str = Form("", max_length=64),
):
    with _errors():
        entitlements.require(entitlements.VOICE_CLONE)  # refuse before reading the upload
        data = audio.file.read(voices.MAX_UPLOAD_BYTES + 1)
        return voices.create_clone(name, data, method, consent_name, consent_confirmed,
                                   transcript or None, challenge_id or None)


@router.delete("/voices/{vid}")
def delete_voice(vid: str):
    with _errors():
        voices.delete_clone(vid)
        # Personas that spoke with it fall back to Kaki's voice rather than pointing at nothing.
        for p in personas.list_personas():
            if p["voice_id"] == vid:
                personas.update(p["id"], {"voice_id": personas.FACTORY_KAKI["voice_id"]})
    _refresh()
    return {"ok": True}


# ---------------------------------------------------------------- plan

@router.get("/plan")
def plan():
    return entitlements.current_plan()


@router.post("/plan/license")
def install_license(body: LicenseIn):
    with _errors():
        result = entitlements.install(body.token)
    _refresh()
    return result


@router.delete("/plan/license")
def remove_license():
    result = entitlements.remove()
    _refresh()
    return result
