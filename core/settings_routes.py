"""
HTTP API behind the GUI's settings panel, setup wizard and status chips.

    GET  /api/status            what's running right now (polled by the GUI)
    GET  /api/settings          saved settings (secrets masked), provider catalog, detected GPUs
    POST /api/settings          partial update, applied live
    POST /api/llm/models        list a provider's models    (form values, before saving)
    POST /api/llm/test          send a tiny prompt and time it
    POST /api/worker/test       reach a GPU worker and report its GPU
    POST /api/voice/retry       retry loading the voice engine after an error

The server is unauthenticated by design (it binds to loopback), so every route here also refuses
foreign Host headers (DNS rebinding) and cross-origin writes (CSRF from other sites).
"""

from typing import Optional
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from core.config import get_env
from core.engine import engine
from core.llm import PROVIDERS, LLMError, list_models, probe
from core.settings import normalize_worker_url

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _allowed_hosts() -> set:
    extra = {h.strip().lower() for h in (get_env("JASMINE_ALLOWED_HOSTS") or "").split(",") if h.strip()}
    bind = (get_env("JASMINE_HOST") or "").strip().lower()
    if bind and bind not in ("0.0.0.0", "::"):
        extra.add(bind)
    return _LOOPBACK | extra


def _hostname(netloc: str) -> str:
    try:
        return (urlsplit("//" + netloc).hostname or "").lower()
    except ValueError:
        return ""


def untrusted_reason(request: Request) -> Optional[str]:
    """None if the request may use the local API, else why not."""
    host = request.headers.get("host", "")
    hosts = _allowed_hosts()
    if "*" not in hosts and _hostname(host) not in hosts:
        return "Unknown Host header (set JASMINE_ALLOWED_HOSTS to serve other names)"
    origin = request.headers.get("origin")
    if origin and request.method not in ("GET", "HEAD", "OPTIONS"):
        if urlsplit(origin).netloc.lower() != host.lower():
            return "Cross-origin request refused"
    return None


def local_only(request: Request):
    reason = untrusted_reason(request)
    if reason:
        raise HTTPException(status_code=403, detail=reason)


router = APIRouter(prefix="/api", dependencies=[Depends(local_only)])


def _catalog():
    return [{
        "id": p.id, "name": p.name, "protocol": p.protocol, "local": p.local, "needs_key": p.needs_key,
        "key_url": p.key_url, "blurb": p.blurb, "tags": list(p.tags), "models": list(p.models),
        "default_model": p.default_model, "base_url": p.base_url,
    } for p in PROVIDERS.values()]


@router.get("/status")
def status():
    return engine.status()


@router.get("/settings")
def get_settings():
    from audio.tts_backends import detect_gpus
    return {"settings": engine.settings.public(), "providers": _catalog(), "gpus": detect_gpus(),
            "status": engine.status()}


@router.post("/settings")
def save_settings(patch: dict):
    try:
        result = engine.apply(patch)
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"settings": engine.settings.public(), "status": engine.status(), **result}


class LLMProbe(BaseModel):
    provider: str = Field(max_length=32)
    model: Optional[str] = Field(default=None, max_length=256)
    base_url: Optional[str] = Field(default=None, max_length=2048)
    api_key: Optional[str] = Field(default=None, max_length=4096)


def _probe_config(req: LLMProbe):
    if req.provider not in PROVIDERS:
        raise HTTPException(status_code=422, detail="Unknown provider")
    base_url = (req.base_url or "").strip().rstrip("/") or None
    if base_url and not base_url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=422, detail="Server addresses must start with http:// or https://")
    api_key = (req.api_key or "").strip() or None
    saved = engine.settings.llm_config(req.provider)
    if api_key is None and base_url and base_url != saved.url:
        api_key = ""      # never send a saved key to an address it wasn't saved for
    return engine.settings.llm_config(req.provider, model=(req.model or "").strip() or None,
                                      base_url=base_url, api_key=api_key)


@router.post("/llm/models")
def llm_models(req: LLMProbe):
    cfg = _probe_config(req)
    try:
        return {"ok": True, "models": list_models(cfg)}
    except LLMError as e:
        return {"ok": False, "error": str(e), "hint": e.hint}


@router.post("/llm/test")
def llm_test(req: LLMProbe):
    cfg = _probe_config(req)
    if cfg.provider == "crm":
        if not cfg.api_key:
            return {"ok": False, "error": "The CRM agent needs its bridge secret.",
                    "hint": "Paste the AGENT_BRIDGE_SECRET the agent was started with."}
        try:
            requests.get(cfg.url, timeout=3)
        except requests.RequestException:
            return {"ok": False, "error": f"Can't reach the CRM agent at {cfg.url}.",
                    "hint": "Start it (crm/apps/agent) and try again."}
        return {"ok": True, "reply": "The CRM agent is reachable.", "model": "", "first_token_ms": 0, "total_ms": 0}
    try:
        return probe(cfg)
    except LLMError as e:
        return {"ok": False, "error": str(e), "hint": e.hint}
    except Exception as e:
        print(f"[llm/test] {e!r}")
        return {"ok": False, "error": "Something unexpected went wrong.", "hint": "The server window has details."}


class WorkerProbe(BaseModel):
    url: str = Field(max_length=2048)
    token: Optional[str] = Field(default=None, max_length=4096)


@router.post("/worker/test")
def worker_test(req: WorkerProbe):
    from audio.tts_backends import RemoteTTS, TTSError
    try:
        url = normalize_worker_url(req.url)
    except ValueError as e:
        return {"ok": False, "error": str(e), "hint": ""}
    saved = engine.settings.voice
    token = (req.token or "").strip()
    if not token and url == normalize_worker_url(saved["worker_url"]):
        token = saved["worker_token"]      # the saved token only ever goes to the saved address
    try:
        tts = RemoteTTS(url, token)
        try:
            info = tts.check()
        finally:
            tts.close()
    except TTSError as e:
        return {"ok": False, "error": str(e), "hint": e.hint}
    return {"ok": True, "url": url, **info}


@router.post("/voice/retry")
def voice_retry():
    engine.retry_voice()
    return engine.status()
