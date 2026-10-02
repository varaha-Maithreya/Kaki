"""
Settings chosen in the GUI (brain provider, keys, where the voice runs), saved to kaki_settings.json.

Precedence: values saved from the GUI win; empty values fall back to environment variables / .env,
so headless setups (Docker, CI, the old .env workflow) keep working. Secrets never leave this
process in full: the browser only ever sees a masked hint.
"""

import copy
import json
import os
import threading
from typing import Optional

from core.config import get_env
from core.llm import CHAT_PROVIDERS, PROVIDERS, LLMConfig

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOICE_MODES = ("local", "remote", "browser")
MAX_STR = 4096


def _default_path() -> str:
    return get_env("KAKI_SETTINGS") or os.path.join(_ROOT, "kaki_settings.json")


def _mask(secret: str) -> dict:
    if not secret:
        return {"set": False, "hint": ""}
    return {"set": True, "hint": ("••••" + secret[-4:]) if len(secret) > 10 else "••••"}


def _clean_url(value) -> str:
    value = str(value or "").strip()[:MAX_STR]
    if value and not value.lower().startswith(("http://", "https://")):
        raise ValueError("Server addresses must start with http:// or https://")
    return value.rstrip("/")


def _default_device() -> str:
    """Best guess for a fresh install: an NVIDIA GPU, else Apple Silicon's GPU, else CPU. No torch
    import (detect_gpus() only shells out to nvidia-smi / sysctl), so this is always cheap."""
    try:
        from audio.tts_backends import default_device
        return default_device()
    except Exception:
        return "cuda"


def _env_brain_provider() -> str:
    explicit = (get_env("KAKI_LLM_PROVIDER") or "").strip().lower()
    if explicit in PROVIDERS:
        return explicit
    if get_env("AGENT_BRIDGE_SECRET"):
        return "crm"           # the original setup: the CRM agent is the brain
    for pid in ("gemini", "anthropic", "openai", "groq", "openrouter"):
        if get_env(PROVIDERS[pid].env_key):
            return pid
    return ""


def _defaults() -> dict:
    brain = _env_brain_provider()
    helper = "gemini" if get_env("GEMINI_API_KEY") else ""
    worker_url = get_env("KAKI_WORKER_URL", "")
    mode = (get_env("KAKI_TTS_MODE") or ("remote" if worker_url else "local")).lower()
    return {
        "version": 1,
        # An existing .env setup counts as onboarded, so the voice model loads at startup like before.
        "onboarded": bool(brain),
        "brain": {"provider": brain, "helper": helper, "temperature": 0.8},
        "providers": {pid: {"model": "", "base_url": "", "api_key": ""} for pid in PROVIDERS},
        "voice": {
            "mode": mode if mode in VOICE_MODES else "local",
            "device": get_env("KAKI_DEVICE") or _default_device(),
            "worker_url": worker_url,
            "worker_token": "",
            "hf_token": "",
        },
    }


class Settings:
    def __init__(self, path: Optional[str] = None):
        self.path = path or _default_path()
        self._lock = threading.RLock()
        self.data = self._load()

    # ---- persistence ----
    def _load(self) -> dict:
        data = _defaults()
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self._merge(data, saved)
            except (OSError, ValueError) as e:
                print(f"[Settings] ignoring unreadable {self.path}: {e}")
        return data

    @staticmethod
    def _merge(base: dict, saved: dict):
        for key, value in (saved or {}).items():
            if isinstance(base.get(key), dict) and isinstance(value, dict):
                Settings._merge(base[key], value)
            elif key in base:
                base[key] = value

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        try:
            os.chmod(tmp, 0o600)      # keys live here; keep them readable by this user only
        except OSError:
            pass
        os.replace(tmp, self.path)

    # ---- reads ----
    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self.data)

    @property
    def brain_provider(self) -> str:
        return self.data["brain"]["provider"]

    @property
    def voice(self) -> dict:
        with self._lock:
            v = dict(self.data["voice"])
        v["worker_url"] = v["worker_url"] or get_env("KAKI_WORKER_URL", "")
        v["worker_token"] = v["worker_token"] or get_env("KAKI_WORKER_TOKEN", "")
        v["hf_token"] = v["hf_token"] or get_env("HF_TOKEN", "")
        return v

    def api_key(self, provider: str) -> str:
        saved = self.data["providers"].get(provider, {}).get("api_key", "")
        spec = PROVIDERS.get(provider)
        return saved or (get_env(spec.env_key, "") if spec and spec.env_key else "")

    def llm_config(self, provider: Optional[str] = None, **overrides) -> LLMConfig:
        """Config for `provider` (default: the brain). Overrides with value None are ignored."""
        with self._lock:
            provider = provider or self.brain_provider
            saved = self.data["providers"].get(provider, {})
            env_model = get_env("KAKI_LLM_MODEL", "") if provider == _env_brain_provider() else ""
            env_url = get_env("KAKI_LLM_BASE_URL", "") if provider == _env_brain_provider() else ""
            fields = {
                "provider": provider,
                "model": saved.get("model") or env_model,
                "base_url": saved.get("base_url") or env_url,
                "api_key": self.api_key(provider),
                "temperature": self.data["brain"].get("temperature", 0.8),
            }
        fields.update({k: v for k, v in overrides.items() if v is not None})
        return LLMConfig(**fields)

    def helper_config(self) -> Optional[LLMConfig]:
        """The chat model for side jobs (emotion scoring, intent routing, skills, memory)."""
        brain = self.brain_provider
        pid = brain if brain in CHAT_PROVIDERS else self.data["brain"].get("helper", "")
        return self.llm_config(pid) if pid in CHAT_PROVIDERS else None

    def public(self) -> dict:
        """What the browser may see: everything except secrets, which become masked hints."""
        with self._lock:
            d = copy.deepcopy(self.data)
        for pid, p in d["providers"].items():
            p["api_key"] = _mask(self.api_key(pid))
        voice = self.voice
        d["voice"]["worker_token"] = _mask(voice["worker_token"])
        d["voice"]["hf_token"] = _mask(voice["hf_token"])
        d["voice"]["worker_url"] = voice["worker_url"]
        return d

    # ---- writes ----
    def update(self, patch: dict) -> dict:
        """
        Apply a partial update from the GUI and save. Secrets: a missing or null value keeps the
        stored secret, "" clears it, anything else replaces it. Returns the sections that changed.
        """
        if not isinstance(patch, dict):
            raise ValueError("Settings must be an object")
        with self._lock:
            before = copy.deepcopy(self.data)
            d = self.data

            if "onboarded" in patch:
                d["onboarded"] = bool(patch["onboarded"])

            brain = patch.get("brain") or {}
            if "provider" in brain:
                if brain["provider"] not in PROVIDERS:
                    raise ValueError("Unknown brain provider")
                d["brain"]["provider"] = brain["provider"]
            if "helper" in brain:
                if brain["helper"] not in ("",) + CHAT_PROVIDERS:
                    raise ValueError("The helper must be a chat model provider")
                d["brain"]["helper"] = brain["helper"]
            if "temperature" in brain:
                d["brain"]["temperature"] = min(2.0, max(0.0, float(brain["temperature"])))

            for pid, p in (patch.get("providers") or {}).items():
                if pid not in PROVIDERS or not isinstance(p, dict):
                    raise ValueError(f"Unknown provider '{pid}'")
                slot = d["providers"][pid]
                if "model" in p:
                    slot["model"] = str(p["model"] or "").strip()[:256]
                if "base_url" in p:
                    slot["base_url"] = _clean_url(p["base_url"])
                if p.get("api_key") is not None:
                    slot["api_key"] = str(p["api_key"]).strip()[:MAX_STR]

            voice = patch.get("voice") or {}
            if "mode" in voice:
                if voice["mode"] not in VOICE_MODES:
                    raise ValueError("Unknown voice mode")
                d["voice"]["mode"] = voice["mode"]
            if "device" in voice:
                device = str(voice["device"] or "cuda").strip()
                if not (device in ("cpu", "cuda", "mps") or (device.startswith("cuda:") and device[5:].isdigit())):
                    raise ValueError("Device must be cuda, cuda:N, mps (Apple Silicon) or cpu")
                d["voice"]["device"] = device
            if "worker_url" in voice:
                d["voice"]["worker_url"] = normalize_worker_url(voice["worker_url"])
            for secret in ("worker_token", "hf_token"):
                if voice.get(secret) is not None:
                    d["voice"][secret] = str(voice[secret]).strip()[:MAX_STR]

            changed = {k for k in d if d[k] != before.get(k)}
            if changed:
                self._save()
            return {"changed": sorted(changed)}


def normalize_worker_url(value) -> str:
    """Accept what people paste: 'abc-8001.proxy.runpod.net', '1.2.3.4:8001', 'https://x/' ..."""
    value = str(value or "").strip()[:MAX_STR]
    if not value:
        return ""
    if "://" not in value:
        host = value.split("/")[0]
        bare = host.rsplit(":", 1)[0]
        is_ip = bare.replace(".", "").isdigit() or bare in ("localhost", "127.0.0.1")
        value = ("http://" if is_ip or ":" in host else "https://") + value
    return _clean_url(value)
