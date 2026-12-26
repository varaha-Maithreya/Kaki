"""
Settings chosen in the GUI (brain provider, keys, where the voice runs, tools, memory), saved to kaki_settings.json.

Precedence: values saved from the GUI win; empty values fall back to environment variables / .env,
so headless setups (Docker, CI, the old .env workflow) keep working. Secrets never leave this
process in full: the browser only ever sees a masked hint.
"""

import copy
import json
import os
import re
import threading
from typing import Optional

from core.config import get_env
from core.llm import CHAT_PROVIDERS, PROVIDERS, LLMConfig

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOICE_MODES = ("local", "remote", "google", "browser")
GOOGLE_TTS_ENGINES = ("auto", "gtts", "cloud", "gemini")
DEFAULT_GOOGLE_TTS_MODEL = "gemini-3.8-flash-lite-tts"
MAX_STR = 4096
AUTO_APPROVE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}(:\S{1,128})?$")
MAX_MCP_SERVERS = 20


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
    for pid, spec in PROVIDERS.items():      # the original setup: an enterprise whole brain with its secret set
        if spec.whole_brain and spec.env_key and get_env(spec.env_key):
            return pid
    for pid in ("gemini", "anthropic", "openai", "groq", "openrouter"):
        if get_env(PROVIDERS[pid].env_key):
            return pid
    return ""


def _defaults() -> dict:
    brain = _env_brain_provider()
    helper = "gemini" if get_env("GEMINI_API_KEY") else ""
    worker_url = get_env("KAKI_WORKER_URL", "")
    mode = (get_env("KAKI_TTS_MODE") or ("remote" if worker_url else "local")).lower()
    google_engine = (get_env("KAKI_GOOGLE_TTS_ENGINE") or "auto").strip().lower()
    if google_engine not in GOOGLE_TTS_ENGINES:
        google_engine = "auto"
    return {
        "version": 1,
        # An existing .env setup counts as onboarded, so the voice model loads at startup like before.
        "onboarded": bool(brain),
        "brain": {
            "provider": brain,
            "helper": helper,
            "cheap_model": (get_env("KAKI_LLM_CHEAP_MODEL") or "").strip(),
            "temperature": 0.8,
        },
        "providers": {pid: {"model": "", "base_url": "", "api_key": ""} for pid in PROVIDERS},
        "voice": {
            "mode": mode if mode in VOICE_MODES else "local",
            "device": get_env("KAKI_DEVICE") or _default_device(),
            "worker_url": worker_url,
            "worker_token": "",
            "hf_token": "",
            "google_engine": google_engine,
            "google_voice": get_env("KAKI_GOOGLE_TTS_VOICE") or "",
            "google_lang": get_env("KAKI_GOOGLE_TTS_LANG") or "en",
            "google_tld": get_env("KAKI_GOOGLE_TTS_TLD") or "com",
            "google_model": get_env("KAKI_GOOGLE_TTS_MODEL") or DEFAULT_GOOGLE_TTS_MODEL,
            "google_speaking_rate": _env_float("KAKI_GOOGLE_TTS_RATE", 1.0),
            "google_api_key": "",
        },
        # Empty values fall back to the environment (see tool_config()).
        "tools": {
            "auto_approve": [],                   # tool names (or "tool:pattern") that skip approval
            "homeassistant": {"url": "", "token": ""},
            "mqtt": {"host": "", "port": 0, "username": "", "password": "", "tls": False},
            "ros2": {"enabled": False},
            "calendar": {"url": "", "username": "", "password": "", "calendar": ""},
            "mcp_servers": [],
        },
        # Emotion-gated plastic memory (memory/plastic_memory.py). None = use the environment / default.
        "memory": {"emotion_gated": None, "consolidate_minutes": None},
        # Several people (core/people.py). None = environment / default.
        "people": {"mood": None, "require_person": None, "retention_days": None},
        # What Kaki may spend per day (her compute need, emotion/needs.py). Set by the person only:
        # the engine reads it as a frozen Budget and nothing in Kaki can change it. None = environment.
        "budget": {"tokens_per_day": None, "usd_per_day": None, "tts_seconds_per_day": None},
    }


def _env_bool(name: str) -> bool:
    return (get_env(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    try:
        return float(get_env(name) or default)
    except ValueError:
        print(f"[Settings] ignoring {name}: not a number")
        return float(default)


def _env_mcp_servers() -> list:
    """KAKI_MCP_SERVERS: a JSON list of servers, or the path of a JSON file holding one."""
    raw = (get_env("KAKI_MCP_SERVERS") or "").strip()
    if not raw:
        return []
    try:
        if not raw.startswith("["):
            with open(raw, "r", encoding="utf-8") as f:
                raw = f.read()
        servers = json.loads(raw)
        return servers if isinstance(servers, list) else []
    except (OSError, ValueError) as e:
        print(f"[Settings] ignoring KAKI_MCP_SERVERS: {e}")
        return []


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
        eng = (v.get("google_engine") or get_env("KAKI_GOOGLE_TTS_ENGINE") or "auto").strip().lower()
        v["google_engine"] = eng if eng in GOOGLE_TTS_ENGINES else "auto"
        v["google_voice"] = v.get("google_voice") or get_env("KAKI_GOOGLE_TTS_VOICE", "")
        v["google_lang"] = v.get("google_lang") or get_env("KAKI_GOOGLE_TTS_LANG", "en")
        v["google_tld"] = v.get("google_tld") or get_env("KAKI_GOOGLE_TTS_TLD", "com")
        v["google_model"] = v.get("google_model") or get_env("KAKI_GOOGLE_TTS_MODEL", DEFAULT_GOOGLE_TTS_MODEL)
        try:
            rate = float(v.get("google_speaking_rate") or get_env("KAKI_GOOGLE_TTS_RATE", "1.0") or 1.0)
        except ValueError:
            rate = 1.0
        v["google_speaking_rate"] = min(4.0, max(0.25, rate))
        v["google_api_key"] = v.get("google_api_key") or get_env("GOOGLE_TTS_API_KEY", "")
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

    def tool_config(self) -> dict:
        """Tool settings with environment fallbacks filled in. Contains secrets: server-side only."""
        with self._lock:
            t = copy.deepcopy(self.data["tools"])
        ha, mq, cal = t["homeassistant"], t["mqtt"], t["calendar"]
        ha["url"] = ha["url"] or get_env("HA_URL", "")
        ha["token"] = ha["token"] or get_env("HA_TOKEN", "")
        mq["host"] = mq["host"] or get_env("MQTT_HOST", "")
        try:
            mq["port"] = int(mq["port"] or get_env("MQTT_PORT", "0") or 0)
        except ValueError:
            mq["port"] = 0
        mq["username"] = mq["username"] or get_env("MQTT_USERNAME", "")
        mq["password"] = mq["password"] or get_env("MQTT_PASSWORD", "")
        mq["tls"] = bool(mq["tls"]) or _env_bool("MQTT_TLS")
        t["ros2"]["enabled"] = bool(t["ros2"]["enabled"]) or _env_bool("KAKI_ENABLE_ROS2")
        cal["url"] = cal["url"] or get_env("CALDAV_URL", "")
        cal["username"] = cal["username"] or get_env("CALDAV_USERNAME", "")
        cal["password"] = cal["password"] or get_env("CALDAV_PASSWORD", "")
        cal["calendar"] = cal["calendar"] or get_env("CALDAV_CALENDAR", "")
        env_auto = [a.strip() for a in (get_env("KAKI_TOOLS_AUTO_APPROVE") or "").split(",") if a.strip()]
        t["auto_approve"] = list(dict.fromkeys(list(t["auto_approve"]) + env_auto))
        names = {str(m.get("name")) for m in t["mcp_servers"] if isinstance(m, dict)}
        t["mcp_servers"] = list(t["mcp_servers"]) + [m for m in _env_mcp_servers()
                                                     if isinstance(m, dict) and str(m.get("name")) not in names]
        t["code_exec"] = get_env("KAKI_ENABLE_CODE_EXEC") == "1"
        # The skill library (core/skills.py): on whenever code execution is on; KAKI_SKILLS=0 switches it off.
        t["skills"] = {"enabled": (get_env("KAKI_SKILLS") or "1").strip().lower() not in ("0", "false", "no", "off"),
                       "path": get_env("KAKI_SKILLS_PATH") or os.path.join(_ROOT, "data", "skills.json"),
                       "max_tools": max(0, int(_env_float("KAKI_SKILLS_MAX_TOOLS", 24)))}
        return t

    def cheap_model(self) -> str:
        """A cheaper model of the brain's own provider, used while Kaki is over budget (KAKI_LLM_CHEAP_MODEL).
        Empty = none configured: she stays on the same model and economises in other ways."""
        with self._lock:
            saved = str(self.data["brain"].get("cheap_model") or "")
        return saved or (get_env("KAKI_LLM_CHEAP_MODEL") or "").strip()

    def memory_config(self) -> dict:
        """
        Emotion-gated memory settings with environment fallbacks. On by default: it only stores what is
        said to Kaki, on this machine (data/ is git-ignored), needs nothing beyond numpy, and is bounded
        in size. KAKI_PLASTIC_MEMORY=0 (or "emotion_gated": false in the GUI settings) turns it off.
        """
        with self._lock:
            m = dict(self.data.get("memory") or {})
        enabled = m.get("emotion_gated")
        if enabled is None:
            enabled = (get_env("KAKI_PLASTIC_MEMORY") or "1").strip().lower() not in ("0", "false", "no", "off")
        minutes = m.get("consolidate_minutes") or _env_float("KAKI_PLASTIC_CONSOLIDATE_MINUTES", 30)
        return {
            "emotion_gated": bool(enabled),
            "consolidate_minutes": max(1.0, float(minutes)),
            "idle_seconds": max(0.0, _env_float("KAKI_PLASTIC_IDLE_SECONDS", 120)),
            "capacity": max(10, int(_env_float("KAKI_PLASTIC_CAPACITY", 2000))),
            "path": get_env("KAKI_PLASTIC_PATH") or os.path.join(_ROOT, "data", "plastic_memory.npz"),
            "appraise": _env_bool("KAKI_PLASTIC_APPRAISE"),
            # The helper-LLM contradiction check: at most one call per this many seconds, and per hour.
            "resolver_interval_seconds": max(0.0, _env_float("KAKI_PLASTIC_RESOLVER_INTERVAL_SECONDS", 15)),
            "resolver_per_hour": max(0, int(_env_float("KAKI_PLASTIC_RESOLVER_PER_HOUR", 30))),
        }

    def people_config(self) -> dict:
        """
        Multiple people (core/people.py). `mood`: "global" (everyone shares Kaki's mood), "reset_per_conversation"
        (every conversation with someone other than the owner starts calm and its mood is forgotten) or
        "auto" (the default): reset whenever people other than the owner are talking to her, global for the
        owner alone. `require_person`: refuse requests that name nobody (no fallback to the owner) -- turn this
        on for a customer line, so an anonymous request can never land in the owner's memory.
        """
        with self._lock:
            p = dict(self.data.get("people") or {})
        mood = p.get("mood") or (get_env("KAKI_PEOPLE_MOOD") or "auto").strip().lower()
        if mood not in ("auto", "global", "reset_per_conversation"):
            print(f"[Settings] ignoring KAKI_PEOPLE_MOOD={mood!r}")
            mood = "auto"
        require = p.get("require_person")
        if require is None:
            require = _env_bool("KAKI_PEOPLE_REQUIRE")
        days = p.get("retention_days")
        if days is None:
            days = _env_float("KAKI_PEOPLE_RETENTION_DAYS", 0)
        tools = get_env("KAKI_PEOPLE_TOOLS")
        tools = ["reminder_add", "reminder_list", "reminder_cancel"] if tools is None else [
            t.strip() for t in tools.split(",") if t.strip()]
        return {"mood": mood, "require_person": bool(require), "retention_days": max(0.0, float(days)),
                "max_loaded": max(1, int(_env_float("KAKI_PEOPLE_MAX_LOADED", 64))), "tools": tools}

    def budget_config(self):
        """The person's daily budget as a frozen emotion.needs.Budget (read-only to the engine)."""
        from emotion.needs import Budget
        with self._lock:
            b = dict(self.data.get("budget") or {})

        def pick(key, env):
            value = b.get(key)
            if value is None:
                raw = (get_env(env) or "").strip()
                try:
                    value = float(raw) if raw else None
                except ValueError:
                    print(f"[Settings] ignoring {env}: not a number")
                    value = None
            return float(value) if value and float(value) > 0 else None
        return Budget(tokens_per_day=pick("tokens_per_day", "KAKI_BUDGET_TOKENS_PER_DAY"),
                      usd_per_day=pick("usd_per_day", "KAKI_BUDGET_USD_PER_DAY"),
                      tts_seconds_per_day=pick("tts_seconds_per_day", "KAKI_BUDGET_TTS_SECONDS_PER_DAY"),
                      usd_per_1k_input=max(0.0, _env_float("KAKI_PRICE_USD_PER_1K_INPUT", 0)),
                      usd_per_1k_output=max(0.0, _env_float("KAKI_PRICE_USD_PER_1K_OUTPUT", 0)))

    def inner_life_config(self) -> dict:
        """Drives, purpose and their slow evolution (core/inner_life.py). The constitution is not a
        setting: it always applies. KAKI_DRIVES=0 turns the drives (urges, rewards) off."""
        return {
            "drives": (get_env("KAKI_DRIVES") or "1").strip().lower() not in ("0", "false", "no", "off"),
            "path": get_env("KAKI_INNER_LIFE_PATH") or os.path.join(_ROOT, "data", "inner_life.json"),
            "sleep_hours": max(0.1, _env_float("KAKI_INNER_SLEEP_HOURS", 20)),
            "idle_seconds": max(0.0, _env_float("KAKI_PLASTIC_IDLE_SECONDS", 120)),
            "population": max(2, int(_env_float("KAKI_EVOLUTION_POPULATION", 6))),
            "reflect": (get_env("KAKI_ORIGIN_REFLECTION") or "1").strip().lower() not in ("0", "false", "no", "off"),
        }

    def public(self) -> dict:
        """What the browser may see: everything except secrets, which become masked hints."""
        with self._lock:
            d = copy.deepcopy(self.data)
        tc = self.tool_config()
        d["tools"]["homeassistant"]["token"] = _mask(tc["homeassistant"]["token"])
        d["tools"]["homeassistant"]["url"] = tc["homeassistant"]["url"]
        d["tools"]["mqtt"]["password"] = _mask(tc["mqtt"]["password"])
        d["tools"]["calendar"]["password"] = _mask(tc["calendar"]["password"])
        for server in d["tools"]["mcp_servers"]:
            for key in ("env", "headers"):
                if isinstance(server.get(key), dict):
                    server[key] = {k: _mask(v) for k, v in server[key].items()}
        for pid, p in d["providers"].items():
            p["api_key"] = _mask(self.api_key(pid))
        voice = self.voice
        d["voice"]["worker_token"] = _mask(voice["worker_token"])
        d["voice"]["hf_token"] = _mask(voice["hf_token"])
        d["voice"]["worker_url"] = voice["worker_url"]
        d["voice"]["google_api_key"] = _mask(voice["google_api_key"])
        for key in ("google_engine", "google_voice", "google_lang", "google_tld", "google_model", "google_speaking_rate"):
            d["voice"][key] = voice[key]
        d["brain"]["cheap_model"] = self.cheap_model()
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
            if "cheap_model" in brain:
                d["brain"]["cheap_model"] = _short_str(brain["cheap_model"], 256)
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
            if "google_engine" in voice:
                eng = str(voice["google_engine"] or "auto").strip().lower()
                if eng not in GOOGLE_TTS_ENGINES:
                    raise ValueError(f"Google TTS engine must be one of: {', '.join(GOOGLE_TTS_ENGINES)}")
                d["voice"]["google_engine"] = eng
            for key in ("google_voice", "google_lang", "google_tld", "google_model"):
                if key in voice:
                    d["voice"][key] = _short_str(voice[key], 128)
            if "google_speaking_rate" in voice:
                rate = float(voice["google_speaking_rate"])
                if not 0.25 <= rate <= 4.0:
                    raise ValueError("Google TTS speaking rate must be between 0.25 and 4.0")
                d["voice"]["google_speaking_rate"] = rate
            for secret in ("worker_token", "hf_token", "google_api_key"):
                if voice.get(secret) is not None:
                    d["voice"][secret] = str(voice[secret]).strip()[:MAX_STR]

            if "tools" in patch:
                _update_tools(d["tools"], patch["tools"])

            if "memory" in patch:
                _update_memory(d["memory"], patch["memory"])

            if "budget" in patch:
                _update_budget(d["budget"], patch["budget"])

            if "people" in patch:
                _update_people(d["people"], patch["people"])

            changed = {k for k in d if d[k] != before.get(k)}
            if changed:
                self._save()
            return {"changed": sorted(changed)}


def _short_str(value, limit: int = 256) -> str:
    value = str(value or "").strip()
    if len(value) > limit or any(c in value for c in "\r\n\x00"):
        raise ValueError("Text settings must be one line and not too long")
    return value


def _update_memory(m: dict, patch):
    """Validate the "memory" part of a settings patch. null restores the environment default."""
    if not isinstance(patch, dict):
        raise ValueError("memory must be an object")
    if "emotion_gated" in patch:
        value = patch["emotion_gated"]
        if value is not None and not isinstance(value, bool):
            raise ValueError("memory.emotion_gated must be true, false or null")
        m["emotion_gated"] = value
    if "consolidate_minutes" in patch:
        value = patch["consolidate_minutes"]
        if value is not None:
            value = float(value)
            if not 1 <= value <= 24 * 60:
                raise ValueError("memory.consolidate_minutes must be between 1 and 1440")
        m["consolidate_minutes"] = value


def _update_people(p: dict, patch):
    """Validate the "people" part of a settings patch. null restores the environment default."""
    if not isinstance(patch, dict):
        raise ValueError("people must be an object")
    if "mood" in patch:
        value = patch["mood"]
        if value is not None and value not in ("auto", "global", "reset_per_conversation"):
            raise ValueError("people.mood must be auto, global, reset_per_conversation or null")
        p["mood"] = value
    if "require_person" in patch:
        value = patch["require_person"]
        if value is not None and not isinstance(value, bool):
            raise ValueError("people.require_person must be true, false or null")
        p["require_person"] = value
    if "retention_days" in patch:
        value = patch["retention_days"]
        if value is not None:
            value = float(value)
            if not 0 <= value <= 3650:
                raise ValueError("people.retention_days must be between 0 (keep until erased) and 3650")
        p["retention_days"] = value


def _update_budget(b: dict, patch):
    """Validate the "budget" part of a settings patch (the person's own choice). null = environment."""
    if not isinstance(patch, dict):
        raise ValueError("budget must be an object")
    for key, top in (("tokens_per_day", 1e9), ("usd_per_day", 1e5), ("tts_seconds_per_day", 86400 * 10)):
        if key in patch:
            value = patch[key]
            if value is not None:
                value = float(value)
                if not 0 < value <= top:
                    raise ValueError(f"budget.{key} must be a positive number")
            b[key] = value


def _update_tools(t: dict, patch):
    """Validate and apply the "tools" part of a settings patch (secrets: None keeps, "" clears)."""
    if not isinstance(patch, dict):
        raise ValueError("tools must be an object")
    if "auto_approve" in patch:
        items = patch["auto_approve"] or []
        if not isinstance(items, list) or not all(isinstance(i, str) and AUTO_APPROVE_RE.match(i.strip()) for i in items):
            raise ValueError("auto_approve must be a list of tool names, optionally 'tool:pattern'")
        t["auto_approve"] = [i.strip() for i in items]

    ha = patch.get("homeassistant") or {}
    if "url" in ha:
        t["homeassistant"]["url"] = _clean_url(ha["url"])
    if ha.get("token") is not None:
        t["homeassistant"]["token"] = str(ha["token"]).strip()[:MAX_STR]

    mq = patch.get("mqtt") or {}
    if "host" in mq:
        host = _short_str(mq["host"])
        if "://" in host or "/" in host:
            raise ValueError("The MQTT host is a name or IP address, without mqtt:// or a path")
        t["mqtt"]["host"] = host
    if "port" in mq:
        port = int(mq["port"] or 0)
        if not 0 <= port <= 65535:
            raise ValueError("The MQTT port must be between 1 and 65535")
        t["mqtt"]["port"] = port
    if "username" in mq:
        t["mqtt"]["username"] = _short_str(mq["username"])
    if mq.get("password") is not None:
        t["mqtt"]["password"] = str(mq["password"])[:MAX_STR]
    if "tls" in mq:
        t["mqtt"]["tls"] = bool(mq["tls"])

    ros = patch.get("ros2") or {}
    if "enabled" in ros:
        t["ros2"]["enabled"] = bool(ros["enabled"])

    cal = patch.get("calendar") or {}
    if "url" in cal:
        t["calendar"]["url"] = _clean_url(cal["url"])
    for key in ("username", "calendar"):
        if key in cal:
            t["calendar"][key] = _short_str(cal[key])
    if cal.get("password") is not None:
        t["calendar"]["password"] = str(cal["password"])[:MAX_STR]

    if "mcp_servers" in patch:
        from tools.mcp_client import validate_server_config

        servers = patch["mcp_servers"] or []
        if not isinstance(servers, list) or len(servers) > MAX_MCP_SERVERS:
            raise ValueError(f"mcp_servers must be a list of at most {MAX_MCP_SERVERS} servers")
        cleaned, names = [], set()
        for server in servers:
            c = validate_server_config(server)
            if c["name"] in names:
                raise ValueError(f"Two MCP servers are called '{c['name']}'")
            names.add(c["name"])
            cleaned.append({k: v for k, v in c.items() if v not in (None, "", [], {}) or k in ("enabled",)})
        t["mcp_servers"] = cleaned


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
