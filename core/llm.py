"""
One interface to every LLM Jasmine can think with.

Nearly every provider speaks one of two wire protocols, so two small HTTP clients cover them all:
  - OpenAI-compatible chat completions: OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Mistral, Together,
    and every local server (Ollama, LM Studio, llama.cpp, vLLM, Jan).
  - Anthropic Messages.
Switching providers is a settings change, never a new SDK. Both clients stream, so the first sentence
can be spoken while the model is still writing the rest.
"""

import json
import re
import time
from dataclasses import dataclass, replace
from typing import Dict, Iterator, List, Optional

import requests

from core.chunker import SentenceChunker

APP_URL = "https://github.com/varaha-Maithreya/Jasmine"


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    protocol: str                 # "openai" | "anthropic" | "crm"
    base_url: str = ""
    default_model: str = ""
    needs_key: bool = True
    local: bool = False
    env_key: str = ""             # environment variable that may hold the API key
    key_url: str = ""             # where a person gets a key (or the app, for local servers)
    blurb: str = ""
    tags: tuple = ()
    models: tuple = ()            # suggestions shown before "Load models" is pressed


PROVIDERS: Dict[str, Provider] = {p.id: p for p in [
    Provider("ollama", "Ollama", "openai", "http://127.0.0.1:11434/v1", "llama3.2",
             needs_key=False, local=True, key_url="https://ollama.com/download",
             blurb="Free and 100% private. Runs on your own computer, works offline.",
             tags=("Free", "Private", "Offline"),
             models=("llama3.2", "llama3.1:8b", "qwen2.5:7b", "gemma3", "mistral")),
    Provider("lmstudio", "LM Studio", "openai", "http://127.0.0.1:1234/v1", "",
             needs_key=False, local=True, key_url="https://lmstudio.ai",
             blurb="Free and private. Pick any open model in a friendly desktop app.",
             tags=("Free", "Private", "Offline")),
    Provider("gemini", "Google Gemini", "openai", "https://generativelanguage.googleapis.com/v1beta/openai",
             "gemini-3.5-flash", env_key="GEMINI_API_KEY", key_url="https://aistudio.google.com/apikey",
             blurb="Quick and clever, with a generous free tier.",
             tags=("Free tier", "Fast"), models=("gemini-3.5-flash",)),
    Provider("openai", "OpenAI", "openai", "https://api.openai.com/v1", "gpt-5-mini",
             env_key="OPENAI_API_KEY", key_url="https://platform.openai.com/api-keys",
             blurb="The GPT family of models.",
             tags=("Paid",), models=("gpt-5-mini", "gpt-5", "gpt-4.1-mini")),
    Provider("anthropic", "Anthropic Claude", "anthropic", "https://api.anthropic.com/v1", "claude-sonnet-5",
             env_key="ANTHROPIC_API_KEY", key_url="https://console.anthropic.com/settings/keys",
             blurb="Warm, thoughtful and great at conversation.",
             tags=("Paid",), models=("claude-sonnet-5", "claude-haiku-4-5-20251001", "claude-opus-5-5")),
    Provider("groq", "Groq", "openai", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile",
             env_key="GROQ_API_KEY", key_url="https://console.groq.com/keys",
             blurb="Blazing-fast open models, with a free tier.",
             tags=("Free tier", "Fastest"), models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant")),
    Provider("openrouter", "OpenRouter", "openai", "https://openrouter.ai/api/v1",
             "meta-llama/llama-3.3-70b-instruct", env_key="OPENROUTER_API_KEY", key_url="https://openrouter.ai/keys",
             blurb="Hundreds of models from every lab behind one key.",
             tags=("Pay as you go",)),
    Provider("custom", "Custom server", "openai", "", "", needs_key=False, env_key="JASMINE_LLM_API_KEY",
             blurb="Any OpenAI-compatible endpoint: vLLM, llama.cpp, Jan, DeepSeek, Mistral, Together...",
             tags=("Advanced",)),
    Provider("crm", "CRM agent", "crm", "http://127.0.0.1:2000", "", env_key="AGENT_BRIDGE_SECRET",
             blurb="The CRM eve agent owns persona, memory and tools. Needs the crm/ app running.",
             tags=("Advanced",)),
]}

# Providers that can answer a plain chat request (everything except the CRM agent, which is a whole brain).
CHAT_PROVIDERS = tuple(pid for pid, p in PROVIDERS.items() if p.protocol != "crm")

# Model ids a /models listing returns that can't hold a conversation.
_NON_CHAT = re.compile(r"embed|whisper|tts|dall-e|moderation|image|imagen|audio|realtime|transcribe|aqa|search|vision-preview|guard", re.I)


class LLMError(RuntimeError):
    """A failure with a message a non-technical person can act on (`hint` says how to fix it)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: Optional[float] = 0.8
    timeout: float = 60.0

    @property
    def spec(self) -> Provider:
        spec = PROVIDERS.get(self.provider)
        if spec is None:
            raise LLMError(f"Unknown LLM provider '{self.provider}'.", "Pick a provider in Settings > Brain.")
        return spec

    @property
    def url(self) -> str:
        return (self.base_url or self.spec.base_url).rstrip("/")

    @property
    def model_id(self) -> str:
        return self.model or self.spec.default_model

    def check(self):
        """Raise LLMError if this config can't possibly work, before any network call."""
        spec = self.spec
        if spec.protocol == "crm":
            raise LLMError("The CRM agent is a complete brain, not a chat model.",
                           "Choose a helper LLM for emotion scoring and skills in Settings > Brain.")
        if not self.url:
            raise LLMError(f"{spec.name} needs a server address.", "Enter the server URL under Advanced.")
        if spec.needs_key and not self.api_key:
            raise LLMError(f"{spec.name} needs an API key.", f"Get one at {spec.key_url} and paste it in Settings > Brain.")
        if not self.model_id and self.provider != "lmstudio":
            raise LLMError(f"Pick a {spec.name} model.", "Click 'Load models' in Settings > Brain and choose one.")


# ---------------------------------------------------------------------------------------------
# Message shaping
# ---------------------------------------------------------------------------------------------

def _split_messages(messages: List[dict]):
    """
    -> (system_text, turns). Turns strictly alternate and open with the user, which Anthropic and
    many local chat templates require; consecutive same-role messages are merged.
    """
    system = "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system").strip()
    turns: List[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        role = "assistant" if role in ("assistant", "model") else "user"
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + content
        else:
            turns.append({"role": role, "content": content})
    if not turns:
        # Callers sometimes send a single system prompt as the whole request.
        turns, system = [{"role": "user", "content": system or "Hello."}], ""
    elif turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": "(continuing our conversation)"})
    return system, turns


# ---------------------------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------------------------

def _sse_data(resp, cancel=None) -> Iterator[str]:
    """
    Yield each server-sent event's `data:` payload the moment its line arrives. requests'
    iter_lines() waits to fill a chunk, which would hold back the first words of a reply.
    """
    raw = resp.raw
    raw.decode_content = True
    while True:
        if cancel is not None and cancel.is_set():
            return
        line = raw.readline()
        if not line:
            return
        line = line.decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            yield line[5:].strip()


def _error_text(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "").strip()[:300]
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or err)[:300]
        return str(err)[:300]
    return str(body)[:300]


def _raise_for(resp, cfg: LLMConfig):
    if resp.status_code < 400:
        return
    spec, detail = cfg.spec, _error_text(resp)
    if resp.status_code in (401, 403):
        raise LLMError(f"{spec.name} rejected the API key.",
                       f"Paste a fresh key from {spec.key_url}." if spec.key_url else "Check the API key.")
    if resp.status_code == 404:
        if cfg.provider == "ollama":
            raise LLMError(f"Ollama doesn't have the model '{cfg.model_id}' yet.",
                           f"Open a terminal and run:  ollama pull {cfg.model_id}")
        raise LLMError(f"{spec.name} couldn't find the model '{cfg.model_id}'.",
                       "Click 'Load models' and pick one from the list.")
    if resp.status_code == 429:
        raise LLMError(f"{spec.name} says you've hit a rate limit or run out of credits.",
                       "Wait a minute, check your plan's billing page, or switch provider.")
    if resp.status_code >= 500:
        raise LLMError(f"{spec.name} had a server problem ({resp.status_code}).", "Try again in a moment.")
    raise LLMError(f"{spec.name} refused the request: {detail or resp.status_code}", "")


def _connect_error(cfg: LLMConfig, exc: Exception) -> LLMError:
    spec = cfg.spec
    if spec.local:
        return LLMError(f"Can't reach {spec.name} at {cfg.url}.",
                        f"Make sure {spec.name} is installed and open ({spec.key_url}), then try again.")
    if isinstance(exc, requests.Timeout):
        return LLMError(f"{spec.name} took too long to answer.", "Check your internet connection and try again.")
    return LLMError(f"Can't reach {spec.name} at {cfg.url}.", "Check your internet connection and the server URL.")


def _post_stream(cfg: LLMConfig, url: str, headers: dict, body: dict):
    """POST a streaming request; retry once without `temperature` if the model refuses it."""
    for attempt in (0, 1):
        try:
            resp = requests.post(url, headers=headers, json=body, stream=True,
                                 timeout=(3 if cfg.spec.local else 10, cfg.timeout))
        except (requests.ConnectionError, requests.Timeout) as e:
            raise _connect_error(cfg, e) from None
        if resp.status_code == 400 and attempt == 0 and "temperature" in body:
            detail = _error_text(resp)
            if "temperature" in detail.lower():
                resp.close()
                body = {k: v for k, v in body.items() if k != "temperature"}
                continue
        try:
            _raise_for(resp, cfg)
        except LLMError:
            resp.close()
            raise
        return resp


def _openai_headers(cfg: LLMConfig) -> dict:
    h = {"Content-Type": "application/json", "Accept": "text/event-stream", "Accept-Encoding": "identity"}
    if cfg.api_key:
        h["Authorization"] = f"Bearer {cfg.api_key}"
    if cfg.provider == "openrouter":
        h["HTTP-Referer"], h["X-Title"] = APP_URL, "Jasmine"
    return h


def _anthropic_headers(cfg: LLMConfig) -> dict:
    return {"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json",
            "accept": "text/event-stream", "accept-encoding": "identity"}


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------

def stream_chat(cfg: LLMConfig, messages: List[dict], cancel=None, max_tokens: int = 1024) -> Iterator[str]:
    """Yield text deltas as the model writes them. `cancel` is an optional threading.Event."""
    cfg.check()
    system, turns = _split_messages(messages)

    if cfg.spec.protocol == "anthropic":
        body = {"model": cfg.model_id, "max_tokens": max_tokens, "messages": turns, "stream": True}
        if system:
            body["system"] = system
        if cfg.temperature is not None:
            body["temperature"] = min(1.0, max(0.0, cfg.temperature))
        resp = _post_stream(cfg, f"{cfg.url}/messages", _anthropic_headers(cfg), body)
        try:
            for data in _sse_data(resp, cancel):
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                kind = ev.get("type")
                if kind == "content_block_delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield delta["text"]
                elif kind == "error":
                    raise LLMError(f"Claude stopped: {(ev.get('error') or {}).get('message', 'unknown error')}")
                elif kind == "message_stop":
                    return
        finally:
            resp.close()
        return

    # OpenAI-compatible. max_tokens is left out on purpose: OpenAI's reasoning models reject it, and
    # spoken replies are kept short by the persona prompt instead.
    msgs = ([{"role": "system", "content": system}] if system else []) + turns
    body = {"messages": msgs, "stream": True}
    if cfg.model_id:
        body["model"] = cfg.model_id
    if cfg.temperature is not None:
        body["temperature"] = cfg.temperature
    resp = _post_stream(cfg, f"{cfg.url}/chat/completions", _openai_headers(cfg), body)
    try:
        for data in _sse_data(resp, cancel):
            if data == "[DONE]":
                return
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("error"):
                raise LLMError(f"{cfg.spec.name} stopped: {_error_text_from(ev)}")
            for choice in ev.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
    finally:
        resp.close()


def _error_text_from(ev: dict) -> str:
    err = ev.get("error")
    return str(err.get("message") if isinstance(err, dict) else err)[:300]


def chat(cfg: LLMConfig, messages: List[dict], max_tokens: int = 1024) -> str:
    return "".join(stream_chat(cfg, messages, max_tokens=max_tokens)).strip()


def list_models(cfg: LLMConfig) -> List[str]:
    """Model ids the server offers, best guess first. Raises LLMError with a friendly hint."""
    spec = cfg.spec
    if spec.protocol == "crm":
        return []
    if not cfg.url:
        raise LLMError(f"{spec.name} needs a server address.", "Enter the server URL under Advanced.")
    if spec.needs_key and not cfg.api_key:
        raise LLMError(f"Paste your {spec.name} API key first.", f"Get one at {spec.key_url}.")
    headers = _anthropic_headers(cfg) if spec.protocol == "anthropic" else _openai_headers(cfg)
    headers.pop("Accept", None)
    headers.pop("accept", None)
    try:
        resp = requests.get(f"{cfg.url}/models", headers=headers, timeout=(3 if spec.local else 10, 20))
    except (requests.ConnectionError, requests.Timeout) as e:
        raise _connect_error(cfg, e) from None
    _raise_for(resp, cfg)
    try:
        items = resp.json().get("data") or []
    except (ValueError, AttributeError):
        raise LLMError(f"{spec.name} returned a model list Jasmine couldn't read.", "Type the model name instead.")
    ids = []
    for item in items:
        mid = str(item.get("id") or "").removeprefix("models/")
        if mid and not _NON_CHAT.search(mid) and mid not in ids:
            ids.append(mid)
    preferred = [m for m in (cfg.model_id, *spec.models) if m in ids]
    return preferred + sorted(m for m in ids if m not in preferred)


def probe(cfg: LLMConfig) -> dict:
    """Send a tiny prompt and time it. Used by the GUI's Test button."""
    messages = [
        {"role": "system", "content": "You are Jasmine, a friendly voice assistant. Reply in one short, warm sentence."},
        {"role": "user", "content": "Say hello to me in under ten words."},
    ]
    t0 = time.time()
    first = None
    parts = []
    for delta in stream_chat(cfg, messages, max_tokens=60):
        if first is None:
            first = time.time() - t0
        parts.append(delta)
        if sum(len(p) for p in parts) > 400:
            break
    reply = "".join(parts).strip()
    if not reply:
        raise LLMError(f"{cfg.spec.name} answered with an empty message.", "Try a different model.")
    return {"ok": True, "reply": reply[:200], "model": cfg.model_id,
            "first_token_ms": int((first or 0) * 1000), "total_ms": int((time.time() - t0) * 1000)}


def _extract_json(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


class ChatLLM:
    """
    Drop-in for the old GeminiReasoningLLM (chat / chat_stream / determine_intent), backed by any
    provider. Used by the local voice agent's appraisal, routing and memory engines and by skills.
    """

    def __init__(self, cfg: LLMConfig):
        cfg.check()
        self.cfg = cfg
        self.model_name = cfg.model_id

    def with_temperature(self, temperature: Optional[float]) -> "ChatLLM":
        return ChatLLM(replace(self.cfg, temperature=temperature))

    def chat(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Dict:
        return {"content": chat(self.cfg, messages)}

    def chat_stream(self, messages: List[Dict], tools: Optional[List[Dict]] = None):
        """Yields speakable sentences as they are generated."""
        chunker = SentenceChunker()
        for delta in stream_chat(self.cfg, messages):
            yield from chunker.push(delta)
        yield from chunker.flush()

    def determine_intent(self, text: str) -> Dict:
        prompt = f"""Classify this user request:
{text}

Categories:
- execute_action: Task that requires writing and running code (e.g., system info, read files, home automation)
- simple_fact: Quick factual questions
- memory_query: Remember or recall facts about the user
- complex_reasoning: Needs multi-step reasoning
- emotional: User needs emotional support

Respond with ONLY JSON: {{"intent": "...", "confidence": 0.0-1.0}}"""
        try:
            result = _extract_json(chat(replace(self.cfg, temperature=0.0), [{"role": "user", "content": prompt}], max_tokens=60))
            if not isinstance(result, dict) or "intent" not in result:
                return {"intent": "complex_reasoning", "confidence": 0.5}
            return result
        except Exception as e:
            print(f"[LLM] intent routing failed: {e}")
            return {"intent": "complex_reasoning", "confidence": 0.5}
