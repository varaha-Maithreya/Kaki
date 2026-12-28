"""
One interface to every LLM Kaki can think with.

Nearly every provider speaks one of two wire protocols, so two small HTTP clients cover them all:
  - OpenAI-compatible chat completions: OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Mistral, Together,
    and every local server (Ollama, LM Studio, llama.cpp, vLLM, Jan).
  - Anthropic Messages.
Switching providers is a settings change, never a new SDK. Both clients stream, so the first sentence
can be spoken while the model is still writing the rest.

Both protocols also do native tool (function) calling: pass `tools=[{"name", "description",
"parameters"}]` to stream_events() / chat_with_tools() and the model can pick a tool in the same pass
that would otherwise only write text. Servers or models without tool support are detected (and
remembered) so callers can fall back to plain chat instead of failing.
"""

import json
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Union

import requests

from core import plugins as _plugins
from core.chunker import SentenceChunker

APP_URL = "https://github.com/varaha-Maithreya/Kaki"


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    protocol: str                 # "openai" | "anthropic" | or an enterprise whole-brain protocol
    base_url: str = ""
    default_model: str = ""
    needs_key: bool = True
    local: bool = False
    env_key: str = ""             # environment variable that may hold the API key
    key_url: str = ""             # where a person gets a key (or the app, for local servers)
    blurb: str = ""
    tags: tuple = ()
    models: tuple = ()            # suggestions shown before "Load models" is pressed
    tools: bool = True            # speaks native tool calling (individual models may still refuse)
    whole_brain: bool = False     # owns persona, memory and tools itself (enterprise/); not a chat model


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
             "gemini-3.5-flash-lite", env_key="GEMINI_API_KEY", key_url="https://aistudio.google.com/apikey",
             blurb="Quick and clever, with a generous free tier.",
             tags=("Free tier", "Fast"),
             models=("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-2.5-flash-lite")),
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
    Provider("custom", "Custom server", "openai", "", "", needs_key=False, env_key="KAKI_LLM_API_KEY",
             blurb="Any OpenAI-compatible endpoint: vLLM, llama.cpp, Jan, DeepSeek, Mistral, Together...",
             tags=("Advanced",)),
]}

# Whole-brain providers from the optional enterprise/ package (core/plugins.py); none when it isn't installed.
for _spec in _plugins.provider_specs():
    PROVIDERS[_spec["id"]] = Provider(**_spec)

# Providers that can answer a plain chat request (everything except whole brains).
CHAT_PROVIDERS = tuple(pid for pid, p in PROVIDERS.items() if not p.whole_brain)


def is_whole_brain(provider: str) -> bool:
    spec = PROVIDERS.get(provider)
    return bool(spec and spec.whole_brain)

# Model ids a /models listing returns that can't hold a conversation.
_NON_CHAT = re.compile(r"embed|whisper|tts|dall-e|moderation|image|imagen|audio|realtime|transcribe|aqa|search|vision-preview|guard", re.I)


class LLMError(RuntimeError):
    """A failure with a message a non-technical person can act on (`hint` says how to fix it)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


class ToolsUnsupported(LLMError):
    """The server or model refused a request because it carried tools. Retry without them."""


@dataclass
class ToolCall:
    """One tool the model asked to run. `error` is set when its arguments weren't valid JSON."""
    id: str
    name: str
    arguments: dict = field(default_factory=dict)
    error: str = ""
    extra_content: Optional[dict] = None

    def as_dict(self) -> dict:
        out = {"id": self.id, "name": self.name, "arguments": self.arguments}
        if self.extra_content:
            out["extra_content"] = self.extra_content
        return out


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
        if spec.whole_brain:
            raise LLMError(f"{spec.name} is a complete brain, not a chat model.",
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


def _has_tool_turns(messages: List[dict]) -> bool:
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)


def _tool_turns(messages: List[dict]):
    """
    Like _split_messages, but keeps tool calls and tool results. Messages use one neutral shape:
        {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "arguments": {...}}]}
        {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}
    -> (system, turns) where each turn is {"role": "user"|"assistant", "parts": [...]} and a part is
    ("text", str) | ("tool_use", id, name, args) | ("tool_result", id, name, content). Tool results
    count as the user's side of the conversation, which is how Anthropic models them.
    """
    system = "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system").strip()
    turns: List[dict] = []

    def add(role, part):
        if turns and turns[-1]["role"] == role:
            parts = turns[-1]["parts"]
            if part[0] == "text" and parts and parts[-1][0] == "text":
                parts[-1] = ("text", parts[-1][1] + "\n\n" + part[1])
            else:
                parts.append(part)
        else:
            turns.append({"role": role, "parts": [part]})

    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool":
            add("user", ("tool_result", str(m.get("tool_call_id") or ""), str(m.get("name") or ""),
                         str(m.get("content") or "")))
            continue
        role = "assistant" if role in ("assistant", "model") else "user"
        content = str(m.get("content") or "").strip()
        if content:
            add(role, ("text", content))
        for tc in (m.get("tool_calls") or []) if role == "assistant" else []:
            add("assistant", ("tool_use", str(tc.get("id") or ""), str(tc.get("name") or ""),
                              dict(tc.get("arguments") or {}), tc.get("extra_content")))
    if not turns:
        turns, system = [{"role": "user", "parts": [("text", system or "Hello.")]}], ""
    elif turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "parts": [("text", "(continuing our conversation)")]})
    return system, turns


def _anthropic_turns(turns: List[dict]) -> List[dict]:
    out = []
    for t in turns:
        parts = t["parts"]
        if len(parts) == 1 and parts[0][0] == "text":
            out.append({"role": t["role"], "content": parts[0][1]})
            continue
        blocks = []
        # Anthropic wants tool_result blocks first in the user turn that answers a tool_use.
        for p in sorted(parts, key=lambda p: 0 if p[0] == "tool_result" else 1):
            if p[0] == "text":
                blocks.append({"type": "text", "text": p[1]})
            elif p[0] == "tool_use":
                blocks.append({"type": "tool_use", "id": p[1], "name": p[2], "input": p[3]})
            else:
                blocks.append({"type": "tool_result", "tool_use_id": p[1], "content": p[3]})
        out.append({"role": t["role"], "content": blocks})
    return out


def _openai_turns(turns: List[dict]) -> List[dict]:
    out = []
    for t in turns:
        texts = "\n\n".join(p[1] for p in t["parts"] if p[0] == "text")
        if t["role"] == "assistant":
            calls = []
            for p in t["parts"]:
                if p[0] != "tool_use":
                    continue
                call = {"id": p[1], "type": "function",
                        "function": {"name": p[2], "arguments": json.dumps(p[3], ensure_ascii=False)}}
                if len(p) > 4 and p[4]:
                    call["extra_content"] = p[4]
                calls.append(call)
            msg = {"role": "assistant", "content": texts or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        # Tool results must directly follow the assistant message that asked for them.
        for p in t["parts"]:
            if p[0] == "tool_result":
                out.append({"role": "tool", "tool_call_id": p[1], "content": p[3]})
        if texts:
            out.append({"role": "user", "content": texts})
    return out


def _tool_specs(tools: List[dict], protocol: str) -> List[dict]:
    """Neutral {"name", "description", "parameters"} tool specs in the wire format `protocol` expects."""
    out = []
    for t in tools:
        params = t.get("parameters") or {"type": "object", "properties": {}}
        if protocol == "anthropic":
            out.append({"name": t["name"], "description": t.get("description", ""), "input_schema": params})
        else:
            out.append({"type": "function",
                        "function": {"name": t["name"], "description": t.get("description", ""), "parameters": params}})
    return out


def _parse_arguments(raw) -> tuple:
    """-> (arguments dict, error string). Models occasionally emit broken or empty JSON."""
    if isinstance(raw, dict):
        return raw, ""
    raw = (raw or "").strip()
    if not raw:
        return {}, ""
    try:
        value = json.loads(raw)
    except ValueError:
        return {}, "the tool arguments weren't valid JSON"
    if not isinstance(value, dict):
        return {}, "the tool arguments must be a JSON object"
    return value, ""


# (provider, url, model) combinations that refused tools once; later calls skip tools up front.
_NO_TOOLS = set()
_NO_TOOLS_LOCK = threading.Lock()


def _tools_key(cfg: "LLMConfig"):
    return (cfg.provider, cfg.url, cfg.model_id)


def supports_tools(cfg: "LLMConfig") -> bool:
    """Best knowledge of whether this provider + model accepts native tool calls."""
    spec = PROVIDERS.get(cfg.provider)
    if spec is None or not spec.tools:
        return False
    with _NO_TOOLS_LOCK:
        return _tools_key(cfg) not in _NO_TOOLS


def _mark_no_tools(cfg: "LLMConfig"):
    with _NO_TOOLS_LOCK:
        _NO_TOOLS.add(_tools_key(cfg))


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
    """POST a streaming request; retry once without `temperature` or `stream_options` if refused."""
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=body, stream=True,
                                 timeout=(3 if cfg.spec.local else 10, cfg.timeout))
        except (requests.ConnectionError, requests.Timeout) as e:
            raise _connect_error(cfg, e) from None
        if resp.status_code in (400, 422) and attempt < 2:
            detail = _error_text(resp).lower()
            if "temperature" in body and "temperature" in detail and "tool" not in detail and "function" not in detail:
                resp.close()
                body = {k: v for k, v in body.items() if k != "temperature"}
                continue
            if "stream_options" in body and "stream_options" in detail:
                resp.close()
                body = {k: v for k, v in body.items() if k != "stream_options"}
                continue
        if resp.status_code in (400, 404, 422, 501) and body.get("tools"):
            detail = _error_text(resp).lower()
            if "tool" in detail or "function" in detail:
                resp.close()
                _mark_no_tools(cfg)
                raise ToolsUnsupported(f"{cfg.spec.name} model '{cfg.model_id}' can't use tools.",
                                       "Pick a model that supports tool calling, or Kaki will just chat.")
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
        h["HTTP-Referer"], h["X-Title"] = APP_URL, "Kaki"
    return h


def _anthropic_headers(cfg: LLMConfig) -> dict:
    return {"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json",
            "accept": "text/event-stream", "accept-encoding": "identity"}


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------

# ---- resource use: every call is reported to listeners (Kaki's compute need, emotion/needs.py) ----
_usage_listeners: List = []


def add_usage_listener(callback) -> None:
    """callback(cfg, tokens_in, tokens_out, estimated) after every model call (also cancelled or failed
    ones). Token counts come from the provider when it reports them, else ~4 characters per token."""
    if callback not in _usage_listeners:
        _usage_listeners.append(callback)


def remove_usage_listener(callback) -> None:
    if callback in _usage_listeners:
        _usage_listeners.remove(callback)


def _report_usage(cfg, usage: dict, prompt_chars: int, out_chars: int):
    if not _usage_listeners:
        return
    tin, tout = usage.get("in"), usage.get("out")
    estimated = tin is None or tout is None
    tin = tin if tin is not None else prompt_chars / 4.0
    tout = tout if tout is not None else out_chars / 4.0
    for cb in list(_usage_listeners):
        try:
            cb(cfg, float(tin), float(tout), estimated)
        except Exception as e:
            print(f"[LLM] usage listener failed: {e!r}")


def stream_events(cfg: LLMConfig, messages: List[dict], tools: Optional[List[dict]] = None, cancel=None,
                  max_tokens: int = 1024) -> Iterator[Union[str, ToolCall]]:
    """
    Yield text deltas (str) as the model writes them, then any ToolCall it made. `tools` is a list of
    neutral {"name", "description", "parameters"} specs; `cancel` is an optional threading.Event.
    Raises ToolsUnsupported (before anything is yielded) if the model refuses tools.
    Every call's token use is reported to add_usage_listener() callbacks when it ends.
    """
    usage: dict = {}
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages) + len(json.dumps(tools or []))
    out_chars = 0
    started = False
    try:
        for ev in _stream_events(cfg, messages, tools, cancel, max_tokens, usage):
            started = True
            out_chars += len(ev) if isinstance(ev, str) else len(json.dumps(getattr(ev, "arguments", {}) or {}))
            yield ev
    finally:
        if started or usage:
            _report_usage(cfg, usage, prompt_chars, out_chars)


def _stream_events(cfg: LLMConfig, messages: List[dict], tools: Optional[List[dict]], cancel, max_tokens: int,
                   usage: dict) -> Iterator[Union[str, ToolCall]]:
    cfg.check()
    if tools and not supports_tools(cfg):
        raise ToolsUnsupported(f"{cfg.spec.name} model '{cfg.model_id}' can't use tools.",
                               "Pick a model that supports tool calling, or Kaki will just chat.")
    structured = bool(tools) or _has_tool_turns(messages)
    if structured:
        system, tturns = _tool_turns(messages)
    else:
        system, turns = _split_messages(messages)

    if cfg.spec.protocol == "anthropic":
        body = {"model": cfg.model_id, "max_tokens": max_tokens,
                "messages": _anthropic_turns(tturns) if structured else turns, "stream": True}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = _tool_specs(tools, "anthropic")
        if cfg.temperature is not None:
            body["temperature"] = min(1.0, max(0.0, cfg.temperature))
        resp = _post_stream(cfg, f"{cfg.url}/messages", _anthropic_headers(cfg), body)
        blocks: Dict[int, dict] = {}
        try:
            for data in _sse_data(resp, cancel):
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                kind = ev.get("type")
                if kind == "message_start":
                    u = (ev.get("message") or {}).get("usage") or {}
                    if u.get("input_tokens") is not None:
                        usage["in"] = u["input_tokens"]
                elif kind == "message_delta" and (ev.get("usage") or {}).get("output_tokens") is not None:
                    usage["out"] = ev["usage"]["output_tokens"]
                if kind == "content_block_start":
                    block = ev.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        blocks[ev.get("index", len(blocks))] = {"id": block.get("id", ""), "name": block.get("name", ""),
                                                                "json": ""}
                elif kind == "content_block_delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield delta["text"]
                    elif delta.get("type") == "input_json_delta" and ev.get("index") in blocks:
                        blocks[ev["index"]]["json"] += delta.get("partial_json") or ""
                elif kind == "error":
                    raise LLMError(f"Claude stopped: {(ev.get('error') or {}).get('message', 'unknown error')}")
                elif kind == "message_stop":
                    break
        finally:
            resp.close()
        for _, b in sorted(blocks.items()):
            args, err = _parse_arguments(b["json"])
            yield ToolCall(b["id"], b["name"], args, err)
        return

    # OpenAI-compatible. max_tokens is left out on purpose: OpenAI's reasoning models reject it, and
    # spoken replies are kept short by the persona prompt instead.
    if structured:
        msgs = ([{"role": "system", "content": system}] if system else []) + _openai_turns(tturns)
    else:
        msgs = ([{"role": "system", "content": system}] if system else []) + turns
    body = {"messages": msgs, "stream": True, "stream_options": {"include_usage": True}}
    if cfg.model_id:
        body["model"] = cfg.model_id
    if cfg.temperature is not None:
        body["temperature"] = cfg.temperature
    if tools:
        body["tools"] = _tool_specs(tools, "openai")
    resp = _post_stream(cfg, f"{cfg.url}/chat/completions", _openai_headers(cfg), body)
    calls: Dict[object, dict] = {}
    try:
        for data in _sse_data(resp, cancel):
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("error"):
                raise LLMError(f"{cfg.spec.name} stopped: {_error_text_from(ev)}")
            u = ev.get("usage") or {}
            if isinstance(u, dict) and u.get("prompt_tokens") is not None:
                pin = int(u["prompt_tokens"])
                pout = int(u.get("completion_tokens") or 0)
                if u.get("total_tokens") is not None:
                    # Include thinking/reasoning tokens if a provider counts them in total_tokens beyond completion_tokens.
                    pout = max(pout, int(u["total_tokens"]) - pin)
                usage["in"] = pin
                usage["out"] = pout
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if text:
                    yield text
                for tc in delta.get("tool_calls") or []:
                    # Fragments of one call share an index; some servers send whole calls without one.
                    key = tc.get("index")
                    if key is None:
                        key = tc.get("id") or len(calls)
                    slot = calls.setdefault(key, {"id": "", "name": "", "args": "", "extra_content": None})
                    fn = tc.get("function") or {}
                    slot["id"] = slot["id"] or tc.get("id") or ""
                    slot["name"] = slot["name"] or fn.get("name") or ""
                    if tc.get("extra_content") and not slot["extra_content"]:
                        slot["extra_content"] = tc["extra_content"]
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        slot["args"] = args
                    elif args:
                        slot["args"] += args
    finally:
        resp.close()
    for n, (_, c) in enumerate(calls.items()):
        args, err = _parse_arguments(c["args"])
        yield ToolCall(c["id"] or f"call_{n}", c["name"], args, err, c["extra_content"])


def stream_chat(cfg: LLMConfig, messages: List[dict], cancel=None, max_tokens: int = 1024) -> Iterator[str]:
    """Yield text deltas as the model writes them. `cancel` is an optional threading.Event."""
    for ev in stream_events(cfg, messages, cancel=cancel, max_tokens=max_tokens):
        if isinstance(ev, str):
            yield ev


def chat_with_tools(cfg: LLMConfig, messages: List[dict], tools: List[dict], max_tokens: int = 1024) -> dict:
    """
    One non-streaming turn that may call tools. -> {"content": str, "tool_calls": [ToolCall]}.
    Raises ToolsUnsupported if the model can't take tools (callers then fall back to plain chat).
    """
    text, calls = [], []
    for ev in stream_events(cfg, messages, tools=tools, max_tokens=max_tokens):
        (calls if isinstance(ev, ToolCall) else text).append(ev)
    return {"content": "".join(text).strip(), "tool_calls": calls}


def _error_text_from(ev: dict) -> str:
    err = ev.get("error")
    return str(err.get("message") if isinstance(err, dict) else err)[:300]


def chat(cfg: LLMConfig, messages: List[dict], max_tokens: int = 1024) -> str:
    return "".join(stream_chat(cfg, messages, max_tokens=max_tokens)).strip()


def list_models(cfg: LLMConfig) -> List[str]:
    """Model ids the server offers, best guess first. Raises LLMError with a friendly hint."""
    spec = cfg.spec
    if spec.whole_brain:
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
        raise LLMError(f"{spec.name} returned a model list Kaki couldn't read.", "Type the model name instead.")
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
        {"role": "system", "content": "You are Kaki, a friendly voice assistant. Reply in one short, warm sentence."},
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

    @property
    def supports_tools(self) -> bool:
        return supports_tools(self.cfg)

    def chat(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Dict:
        """
        -> {"content": str} or, with `tools`, {"content", "tool_calls": [ToolCall], "tools_used": bool}.
        A model that refuses tools gets the same messages again without them ("tools_used": False).
        """
        if not tools:
            return {"content": chat(self.cfg, messages)}
        try:
            out = chat_with_tools(self.cfg, messages, tools)
            out["tools_used"] = True
            return out
        except ToolsUnsupported:
            return {"content": chat(self.cfg, messages), "tool_calls": [], "tools_used": False}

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
