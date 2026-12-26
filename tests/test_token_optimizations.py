"""Tests for Gemini default model, streaming usage metering, cheap_model persistence, and prefix-cache ordering."""

import datetime as dt
import io
import json
import threading

import pytest

import core.agent as agent_mod
import core.llm as llm
from core.brains import DEFAULT_SYSTEM_PROMPT, LLMBrain
from core.inner_life import InnerLife
from core.llm import PROVIDERS, LLMConfig, add_usage_listener, remove_usage_listener, stream_events
from core.settings import Settings
from emotion.needs import Budget
from memory.plastic_memory import EmotionGatedMemory, PlasticConfig, PlasticMemory
from tools.registry import Tool, ToolRegistry


class FakeResp:
    def __init__(self, events=None, status=200, body=None):
        self.status_code = status
        lines = "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in (events or []))
        self.raw = io.BytesIO(lines.encode("utf-8"))
        self._body = body
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body

    def close(self):
        pass


def test_gemini_default_model_is_flash_lite():
    spec = PROVIDERS["gemini"]
    assert spec.default_model == "gemini-3.5-flash-lite"
    assert "gemini-3.5-flash-lite" in spec.models


def test_stream_options_sent_and_thinking_tokens_metered(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        calls.append(json)
        return FakeResp([
            {"choices": [{"delta": {"content": "Hi!"}}]},
            {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 40, "total_tokens": 1450}},
            "[DONE]",
        ])

    monkeypatch.setattr(llm.requests, "post", fake_post)
    seen_usage = []
    cb = lambda cfg, tin, tout, est: seen_usage.append((tin, tout, est))
    add_usage_listener(cb)
    try:
        cfg = LLMConfig(provider="gemini", api_key="k", model="gemini-3.5-flash-lite")
        out = "".join(stream_events(cfg, [{"role": "user", "content": "hello"}]))
    finally:
        remove_usage_listener(cb)

    assert out == "Hi!"
    assert calls[0]["stream_options"] == {"include_usage": True}
    # total_tokens (1450) - prompt_tokens (1200) = 250 captures 210 hidden thinking tokens
    assert seen_usage == [(1200.0, 250.0, False)]


def test_post_stream_retries_without_unsupported_stream_options(monkeypatch):
    calls = []
    responses = [
        FakeResp(status=400, body={"error": {"message": "Unknown field: stream_options"}}),
        FakeResp([{"choices": [{"delta": {"content": "Recovered"}}]}, "[DONE]"]),
    ]

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        calls.append(dict(json))
        return responses.pop(0)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    cfg = LLMConfig(provider="openai", api_key="k", model="m")
    out = "".join(stream_events(cfg, [{"role": "user", "content": "hi"}]))
    assert out == "Recovered"
    assert len(calls) == 2
    assert "stream_options" in calls[0]
    assert "stream_options" not in calls[1]


def test_cheap_model_persists_and_validates(tmp_path):
    path = str(tmp_path / "settings.json")
    s = Settings(path)
    s.update({"brain": {"cheap_model": "gemini-2.5-flash-lite"}})
    assert s.cheap_model() == "gemini-2.5-flash-lite"
    assert s.public()["brain"]["cheap_model"] == "gemini-2.5-flash-lite"

    reloaded = Settings(path)
    assert reloaded.cheap_model() == "gemini-2.5-flash-lite"
    assert reloaded.public()["brain"]["cheap_model"] == "gemini-2.5-flash-lite"

    with pytest.raises(ValueError):
        s.update({"brain": {"cheap_model": "bad\nmodel"}})


def test_prefix_cache_ordering_keeps_static_prefix_identical(tmp_path, monkeypatch):
    pm = PlasticMemory(path=None, config=PlasticConfig(capacity=50), autosave=False)
    pm.write("My dog Bruno loves peanut butter.", valence=0.8, arousal=0.7)
    pm.write("My sister Divya plays violin.", valence=0.8, arousal=0.7)
    hook = EmotionGatedMemory(pm)

    il = InnerLife(
        path=str(tmp_path / "il.json"),
        budget=lambda: Budget(tokens_per_day=1000),
        autosave=False,
    )
    # Trigger compute deficit so <FELT_SENSE> appears.
    il.record_usage(tokens_in=800, tokens_out=400, background=True)

    reg = ToolRegistry()
    reg.register(Tool("ping", "Ping test", lambda a: "pong", requires_approval=False))

    captured = []

    def fake_stream_events(cfg, messages, tools=None, cancel=None, max_tokens=1024):
        captured.append(messages[0]["content"])
        yield "Ok."

    monkeypatch.setattr(agent_mod, "stream_events", fake_stream_events)
    monkeypatch.setattr(agent_mod, "supports_tools", lambda cfg: True)

    class FakeDatetime:
        values = [
            dt.datetime(2026, 12, 26, 10, 0, tzinfo=dt.timezone.utc),
            dt.datetime(2026, 12, 26, 10, 15, tzinfo=dt.timezone.utc),
        ]
        idx = 0

        @classmethod
        def now(cls):
            v = cls.values[min(cls.idx, len(cls.values) - 1)]
            cls.idx += 1
            return v

    monkeypatch.setattr(agent_mod, "datetime", FakeDatetime)

    brain = LLMBrain(
        LLMConfig(provider="gemini", api_key="k", model="gemini-3.5-flash-lite"),
        toolbox=lambda: (reg, None),
        memory=lambda: hook,
        inner=lambda: il,
    )
    list(brain.sentences("how is Bruno the dog?", "s1", threading.Event()))
    # Change urgency/urges on turn 2 too.
    il.record_usage(tokens_in=2000, tokens_out=1000, background=True)
    list(brain.sentences("what does Divya play?", "s1", threading.Event()))

    assert len(captured) == 2
    sys1, sys2 = captured

    for sys_text in (sys1, sys2):
        idx_persona = sys_text.index(DEFAULT_SYSTEM_PROMPT.strip()[:40])
        idx_const = sys_text.index("<CONSTITUTION>")
        idx_purpose = sys_text.index("<PURPOSE>")
        idx_identity = sys_text.index("<IDENTITY>")
        idx_rules = sys_text.index(agent_mod.TOOL_GUIDE_RULES[:40])
        idx_felt = sys_text.index("<FELT_SENSE>")
        idx_mem = sys_text.index("<EMOTIONAL_MEMORY>")
        idx_time = sys_text.index("The current local date and time is")
        assert idx_persona < idx_const < idx_purpose < idx_identity < idx_rules
        assert idx_rules < idx_felt
        assert idx_rules < idx_mem
        assert idx_felt < idx_mem < idx_time

    # Everything before the first dynamic marker (<FELT_SENSE>) is byte-identical and > 4000 chars (~1000+ tokens).
    prefix1 = sys1[: sys1.index("<FELT_SENSE>")]
    prefix2 = sys2[: sys2.index("<FELT_SENSE>")]
    assert prefix1 == prefix2
    assert len(prefix1) > 4000
    assert "Bruno" in sys1 and "Divya" in sys2
    assert "10:00" in sys1 and "10:15" in sys2
