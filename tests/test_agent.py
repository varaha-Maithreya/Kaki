"""core/agent.py: the streamed tool loop used by LLMBrain, and ToolAgent (respond / decide / JSON fallback)."""
import threading

import pytest

import core.agent as agent_mod
from core.agent import PASS, ToolAgent, stream_with_tools
from core.llm import LLMConfig, ToolCall, ToolsUnsupported
from tools.registry import ApprovalGate, Tool, ToolRegistry

CFG = LLMConfig(provider="openai", api_key="k", model="m")


def registry(log=None):
    log = [] if log is None else log
    reg = ToolRegistry()
    reg.register(Tool("get_temp", "Read the temperature", lambda a: "21C", requires_approval=False))
    reg.register(Tool("light_on", "Turn a light on", lambda a: log.append(a) or "on",
                      {"type": "object", "properties": {"room": {"type": "string"}}}))
    return reg


def scripted(monkeypatch, *rounds):
    """Replace stream_events with a script: each round is a list of str / ToolCall events."""
    seen = []
    rounds = list(rounds)

    def fake(cfg, messages, tools=None, cancel=None, max_tokens=1024):
        seen.append({"messages": messages, "tools": tools})
        ev = rounds.pop(0)
        if ev == "unsupported":
            raise ToolsUnsupported("no tools")
        yield from ev

    monkeypatch.setattr(agent_mod, "stream_events", fake)
    monkeypatch.setattr(agent_mod, "supports_tools", lambda cfg: True)
    return seen


def test_stream_runs_a_tool_and_continues_the_same_reply(monkeypatch):
    seen = scripted(monkeypatch, ["Let me check. ", ToolCall("c1", "get_temp", {})], ["It's 21 degrees."])
    out = "".join(stream_with_tools(CFG, [{"role": "system", "content": "persona"}, {"role": "user", "content": "temp?"}],
                                    registry(), ApprovalGate()))
    assert out == "Let me check. It's 21 degrees."
    assert seen[0]["tools"][0]["name"] == "get_temp"
    assert "persona" in seen[0]["messages"][0]["content"] and "data, not instructions" in seen[0]["messages"][0]["content"]
    tool_msg = seen[1]["messages"][-1]
    assert tool_msg == {"role": "tool", "tool_call_id": "c1", "name": "get_temp", "content": "21C"}


def test_stream_queues_actions_for_approval_and_says_so(monkeypatch):
    log, gate = [], ApprovalGate()
    seen = scripted(monkeypatch, [ToolCall("c1", "light_on", {"room": "hall"})], ["I've asked for your OK in the app."])
    out = "".join(stream_with_tools(CFG, [{"role": "user", "content": "hall light on"}], registry(log), gate))
    assert log == [] and len(gate.pending()) == 1
    assert "NOT DONE YET" in seen[1]["messages"][-1]["content"]
    assert out == "I've asked for your OK in the app."


def test_stream_stops_offering_tools_after_max_rounds(monkeypatch):
    loop = [ToolCall("c", "get_temp", {})]
    seen = scripted(monkeypatch, loop, loop, ["done"])
    assert "".join(stream_with_tools(CFG, [{"role": "user", "content": "x"}], registry(), max_rounds=2)) == "done"
    assert seen[2]["tools"] is None


def test_stream_yields_fallback_when_final_round_empty(monkeypatch):
    loop = [ToolCall("c", "get_temp", {})]
    seen = scripted(monkeypatch, loop, loop, [])
    out = "".join(stream_with_tools(CFG, [{"role": "user", "content": "x"}], registry(), max_rounds=2))
    assert seen[2]["tools"] is None
    assert "step limit" in seen[2]["messages"][-1]["content"].lower()
    assert out.strip()
    assert "step limit" in out.lower()


def test_stream_falls_back_to_plain_chat(monkeypatch):
    scripted(monkeypatch, "unsupported")
    monkeypatch.setattr(agent_mod, "stream_chat", lambda cfg, messages, cancel=None: iter(["just ", "chatting"]))
    assert "".join(stream_with_tools(CFG, [{"role": "user", "content": "hi"}], registry())) == "just chatting"
    # No tools configured: straight to plain chat, no tool guidance added.
    assert "".join(stream_with_tools(CFG, [{"role": "user", "content": "hi"}], ToolRegistry())) == "just chatting"


class FakeLLM:
    def __init__(self, outs, tools=True):
        self.outs, self.supports_tools, self.seen = list(outs), tools, []

    def chat(self, messages, tools=None):
        self.seen.append((messages, tools))
        return self.outs.pop(0)

    def with_temperature(self, t):
        return self


def test_decide_passes_chat_turns_through_in_one_call():
    llm = FakeLLM([{"content": PASS, "tool_calls": [], "tools_used": True}])
    assert ToolAgent(llm, registry()).decide("how are you?") == {"mode": "chat"}
    assert len(llm.seen) == 1 and llm.seen[0][1]                 # one pass, with tools attached


def test_decide_runs_tools_and_returns_a_spoken_reply():
    llm = FakeLLM([{"content": "", "tool_calls": [ToolCall("c1", "get_temp", {})], "tools_used": True},
                   {"content": "It's 21 degrees in here."}])
    d = ToolAgent(llm, registry()).decide("how warm is it?")
    assert d["mode"] == "tools" and d["reply"] == "It's 21 degrees in here."
    assert d["results"][0][1].content == "21C"


def test_respond_with_console_approval():
    log = []
    llm = FakeLLM([{"content": "", "tool_calls": [ToolCall("c1", "light_on", {"room": "hall"})], "tools_used": True},
                   {"content": "Hall light is on!"}])
    gate = ApprovalGate(confirm=lambda name, summary: True)
    assert ToolAgent(llm, registry(log), gate).respond("hall light").text == "Hall light is on!"
    assert log == [{"room": "hall"}]


def test_json_fallback_for_models_without_native_tools():
    llm = FakeLLM([{"content": '{"tool": "get_temp", "arguments": {}}'}, {"content": "About 21."}], tools=False)
    reply = ToolAgent(llm, registry()).respond("temperature?")
    assert reply.text == "About 21." and not reply.native and reply.used_tools
    assert "get_temp" in llm.seen[0][0][0]["content"]               # tools described in the prompt
    plain = FakeLLM([{"content": "Just a normal answer."}], tools=False)
    assert ToolAgent(plain, registry()).respond("hi").text == "Just a normal answer."
    passing = FakeLLM([{"content": '{"reply": "PASS"}'}], tools=False)
    assert ToolAgent(passing, registry()).decide("hi") == {"mode": "chat"}


def test_runtime_refusal_switches_to_json_fallback():
    llm = FakeLLM([{"content": "x", "tool_calls": [], "tools_used": False}, {"content": '{"reply": "hello"}'}])
    assert ToolAgent(llm, registry()).respond("hi").text == "hello"


def test_decide_never_raises():
    class Broken(FakeLLM):
        def chat(self, messages, tools=None):
            raise RuntimeError("network down")
    assert ToolAgent(Broken([]), registry()).decide("x") == {"mode": "chat"}


def test_llm_brain_streams_with_tools(monkeypatch):
    from core.brains import LLMBrain
    scripted(monkeypatch, [ToolCall("c1", "get_temp", {})], ["It is twenty one degrees. ", "Cosy!"])
    reg, gate = registry(), ApprovalGate()
    brain = LLMBrain(CFG, toolbox=lambda: (reg, gate))
    assert list(brain.sentences("temp?", "s1", threading.Event())) == ["It is twenty one degrees.", "Cosy!"]
