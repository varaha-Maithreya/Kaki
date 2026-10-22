"""core/llm.py native tool calling against fake OpenAI-compatible and Anthropic streams (no network)."""
import io
import json

import pytest

import core.llm as llm
from core.llm import ChatLLM, LLMConfig, ToolCall, ToolsUnsupported, chat_with_tools, stream_events

TOOLS = [{"name": "ha_get_state", "description": "Read a state",
          "parameters": {"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]}}]


class FakeResp:
    def __init__(self, events=None, status=200, body=None):
        self.status_code = status
        lines = "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in (events or []))
        self.raw = io.BytesIO(lines.encode())
        self._body = body
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body

    def close(self):
        pass


@pytest.fixture
def post(monkeypatch):
    calls = []
    queue = []

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        calls.append({"url": url, "body": json})
        return queue.pop(0)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    llm._NO_TOOLS.clear()
    return calls, queue


def openai_cfg(**kw):
    return LLMConfig(provider="openai", api_key="sk-test", model="gpt-test", **kw)


def anthropic_cfg():
    return LLMConfig(provider="anthropic", api_key="sk-ant", model="claude-test")


def test_openai_streamed_tool_call_fragments_are_assembled(post):
    calls, queue = post
    queue.append(FakeResp([
        {"choices": [{"delta": {"content": "Sure, "}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                "function": {"name": "ha_get_state", "arguments": "{\"entity"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "_id\": \"light.kitchen\"}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        "[DONE]",
    ]))
    events = list(stream_events(openai_cfg(), [{"role": "user", "content": "kitchen light?"}], tools=TOOLS))
    assert events[0] == "Sure, "
    call = events[-1]
    assert isinstance(call, ToolCall) and call.name == "ha_get_state" and call.id == "call_1"
    assert call.arguments == {"entity_id": "light.kitchen"} and not call.error
    body = calls[0]["body"]
    assert body["tools"][0] == {"type": "function", "function": TOOLS[0]}


def test_openai_tool_results_are_sent_in_openai_shape(post):
    calls, queue = post
    queue.append(FakeResp([{"choices": [{"delta": {"content": "It's on."}}]}, "[DONE]"]))
    messages = [
        {"role": "system", "content": "be kind"},
        {"role": "user", "content": "kitchen light?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "ha_get_state",
                                                              "arguments": {"entity_id": "light.kitchen"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "ha_get_state", "content": "on"},
    ]
    out = chat_with_tools(openai_cfg(), messages, TOOLS)
    assert out == {"content": "It's on.", "tool_calls": []}
    msgs = calls[0]["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "be kind"}
    assert msgs[2]["role"] == "assistant" and msgs[2]["tool_calls"][0]["function"]["name"] == "ha_get_state"
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"entity_id": "light.kitchen"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "on"}


def test_anthropic_tool_use_stream_and_tool_result_shape(post):
    calls, queue = post
    queue.append(FakeResp([
        {"type": "message_start"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking."}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu_1",
                                                                      "name": "ha_get_state", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"entity_id\":"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": " \"light.hall\"}"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_stop"},
    ]))
    out = chat_with_tools(anthropic_cfg(), [{"role": "user", "content": "hall?"}], TOOLS)
    assert out["content"] == "Checking."
    assert out["tool_calls"][0].as_dict() == {"id": "tu_1", "name": "ha_get_state", "arguments": {"entity_id": "light.hall"}}
    body = calls[0]["body"]
    assert body["tools"][0] == {"name": "ha_get_state", "description": "Read a state", "input_schema": TOOLS[0]["parameters"]}

    queue.append(FakeResp([{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Off."}},
                           {"type": "message_stop"}]))
    chat_with_tools(anthropic_cfg(), [
        {"role": "user", "content": "hall?"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [out["tool_calls"][0].as_dict()]},
        {"role": "tool", "tool_call_id": "tu_1", "name": "ha_get_state", "content": "off"},
    ], TOOLS)
    turns = calls[1]["body"]["messages"]
    assert turns[1] == {"role": "assistant", "content": [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "tu_1", "name": "ha_get_state", "input": {"entity_id": "light.hall"}}]}
    assert turns[2] == {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "off"}]}


def test_bad_tool_json_is_reported_not_raised(post):
    _, queue = post
    queue.append(FakeResp([{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x", "function": {
        "name": "ha_get_state", "arguments": "{oops"}}]}}]}, "[DONE]"]))
    call = list(stream_events(openai_cfg(), [{"role": "user", "content": "hi"}], tools=TOOLS))[-1]
    assert call.arguments == {} and "valid JSON" in call.error


def test_model_without_tools_is_detected_remembered_and_chat_falls_back(post):
    calls, queue = post
    cfg = LLMConfig(provider="ollama", model="tiny")
    queue.append(FakeResp(status=400, body={"error": {"message": "registry.ollama.ai/library/tiny does not support tools"}}))
    with pytest.raises(ToolsUnsupported):
        list(stream_events(cfg, [{"role": "user", "content": "hi"}], tools=TOOLS))
    assert not llm.supports_tools(cfg)
    # ChatLLM retries the same messages as plain chat.
    queue.append(FakeResp([{"choices": [{"delta": {"content": "Hello!"}}]}, "[DONE]"]))
    out = ChatLLM(cfg).chat([{"role": "user", "content": "hi"}], tools=TOOLS)
    assert out == {"content": "Hello!", "tool_calls": [], "tools_used": False}
    assert "tools" not in calls[-1]["body"]
    assert len(calls) == 2          # the second call skipped the tools attempt entirely


def test_plain_stream_chat_unchanged_without_tools(post):
    calls, queue = post
    queue.append(FakeResp([{"choices": [{"delta": {"content": "a"}}]}, {"choices": [{"delta": {"content": "b"}}]}, "[DONE]"]))
    assert "".join(llm.stream_chat(openai_cfg(), [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}])) == "ab"
    body = calls[0]["body"]
    assert "tools" not in body and body["messages"] == [{"role": "user", "content": "x\n\ny"}]


def test_crm_provider_never_claims_tools():
    assert not llm.supports_tools(LLMConfig(provider="crm"))
