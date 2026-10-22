"""tools/mcp_client.py: server config validation, tool discovery and calls with a faked MCP SDK, plus a
real stdio round trip when the `mcp` package is installed."""
import importlib.util
import os
import sys
import time
import types
from contextlib import asynccontextmanager

import pytest

import tools.mcp_client as mc
from core.llm import ToolCall
from tools.registry import ApprovalGate, ToolRegistry

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "mcp_echo_server.py")


class FakeSession:
    calls = []

    def __init__(self, read, write):
        assert (read, write) == ("r", "w")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def initialize(self):
        pass

    async def list_tools(self):
        return types.SimpleNamespace(tools=[
            types.SimpleNamespace(name="search", description="Search notes",
                                  inputSchema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                                  annotations=types.SimpleNamespace(readOnlyHint=True)),
            types.SimpleNamespace(name="delete_note", description="Delete a note", inputSchema=None, annotations=None),
        ])

    async def call_tool(self, name, arguments):
        FakeSession.calls.append((name, arguments))
        if name == "search":
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=f"found {arguments['q']}")],
                                         isError=False)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="no such note")], isError=True)


@pytest.fixture
def fake_sdk(monkeypatch):
    FakeSession.calls = []
    seen = {}

    class Params:
        def __init__(self, **kw):
            seen["stdio"] = kw

    @asynccontextmanager
    async def stdio_client(params):
        yield ("r", "w")

    def http_client(url, headers=None):
        seen["http"] = (url, headers)

        @asynccontextmanager
        async def cm():
            yield ("r", "w", lambda: "session-id")      # mcp 1.x shape: a third item
        return cm()

    monkeypatch.setattr(mc, "_mcp_sdk", lambda: (FakeSession, Params, stdio_client, http_client))
    return seen


def test_config_validation():
    ok = mc.validate_server_config({"name": "notes", "command": "npx", "args": ["-y", "notes-mcp"], "env": {"A": "1"}})
    assert ok["command"] == "npx" and ok["enabled"] and ok["read_only_tools"] == []
    for bad in ({"name": "has space", "command": "x"}, {"name": "x"}, {"name": "x", "command": "a", "url": "http://b"},
                {"name": "x", "url": "file:///etc/passwd"}, {"name": "x", "command": "a", "args": "rm -rf"},
                {"name": "x", "command": "a", "env": {"A": 1}}):
        with pytest.raises(ValueError):
            mc.validate_server_config(bad)


def test_registry_names_are_safe_and_bounded():
    assert mc.registry_name("notes", "search.v2") == "mcp_notes_search_v2"
    long = mc.registry_name("server", "x" * 100)
    assert len(long) == 64 and long == mc.registry_name("server", "x" * 100)


def test_discovers_tools_and_registers_them_with_approval_rules(fake_sdk):
    reg = ToolRegistry()
    manager = mc.McpManager([{"name": "notes", "command": "notes-mcp", "env": {"TOKEN": "t"},
                              "trust_read_only_hints": True}])
    manager.start(reg, wait=5)
    try:
        assert manager.status["notes"] == {"state": "ready", "detail": "2 tools"}
        assert fake_sdk["stdio"]["command"] == "notes-mcp" and fake_sdk["stdio"]["env"] == {"TOKEN": "t"}
        search, delete = reg.get("mcp_notes_search"), reg.get("mcp_notes_delete_note")
        assert search.description.startswith("[from MCP server 'notes']")
        assert not search.requires_approval          # read-only hint trusted for this server
        assert delete.requires_approval and delete.parameters == {"type": "object", "properties": {}}

        r = reg.execute(ToolCall("1", "mcp_notes_search", {"q": "milk"}))
        assert r.ok and r.content == "found milk"
        gate = ApprovalGate()
        pending = reg.execute(ToolCall("2", "mcp_notes_delete_note", {"id": "1"}), gate)
        assert pending.pending_id and FakeSession.calls == [("search", {"q": "milk"})]
        failed = reg.run_approved(gate, pending.pending_id)
        assert not failed.ok and failed.content == "no such note"
    finally:
        manager.close(reg)
    assert "mcp_notes_search" not in reg


def test_read_only_hints_are_ignored_unless_trusted(fake_sdk):
    reg = ToolRegistry()
    manager = mc.McpManager([{"name": "notes", "url": "https://mcp.example/mcp", "headers": {"Authorization": "Bearer x"}},
                             {"name": "off", "command": "x", "enabled": False},
                             {"name": "bad name!", "command": "x"}])
    manager.start(reg, wait=5)
    try:
        assert fake_sdk["http"] == ("https://mcp.example/mcp", {"Authorization": "Bearer x"})
        assert reg.get("mcp_notes_search").requires_approval
        assert manager.status["off"]["state"] == "disabled" and manager.status["bad name!"]["state"] == "error"
    finally:
        manager.close(reg)


def test_server_that_fails_to_start_is_reported(monkeypatch):
    def broken():
        raise mc.ToolError("MCP support isn't installed.", "Run: pip install mcp")
    monkeypatch.setattr(mc, "_mcp_sdk", broken)
    reg = ToolRegistry()
    manager = mc.McpManager([{"name": "notes", "command": "x"}])
    manager.start(reg, wait=5)
    assert manager.status["notes"]["state"] == "error" and "pip install mcp" in manager.status["notes"]["detail"]
    assert len(reg) == 0


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="the mcp package isn't installed")
def test_real_stdio_server_round_trip():
    reg = ToolRegistry()
    manager = mc.McpManager([{"name": "echo", "command": sys.executable, "args": [FIXTURE], "read_only_tools": ["echo"]}])
    manager.start(reg, wait=30)
    try:
        assert manager.status["echo"]["state"] == "ready", manager.status
        assert reg.execute(ToolCall("1", "mcp_echo_echo", {"text": "namaste"})).content == "echo: namaste"
        assert reg.execute(ToolCall("2", "mcp_echo_add", {"a": 2, "b": 3}), ApprovalGate(confirm=lambda n, s: True)).content == "5"
        assert reg.get("mcp_echo_add").requires_approval
    finally:
        manager.close(reg)
        time.sleep(0.2)
