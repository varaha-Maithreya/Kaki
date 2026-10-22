"""Reminders (persisted, fired once, delivered when idle), engine tool wiring, and tool settings."""
import json
import time
from datetime import datetime, timedelta

import pytest

from core.engine import Engine
from core.llm import ToolCall
from core.settings import Settings
from tools import build_registry
from tools.reminders import ReminderScheduler, ReminderStore, make_tools
from tools.registry import ToolRegistry


def test_store_persists_and_each_reminder_fires_once(tmp_path):
    path = str(tmp_path / "reminders.json")
    store = ReminderStore(path)
    soon = store.add("call Amma", datetime.now().astimezone() + timedelta(seconds=1))
    store.add("water plants", datetime.now().astimezone() + timedelta(days=1))
    reloaded = ReminderStore(path)                      # survives a restart
    assert [r["text"] for r in reloaded.list()] == ["call Amma", "water plants"]
    fired = []
    sched = ReminderScheduler(reloaded, fired.append)
    assert sched.tick(now=time.time()) == []
    sched.tick(now=soon["due_ts"] + 1)
    sched.tick(now=soon["due_ts"] + 2)
    assert [r["text"] for r in fired] == ["call Amma"]
    assert [r["text"] for r in ReminderStore(path).list()] == ["water plants"]
    assert ReminderStore(path).cancel(ReminderStore(path).list()[0]["id"])


def test_reminder_tools(tmp_path):
    store = ReminderStore(str(tmp_path / "r.json"))
    reg = ToolRegistry()
    for t in make_tools(lambda: store):
        reg.register(t)
    assert not reg.get("reminder_add").requires_approval
    assert "Reminder set" in reg.execute(ToolCall("1", "reminder_add", {"text": "stretch", "in_minutes": 30})).content
    when = (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M")
    assert reg.execute(ToolCall("2", "reminder_add", {"text": "tea", "at": when})).ok
    assert "already passed" in reg.execute(ToolCall("3", "reminder_add", {"text": "x", "at": "2001-01-01T10:00"})).content
    assert "When should I" in reg.execute(ToolCall("4", "reminder_add", {"text": "x"})).content
    listing = reg.execute(ToolCall("5", "reminder_list", {})).content
    assert "stretch" in listing and "tea" in listing


def test_engine_delivers_reminders_after_the_current_reply(tmp_path, monkeypatch):
    e = Engine(Settings(str(tmp_path / "s.json")))
    e._reminder_store = ReminderStore(str(tmp_path / "r.json"))
    heard = []
    e.add_listener(heard.append)
    monkeypatch.setattr(Engine, "busy", property(lambda self: True))
    e._on_reminder_due({"id": "a1", "text": "call Amma", "due": "now"})
    assert heard == [] and len(e._idle_actions) == 1     # waits: Kaki is mid-sentence
    e._run_idle_actions()                                # the pipeline's on_idle hook
    assert heard[0]["type"] == "reminder" and heard[0]["text"] == "call Amma"
    assert e.take_notifications()[0]["text"] == "call Amma" and e.take_notifications() == []


def test_engine_builds_tools_from_settings_and_approves(tmp_path, monkeypatch):
    for var in ("HA_URL", "HA_TOKEN", "MQTT_HOST", "CALDAV_URL", "KAKI_MCP_SERVERS", "KAKI_ENABLE_CODE_EXEC"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(str(tmp_path / "s.json"))
    s.update({"tools": {"homeassistant": {"url": "http://ha.local:8123", "token": "secret-token-123"},
                        "auto_approve": ["ha_call_service:light.*"]}})
    e = Engine(s)
    e._reminder_store = ReminderStore(str(tmp_path / "r.json"))
    e._rebuild_tools()
    names = {t["name"] for t in e.tool_status()["tools"]}
    assert {"ha_list_entities", "ha_call_service", "reminder_add"} <= names and "mqtt_publish" not in names
    assert e.approvals.auto_approve == ["ha_call_service:light.*"]

    calls = []
    import tools.homeassistant as ha
    monkeypatch.setattr(ha.HomeAssistantClient, "call_service", lambda self, *a: calls.append(a) or [])
    r = e.tools.execute(ToolCall("1", "ha_call_service", {"domain": "lock", "service": "unlock", "entity_id": "lock.door"}),
                        e.approvals)
    assert r.pending_id and calls == []
    assert e.tool_status()["pending"][0]["tool"] == "ha_call_service"
    assert e.approve(r.pending_id).ok and calls and e.take_notifications()[0]["type"] == "action"
    assert not e.approve(r.pending_id).ok                 # can't replay an approval


def test_tool_settings_env_fallbacks_validation_and_masking(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_URL", "http://env-ha:8123")
    monkeypatch.setenv("HA_TOKEN", "env-token-abcdef")
    monkeypatch.setenv("MQTT_HOST", "broker.lan")
    monkeypatch.setenv("MQTT_PORT", "1884")
    monkeypatch.setenv("KAKI_TOOLS_AUTO_APPROVE", "reminder_add, ha_call_service:light.*")
    monkeypatch.setenv("KAKI_MCP_SERVERS", json.dumps([{"name": "files", "command": "npx", "args": ["fs"]}]))
    s = Settings(str(tmp_path / "s.json"))
    tc = s.tool_config()
    assert tc["homeassistant"] == {"url": "http://env-ha:8123", "token": "env-token-abcdef"}
    assert tc["mqtt"]["host"] == "broker.lan" and tc["mqtt"]["port"] == 1884
    assert tc["auto_approve"] == ["reminder_add", "ha_call_service:light.*"]
    assert tc["mcp_servers"][0]["name"] == "files"
    pub = s.public()["tools"]
    assert pub["homeassistant"]["token"] == {"set": True, "hint": "••••cdef"}
    assert "env-token" not in json.dumps(pub)

    for bad in ({"auto_approve": ["has space"]}, {"mqtt": {"host": "mqtt://x"}}, {"mqtt": {"port": 70000}},
                {"homeassistant": {"url": "ftp://x"}}, {"mcp_servers": [{"name": "x"}]},
                {"mcp_servers": [{"name": "a", "command": "x"}, {"name": "a", "command": "y"}]}):
        with pytest.raises(ValueError):
            s.update({"tools": bad})
    s.update({"tools": {"mcp_servers": [{"name": "search", "url": "https://mcp.example/mcp",
                                         "headers": {"Authorization": "Bearer sk-12345678901"}}]}})
    pub = json.dumps(s.public())
    assert "sk-12345678901" not in pub
    # Secrets: None keeps, "" clears.
    s.update({"tools": {"homeassistant": {"token": "saved-token-xyz1"}}})
    s.update({"tools": {"homeassistant": {"token": None}}})
    assert s.tool_config()["homeassistant"]["token"] == "saved-token-xyz1"


def test_unconfigured_registry_has_only_local_tools(tmp_path):
    reg, mcp = build_registry({}, reminder_store=ReminderStore(str(tmp_path / "r.json")))
    assert {t.name for t in reg.tools()} == {"reminder_add", "reminder_list", "reminder_cancel"} and mcp is None
