"""Unit tests for PhoneBridge and the 11 Android phone control tools."""

import threading

import pytest

from core.llm import ToolCall
from tools.phone import PhoneBridge, make_tools
from tools.registry import ApprovalGate, ToolError, ToolRegistry


def test_phone_bridge_round_trip():
    bridge = PhoneBridge()
    assert bridge.is_connected() is False
    with pytest.raises(ToolError):
        bridge.call("read_screen")

    received = {}

    def phone_worker():
        cmd = bridge.wait_next(device="S25", accessibility=True, control_enabled=True, timeout=2.0)
        assert cmd is not None
        received.update(cmd)
        assert bridge.complete(cmd["id"], True, "App: com.google.android.youtube") is True

    t = threading.Thread(target=phone_worker)
    t.start()

    # Wait briefly for phone_worker to register presence.
    deadline = threading.Event()
    for _ in range(20):
        if bridge.is_connected():
            break
        deadline.wait(0.02)

    out = bridge.call("open_app", {"app_name": "YouTube"}, timeout=2.0)
    t.join(timeout=2.0)

    assert out == "App: com.google.android.youtube"
    assert received["action"] == "open_app"
    assert received["args"] == {"app_name": "YouTube"}
    st = bridge.status()
    assert st["connected"] is True
    assert st["device"] == "S25"
    assert st["accessibility"] is True
    assert st["control_enabled"] is True


def test_phone_bridge_error_and_disabled():
    bridge = PhoneBridge()
    t = threading.Thread(
        target=lambda: bridge.wait_next(device="S25", accessibility=False, control_enabled=False, timeout=2.0)
    )
    t.start()
    ev = threading.Event()
    for _ in range(20):
        if bridge.is_connected():
            break
        ev.wait(0.02)

    with pytest.raises(ToolError, match="turned off"):
        bridge.call("set_alarm", {"hour": 7, "minute": 30}, timeout=1.0)
    t.join(timeout=2.5)


def test_all_11_phone_tools_register_and_execute():
    bridge = PhoneBridge()
    reg = ToolRegistry()
    tools = make_tools(bridge)
    assert len(tools) == 11
    for tool in tools:
        reg.register(tool)

    expected = {
        "phone_set_alarm",
        "phone_set_timer",
        "phone_open_app",
        "phone_list_apps",
        "phone_open_url",
        "phone_media",
        "phone_read_screen",
        "phone_tap",
        "phone_type",
        "phone_swipe",
        "phone_nav",
    }
    assert {t.name for t in reg.tools()} == expected

    def fake_phone():
        for _ in range(len(tools)):
            cmd = bridge.wait_next(device="S25", accessibility=True, control_enabled=True, timeout=2.0)
            if cmd is None:
                return
            bridge.complete(cmd["id"], True, f"ok:{cmd['action']}")

    worker = threading.Thread(target=fake_phone)
    worker.start()
    ev = threading.Event()
    for _ in range(20):
        if bridge.is_connected():
            break
        ev.wait(0.02)

    gate = ApprovalGate()
    sample_args = {
        "phone_set_alarm": {"hour": 7, "minute": 30, "label": "Wake up"},
        "phone_set_timer": {"seconds": 90, "label": "Tea"},
        "phone_open_app": {"app_name": "Spotify"},
        "phone_list_apps": {"query": "you"},
        "phone_open_url": {"url": "https://example.com"},
        "phone_media": {"command": "play_pause"},
        "phone_read_screen": {},
        "phone_tap": {"element_id": 2},
        "phone_type": {"text": "lo-fi beats", "submit": True},
        "phone_swipe": {"direction": "up", "distance": "medium"},
        "phone_nav": {"action": "back"},
    }
    for name, args in sample_args.items():
        res = reg.execute(ToolCall(id=name, name=name, arguments=args), gate)
        assert res.ok is True, f"{name} failed: {res.content}"
        assert res.content.startswith("ok:")
    worker.join(timeout=2.0)
