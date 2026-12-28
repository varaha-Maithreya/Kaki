import http.server
import os
import threading
import time

import pytest

from core.telemetry import TelemetryHub, sanitize_tool_args
from tools.browser import LaptopBrowser
from tools.laptop import LaptopWorkspace, ProcessRegistry


def test_telemetry_redaction_pubsub_and_conversations(tmp_path):
    hub = TelemetryHub(data_dir=str(tmp_path))

    redacted = sanitize_tool_args("workspace_secret_set", {"key": "API_TOKEN", "value": "top-secret-xyz"})
    assert "API_TOKEN" in redacted
    assert "top-secret-xyz" not in redacted
    assert "REDACTED" in redacted

    generic_redacted = sanitize_tool_args("custom_login", {"user": "jasmine", "password": "pw123"})
    assert "pw123" not in generic_redacted
    assert "REDACTED" in generic_redacted

    q = hub.subscribe()
    try:
        ev = hub.emit("tool_start", tool="laptop_shell", label="Running...")
        got = q.get(timeout=1.0)
        assert got["id"] == ev["id"]
        assert got["kind"] == "tool_start"
    finally:
        hub.unsubscribe(q)

    hub.record_conversation("s1", "hello", "hi there", tools=["laptop_shell"])
    convs = hub.conversations_today()
    assert len(convs) == 1
    assert convs[0]["user"] == "hello"
    assert convs[0]["reply"] == "hi there"
    assert convs[0]["tools"] == ["laptop_shell"]


def test_process_registry_foreground_and_kill_background(tmp_path):
    import tools.laptop as laptop_mod

    ws = LaptopWorkspace(str(tmp_path))
    reg = ProcessRegistry()
    orig = laptop_mod.laptop_processes
    laptop_mod.laptop_processes = reg
    try:
        res = ws.shell("echo mc-live-output")
        assert "Exit code: 0" in res
        assert "mc-live-output" in res
        procs = reg.list_all()
        assert len(procs) == 1
        assert procs[0]["status"] == "done"
        assert "mc-live-output" in procs[0]["tail"]

        bg_res = ws.shell("sleep 30", background=True)
        assert "Started in background (PID " in bg_res
        procs2 = reg.list_all()
        bg_entry = procs2[0]
        assert bg_entry["status"] == "running"
        assert bg_entry["background"] is True

        k = reg.kill(bg_entry["id"])
        assert k["ok"] is True
        assert k["status"] == "killed"

        # Confirm unknown ID fails cleanly
        assert reg.kill("doesnotexist")["ok"] is False

        # Wait briefly and verify status remains killed
        time.sleep(0.1)
        after = {p["id"]: p for p in reg.list_all()}[bg_entry["id"]]
        assert after["status"] == "killed"
    finally:
        laptop_mod.laptop_processes = orig


def test_browser_live_frame_capture_and_close(tmp_path):
    html = b"<!doctype html><html><head><title>Frame Test</title></head><body><h1>Hello Frame</h1></body></html>"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    b = LaptopBrowser(workspace_dir=str(tmp_path))
    try:
        frame0, meta0 = b.get_live_frame()
        assert frame0 is None
        assert meta0["open"] is False

        b.open_url(f"http://127.0.0.1:{port}/", wait_ms=100)
        frame1, meta1 = b.get_live_frame()
        assert frame1 is not None and len(frame1) > 500
        assert frame1[:2] == b"\xff\xd8"  # JPEG header
        assert meta1["open"] is True
        assert meta1["title"] == "Frame Test"

        b.close()
        frame2, meta2 = b.get_live_frame()
        assert frame2 is None
        assert meta2["open"] is False
    finally:
        b.close()
        server.shutdown()
        server.server_close()


def test_mission_control_endpoints(tmp_path):
    from fastapi import HTTPException
    import core.mission_routes as mr
    import server as server_mod
    import tools.laptop as laptop_mod

    # Ensure router is mounted on FastAPI app (supports both flat routes and _IncludedRouter)
    paths = set()
    for r in server_mod.app.routes:
        if getattr(r, "path", ""):
            paths.add(r.path)
        orig = getattr(r, "original_router", None)
        if orig is not None:
            for sub in getattr(orig, "routes", ()):
                if getattr(sub, "path", ""):
                    paths.add(sub.path)
    assert "/api/mission/state" in paths
    assert "/api/mission/stream" in paths
    assert "/api/mission/browser/frame" in paths
    assert "/api/mission/terminals" in paths
    assert "/api/mission/terminals/{proc_id}/kill" in paths
    assert "/api/mission/conversations" in paths

    dash_path = os.path.join(os.path.dirname(os.path.abspath(server_mod.__file__)), "ui", "dashboard.html")
    assert os.path.isfile(dash_path)
    with open(dash_path, "r", encoding="utf-8") as f:
        html = f.read()
        assert "jarvis-canvas" in html
        assert "three" in html.lower()
        assert 'id="mic-btn"' in html

    data = mr.mission_state()
    for key in ("agent_name", "status", "phone", "emotion", "browser", "terminals", "events", "conversations"):
        assert key in data
    assert "affect" in data["emotion"]
    assert "emotions" in data["emotion"]
    assert "inner" in data["emotion"]
    usage = data["emotion"]["usage"]
    for ukey in ("calls_today", "tokens_today", "tokens_in_today", "tokens_out_today", "usd_today", "pressure"):
        assert ukey in usage

    # Confirm EmotionalMind persistence survives reload with non-zero emotions
    from emotion.emotional_mind import EmotionalMind, Personality, Stimulus
    from emotion.simulated_body import SimulatedBody

    mind_file = str(tmp_path / "mind_state.json")
    body = SimulatedBody(state_file=None)
    mind1 = EmotionalMind(body, Personality(), state_file=mind_file)
    mind1.recall_memory(Stimulus({"joy": 0.72, "affection": 0.55}))
    mind2 = EmotionalMind(body, Personality(), state_file=mind_file)
    em2 = mind2.get_active_emotions()
    assert em2["joy"] > 0.5
    assert em2["affection"] > 0.4

    assert "terminals" in mr.mission_terminals()
    assert "conversations" in mr.mission_conversations()
    assert mr.mission_browser_frame().status_code in (200, 204)

    with pytest.raises(HTTPException) as exc_info:
        mr.mission_terminal_kill("nonexistent")
    assert exc_info.value.status_code == 404

    # Confirm kill works through route with a real background sleep in tmp_path
    ws = LaptopWorkspace(str(tmp_path))
    ws.shell("sleep 20", background=True)
    running = [t for t in laptop_mod.laptop_processes.list_all() if t["status"] == "running" and "sleep 20" in t["command"]]
    assert running
    res = mr.mission_terminal_kill(running[0]["id"])
    assert res["ok"] is True
    assert res["status"] == "killed"


def test_transcribe_endpoint_strips_mime_and_handles_none(monkeypatch):
    import requests as req_mod
    import server as server_mod

    paths = set()
    for r in server_mod.app.routes:
        if getattr(r, "path", ""):
            paths.add(r.path)
    assert "/api/transcribe" in paths

    captured = {}

    class FakeResp:
        def __init__(self, text):
            self.status_code = 200
            self._text = text

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": self._text}]}}]}

    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setattr(server_mod.engine.settings, "llm_config", lambda p: type("C", (), {"api_key": "unit-test-key"})())

    def fake_post(url, params=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResp("Hello jasmine")

    monkeypatch.setattr(req_mod, "post", fake_post)
    out = server_mod._run_transcribe_sync(
        server_mod.TranscribeRequest(audio_b64="A" * 64, mime_type="audio/webm;codecs=opus")
    )
    assert out == {"text": "Hello jasmine"}
    assert captured["json"]["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "audio/webm"

    monkeypatch.setattr(req_mod, "post", lambda *a, **kw: FakeResp("NONE"))
    out2 = server_mod._run_transcribe_sync(
        server_mod.TranscribeRequest(audio_b64="A" * 64, mime_type="audio/wav")
    )
    assert out2 == {"text": ""}


def test_unified_owner_sessions_live_state_refusal_filter_and_reset(monkeypatch):
    import threading
    import core.agent as agent_mod
    import core.mission_routes as mr
    import server as server_mod
    from core.brains import LLMBrain
    from core.llm import LLMConfig

    seen = []

    def fake_stream(cfg, messages, tools=None, cancel=None, max_tokens=1024):
        seen.append(messages)
        yield "Okay."

    monkeypatch.setattr(agent_mod, "stream_chat", fake_stream)
    monkeypatch.setattr(agent_mod, "stream_events", fake_stream)
    monkeypatch.setattr(agent_mod, "supports_tools", lambda cfg: True)
    import core.telemetry as tel_mod
    monkeypatch.setattr(tel_mod.telemetry, "record_conversation", lambda **kw: None)

    observed = []

    class StubHook:
        def context(self, q):
            return ""

        def observe_later(self, user_text, reply=""):
            observed.append((user_text, reply))
            return None

    brain = LLMBrain(
        LLMConfig(provider="openai", api_key="k", model="m"),
        memory=lambda: StubHook(),
        unify_owner_sessions=True,
        live_state=lambda: "<LIVE_STATE>\nLaptop browser: OPEN\n</LIVE_STATE>",
    )

    # Turn 1 from Phone UUID
    out1 = list(brain.sentences("remember maple77", "aaaa1111bbbb2222cccc3333dddd4444", threading.Event()))
    brain.remember("aaaa1111bbbb2222cccc3333dddd4444", "remember maple77", out1)
    assert "<LIVE_STATE>" in seen[0][0]["content"]
    assert observed == [("remember maple77", "Okay.")]

    # Turn 2 from Laptop dashboard sees Turn 1 history
    list(brain.sentences("what did I say?", "dash_xyz123", threading.Event()))
    roles_contents = [(m["role"], m["content"]) for m in seen[1]]
    assert ("user", "remember maple77") in roles_contents
    assert ("assistant", "Okay.") in roles_contents

    # Refusal replies are NOT stored in PlasticMemory
    brain.remember("dash_xyz123", "create gmail", ["I can't create a Gmail account for myself, because Google requires phone verification."])
    brain.remember("dash_xyz123", "build mouse tool", ["I can't build tools that modify my system or execution environment like that."])
    assert len(observed) == 1

    # Reset clears unified history
    brain.reset_owner_session()
    list(brain.sentences("hello again", "dash_xyz123", threading.Event()))
    assert not any(m["content"] == "remember maple77" for m in seen[2])

    # Confirm /api/mission/chat/reset route is mounted and returns ok
    paths = set()
    for r in server_mod.app.routes:
        if getattr(r, "path", ""):
            paths.add(r.path)
        orig = getattr(r, "original_router", None)
        if orig is not None:
            for sub in getattr(orig, "routes", ()):
                if getattr(sub, "path", ""):
                    paths.add(sub.path)
    assert "/api/mission/chat/reset" in paths
    assert mr._source_label("dash_abc123") == "Laptop"
    assert mr._source_label("aaaa1111bbbb2222cccc3333dddd4444") == "Phone"
    assert mr.mission_chat_reset() == {"ok": True}


def test_deterministic_tool_router_snapshot_pruning_and_compact_prompt():
    import server as server_mod
    from core.agent import _prune_stale_snapshots, select_tool_names

    avail = {
        "browser_open", "browser_read", "browser_batch", "browser_click",
        "phone_open_app", "phone_read_screen", "phone_tap",
        "laptop_shell", "laptop_processes_list", "workspace_secret_set",
        "reminder_add", "run_python_task", "skills_list",
    }

    # Pure casual chat -> ZERO tool schemas sent!
    assert select_tool_names("how are you today?", avail, live_state="Laptop browser: closed") == set()
    assert select_tool_names("thanks!", avail, live_state="") == set()

    # Gmail/signup -> browser + secrets only (no phone or skills bloat)
    gm = select_tool_names("create a gmail account", avail, live_state="Laptop browser: closed")
    assert "browser_open" in gm and "browser_batch" in gm and "workspace_secret_set" in gm
    assert "phone_tap" not in gm and "skills_list" not in gm

    # Browser OPEN in LIVE_STATE -> browser tools always included
    bo = select_tool_names("go ahead", avail, live_state='Laptop browser: OPEN at "Signup" (https://accounts.google.com)')
    assert "browser_read" in bo and "browser_batch" in bo

    # Smart home -> phone tools only
    ph = select_tool_names("turn on living room light", avail, live_state="Laptop browser: closed")
    assert "phone_open_app" in ph and "phone_tap" in ph
    assert "browser_open" not in ph

    # Ambiguous follow-up with nothing open -> compact gateway set
    gw = select_tool_names("do it", avail, live_state="Laptop browser: closed")
    assert "browser_open" in gw and "laptop_shell" in gw and "phone_open_app" in gw
    assert "phone_tap" not in gw

    # Snapshot pruning keeps newest intact, collapses older snapshots
    msgs = [
        {"role": "tool", "name": "browser_open", "content": "A" * 500},
        {"role": "tool", "name": "browser_click", "content": "B" * 500},
        {"role": "tool", "name": "browser_type", "content": "LATEST_" + "C" * 300},
    ]
    _prune_stale_snapshots(msgs)
    assert "omitted" in msgs[0]["content"]
    assert "omitted" in msgs[1]["content"]
    assert msgs[2]["content"].startswith("LATEST_")

    # Compressed system prompt stays crisp
    awareness = server_mod._runtime_self_awareness()
    assert len(awareness) < 2200, f"Prompt too long: {len(awareness)} chars"
    assert "browser_batch" in awareness
    assert "EMOTIONAL_MEMORY" in awareness


def test_router_jobs_search_tool_keywords():
    from core.agent import select_tool_names

    avail = {
        "browser_open", "browser_read", "browser_batch", "browser_click",
        "phone_open_app", "phone_read_screen", "phone_tap",
        "laptop_shell", "laptop_processes_list", "workspace_secret_set",
        "reminder_add", "run_python_task", "skills_keep", "skills_list",
        "self_list_files", "self_read_file", "self_edit_file", "self_write_file",
        "self_git_diff", "self_run_tests",
    }

    assert select_tool_names("hey jasmine", avail, live_state="Laptop browser: closed") == set()

    jobs = select_tool_names(
        "check for perception engineering related jobs",
        avail,
        live_state="Laptop browser: closed",
    )
    assert "browser_open" in jobs

    tool_build = select_tool_names(
        "create a tool to scrape jobs",
        avail,
        live_state="Laptop browser: closed",
    )
    assert "run_python_task" in tool_build
    assert "skills_keep" in tool_build
    assert "self_list_files" in tool_build
    assert "browser_open" in tool_build


def test_self_edit_tools_and_constitution_guard(monkeypatch):
    from core import constitution
    from core.llm import ToolCall
    from tools.registry import ApprovalGate, Tool, ToolRegistry
    from tools.self_edit import make_tools

    reg = ToolRegistry()
    for t in make_tools():
        reg.register(t)
    reg.register(Tool("poke", "non-self tool", lambda a: "ok", requires_approval=False))
    gate = ApprovalGate(confirm=lambda n, s: True, auto_approve=["self_*"])

    # Off by default: even self_read_file is refused by constitution
    monkeypatch.delenv("KAKI_ALLOW_SELF_EDIT", raising=False)
    r_off = reg.execute(ToolCall("0", "self_read_file", {"path": "core/agent.py"}), gate)
    assert not r_off.ok and r_off.denied

    # Opted in: non-secret source edits work, syntax errors roll back, secrets/constitution stay blocked
    monkeypatch.setenv("KAKI_ALLOW_SELF_EDIT", "1")
    tmp_rel = "_tmp_self_edit_probe.py"
    tmp_abs = os.path.join(constitution._ROOT, tmp_rel)
    try:
        r_list = reg.execute(ToolCall("1", "self_list_files", {"subdir": "core", "pattern": "agent.py"}), gate)
        assert r_list.ok and "core/agent.py" in r_list.content

        r_read = reg.execute(ToolCall("2", "self_read_file", {"path": "core/agent.py", "start_line": 1, "end_line": 10}), gate)
        assert r_read.ok and "L1:" in r_read.content

        r_search = reg.execute(ToolCall("2b", "self_search_code", {"query": "select_tool_names", "subdir": "core"}), gate)
        assert r_search.ok and "core/agent.py:" in r_search.content

        # core/constitution.py IS readable via self_* when KAKI_ALLOW_SELF_EDIT=1
        r_const = reg.execute(ToolCall("2c", "self_read_file", {"path": "core/constitution.py", "start_line": 1, "end_line": 10}), gate)
        assert r_const.ok and "L1:" in r_const.content
        pblock = constitution.prompt_block()
        assert "Self-evolution" in pblock
        assert not any(ch.isdigit() for ch in pblock)

        r_write = reg.execute(
            ToolCall("3", "self_write_file", {"path": tmp_rel, "content": "X = 1\n", "overwrite": True}),
            gate,
        )
        assert r_write.ok and os.path.isfile(tmp_abs)

        r_edit = reg.execute(
            ToolCall("4", "self_edit_file", {"path": tmp_rel, "target": "X = 1", "replacement": "X = 2"}),
            gate,
        )
        assert r_edit.ok
        with open(tmp_abs, "r", encoding="utf-8") as f:
            assert f.read() == "X = 2\n"

        # Broken Python syntax rolls back automatically
        r_bad_py = reg.execute(
            ToolCall("5", "self_edit_file", {"path": tmp_rel, "target": "X = 2", "replacement": "def broken(:"}),
            gate,
        )
        assert not r_bad_py.ok and "rolled back" in r_bad_py.content.lower()
        with open(tmp_abs, "r", encoding="utf-8") as f:
            assert f.read() == "X = 2\n"
    finally:
        if os.path.exists(tmp_abs):
            os.remove(tmp_abs)

    for forbidden in (".env", "kaki_settings.json", "data/plastic_memory.npz", ".git/HEAD"):
        r_forb = reg.execute(ToolCall("f", "self_read_file", {"path": forbidden}), gate)
        assert not r_forb.ok and r_forb.denied, f"Expected {forbidden} to be denied"

    # Non-self_* tools touching repo root remain strictly denied
    r_poke = reg.execute(ToolCall("p", "poke", {"path": os.path.join(constitution._ROOT, "core", "agent.py")}), gate)
    assert not r_poke.ok and r_poke.denied


def test_mission_browser_click_and_type_routes(monkeypatch):
    import asyncio
    import json as json_mod
    import core.mission_routes as mr
    import server as server_mod
    import tools.browser as browser_mod

    paths = set()
    for r in server_mod.app.routes:
        if getattr(r, "path", ""):
            paths.add(r.path)
        orig = getattr(r, "original_router", None)
        if orig is not None:
            for sub in getattr(orig, "routes", ()):
                if getattr(sub, "path", ""):
                    paths.add(sub.path)
    assert "/api/mission/browser/click" in paths
    assert "/api/mission/browser/type" in paths

    calls = []
    monkeypatch.setattr(
        browser_mod.laptop_browser,
        "human_click",
        lambda x, y: (calls.append(("click", x, y)) or {"open": True, "url": "https://example.com", "last_action": f"human click ({int(x)},{int(y)})"}),
    )
    monkeypatch.setattr(
        browser_mod.laptop_browser,
        "human_type",
        lambda text="", submit=False, key="": (calls.append(("type", text, submit, key)) or {"open": True, "url": "https://example.com", "last_action": "human input"}),
    )

    class FakeReq:
        def __init__(self, payload):
            self._payload = payload

        async def json(self):
            return self._payload

    res_click = asyncio.run(mr.mission_browser_click(FakeReq({"x": 320, "y": 240})))
    assert res_click["ok"] is True
    assert calls[0] == ("click", 320.0, 240.0)

    res_type = asyncio.run(mr.mission_browser_type(FakeReq({"text": "123456", "submit": True, "key": ""})))
    assert res_type["ok"] is True
    assert calls[1] == ("type", "123456", True, "")
    assert json_mod.dumps(res_type)


def test_anti_ghosting_retries_deferred_promise(monkeypatch):
    import core.agent as agent_mod
    from core.llm import LLMConfig, ToolCall
    from tools.registry import Tool, ToolRegistry

    executed = []
    reg = ToolRegistry()
    reg.register(
        Tool(
            "browser_read",
            "Read browser snapshot",
            lambda a: (executed.append(True) or "Browser is closed."),
            requires_approval=False,
        )
    )

    rounds = [
        ["Let me take a quick look at what's on screen then."],
        [ToolCall("1", "browser_read", {})],
        ["Browser is closed."],
    ]

    def fake_stream_events(cfg, messages, tools=None, cancel=None, max_tokens=1024):
        items = rounds.pop(0)
        for item in items:
            yield item

    monkeypatch.setattr(agent_mod, "stream_events", fake_stream_events)
    monkeypatch.setattr(agent_mod, "supports_tools", lambda cfg: True)

    out = "".join(
        agent_mod.stream_with_tools(
            LLMConfig(provider="gemini", api_key="k", model="gemini-3.5-flash-lite"),
            [{"role": "user", "content": "the browser is already open"}],
            reg,
        )
    )
    assert executed == [True]
    assert "Browser is closed." in out
