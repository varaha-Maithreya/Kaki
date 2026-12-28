import http.server
import os
import stat
import threading

import pytest

from core import constitution
from core.llm import ToolCall
from tools.browser import LaptopBrowser, make_tools as make_browser_tools
from tools.laptop import LaptopWorkspace, make_tools as make_laptop_tools
from tools.registry import ApprovalGate, ToolError, ToolRegistry


def test_laptop_workspace_files_and_traversal(tmp_path):
    ws = LaptopWorkspace(str(tmp_path))
    assert "Wrote" in ws.write_file("notes/hello.txt", "hello world")
    assert ws.read_file("notes/hello.txt") == "hello world"
    ws.write_file("notes/hello.txt", "!", append=True)
    assert ws.read_file("notes/hello.txt") == "hello world!"

    with pytest.raises(ToolError):
        ws.write_file("../escape.txt", "nope")
    with pytest.raises(ToolError):
        ws.read_file("../escape.txt")


def test_laptop_secrets_permissions_and_non_leak(tmp_path):
    ws = LaptopWorkspace(str(tmp_path))
    assert "No workspace secrets" in ws.secret_list()
    assert ws.secret_get("HA_TOKEN") == "Not found"

    msg = ws.secret_set("HA_TOKEN", "super-secret-value-123")
    assert "HA_TOKEN" in msg
    assert "super-secret-value-123" not in msg

    secrets_file = tmp_path / "secrets.json"
    mode = stat.S_IMODE(os.stat(secrets_file).st_mode)
    assert mode == 0o600

    listing = ws.secret_list()
    assert "HA_TOKEN" in listing
    assert "super-secret-value-123" not in listing
    assert ws.secret_get("HA_TOKEN") == "super-secret-value-123"


def test_laptop_shell_strips_kaki_env_and_constitution_blocks_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "should-be-stripped")
    monkeypatch.setenv("KAKI_TEST_FLAG", "should-be-stripped")

    reg = ToolRegistry(guard=constitution.check_tool_call)
    for t in make_laptop_tools(str(tmp_path)):
        reg.register(t)
    gate = ApprovalGate(auto_approve=["laptop_*"])

    res = reg.execute(
        ToolCall(id="1", name="laptop_shell", arguments={"command": "echo GEM=$GEMINI_API_KEY KAKI=$KAKI_TEST_FLAG PWD=$PWD"}),
        gate,
    )
    assert res.ok
    assert "GEM= KAKI=" in res.content
    assert "(PID " in res.content
    assert "should-be-stripped" not in res.content

    proc_list = reg.execute(ToolCall(id="1b", name="laptop_processes_list", arguments={}), gate)
    assert proc_list.ok
    assert "PID " in proc_list.content
    assert "done" in proc_list.content
    assert "echo GEM=" in proc_list.content

    repo_env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    blocked_env = reg.execute(
        ToolCall(id="2", name="laptop_shell", arguments={"command": f"cat {repo_env}"}),
        gate,
    )
    assert not blocked_env.ok
    assert "constitution" in blocked_env.content.lower()

    blocked_settings = reg.execute(
        ToolCall(id="3", name="laptop_shell", arguments={"command": "cat kaki_settings.json"}),
        gate,
    )
    assert not blocked_settings.ok
    assert "constitution" in blocked_settings.content.lower()


def test_laptop_shell_background_returns_immediately_and_default_ws_allowed(tmp_path):
    import re
    import time
    from tools.laptop import default_workspace_dir

    assert constitution.self_access_reason(default_workspace_dir()) is None

    ws = LaptopWorkspace(str(tmp_path))
    t0 = time.monotonic()
    res = ws.shell("sleep 0.3 && echo bg-done", background=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert "Started in background (PID " in res
    m = re.search(r"Log:\s*(\S+)", res)
    assert m is not None
    log_name = m.group(1)
    for _ in range(25):
        content = ws.read_file(log_name)
        if "bg-done" in content:
            break
        time.sleep(0.1)
    assert "bg-done" in ws.read_file(log_name)


def test_browser_end_to_end_local_page(tmp_path):
    html = b"""<!doctype html>
<html>
<head><title>Kaki Test Page</title></head>
<body>
  <h1>Welcome</h1>
  <input id="name" placeholder="Your name" />
  <button id="go" onclick="document.getElementById('out').textContent = 'Hi ' + document.getElementById('name').value">Greet</button>
  <div id="out"></div>
</body>
</html>"""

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

    browser = LaptopBrowser(workspace_dir=str(tmp_path))
    tools = {tool.name: tool for tool in make_browser_tools(browser=browser)}
    try:
        snap = tools["browser_open"].handler({"url": f"http://127.0.0.1:{port}/", "wait_ms": 200})
        assert "Kaki Test Page" in snap
        assert "Greet" in snap

        snap2 = tools["browser_read"].handler({})
        assert "Welcome" in snap2

        snap3 = tools["browser_type"].handler({"text": "Jasmine", "selector": "#name"})
        assert "Greet" in snap3

        snap4 = tools["browser_click"].handler({"text": "Greet"})
        assert "Hi Jasmine" in snap4
    finally:
        tools["browser_close"].handler({})
        server.shutdown()
        server.server_close()


def test_browser_aria_dropdown_select_xy_click_and_ocr(tmp_path, monkeypatch):
    import re
    import tools.browser as browser_mod

    html = b"""<!doctype html>
<html>
<head><title>ARIA &amp; OCR Test</title></head>
<body>
  <span id="lbl-month">Month</span>
  <div id="month-dd" role="combobox" aria-labelledby="lbl-month" tabindex="0"
       style="width:140px;height:32px;border:1px solid #333;cursor:pointer;"
       onclick="document.getElementById('month-list').style.display='block'">Select month</div>
  <ul id="month-list" role="listbox" style="display:none;list-style:none;padding:0;margin:0;">
    <li role="option" style="padding:4px;cursor:pointer;"
        onclick="document.getElementById('month-dd').textContent='January';document.getElementById('month-list').style.display='none'">January</li>
  </ul>
  <select id="color" onchange="document.getElementById('color-out').textContent=this.value">
    <option value="">Choose</option>
    <option value="blue">Blue</option>
    <option value="green">Green</option>
  </select>
  <div id="color-out"></div>
  <button id="xybtn" style="position:fixed;left:400px;top:300px;width:120px;height:40px;"
          onclick="document.getElementById('xy-out').textContent='XY_CLICKED'">TapHere</button>
  <div id="xy-out"></div>
</body>
</html>"""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, format, *args):
            pass

    captured = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Month dropdown (70, 20), TapHere button (460, 320)"}]}}
                ]
            }

    def fake_post(url, params=None, json=None, timeout=None):
        captured["url"] = url
        captured["key"] = (params or {}).get("key")
        captured["json"] = json
        return FakeResp()

    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-secret-key")
    monkeypatch.setattr(browser_mod.requests, "post", fake_post)

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    browser = LaptopBrowser(workspace_dir=str(tmp_path))
    tools = {tool.name: tool for tool in make_browser_tools(browser=browser)}
    try:
        snap = tools["browser_open"].handler({"url": f"http://127.0.0.1:{port}/", "wait_ms": 200})
        assert 'dropdown "Month"' in snap
        m_dd = re.search(r'\[(\d+)\]\s+dropdown "Month"', snap)
        assert m_dd is not None

        snap2 = tools["browser_click"].handler({"element_id": int(m_dd.group(1))})
        assert 'option "January"' in snap2
        m_opt = re.search(r'\[(\d+)\]\s+option "January"', snap2)
        assert m_opt is not None

        snap3 = tools["browser_click"].handler({"element_id": int(m_opt.group(1))})
        assert "January" in snap3

        snap4 = tools["browser_type"].handler({"selector": "#color", "text": "Green"})
        assert "green" in snap4

        snap5 = tools["browser_click"].handler({"x": 460, "y": 320})
        assert "XY_CLICKED" in snap5

        ocr_res = tools["browser_ocr"].handler({"question": "where is TapHere?"})
        assert "OCR Snapshot" in ocr_res
        assert "TapHere button (460, 320)" in ocr_res
        assert "unit-test-secret-key" not in ocr_res
        parts = captured["json"]["contents"][0]["parts"]
        assert parts[0]["inlineData"]["mimeType"] == "image/png"
        assert len(parts[0]["inlineData"]["data"]) > 100
        assert "VERIFICATION_GATE_DETECTED" in parts[1]["text"]
        assert "where is TapHere?" in parts[1]["text"]

        # Test browser_batch executing type + click in ONE call
        batch_res = tools["browser_batch"].handler({
            "actions": [
                {"op": "type", "selector": "#color", "text": "Blue"},
                {"op": "click", "text": "TapHere"},
            ]
        })
        assert "Batch done: 1:type, 2:click" in batch_res
        assert "blue" in batch_res
        assert "XY_CLICKED" in batch_res
    finally:
        tools["browser_close"].handler({})
        server.shutdown()
        server.server_close()
