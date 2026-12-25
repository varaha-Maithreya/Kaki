"""core/subagents.DynamicSkillAgent: provider-agnostic (no google.genai), runtime paths, screen + approval."""
import ast
import os
import re
import subprocess
import sys

import pytest

import core.subagents as sub
from core.llm import ToolCall
from tools import code_tool
from tools.registry import ApprovalGate, ToolRegistry

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        return {"content": self.replies.pop(0) if self.replies else "ok"}


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")

    from core import sandbox

    def make(*replies, confirm=None):
        a = sub.DynamicSkillAgent(confirm=confirm, llm=FakeLLM(*replies))
        a.skills_dir = str(tmp_path)
        cfg = sandbox.SandboxConfig(workspace=str(tmp_path / "workspace"))
        a.sandbox = sandbox.PosixBackend(cfg) if os.name == "posix" else sandbox.UnsafeLocalBackend(cfg)
        return a
    return make


def test_source_does_not_import_google_genai():
    tree = ast.parse(open(os.path.join(ROOT, "core", "subagents.py"), encoding="utf-8").read())
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not any(m and m.startswith("google") for m in imported)
    source = open(os.path.join(ROOT, "core", "subagents.py"), encoding="utf-8").read()
    assert "gemini-3.5-flash" not in source and not re.search(r"(?<![A-Za-z0-9_])[a-zA-Z]:(?:\\|/(?!/))", source)


def test_importing_subagents_never_loads_genai():
    code = "import sys, core.subagents; print(any(m.startswith('google') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env=dict(os.environ, PYTHONPATH=ROOT), check=True)
    assert out.stdout.strip() == "False"


def test_system_prompt_uses_the_real_project_root(agent):
    prompt = agent().system_prompt()
    assert ROOT.replace("\\", "/") + "/" in prompt
    assert (not re.search(r"(?i)d:[/\\]", prompt) and "Windows machine" not in prompt) or sys.platform == "win32"


def test_uses_the_given_llm_and_runs_only_approved_screened_code(agent):
    approved = []
    a = agent("```python\nprint(6 * 7)\n```", "Forty-two, obviously!",
              confirm=lambda code: approved.append(code) or True)
    assert a.execute("what is six times seven") == "Forty-two, obviously!"
    assert approved == ["print(6 * 7)"]
    assert a.llm.seen[0][0]["role"] == "system" and a.llm.seen[0][1]["content"] == "what is six times seven"
    assert "42" in a.llm.seen[1][0]["content"]            # the output went to the summary step


def test_refuses_without_approval_and_screens_dangerous_code(agent):
    a = agent("```python\nprint('hi')\n```")
    assert "wasn't approved" in a.execute("say hi")         # no confirm callback -> never runs
    b = agent("```python\nimport subprocess\nsubprocess.run(['ls'])\n```", confirm=lambda code: True)
    assert "refused to run" in b.execute("list files")


def test_disabled_and_missing_llm_messages(monkeypatch):
    monkeypatch.delenv("KAKI_ENABLE_CODE_EXEC", raising=False)
    assert "switched off" in sub.DynamicSkillAgent(llm=FakeLLM()).execute("x")
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
    monkeypatch.setattr(sub, "_default_helper_llm", lambda: None)
    assert "helper model" in sub.DynamicSkillAgent().execute("x")


def test_code_tool_shows_the_exact_script_for_approval(agent):
    a = agent("```python\nprint('disk ok')\n```")
    reg = ToolRegistry()
    reg.register(code_tool(a))
    gate = ApprovalGate()
    r = reg.execute(ToolCall("1", "run_python_task", {"task": "check disk"}), gate)
    assert r.pending_id
    assert gate.pending()[0].summary == "Run this Python script:\nprint('disk ok')"
    out = reg.run_approved(gate, r.pending_id)
    assert out.ok and "disk ok" in out.content
