"""The personal agent must import and run with the optional enterprise/ package unavailable."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

BLOCK = textwrap.dedent("""
    import sys
    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name == "enterprise" or name.startswith("enterprise."):
                raise ImportError("enterprise is blocked for this test")
    sys.meta_path.insert(0, _Block())
""")


def run_blocked(code: str) -> str:
    proc = subprocess.run([sys.executable, "-c", BLOCK + textwrap.dedent(code)], cwd=ROOT, capture_output=True,
                          text=True, timeout=120, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_core_imports_and_lists_providers_without_enterprise():
    out = run_blocked("""
        import core.llm, core.brains, core.settings, core.engine, core.plugins
        from core.llm import PROVIDERS, CHAT_PROVIDERS
        assert "crm" not in PROVIDERS and "ollama" in PROVIDERS and set(CHAT_PROVIDERS) == set(PROVIDERS)
        assert not core.plugins.enterprise_available() and core.plugins.frame_sources() == []
        assert not any(m == "enterprise" or m.startswith("enterprise.") for m in sys.modules)
        print("ok")
    """)
    assert out.strip() == "ok"


def test_selecting_crm_without_enterprise_is_a_friendly_error_and_the_rest_works():
    out = run_blocked("""
        import os, tempfile
        os.environ["KAKI_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "s.json")
        os.environ["AGENT_BRIDGE_SECRET"] = "x" * 40            # would have selected the CRM brain
        from core import plugins
        from core.llm import LLMError
        from core.settings import Settings
        from core.brains import build_brain, LLMBrain
        s = Settings(os.environ["KAKI_SETTINGS"])
        assert s.brain_provider != "crm"
        try:
            plugins.build_brain("crm", s)
        except LLMError as e:
            assert "enterprise" in str(e) and e.hint
        else:
            raise AssertionError("expected a friendly LLMError")
        s.data["brain"]["provider"] = "ollama"
        assert isinstance(build_brain(s), LLMBrain)
        print("ok")
    """)
    assert out.strip() == "ok"


def test_the_web_app_serves_settings_without_enterprise():
    pytest.importorskip("fastapi")
    out = run_blocked("""
        import server
        from core.settings_routes import _catalog
        assert "crm" not in [p["id"] for p in _catalog()]
        print("ok")
    """)
    assert out.strip() == "ok"


def test_with_enterprise_present_crm_is_listed_and_loaded_lazily():
    out = subprocess.run([sys.executable, "-c", textwrap.dedent("""
        import sys
        import core.llm, core.brains
        assert core.llm.PROVIDERS["crm"].whole_brain
        assert "enterprise.crm.client" not in sys.modules and "enterprise.crm.brain" not in sys.modules
        print("ok")
    """)], cwd=ROOT, capture_output=True, text=True, timeout=120, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert out.stdout.strip() == "ok", out.stdout + out.stderr
