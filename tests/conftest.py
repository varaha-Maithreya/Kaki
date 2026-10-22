"""
Shared pytest setup.

- Memory embeddings use the deterministic hashing backend, so no test ever downloads a model.
- Settings go to a throwaway file, so tests never read or write a real kaki_settings.json (the same
  goes for the emotion-gated memory's data/plastic_memory.npz and the inner life's data/inner_life.json).
- Several files in tests/ are manual GPU scripts (they load CSM-1B / torch at import time). When
  their heavy dependencies aren't installed they're skipped at collection instead of erroring.
"""
import importlib.util
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("KAKI_EMBED_BACKEND", "hash")
os.environ.setdefault("KAKI_SETTINGS", os.path.join(tempfile.mkdtemp(prefix="kaki-test-"), "kaki_settings.json"))
os.environ.setdefault("KAKI_PLASTIC_PATH", os.path.join(tempfile.mkdtemp(prefix="kaki-test-"), "plastic_memory.npz"))
os.environ.setdefault("KAKI_INNER_LIFE_PATH", os.path.join(tempfile.mkdtemp(prefix="kaki-test-"), "inner_life.json"))
# Generated-code tests never start real containers: the POSIX backend (or unsafe-local on Windows,
# set per test) runs them, and the Docker backend is tested with a mocked runtime.
os.environ.setdefault("KAKI_SANDBOX", "posix" if os.name == "posix" else "off")

# Script-style files and the import they need. Missing dependency -> skipped (reported in the header).
_HEAVY = {
    "test_async_chat.py": "torch", "test_chunking_strategies.py": "torch", "test_dynamic_skill.py": "torch",
    "test_emotions.py": "soundfile", "test_experiments.py": "torch", "test_fast_depth.py": "torch",
    "test_local_stream.py": "torch", "test_long_audio.py": "torch", "test_pipeline.py": "torch",
    "test_studio_api.py": "soundfile",
}


def _missing(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is None
    except (ImportError, ValueError):
        return True


collect_ignore = [name for name, dep in _HEAVY.items() if _missing(dep)]
if _missing("fastapi") and "test_studio_api.py" not in collect_ignore:
    collect_ignore.append("test_studio_api.py")


def pytest_report_header(config):
    if collect_ignore:
        return f"skipped (heavy deps not installed: torch/soundfile/fastapi): {', '.join(sorted(collect_ignore))}"


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    from core.settings import Settings
    return Settings(str(tmp_path / "settings.json"))
