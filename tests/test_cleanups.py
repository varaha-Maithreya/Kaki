"""Guards for the memory and audio cleanups: no TencentDB dependency, and no google.genai at import time."""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_memory_manager_works_without_tencentdb():
    import memory.memory_manager as mm

    assert "tencentdb_agent_memory" not in sys.modules
    assert not hasattr(mm, "MemoryCore")

    m = mm.MemoryManager()
    m.add_memory("alice", "likes tea")
    m.add_memory("bob", "likes coffee")
    assert m.get_memories("alice") == ["likes tea"]
    assert m.get_memories("bob") == ["likes coffee"]
    assert m.get_memories("nobody") == []


def test_importing_audio_model_does_not_import_genai():
    # Heavy ML packages are stubbed so this runs without torch/transformers; the point is what
    # audio/model.py itself pulls in at import time.
    code = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "for name in ('torch', 'torch.nn', 'transformers', 'torchaudio'):\n"
        "    sys.modules.setdefault(name, MagicMock())\n"
        "import audio.model\n"
        "leaked = sorted(m for m in sys.modules if m == 'google' or m.startswith('google.'))\n"
        "print('LEAKED', leaked)\n"
        "assert not leaked, leaked\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "LEAKED []" in proc.stdout
