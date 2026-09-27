"""Central configuration: secrets come from the environment (or a local .env), never from source."""

import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_loaded = False


def load_env(path: str = None):
    """Minimal .env loader (KEY=VALUE lines). Real environment variables always win."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    path = path or os.path.join(_ROOT, ".env")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_env(name: str, default: str = None) -> str:
    load_env()
    return os.environ.get(name, default)


def require_env(name: str) -> str:
    value = get_env(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable {name}. "
            f"Set it in your shell or in a local .env file (see .env.example)."
        )
    return value
