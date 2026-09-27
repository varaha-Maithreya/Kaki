"""
Storage for Jasmine Studio (personas, uploaded sources, cloned voices, the license).

Everything lives under one root, data/studio/ by default (git-ignored: it holds private user data).
Set JASMINE_STUDIO_DIR to move it. Paths are only ever built from server-generated ids, and every
path is checked to stay inside the root. Writes are atomic (temp file + rename), so a crash
never leaves a half-written persona behind.
"""

import json
import os
import tempfile
import threading

from core.config import get_env

_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "studio")

# One lock for all Studio writes: they are small and rare, and it keeps read-modify-write safe.
lock = threading.RLock()


class StudioError(ValueError):
    """A request the Studio can't carry out; the message is safe to show to the user."""


class NotFound(StudioError):
    pass


class Conflict(StudioError):
    pass


def root() -> str:
    base = os.path.abspath(get_env("JASMINE_STUDIO_DIR") or _DEFAULT_ROOT)
    os.makedirs(base, exist_ok=True)
    return base


def path(*parts: str) -> str:
    """Join parts under the Studio root, refusing anything that would land outside it."""
    base = root()
    full = os.path.abspath(os.path.join(base, *parts))
    if os.path.commonpath([base, full]) != base:
        raise StudioError("Invalid path")
    return full


def write_bytes(target: str, data: bytes):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_text(target: str, text: str):
    write_bytes(target, text.encode("utf-8"))


def write_json(target: str, obj):
    write_bytes(target, json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"))


def read_json(target: str, default=None):
    try:
        with open(target, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def read_text(target: str, default: str = "") -> str:
    try:
        with open(target, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return default
