"""
The plug point for the optional `enterprise/` package (see enterprise/README.md).

Core never imports enterprise code at module import time except the tiny `enterprise` package itself,
and only to ask which whole-brain providers it offers. Anything heavier is loaded when that provider is
selected. If the package is missing (or blocked), every function here degrades to "not available" and the
rest of the app is unaffected.
"""
import importlib
from typing import List, Optional


def enterprise_module():
    """The `enterprise` package, or None when it isn't installed."""
    try:
        return importlib.import_module("enterprise")
    except ImportError:
        return None


def enterprise_available() -> bool:
    return enterprise_module() is not None


def provider_specs() -> List[dict]:
    """Whole-brain providers the enterprise package adds (plain dicts; core/llm.py turns them into Providers)."""
    mod = enterprise_module()
    if mod is None:
        return []
    try:
        return list(mod.provider_specs())
    except Exception as e:           # a broken enterprise install must never take the app down
        print(f"[enterprise] provider list unavailable: {e!r}")
        return []


def _require(provider: str):
    from core.llm import LLMError
    mod = enterprise_module()
    if mod is None:
        raise LLMError(f"The '{provider}' brain is part of the optional enterprise package, which isn't installed.",
                       "Pick another provider in Settings > Brain, or add the enterprise/ folder (see enterprise/README.md).")
    return mod


def build_brain(provider: str, settings, system_prompt: Optional[str] = None, people=None):
    from core.llm import LLMError
    mod = _require(provider)
    try:
        return mod.build_brain(provider, settings, system_prompt=system_prompt, people=people)
    except ImportError as e:
        raise LLMError(f"The '{provider}' brain couldn't be loaded ({e}).",
                       "Install the enterprise requirements (see enterprise/README.md).") from e


def probe(cfg) -> dict:
    from core.llm import LLMError
    mod = _require(cfg.provider)
    try:
        return mod.probe(cfg)
    except LLMError as e:
        return {"ok": False, "error": str(e), "hint": e.hint}


def frame_sources() -> List[str]:
    """Origins the web UI may embed; empty without the enterprise package."""
    mod = enterprise_module()
    if mod is None:
        return []
    try:
        return list(mod.frame_sources())
    except Exception:
        return []
