"""
Optional enterprise features for Kaki. Nothing in the personal agent imports this package at module
import time: core/plugins.py loads it lazily, and everything works when this folder is absent.

This package must stay light to import (no network clients, no core.brains): `provider_specs()` is
called while core/llm.py builds its provider list.

This folder may be offered under a separate commercial licence; until a licence is chosen, see the
repository root. See README.md in this folder.
"""


def provider_specs() -> list:
    """Whole-brain providers this package adds to Settings > Brain (plain dicts, see core/plugins.py)."""
    from enterprise.crm.provider import SPEC
    return [SPEC]


def build_brain(provider: str, settings, system_prompt=None, people=None):
    """Build the whole-brain `provider` ("crm") from settings. Raises LLMError with a friendly message."""
    if provider == "crm":
        from enterprise.crm import build_brain as build
        return build(settings, system_prompt=system_prompt, people=people)
    raise KeyError(provider)


def probe(cfg):
    """Check that a whole-brain provider's config can work (Settings > Brain > Test). Returns the /llm/test dict."""
    if cfg.provider == "crm":
        from enterprise.crm import probe as check
        return check(cfg)
    raise KeyError(cfg.provider)


def frame_sources() -> list:
    """Origins the web UI may embed (the CRM app's own pages)."""
    from enterprise.crm.provider import app_url
    return [app_url()]
