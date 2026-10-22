"""
CRM integration: the CRM's eve agent as Kaki's brain, with the caller passed through as JWT attributes.

  client.py    streaming HTTP client + bridge JWT (CrmAgentClient)
  brain.py     CrmBrain, one agent session per (person, session)
  identity.py  caller_attributes(): the verified caller as attributes
  provider.py  the Settings > Brain entry (kept import-light)

This module only defines the factory and probe; the heavy imports happen when they are called.
"""


def build_brain(settings, system_prompt=None, people=None):
    from enterprise.crm.brain import CrmBrain
    cfg = settings.llm_config("crm")
    # An unset URL lets the client fall back to CRM_AGENT_URL, then the default port.
    return CrmBrain(base_url=cfg.base_url or None, secret=cfg.api_key or None, system_prompt=system_prompt,
                    people=people)


def probe(cfg) -> dict:
    import requests
    if not cfg.api_key:
        return {"ok": False, "error": "The CRM agent needs its bridge secret.",
                "hint": "Paste the AGENT_BRIDGE_SECRET the agent was started with."}
    try:
        requests.get(cfg.url, timeout=3)
    except requests.RequestException:
        return {"ok": False, "error": f"Can't reach the CRM agent at {cfg.url}.",
                "hint": "Start it (enterprise/crm/agent) and try again."}
    return {"ok": True, "reply": "The CRM agent is reachable.", "model": "", "first_token_ms": 0, "total_ms": 0}
