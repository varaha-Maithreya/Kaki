"""The CRM agent's entry in Settings > Brain. Light on purpose: imported while core/llm.py builds its provider list."""
import os

SPEC = {
    "id": "crm", "name": "CRM agent", "protocol": "crm", "base_url": "http://127.0.0.1:2000", "default_model": "",
    "env_key": "AGENT_BRIDGE_SECRET", "tags": ("Enterprise", "Advanced"), "tools": False, "whole_brain": True,
    "blurb": "The CRM eve agent owns persona, memory and tools. Needs the enterprise/crm agent running.",
}


def app_url() -> str:
    return os.environ.get("CRM_APP_URL", "http://127.0.0.1:3000")
