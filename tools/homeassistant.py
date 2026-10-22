"""
Home Assistant over its REST API: this is how Kaki controls lights, plugs, thermostats and every
other device. Kaki talks to Home Assistant only; device brands are Home Assistant's job, so there are
no device-specific integrations here.

Setup: in Home Assistant open your profile > Security > Long-lived access tokens > Create token,
then set HA_URL (e.g. http://homeassistant.local:8123) and HA_TOKEN, or fill them in kaki_settings.json
under tools.homeassistant.
"""

import json
import re
from typing import List, Optional

import requests

from tools.registry import Tool, ToolError

ENTITY_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
SLUG_RE = re.compile(r"^[a-z0-9_]+$")
MAX_ENTITIES = 150


class HomeAssistantClient:
    def __init__(self, url: str, token: str, timeout: float = 10.0):
        self.url = (url or "").strip().rstrip("/")
        self.token = (token or "").strip()
        self.timeout = timeout
        if not self.url or not self.token:
            raise ToolError("Home Assistant isn't set up.",
                            "Set HA_URL and HA_TOKEN (a long-lived access token from your HA profile page).")
        if not self.url.lower().startswith(("http://", "https://")):
            raise ToolError("HA_URL must start with http:// or https://.", "For example http://homeassistant.local:8123")

    # ---- HTTP ----
    def _request(self, method: str, path: str, json_body=None):
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        try:
            resp = requests.request(method, f"{self.url}/api/{path}", headers=headers, json=json_body,
                                    timeout=(3, self.timeout))
        except requests.Timeout:
            raise ToolError("Home Assistant took too long to answer.", "Check that it's running and reachable.") from None
        except requests.ConnectionError:
            raise ToolError(f"Can't reach Home Assistant at {self.url}.",
                            "Check HA_URL and that this computer is on the same network.") from None
        if resp.status_code in (401, 403):
            raise ToolError("Home Assistant rejected the access token.",
                            "Create a new long-lived access token in your HA profile and update HA_TOKEN.")
        if resp.status_code == 404:
            raise ToolError("Home Assistant doesn't know that entity or service.",
                            "Ask me to list entities to see the exact names.")
        if resp.status_code == 400:
            raise ToolError(f"Home Assistant refused the request: {(resp.text or '').strip()[:200]}")
        if resp.status_code >= 500:
            raise ToolError(f"Home Assistant had a server error ({resp.status_code}).", "Check its logs.")
        if resp.status_code >= 300:
            raise ToolError(f"Home Assistant answered {resp.status_code}.")
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            return resp.text

    # ---- operations ----
    def check(self) -> str:
        data = self._request("GET", "")
        return (data or {}).get("message", "ok") if isinstance(data, dict) else "ok"

    def area_entities(self, area: str) -> List[str]:
        """Entity ids in an area (by area id or name), via HA's template engine."""
        area = str(area or "").strip()
        if not area or len(area) > 100 or any(c in area for c in "{}%'\"\\"):
            raise ToolError("That area name isn't valid.")
        out = self._request("POST", "template", {"template": "{{ area_entities('%s') | tojson }}" % area})
        try:
            ids = json.loads(out) if isinstance(out, str) else (out or [])
        except ValueError:
            ids = []
        return [i for i in ids if isinstance(i, str)]

    def list_entities(self, domain: Optional[str] = None, area: Optional[str] = None) -> List[dict]:
        if domain and not SLUG_RE.match(domain):
            raise ToolError(f"'{domain}' isn't a valid domain (e.g. light, switch, sensor).")
        states = self._request("GET", "states") or []
        wanted = set(self.area_entities(area)) if area else None
        out = []
        for s in states:
            eid = s.get("entity_id", "")
            if domain and not eid.startswith(domain + "."):
                continue
            if wanted is not None and eid not in wanted:
                continue
            out.append({"entity_id": eid, "state": s.get("state"),
                        "name": (s.get("attributes") or {}).get("friendly_name", "")})
        return out

    def get_state(self, entity_id: str) -> dict:
        if not ENTITY_RE.match(entity_id or ""):
            raise ToolError(f"'{entity_id}' isn't a valid entity id (like light.kitchen).")
        s = self._request("GET", f"states/{entity_id}") or {}
        return {"entity_id": s.get("entity_id", entity_id), "state": s.get("state"),
                "attributes": s.get("attributes") or {}, "last_changed": s.get("last_changed")}

    def call_service(self, domain: str, service: str, entity_id=None, area_id=None, data: Optional[dict] = None):
        if not SLUG_RE.match(domain or "") or not SLUG_RE.match(service or ""):
            raise ToolError("Service names look like light.turn_on: lowercase letters, digits and '_'.")
        body = dict(data or {})
        for reserved in ("entity_id", "area_id"):
            body.pop(reserved, None)
        if entity_id:
            ids = entity_id if isinstance(entity_id, list) else [entity_id]
            for e in ids:
                if not ENTITY_RE.match(str(e)):
                    raise ToolError(f"'{e}' isn't a valid entity id (like light.kitchen).")
            body["entity_id"] = ids if len(ids) > 1 else ids[0]
        if area_id:
            if not SLUG_RE.match(str(area_id)):
                raise ToolError(f"'{area_id}' isn't a valid area id (like living_room).")
            body["area_id"] = area_id
        changed = self._request("POST", f"services/{domain}/{service}", body) or []
        return [{"entity_id": s.get("entity_id"), "state": s.get("state")} for s in changed if isinstance(s, dict)]


def make_tools(client_factory) -> List[Tool]:
    """Home Assistant tools. `client_factory()` returns a HomeAssistantClient (raises ToolError if unset)."""

    def list_entities(args):
        items = client_factory().list_entities(args.get("domain"), args.get("area"))
        if not items:
            return "No matching entities."
        lines = [f"{i['entity_id']} = {i['state']}" + (f" ({i['name']})" if i["name"] else "") for i in items[:MAX_ENTITIES]]
        more = f"\n...and {len(items) - MAX_ENTITIES} more; narrow it with domain or area." if len(items) > MAX_ENTITIES else ""
        return "\n".join(lines) + more

    def get_state(args):
        return client_factory().get_state(args["entity_id"])

    def call_service(args):
        changed = client_factory().call_service(args["domain"], args["service"], args.get("entity_id"),
                                                args.get("area_id"), args.get("data"))
        if not changed:
            return f"Called {args['domain']}.{args['service']}."
        return f"Called {args['domain']}.{args['service']}. Now: " + ", ".join(f"{c['entity_id']}={c['state']}" for c in changed)

    return [
        Tool("ha_list_entities",
             "List Home Assistant devices/entities and their current state. Filter by domain "
             "(light, switch, climate, sensor, cover, media_player...) and/or area (e.g. kitchen).",
             list_entities,
             {"type": "object", "properties": {
                 "domain": {"type": "string", "description": "Entity domain, e.g. light"},
                 "area": {"type": "string", "description": "Area id or name, e.g. living_room"}}},
             requires_approval=False, source="homeassistant"),
        Tool("ha_get_state", "Get one Home Assistant entity's state and attributes.",
             get_state,
             {"type": "object", "properties": {"entity_id": {"type": "string", "description": "e.g. light.kitchen"}},
              "required": ["entity_id"]},
             requires_approval=False, source="homeassistant"),
        Tool("ha_call_service",
             "Control a device through Home Assistant by calling a service, e.g. domain=light service=turn_on "
             "with entity_id or area_id, and optional data like {\"brightness_pct\": 50}. Use ha_list_entities "
             "first if you don't know the exact entity id.",
             call_service,
             {"type": "object", "properties": {
                 "domain": {"type": "string"}, "service": {"type": "string"},
                 "entity_id": {"type": ["string", "array"], "items": {"type": "string"}},
                 "area_id": {"type": "string"},
                 "data": {"type": "object", "description": "Extra service data"}},
              "required": ["domain", "service"]},
             requires_approval=True, source="homeassistant",
             approval_key=lambda a: f"{a.get('domain')}.{a.get('service')}",
             describe=lambda a: (f"Home Assistant: {a.get('domain')}.{a.get('service')} on "
                                 f"{a.get('entity_id') or a.get('area_id') or 'everything it applies to'}"
                                 + (f" with {a['data']}" if a.get("data") else ""))),
    ]
