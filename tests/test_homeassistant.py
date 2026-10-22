"""tools/homeassistant.py against a mocked Home Assistant REST API."""
import json

import pytest
import requests

import tools.homeassistant as ha
from core.llm import ToolCall
from tools.registry import ApprovalGate, ToolError, ToolRegistry


class Resp:
    def __init__(self, status=200, body=None, text=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")
        self.content = self.text.encode()

    def json(self):
        if self._body is None:
            return json.loads(self.text)
        return self._body


STATES = [
    {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Kitchen"}},
    {"entity_id": "light.hall", "state": "on", "attributes": {}},
    {"entity_id": "sensor.temp", "state": "21.5", "attributes": {"unit_of_measurement": "C"}},
]


@pytest.fixture
def api(monkeypatch):
    log = []
    routes = {}

    def fake(method, url, headers=None, json=None, timeout=None):
        log.append({"method": method, "url": url, "headers": headers, "json": json, "timeout": timeout})
        handler = routes.get((method, url.split("/api/", 1)[1]))
        if handler is None:
            return Resp(404, text="Not found")
        return handler(json)

    monkeypatch.setattr(ha.requests, "request", fake)
    return log, routes


def client():
    return ha.HomeAssistantClient("http://ha.local:8123/", "tok")


def test_unconfigured_client_explains_setup():
    with pytest.raises(ToolError) as e:
        ha.HomeAssistantClient("", "")
    assert "HA_TOKEN" in e.value.hint


def test_list_entities_filters_by_domain_and_area(api):
    log, routes = api
    routes[("GET", "states")] = lambda body: Resp(200, STATES)
    routes[("POST", "template")] = lambda body: Resp(200, text='["light.kitchen"]')
    assert [e["entity_id"] for e in client().list_entities("light")] == ["light.kitchen", "light.hall"]
    assert [e["entity_id"] for e in client().list_entities("light", area="kitchen")] == ["light.kitchen"]
    assert log[0]["headers"]["Authorization"] == "Bearer tok"
    assert log[0]["url"] == "http://ha.local:8123/api/states"
    assert log[0]["timeout"] == (3, 10.0)
    assert "area_entities('kitchen')" in log[-1]["json"]["template"]


def test_area_names_cannot_inject_template_code(api):
    with pytest.raises(ToolError):
        client().list_entities(area="x') }}{{ states")


def test_get_state_and_validation(api):
    _, routes = api
    routes[("GET", "states/sensor.temp")] = lambda body: Resp(200, STATES[2])
    assert client().get_state("sensor.temp")["state"] == "21.5"
    with pytest.raises(ToolError):
        client().get_state("../config")


def test_call_service_sends_target_and_data(api):
    log, routes = api
    routes[("POST", "services/light/turn_on")] = lambda body: Resp(200, [{"entity_id": "light.kitchen", "state": "on"}])
    changed = client().call_service("light", "turn_on", entity_id="light.kitchen", data={"brightness_pct": 40, "entity_id": "x.y"})
    assert changed == [{"entity_id": "light.kitchen", "state": "on"}]
    assert log[-1]["json"] == {"brightness_pct": 40, "entity_id": "light.kitchen"}
    client().call_service("light", "turn_on", area_id="living_room")
    assert log[-1]["json"] == {"area_id": "living_room"}
    with pytest.raises(ToolError):
        client().call_service("light", "turn_on; rm", entity_id="light.kitchen")


@pytest.mark.parametrize("status,needle", [(401, "token"), (404, "doesn't know"), (500, "server error")])
def test_http_errors_are_plain_language(api, status, needle):
    _, routes = api
    routes[("GET", "states")] = lambda body: Resp(status, text="nope")
    with pytest.raises(ToolError) as e:
        client().list_entities()
    assert needle in str(e.value)


def test_connection_problems(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(ha.requests, "request", down)
    with pytest.raises(ToolError) as e:
        client().get_state("light.kitchen")
    assert "Can't reach" in str(e.value)

    def slow(*a, **k):
        raise requests.Timeout()
    monkeypatch.setattr(ha.requests, "request", slow)
    with pytest.raises(ToolError) as e:
        client().get_state("light.kitchen")
    assert "too long" in str(e.value)


def test_tools_reads_are_free_but_service_calls_need_approval(api):
    log, routes = api
    routes[("GET", "states")] = lambda body: Resp(200, STATES)
    routes[("POST", "services/light/turn_off")] = lambda body: Resp(200, [])
    reg = ToolRegistry()
    for t in ha.make_tools(lambda: client()):
        reg.register(t)
    assert "light.kitchen = off (Kitchen)" in reg.execute(ToolCall("1", "ha_list_entities", {"domain": "light"})).content
    gate = ApprovalGate()
    r = reg.execute(ToolCall("2", "ha_call_service", {"domain": "light", "service": "turn_off", "entity_id": "light.hall"}), gate)
    assert r.pending_id and not any("services" in c["url"] for c in log)
    assert "light.turn_off on light.hall" in gate.pending()[0].summary
    assert reg.run_approved(gate, r.pending_id).ok
    assert log[-1]["url"].endswith("/api/services/light/turn_off")
    # Lights can be pre-approved without approving locks.
    lights = ApprovalGate(auto_approve=["ha_call_service:light.*"])
    assert reg.execute(ToolCall("3", "ha_call_service", {"domain": "light", "service": "turn_off"}), lights).ok
    assert reg.execute(ToolCall("4", "ha_call_service", {"domain": "lock", "service": "unlock"}), lights).pending_id
