"""The /api/people routes and the chat request's person fields (route functions called directly)."""
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import core.people_routes as routes
from core.people import INTEGRATOR_HEADER
from fastapi import HTTPException

KEY = "integrator-key-0123456789"


def req(key=KEY):
    return SimpleNamespace(headers={INTEGRATOR_HEADER: key} if key else {})


@pytest.fixture
def api(people_env, monkeypatch):
    monkeypatch.setattr(routes, "engine", people_env)
    return people_env


def status_of(fn, *a):
    with pytest.raises(HTTPException) as e:
        fn(*a)
    return e.value.status_code


def test_every_people_route_needs_the_integrator_key(api):
    ref = routes.PersonRef(contact={"email": "a@b.co"})
    for key in (None, "", "wrong-key-0123456789"):
        assert status_of(routes.resolve, ref, req(key)) == 403
        assert status_of(routes.notifications, ref, req(key)) == 403
        assert status_of(routes.forget, ref, req(key)) == 403
        assert status_of(routes.forget_by_id, "p_" + "a" * 32, req(key)) == 403


def test_resolve_then_forget_round_trip(api):
    pid = routes.resolve(routes.PersonRef(contact={"email": "a@b.co", "name": "Alice"}), req())["person_id"]
    assert api.people.store.exists(pid)
    assert routes.resolve(routes.PersonRef(contact={"email": "A@B.co"}), req())["person_id"] == pid
    assert routes.notifications(routes.PersonRef(person_id=pid), req()) == {"notifications": []}
    assert routes.forget_by_id(pid, req())["erased"] is True
    assert not api.people.store.exists(pid)
    assert routes.forget_by_id(pid, req())["erased"] is True                      # idempotent
    pid2 = routes.resolve(routes.PersonRef(contact={"phone": "+14155550123"}), req())["person_id"]
    assert routes.forget(routes.PersonRef(contact={"phone": "+14155550123"}), req())["erased"] is True
    assert not api.people.store.exists(pid2)


def test_routes_reject_bad_input_and_the_owner(api):
    assert status_of(routes.resolve, routes.PersonRef(contact={"email": "nope"}), req()) == 422
    assert status_of(routes.resolve, routes.PersonRef(), req()) == 422
    assert status_of(routes.forget_by_id, "owner", req()) == 400
    assert status_of(routes.forget_by_id, "../../data", req()) == 422
    assert status_of(routes.notifications, routes.PersonRef(person_id="p_" + "b" * 32), req()) == 422


def test_due_reminders_are_delivered_through_the_person_route(api):
    from datetime import datetime, timedelta
    pid = routes.resolve(routes.PersonRef(contact={"customer_id": "C1"}), req())["person_id"]
    person = api.people.resolve(person_id=pid)
    sc = api.people.scope(person)
    sc.reminders.add("call the customer back", datetime.now().astimezone() - timedelta(minutes=1))
    out = routes.notifications(routes.PersonRef(person_id=pid), req())["notifications"]
    assert [n["text"] for n in out] == ["call the customer back"]
    assert routes.notifications(routes.PersonRef(person_id=pid), req())["notifications"] == []
