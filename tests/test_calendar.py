"""tools/calendar_caldav.py with the caldav library replaced by a fake."""
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest

from core.llm import ToolCall
from tools import calendar_caldav as cal
from tools.registry import ApprovalGate, ToolError, ToolRegistry

ICS = ("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Dentist\\, Dr. Rao\r\nDTSTART:20261023T093000Z\r\n"
       "DTEND:20261023T100000Z\r\nLOCATION:Banjara Hills\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")


class FakeCalendar:
    def __init__(self, name):
        self.name, self.saved, self.searches = name, [], []

    def search(self, start, end, event, expand):
        self.searches.append((start, end))
        return [types.SimpleNamespace(data=ICS)]

    def save_event(self, ics):
        self.saved.append(ics)


@pytest.fixture
def fake_caldav(monkeypatch):
    cals = [FakeCalendar("Personal"), FakeCalendar("Work")]
    seen = {}

    class DAVClient:
        def __init__(self, url, username=None, password=None):
            seen.update(url=url, username=username, password=password)
            if password == "wrong":
                raise Exception("401 Unauthorized")

        def principal(self):
            return types.SimpleNamespace(calendars=lambda: cals)

    monkeypatch.setitem(sys.modules, "caldav", types.SimpleNamespace(DAVClient=DAVClient))
    return cals, seen


def test_list_events_parses_vevents(fake_caldav):
    cals, seen = fake_caldav
    client = cal.CalendarClient("https://dav.example/", "me", "app-pw")
    start = datetime(2026, 10, 23, tzinfo=timezone.utc)
    events = client.list_events(start, start + timedelta(days=1))
    assert events[0]["summary"] == "Dentist, Dr. Rao" and events[0]["location"] == "Banjara Hills"
    assert events[0]["start"].startswith("2026-10-23")
    assert seen == {"url": "https://dav.example/", "username": "me", "password": "app-pw"}


def test_named_calendar_bad_login_and_missing_lib(fake_caldav, monkeypatch):
    cals, _ = fake_caldav
    start = datetime.now(timezone.utc)
    cal.CalendarClient("https://dav.example/", calendar="work").create_event("Standup", start, start + timedelta(minutes=15))
    assert cals[1].saved and not cals[0].saved
    with pytest.raises(ToolError) as e:
        cal.CalendarClient("https://dav.example/", "me", "wrong").list_events(start, start)
    assert "app password" in e.value.hint
    monkeypatch.setitem(sys.modules, "caldav", None)
    with pytest.raises(ToolError) as e:
        cal.CalendarClient("https://dav.example/").list_events(start, start)
    assert "pip install caldav" in e.value.hint


def test_event_text_cannot_inject_ical_properties():
    start = datetime(2026, 10, 23, 9, 0, tzinfo=timezone.utc)
    ics = cal.build_event_ics("Lunch\r\nATTENDEE:mailto:evil@example.com", start, start + timedelta(hours=1))
    assert "\r\nATTENDEE" not in ics and "DTSTART:20261023T090000Z" in ics


def test_create_needs_approval_and_shows_times(fake_caldav):
    cals, _ = fake_caldav
    reg = ToolRegistry()
    for t in cal.make_tools(lambda: cal.CalendarClient("https://dav.example/")):
        reg.register(t)
    assert "Dentist" in reg.execute(ToolCall("1", "calendar_list_events", {"days": 2})).content
    gate = ApprovalGate()
    r = reg.execute(ToolCall("2", "calendar_create_event", {"summary": "Gym", "start": "2026-10-24T07:00",
                                                            "duration_minutes": 45}), gate)
    assert r.pending_id and not cals[0].saved
    assert "Gym" in gate.pending()[0].summary and "07:00 to 07:45" in gate.pending()[0].summary
    assert reg.run_approved(gate, r.pending_id).ok and "SUMMARY:Gym" in cals[0].saved[0]
    assert "isn't a date" in reg.execute(ToolCall("3", "calendar_create_event", {"summary": "x", "start": "tomorrow"}), gate).content
