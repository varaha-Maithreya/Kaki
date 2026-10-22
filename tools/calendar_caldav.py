"""
Calendar over CalDAV, which works with one URL + username + app password for most providers:
Nextcloud, iCloud (https://caldav.icloud.com, with an app-specific password), Fastmail, Radicale,
Baikal, Synology, and Google (https://apidata.googleusercontent.com/caldav/v2/<calendar-id>/events,
which needs OAuth; most people find an app-password provider simpler).

Optional dependency: `pip install caldav`. Settings: CALDAV_URL, CALDAV_USERNAME, CALDAV_PASSWORD and
optionally CALDAV_CALENDAR (calendar name; default: the first one), or tools.calendar in
kaki_settings.json. Reading events needs no approval; creating one does (it may send invitations).
"""

import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from tools.registry import Tool, ToolError

MAX_EVENTS = 50


def _caldav():
    try:
        import caldav
    except ImportError:
        raise ToolError("Calendar support isn't installed.", "Run: pip install caldav") from None
    return caldav


def parse_when(value: str, default_tz=None) -> datetime:
    """ISO 8601 ('2026-10-22T15:00', '2026-10-22 15:00+05:30', '2026-10-22'). Naive times are local."""
    if not isinstance(value, str) or not value.strip():
        raise ToolError("I need a date/time like 2026-10-22T15:00.")
    text = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        raise ToolError(f"'{value}' isn't a date/time I understand.", "Use ISO format like 2026-10-22T15:00.") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=default_tz) if default_tz else dt.astimezone()
    return dt


def _ics_escape(text: str) -> str:
    text = str(text or "")
    # Escape per RFC 5545 and drop CR/LF so model-written text can't inject extra iCalendar properties.
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r", "").replace("\n", "\\n")[:2000]


def _ics_time(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_event_ics(summary: str, start: datetime, end: datetime, description: str = "", location: str = "",
                    uid: Optional[str] = None) -> str:
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Kaki//Voice Assistant//EN", "BEGIN:VEVENT",
        f"UID:{uid or uuid.uuid4()}@kaki", f"DTSTAMP:{_ics_time(datetime.now(timezone.utc))}",
        f"DTSTART:{_ics_time(start)}", f"DTEND:{_ics_time(end)}", f"SUMMARY:{_ics_escape(summary)}",
    ]
    if description:
        lines.append(f"DESCRIPTION:{_ics_escape(description)}")
    if location:
        lines.append(f"LOCATION:{_ics_escape(location)}")
    lines += ["END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(lines) + "\r\n"


def _unfold(ics: str) -> str:
    return re.sub(r"\r?\n[ \t]", "", ics or "")


def _ics_value_time(prop_line: str) -> str:
    """'DTSTART;TZID=Europe/Berlin:20261022T150000' -> '2026-10-22T15:00:00 (Europe/Berlin)'."""
    params, _, value = prop_line.partition(":")
    tz = re.search(r"TZID=([^;:]+)", params)
    value = value.strip()
    try:
        if len(value) == 8:
            return datetime.strptime(value, "%Y%m%d").date().isoformat()
        if value.endswith("Z"):
            return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone().isoformat()
        out = datetime.strptime(value, "%Y%m%dT%H%M%S").isoformat()
        return f"{out} ({tz.group(1)})" if tz else out
    except ValueError:
        return value


def parse_events(ics: str) -> List[dict]:
    """Minimal VEVENT reader (summary, start, end, location): no icalendar dependency needed."""
    events = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", _unfold(ics), re.S):
        ev = {}
        for line in block.splitlines():
            name = line.split(":", 1)[0].split(";", 1)[0].upper()
            if name == "SUMMARY":
                ev["summary"] = line.split(":", 1)[1].replace("\\,", ",").replace("\\;", ";").replace("\\n", " ")
            elif name == "LOCATION":
                ev["location"] = line.split(":", 1)[1].replace("\\,", ",")
            elif name in ("DTSTART", "DTEND"):
                ev[name.lower()[2:]] = _ics_value_time(line)
        if ev:
            events.append(ev)
    return events


class CalendarClient:
    def __init__(self, url: str, username: str = "", password: str = "", calendar: str = ""):
        if not url:
            raise ToolError("The calendar isn't set up.", "Set CALDAV_URL, CALDAV_USERNAME and CALDAV_PASSWORD.")
        if not url.lower().startswith(("http://", "https://")):
            raise ToolError("CALDAV_URL must start with https:// (or http:// on your own network).")
        self.url, self.username, self.password, self.calendar_name = url, username, password, calendar

    def _calendar(self):
        caldav = _caldav()
        try:
            client = caldav.DAVClient(url=self.url, username=self.username or None, password=self.password or None)
            calendars = client.principal().calendars()
        except Exception as e:
            text = str(e).lower()
            if "401" in text or "unauthor" in text or "forbidden" in text:
                raise ToolError("The calendar server rejected the login.",
                                "Check CALDAV_USERNAME and CALDAV_PASSWORD (many providers need an app password).") from None
            raise ToolError(f"Can't reach the calendar at {self.url}.", "Check CALDAV_URL and your connection.") from None
        if not calendars:
            raise ToolError("That account has no calendars.")
        if self.calendar_name:
            for cal in calendars:
                if str(getattr(cal, "name", "") or "").lower() == self.calendar_name.lower():
                    return cal
            raise ToolError(f"There's no calendar called '{self.calendar_name}'.", "Check CALDAV_CALENDAR.")
        return calendars[0]

    def list_events(self, start: datetime, end: datetime) -> List[dict]:
        cal = self._calendar()
        if hasattr(cal, "search"):
            found = cal.search(start=start, end=end, event=True, expand=True)
        else:                                  # caldav < 1.0
            found = cal.date_search(start, end)
        events = []
        for item in found[:MAX_EVENTS]:
            events.extend(parse_events(str(getattr(item, "data", "") or "")))
        events.sort(key=lambda e: e.get("start", ""))
        return events

    def create_event(self, summary: str, start: datetime, end: datetime, description: str = "", location: str = "") -> str:
        if end <= start:
            raise ToolError("The event has to end after it starts.")
        cal = self._calendar()
        cal.save_event(build_event_ics(summary, start, end, description, location))
        return f"Added '{summary}' on {start.strftime('%a %d %b %Y at %H:%M')}."


def make_tools(client_factory) -> List[Tool]:
    def list_events(args):
        start = parse_when(args["start"]) if args.get("start") else datetime.now().astimezone()
        days = min(60, max(1, int(args.get("days", 1) or 1)))
        events = client_factory().list_events(start, start + timedelta(days=days))
        return events or "Nothing on the calendar in that range."

    def prepare_create(args):
        start = parse_when(args["start"])
        end = parse_when(args["end"]) if args.get("end") else start + timedelta(minutes=int(args.get("duration_minutes") or 60))
        return {**args, "_start": start, "_end": end}

    def create_event(args):
        return client_factory().create_event(args["summary"], args["_start"], args["_end"],
                                             args.get("description", ""), args.get("location", ""))

    return [
        Tool("calendar_list_events", "List calendar events from a start time (default now) for a number of days.",
             list_events,
             {"type": "object", "properties": {
                 "start": {"type": "string", "description": "ISO date/time, e.g. 2026-10-22T09:00"},
                 "days": {"type": "integer", "description": "How many days to look ahead (1-60)"}}},
             requires_approval=False, source="calendar"),
        Tool("calendar_create_event", "Create a calendar event.", create_event,
             {"type": "object", "properties": {
                 "summary": {"type": "string"},
                 "start": {"type": "string", "description": "ISO date/time"},
                 "end": {"type": "string", "description": "ISO date/time (or use duration_minutes)"},
                 "duration_minutes": {"type": "integer"},
                 "description": {"type": "string"}, "location": {"type": "string"}},
              "required": ["summary", "start"]},
             requires_approval=True, source="calendar", prepare=prepare_create,
             describe=lambda a: f"Calendar: add '{a.get('summary')}' from {a['_start']:%a %d %b %H:%M} to {a['_end']:%H:%M}"),
    ]
