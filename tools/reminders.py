"""
Reminders that actually fire. Each one is saved to data/reminders.json (so it survives a restart) and
a background scheduler checks for due reminders every few seconds. The engine decides how a due
reminder is delivered: it waits until Kaki has finished speaking (the idle hook in core/engine.py),
then records a notification for the app and tells any listener (the console voice agent speaks it).

A reminder that came due while Kaki was off fires as soon as she starts again.
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Callable, List, Optional

from tools.calendar_caldav import parse_when
from tools.registry import Tool, ToolError

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAX_REMINDERS = 500
MAX_TEXT = 500


def default_path() -> str:
    return os.path.join(_ROOT, "data", "reminders.json")


class ReminderStore:
    def __init__(self, path: Optional[str] = None):
        self.path = path or default_path()
        self._lock = threading.RLock()
        self._items: List[dict] = self._load()

    def _load(self) -> List[dict]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                items = json.load(f)
            return [i for i in items if isinstance(i, dict) and "id" in i and "due_ts" in i]
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as e:
            print(f"[Reminders] ignoring unreadable {self.path}: {e}")
            return []

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._items, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add(self, text: str, due: datetime) -> dict:
        text = " ".join(str(text or "").split())[:MAX_TEXT]
        if not text:
            raise ToolError("What should I remind you about?")
        with self._lock:
            # Old fired reminders make room for new ones; pending ones are never dropped silently.
            if len(self._items) >= MAX_REMINDERS:
                self._items = [i for i in self._items if not i.get("fired")]
            if len(self._items) >= MAX_REMINDERS:
                raise ToolError("You have too many reminders already.", "Cancel a few first.")
            item = {"id": uuid.uuid4().hex[:8], "text": text, "due": due.isoformat(timespec="minutes"),
                    "due_ts": due.timestamp(), "created": time.time(), "fired": False}
            self._items.append(item)
            self._save()
            return dict(item)

    def list(self, include_fired: bool = False) -> List[dict]:
        with self._lock:
            items = [dict(i) for i in self._items if include_fired or not i.get("fired")]
        return sorted(items, key=lambda i: i["due_ts"])

    def cancel(self, reminder_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [i for i in self._items if i["id"] != reminder_id]
            if len(self._items) != before:
                self._save()
                return True
            return False

    def pop_due(self, now: Optional[float] = None) -> List[dict]:
        """Mark every due, unfired reminder as fired and return them (each fires exactly once)."""
        now = time.time() if now is None else now
        with self._lock:
            due = [i for i in self._items if not i.get("fired") and i["due_ts"] <= now]
            for i in due:
                i["fired"] = True
                i["fired_at"] = now
            if due:
                self._save()
            return [dict(i) for i in due]


class ReminderScheduler:
    """Checks the store every `interval` seconds on a daemon thread and hands due reminders to `on_due`.
    `on_tick` (optional) runs after every check: the engine uses it for other background work, such as
    letting the emotion-gated memory sleep while Kaki is idle."""

    def __init__(self, store: ReminderStore, on_due: Callable[[dict], None], interval: float = 10.0,
                 on_tick: Optional[Callable[[], None]] = None):
        self.store, self.on_due, self.interval, self.on_tick = store, on_due, interval, on_tick
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="reminders")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def tick(self, now: Optional[float] = None) -> List[dict]:
        fired = self.store.pop_due(now)
        for r in fired:
            try:
                self.on_due(r)
            except Exception as e:
                print(f"[Reminders] delivering '{r['text']}' failed: {e!r}")
        return fired

    def _loop(self):
        while True:
            self.tick()
            if self.on_tick is not None:
                try:
                    self.on_tick()
                except Exception as e:
                    print(f"[Reminders] background task failed: {e!r}")
            if self._stop.wait(self.interval):
                return


def make_tools(store_factory) -> List[Tool]:
    def add(args):
        if args.get("at"):
            due = parse_when(args["at"])
        elif args.get("in_minutes") is not None:
            minutes = float(args["in_minutes"])
            if minutes <= 0 or minutes > 60 * 24 * 366:
                raise ToolError("Reminders can be set from a minute to a year ahead.")
            due = datetime.now().astimezone() + timedelta(minutes=minutes)
        else:
            raise ToolError("When should I remind you? Give 'at' (a time) or 'in_minutes'.")
        if due.timestamp() < time.time() - 60:
            raise ToolError("That time has already passed.")
        item = store_factory().add(args["text"], due)
        return f"Reminder set for {due.strftime('%a %d %b at %H:%M')}: {item['text']} (id {item['id']})"

    def list_(args):
        items = store_factory().list()
        if not items:
            return "No reminders pending."
        return "\n".join(f"{i['id']}: {i['due']} - {i['text']}" for i in items[:50])

    def cancel(args):
        return "Cancelled." if store_factory().cancel(args["id"]) else "I couldn't find that reminder."

    return [
        Tool("reminder_add", "Set a reminder that Kaki will announce at a time. Give 'at' (ISO date/time, local) "
                             "or 'in_minutes'.", add,
             {"type": "object", "properties": {
                 "text": {"type": "string"}, "at": {"type": "string"}, "in_minutes": {"type": "number"}},
              "required": ["text"]},
             requires_approval=False, source="reminders"),
        Tool("reminder_list", "List pending reminders.", list_, {"type": "object", "properties": {}},
             requires_approval=False, source="reminders"),
        Tool("reminder_cancel", "Cancel a reminder by id.", cancel,
             {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
             requires_approval=False, source="reminders"),
    ]
