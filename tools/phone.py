"""Phone bridge and native Android Layer 1 + Layer 2 tools.

Layer 1 executes direct Android intents (alarms, timers, open/list apps, URLs, media/volume).
Layer 2 reads the live Accessibility UI tree as lightweight text (zero screenshots) and performs
touch gestures, text entry, swipes, and global navigation (back, home, recents, notifications).
"""

import queue
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple

from tools.registry import Tool, ToolError


class PhoneBridge:
    """Thread-safe HTTP long-poll command bridge between Kaki's server and the Android APK."""

    CONNECTED_TTL_S = 35.0

    def __init__(self):
        self._lock = threading.Lock()
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._waiters: Dict[str, Tuple[threading.Event, dict]] = {}
        self.last_seen: float = 0.0
        self.device: str = ""
        self.accessibility: bool = False
        self.control_enabled: bool = True

    def is_connected(self) -> bool:
        with self._lock:
            return (time.time() - self.last_seen) < self.CONNECTED_TTL_S

    def status(self) -> dict:
        with self._lock:
            seen = self.last_seen
            return {
                "connected": (time.time() - seen) < self.CONNECTED_TTL_S,
                "device": self.device,
                "accessibility": self.accessibility,
                "control_enabled": self.control_enabled,
                "last_seen": seen,
            }

    def wait_next(
        self,
        device: str = "android",
        accessibility: bool = False,
        control_enabled: bool = True,
        timeout: float = 25.0,
    ) -> Optional[dict]:
        with self._lock:
            self.last_seen = time.time()
            self.device = (device or "android")[:80]
            self.accessibility = bool(accessibility)
            self.control_enabled = bool(control_enabled)
        try:
            cmd = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        with self._lock:
            self.last_seen = time.time()
        return cmd

    def complete(self, cmd_id: str, ok: bool, result: str) -> bool:
        with self._lock:
            entry = self._waiters.pop(cmd_id, None)
            self.last_seen = time.time()
        if entry is None:
            return False
        event, box = entry
        box["ok"] = bool(ok)
        box["result"] = str(result or "")
        event.set()
        return True

    def call(self, action: str, args: Optional[dict] = None, timeout: float = 15.0) -> str:
        st = self.status()
        if not st["connected"]:
            raise ToolError(
                "The Android phone app isn't connected right now.",
                "Open the Kaki app on your phone over Tailscale so it can receive commands.",
            )
        if not st["control_enabled"]:
            raise ToolError(
                "Phone control is turned off in the app's Settings.",
                "Turn on 'Allow Phone Control' in Settings on your phone.",
            )

        cmd_id = uuid.uuid4().hex[:16]
        event = threading.Event()
        box: dict = {}
        cmd = {"id": cmd_id, "action": action, "args": dict(args or {})}
        with self._lock:
            self._waiters[cmd_id] = (event, box)
        self._queue.put(cmd)

        if not event.wait(timeout=timeout):
            with self._lock:
                self._waiters.pop(cmd_id, None)
            raise ToolError(
                f"Phone action '{action}' timed out after {int(timeout)}s.",
                "Make sure the phone app is running and connected over Tailscale.",
            )

        if not box.get("ok"):
            raise ToolError(box.get("result") or f"Phone action '{action}' failed.")
        return box.get("result") or "Done."


phone_bridge = PhoneBridge()


def make_tools(bridge: PhoneBridge) -> List[Tool]:
    """Return all 11 Layer 1 + Layer 2 Android phone control tools."""
    return [
        Tool(
            name="phone_set_alarm",
            description=(
                "Set an alarm in the phone's Clock app (direct Android intent — prefer this over tapping the Clock UI). "
                "Use 24-hour time (hour 0-23, minute 0-59)."
            ),
            handler=lambda a: bridge.call(
                "set_alarm",
                {"hour": int(a["hour"]), "minute": int(a["minute"]), "label": str(a.get("label") or "")},
            ),
            parameters={
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23, "description": "Hour in 24h format (0-23)"},
                    "minute": {"type": "integer", "minimum": 0, "maximum": 59, "description": "Minute (0-59)"},
                    "label": {"type": "string", "description": "Optional alarm label"},
                },
                "required": ["hour", "minute"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_set_timer",
            description=(
                "Start a countdown timer in the phone's Clock app (direct Android intent — prefer this over UI tapping)."
            ),
            handler=lambda a: bridge.call(
                "set_timer",
                {"seconds": int(a["seconds"]), "label": str(a.get("label") or "")},
            ),
            parameters={
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "minimum": 1, "description": "Timer length in seconds"},
                    "label": {"type": "string", "description": "Optional timer label"},
                },
                "required": ["seconds"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_open_app",
            description="Open phone app by name/package; returns new UI tree.",
            handler=lambda a: bridge.call("open_app", {"app_name": str(a["app_name"])}),
            parameters={
                "type": "object",
                "properties": {"app_name": {"type": "string"}},
                "required": ["app_name"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_list_apps",
            description="List installed phone apps.",
            handler=lambda a: bridge.call("list_apps", {"query": str(a.get("query") or "")}),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_open_url",
            description="Open URL or deep link on phone.",
            handler=lambda a: bridge.call("open_url", {"url": str(a["url"])}),
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_media",
            description="Control phone media or volume.",
            handler=lambda a: bridge.call("media", {"command": str(a["command"])}),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "enum": ["play_pause", "next", "previous", "volume_up", "volume_down", "mute"],
                    },
                },
                "required": ["command"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_read_screen",
            description="Read current phone UI tree (numbered elements).",
            handler=lambda a: bridge.call("read_screen", {}),
            parameters={"type": "object", "properties": {}},
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_tap",
            description="Tap phone element by element_id, text, or (x,y); returns UI tree.",
            handler=lambda a: bridge.call(
                "tap",
                {
                    "element_id": int(a.get("element_id") or 0),
                    "text": str(a.get("text") or ""),
                    "x": int(a.get("x") or 0),
                    "y": int(a.get("y") or 0),
                    "long_press": bool(a.get("long_press") or False),
                },
            ),
            parameters={
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer"},
                    "text": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "long_press": {"type": "boolean"},
                },
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_type",
            description="Type text into phone input field; returns UI tree.",
            handler=lambda a: bridge.call(
                "type",
                {
                    "text": str(a["text"]),
                    "element_id": int(a.get("element_id") or 0),
                    "clear": bool(a.get("clear") or False),
                    "submit": bool(a.get("submit") or False),
                },
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "element_id": {"type": "integer"},
                    "clear": {"type": "boolean"},
                    "submit": {"type": "boolean"},
                },
                "required": ["text"],
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_swipe",
            description="Swipe/scroll phone screen ('up' reveals lower content).",
            handler=lambda a: bridge.call(
                "swipe",
                {
                    "direction": str(a.get("direction") or "up"),
                    "distance": str(a.get("distance") or "medium"),
                    "x1": int(a.get("x1") or 0),
                    "y1": int(a.get("y1") or 0),
                    "x2": int(a.get("x2") or 0),
                    "y2": int(a.get("y2") or 0),
                },
            ),
            parameters={
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                    "distance": {"type": "string", "enum": ["short", "medium", "long"]},
                    "x1": {"type": "integer"},
                    "y1": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                },
            },
            requires_approval=False,
            source="phone",
        ),
        Tool(
            name="phone_nav",
            description="Android global nav: back, home, recents, notifications, quick_settings, lock_screen.",
            handler=lambda a: bridge.call("nav", {"action": str(a["action"])}),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["back", "home", "recents", "notifications", "quick_settings", "lock_screen"],
                    },
                },
                "required": ["action"],
            },
            requires_approval=False,
            source="phone",
        ),
    ]
