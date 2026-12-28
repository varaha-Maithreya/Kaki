"""
Live telemetry hub for Kaki Mission Control:
  - In-memory event ring buffer + thread-safe SSE pub/sub
  - Secret-safe tool argument redaction
  - Daily JSONL persistence for today's conversations (data/conversations_YYYY-MM-DD.jsonl)
"""

import datetime
import json
import os
import queue
import threading
import time
from collections import deque
from typing import Dict, List, Optional

_DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)

_SENSITIVE_KEYS = (
    "pass",
    "pwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "auth",
    "private",
)


def sanitize_tool_args(name: str, args: Optional[dict]) -> str:
    """Return a short, secret-safe preview of tool call arguments for live UI display."""
    if not isinstance(args, dict) or not args:
        return ""
    if name == "workspace_secret_set":
        return f"key={args.get('key', '?')}, value=[REDACTED]"
    if name == "workspace_secret_get":
        return f"key={args.get('key', '?')}"
    cleaned: Dict[str, object] = {}
    for k, v in args.items():
        kl = str(k).lower()
        if any(tok in kl for tok in _SENSITIVE_KEYS):
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, str) and len(v) > 80:
            cleaned[k] = v[:77] + "..."
        else:
            cleaned[k] = v
    try:
        text = json.dumps(cleaned, ensure_ascii=False)
    except Exception:
        text = ", ".join(f"{k}={v}" for k, v in cleaned.items())
    return text[:160]


class TelemetryHub:
    def __init__(self, data_dir: Optional[str] = None, max_events: int = 200):
        self.data_dir = data_dir or _DEFAULT_DATA_DIR
        self._lock = threading.Lock()
        self._events: "deque[dict]" = deque(maxlen=max_events)
        self._subscribers: "set[queue.Queue]" = set()
        self._next_id = 1
        self._file_lock = threading.Lock()

    def sanitize_tool_args(self, name: str, args: Optional[dict]) -> str:
        return sanitize_tool_args(name, args)

    def _today_str(self) -> str:
        return datetime.datetime.now().strftime("%Y-%m-%d")

    def _conv_path(self, day: Optional[str] = None) -> str:
        d = day or self._today_str()
        return os.path.join(self.data_dir, f"conversations_{d}.jsonl")

    def emit(self, kind: str, **payload) -> dict:
        now = time.time()
        ev = {
            "ts": now,
            "iso": datetime.datetime.fromtimestamp(now).strftime("%H:%M:%S"),
            "kind": kind,
            **payload,
        }
        with self._lock:
            ev["id"] = self._next_id
            self._next_id += 1
            self._events.append(ev)
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass
        return ev

    def recent_events(self, limit: int = 80) -> List[dict]:
        lim = max(1, min(int(limit or 80), 200))
        with self._lock:
            items = list(self._events)
        return items[-lim:]

    def subscribe(self, maxsize: int = 256) -> "queue.Queue":
        q: "queue.Queue" = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: "queue.Queue") -> None:
        with self._lock:
            self._subscribers.discard(q)

    def record_conversation(
        self,
        session_id: str,
        user_text: str,
        reply: str,
        tools: Optional[List[str]] = None,
    ) -> Optional[dict]:
        user_clean = (user_text or "").strip()
        reply_clean = (reply or "").strip()
        if not user_clean and not reply_clean:
            return None
        now = time.time()
        entry = {
            "ts": now,
            "time": datetime.datetime.fromtimestamp(now).strftime("%H:%M:%S"),
            "session_id": str(session_id or "default"),
            "user": user_clean,
            "reply": reply_clean,
            "tools": [str(t) for t in (tools or [])],
        }
        path = self._conv_path()
        try:
            with self._file_lock:
                os.makedirs(self.data_dir, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[Telemetry] conversation write failed: {e!r}")
        self.emit("conversation", entry=entry)
        return entry

    def conversations_today(self, limit: int = 100) -> List[dict]:
        lim = max(1, min(int(limit or 100), 500))
        path = self._conv_path()
        if not os.path.isfile(path):
            return []
        rows: List[dict] = []
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        rows.append(obj)
        except OSError:
            return []
        return rows[-lim:]


telemetry = TelemetryHub()
