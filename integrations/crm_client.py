"""
Streaming client for the CRM's eve agent (apps/agent, default http://127.0.0.1:2000).

Protocol (eve "Sessions, Runs & Streaming"):
  POST /eve/v1/session                {"message"}                        -> {sessionId, continuationToken}
  POST /eve/v1/session/:id            {"continuationToken", "message"}   -> follow-up turn
  GET  /eve/v1/session/:id/stream?startIndex=N                           -> NDJSON events, follows live
  POST /eve/v1/session/:id/cancel                                        -> stop the in-flight turn

Assistant text arrives incrementally as `message.appended` events (`data.messageDelta`), so
callers can start speaking the first sentence while the model is still writing the rest.
Auth is the same HS256 bridge JWT the CRM app mints (issuer crm-app, audience crm-agent),
signed with AGENT_BRIDGE_SECRET.
"""

import json
import time
from typing import Iterator, Optional

import jwt
import requests

from core.config import get_env, require_env

BRIDGE_ISSUER = "crm-app"
BRIDGE_AUDIENCE = "crm-agent"
TURN_DEADLINE_S = 120.0     # a turn quiet for longer than this is treated as dead
MAX_RECONNECTS = 3


class CrmAgentError(RuntimeError):
    pass


def _iter_lines(resp) -> Iterator[str]:
    """
    Yield lines the moment they arrive. requests' iter_lines() waits to fill a 512-byte chunk,
    which would hold back short deltas (and the first sentence!) until more text is written.
    """
    raw = resp.raw
    while True:
        line = raw.readline()
        if not line:
            return
        yield line.decode("utf-8", errors="replace")


class CrmAgentClient:
    def __init__(self, base_url: Optional[str] = None, secret: Optional[str] = None,
                 user_id: str = "jasmine-python", email: str = "jasmine@local", name: str = "Jasmine"):
        self.base_url = (base_url or get_env("CRM_AGENT_URL", "http://127.0.0.1:2000")).rstrip("/")
        self._secret = secret or require_env("AGENT_BRIDGE_SECRET")
        self._claims = {"sub": user_id, "email": email, "name": name}
        self.http = requests.Session()
        self.session_id: Optional[str] = None
        self.continuation: Optional[str] = None
        self.cursor = 0     # absolute count of stream events already consumed

    # ---- auth ----
    def _headers(self) -> dict:
        now = int(time.time())
        token = jwt.encode(
            {"iss": BRIDGE_ISSUER, "aud": BRIDGE_AUDIENCE, "iat": now, "nbf": now - 5, "exp": now + 120,
             **self._claims},
            self._secret, algorithm="HS256",
        )
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # ---- turn ----
    def _send(self, message: str):
        if self.session_id is None:
            r = self.http.post(f"{self.base_url}/eve/v1/session", headers=self._headers(),
                               json={"message": message}, timeout=(5, 30))
        else:
            r = self.http.post(f"{self.base_url}/eve/v1/session/{self.session_id}", headers=self._headers(),
                               json={"continuationToken": self.continuation, "message": message},
                               timeout=(5, 30))
        if r.status_code == 401:
            raise CrmAgentError("CRM agent rejected the bridge token (check AGENT_BRIDGE_SECRET matches the agent's)")
        r.raise_for_status()
        body = r.json()
        self.session_id = body.get("sessionId") or self.session_id
        self.continuation = body.get("continuationToken") or self.continuation

    def cancel(self):
        """Stop the in-flight turn (barge-in). Safe to call when nothing is running."""
        if self.session_id:
            try:
                self.http.post(f"{self.base_url}/eve/v1/session/{self.session_id}/cancel",
                               headers=self._headers(), json={}, timeout=(3, 5))
            except requests.RequestException:
                pass

    def stream_reply(self, message: str, cancel=None) -> Iterator[str]:
        """
        Send `message` and yield assistant text deltas as they are produced. Ends at the turn
        boundary (session.waiting). Raises CrmAgentError if the turn or session fails.
        `cancel` is an optional threading.Event; setting it cancels the turn on the agent.
        """
        self._send(message)
        deadline = time.time() + TURN_DEADLINE_S
        reconnects = 0
        last_error = None

        while True:
            resp = None
            try:
                resp = self.http.get(
                    f"{self.base_url}/eve/v1/session/{self.session_id}/stream",
                    headers=self._headers(), params={"startIndex": self.cursor},
                    stream=True, timeout=(5, 30),
                )
                resp.raise_for_status()
                for line in _iter_lines(resp):
                    if cancel is not None and cancel.is_set():
                        self.cancel()
                        return
                    if time.time() > deadline:
                        raise CrmAgentError("CRM agent turn timed out")
                    if not line or not line.strip():
                        continue        # the stream opens with, and may keep alive with, bare newlines
                    event = json.loads(line)
                    self.cursor += 1
                    etype, data = event.get("type"), event.get("data") or {}

                    if etype == "message.appended":
                        delta = data.get("messageDelta")
                        if delta:
                            yield delta
                    elif etype == "message.completed":
                        yield "\n"      # block boundary: lets the chunker flush interim narration
                    elif etype == "session.waiting":
                        self.continuation = data.get("continuationToken") or self.continuation
                        return
                    elif etype in ("turn.failed", "session.failed", "step.failed"):
                        if etype != "step.failed":      # steps retry; the turn/session outcome is final
                            raise CrmAgentError(f"{etype}: {data.get('message') or data.get('code') or 'unknown'}")
                    elif etype == "session.completed":
                        self.session_id, self.continuation, self.cursor = None, None, 0
                        return
                    elif etype == "turn.cancelled":
                        return
                # stream ended without a boundary: reconnect from the cursor
            except (requests.ConnectionError, requests.Timeout) as e:
                last_error = e
            finally:
                if resp is not None:
                    resp.close()
            # Reached only when the connection dropped or the stream closed before a turn boundary.
            reconnects += 1
            if reconnects > MAX_RECONNECTS:
                raise CrmAgentError(f"lost the CRM agent stream: {last_error or 'closed before the turn finished'}")
            time.sleep(0.3 * reconnects)
