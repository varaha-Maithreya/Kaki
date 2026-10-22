"""CrmAgentClient against a fake eve server that speaks the documented protocol.

Run: python tests/enterprise/test_crm_client.py
"""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import jwt
from enterprise.crm.client import CrmAgentClient, CrmAgentError

SECRET = "test-secret-at-least-32-bytes-long-xxxxxxxx"
EVENTS = []          # the fake session's durable event log
STATE = {"cancelled": False, "auth_ok": True}
LOCK = threading.Lock()


def emit(t, **data):
    with LOCK:
        EVENTS.append({"type": t, "data": data, "meta": {"id": f"evt_{len(EVENTS)}"}})


def run_turn(text):
    emit("turn.started")
    emit("message.received", message=text)
    time.sleep(0.15)
    for delta in ["Sure, ", "I can ", "help with that. ", "Let me look ", "it up."]:
        emit("message.appended", messageDelta=delta)
        time.sleep(0.15)
    emit("message.completed", message="Sure, I can help with that. Let me look it up.", finishReason="stop")
    emit("turn.completed")
    emit("session.waiting", continuationToken=f"eve:tok{len(EVENTS)}")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _auth(self):
        try:
            jwt.decode(self.headers["Authorization"].split()[1], SECRET, algorithms=["HS256"],
                       audience="crm-agent", issuer="crm-app")
            return True
        except Exception:
            self.send_response(401); self.end_headers(); return False

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        if not self._auth(): return
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0)) or 0) or b"{}")
        if self.path == "/eve/v1/session":
            emit("session.started")
            threading.Thread(target=run_turn, args=(body["message"],), daemon=True).start()
            return self._json({"ok": True, "sessionId": "ses_1", "continuationToken": "eve:first"})
        if self.path == "/eve/v1/session/ses_1":
            assert body["continuationToken"].startswith("eve:tok"), body
            threading.Thread(target=run_turn, args=(body["message"],), daemon=True).start()
            return self._json({"ok": True, "sessionId": "ses_1", "continuationToken": "eve:next"})
        if self.path == "/eve/v1/session/ses_1/cancel":
            STATE["cancelled"] = True
            return self._json({"ok": True, "status": "accepted"})
        self.send_response(404); self.end_headers()

    def do_GET(self):
        if not self._auth(): return
        start = int(self.path.split("startIndex=")[1]) if "startIndex=" in self.path else 0
        self.send_response(200); self.send_header("content-type", "application/x-ndjson"); self.end_headers()
        self.wfile.write(b"\n")                      # the real stream opens with a bare newline
        i = start
        try:
            while True:
                with LOCK: ev = EVENTS[i] if i < len(EVENTS) else None
                if ev is None:
                    time.sleep(0.02); continue
                self.wfile.write((json.dumps(ev) + "\n").encode()); self.wfile.flush(); i += 1
                if ev["type"] == "session.waiting": return
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = CrmAgentClient(base_url=f"http://127.0.0.1:{srv.server_port}", secret=SECRET)

    t0 = time.time(); arrivals = []
    text = ""
    for d in c.stream_reply("hello"):
        arrivals.append(time.time() - t0); text += d
    print(f"turn 1: {text!r}\n  deltas arrived at {[round(a, 2) for a in arrivals]} (streamed, not one blob)")
    assert text.startswith("Sure, I can help") and len(arrivals) >= 5
    assert arrivals[0] < arrivals[-1] - 0.4, "first delta must arrive well before the last"

    text2 = "".join(c.stream_reply("and again?"))       # follow-up uses continuation + cursor
    assert text2.startswith("Sure, I can help"), text2
    print("turn 2 (follow-up on same session): ok, cursor =", c.cursor)

    bad = CrmAgentClient(base_url=f"http://127.0.0.1:{srv.server_port}", secret="wrong-secret-wrong-secret-wrong-secret-x")
    try:
        list(bad.stream_reply("x")); raise SystemExit("expected auth failure")
    except CrmAgentError as e:
        print("bad secret rejected:", str(e)[:60])

    ev = threading.Event(); n = 0
    def stop_after_first():
        time.sleep(0.4); ev.set()
    threading.Thread(target=stop_after_first, daemon=True).start()
    for _ in c.stream_reply("interrupt me", cancel=ev): n += 1
    assert STATE["cancelled"], "cancel endpoint should have been called"
    print(f"barge-in: cancelled after {n} deltas, cancel endpoint hit")
    print("ALL OK")


if __name__ == "__main__":
    main()
