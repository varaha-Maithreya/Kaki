"""
MQTT: publish to a topic, or listen to one for a few seconds and report what arrived. For devices
and robots that speak MQTT directly (Zigbee2MQTT, Tasmota, ESPHome, custom firmware).

Optional dependency: `pip install paho-mqtt`. Broker settings come from MQTT_HOST, MQTT_PORT,
MQTT_USERNAME, MQTT_PASSWORD, MQTT_TLS (or tools.mqtt in kaki_settings.json). Publishing changes the
physical world, so it requires approval; reading does not.
"""

import threading
import time
import uuid
from typing import List

from tools.registry import Tool, ToolError

MAX_WAIT = 30.0
MAX_MESSAGES = 20
MAX_PAYLOAD = 64 * 1024


def _paho():
    """Imported lazily so Kaki starts without paho-mqtt (and so tests can substitute a fake)."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        raise ToolError("MQTT support isn't installed.", "Run: pip install paho-mqtt") from None
    return mqtt


def _check_topic(topic: str, allow_wildcards: bool):
    if not isinstance(topic, str) or not topic or len(topic) > 512 or "\x00" in topic:
        raise ToolError("That MQTT topic isn't valid.")
    if not allow_wildcards and ("+" in topic or "#" in topic):
        raise ToolError("You can't publish to a wildcard topic (+ or #).")


class MqttClient:
    def __init__(self, host: str, port: int = 1883, username: str = "", password: str = "", tls: bool = False,
                 timeout: float = 5.0):
        if not host:
            raise ToolError("MQTT isn't set up.", "Set MQTT_HOST (and MQTT_PORT/MQTT_USERNAME/MQTT_PASSWORD if needed).")
        self.host, self.port = host, int(port or (8883 if tls else 1883))
        self.username, self.password, self.tls = username, password, bool(tls)
        self.timeout = timeout

    def _connect(self):
        mqtt = _paho()
        client_id = f"kaki-{uuid.uuid4().hex[:8]}"
        api = getattr(mqtt, "CallbackAPIVersion", None)
        # paho-mqtt 2.x wants the callback API version up front; 1.x doesn't know the argument.
        client = mqtt.Client(api.VERSION2, client_id=client_id) if api else mqtt.Client(client_id=client_id)
        if self.username:
            client.username_pw_set(self.username, self.password or None)
        if self.tls:
            client.tls_set()               # system CA store; certificates are verified
        connected = threading.Event()
        result = {}

        def on_connect(c, userdata, flags, rc, *props):
            result["rc"] = getattr(rc, "value", rc)
            connected.set()

        client.on_connect = on_connect
        try:
            client.connect(self.host, self.port, keepalive=30)
        except (OSError, ValueError) as e:
            raise ToolError(f"Can't reach the MQTT broker at {self.host}:{self.port}.",
                            "Check MQTT_HOST/MQTT_PORT and that the broker is running.") from e
        client.loop_start()
        if not connected.wait(self.timeout):
            self._close(client)
            raise ToolError("The MQTT broker didn't answer in time.", "Check MQTT_HOST/MQTT_PORT.")
        if result.get("rc") not in (0, None):
            self._close(client)
            raise ToolError("The MQTT broker refused the connection.", "Check MQTT_USERNAME and MQTT_PASSWORD.")
        return client

    @staticmethod
    def _close(client):
        try:
            client.disconnect()
        finally:
            client.loop_stop()

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> str:
        _check_topic(topic, allow_wildcards=False)
        payload = "" if payload is None else str(payload)
        if len(payload.encode("utf-8")) > MAX_PAYLOAD:
            raise ToolError("That message is too large to publish.")
        if qos not in (0, 1, 2):
            raise ToolError("qos must be 0, 1 or 2.")
        client = self._connect()
        try:
            info = client.publish(topic, payload, qos=qos, retain=bool(retain))
            if qos:
                info.wait_for_publish(timeout=self.timeout)
            rc = getattr(info, "rc", 0)
            if rc not in (0, None):
                raise ToolError(f"The broker didn't accept the message (code {rc}).")
        finally:
            self._close(client)
        return f"Published to {topic}."

    def read(self, topic: str, timeout: float = 5.0, max_messages: int = 1) -> List[dict]:
        """Subscribe, collect up to `max_messages` (retained ones arrive at once), then unsubscribe."""
        _check_topic(topic, allow_wildcards=True)
        timeout = min(MAX_WAIT, max(0.1, float(timeout or 5.0)))
        max_messages = min(MAX_MESSAGES, max(1, int(max_messages or 1)))
        messages, done = [], threading.Event()

        def on_message(c, userdata, msg):
            if len(messages) < max_messages:
                messages.append({"topic": msg.topic, "payload": msg.payload.decode("utf-8", errors="replace")[:2000],
                                 "retained": bool(getattr(msg, "retain", False))})
            if len(messages) >= max_messages:
                done.set()

        client = self._connect()
        try:
            client.on_message = on_message
            client.subscribe(topic, qos=0)
            done.wait(timeout)
        finally:
            self._close(client)
        return messages


def make_tools(client_factory) -> List[Tool]:
    def publish(args):
        return client_factory().publish(args["topic"], args.get("payload", ""), int(args.get("qos", 0)),
                                        bool(args.get("retain", False)))

    def read(args):
        msgs = client_factory().read(args["topic"], args.get("timeout", 5.0), args.get("max_messages", 1))
        if not msgs:
            return f"No messages on {args['topic']} within the timeout."
        return msgs

    return [
        Tool("mqtt_publish", "Publish a message to an MQTT topic (controls MQTT devices directly).", publish,
             {"type": "object", "properties": {
                 "topic": {"type": "string"}, "payload": {"type": "string"},
                 "qos": {"type": "integer", "enum": [0, 1, 2]}, "retain": {"type": "boolean"}},
              "required": ["topic"]},
             requires_approval=True, source="mqtt", approval_key=lambda a: a.get("topic", ""),
             describe=lambda a: f"MQTT: publish {str(a.get('payload', ''))[:200]!r} to {a.get('topic')}"),
        Tool("mqtt_read", "Listen on an MQTT topic (wildcards + and # allowed) and return the messages that "
                          "arrive within a few seconds, e.g. a sensor reading.", read,
             {"type": "object", "properties": {
                 "topic": {"type": "string"},
                 "timeout": {"type": "number", "description": "Seconds to wait (max 30)"},
                 "max_messages": {"type": "integer"}},
              "required": ["topic"]},
             requires_approval=False, source="mqtt"),
    ]
