"""
ROS 2 bridge: publish to a topic, call a service, or read the latest message from a topic. This is
how Kaki talks to robots.

Requirements: a ROS 2 installation and a SOURCED environment in the shell that starts Kaki, e.g.
    source /opt/ros/jazzy/setup.bash        # plus your workspace's install/setup.bash
    KAKI_ENABLE_ROS2=1 python server.py
rclpy and the message packages come from that environment, not from pip, so this module imports
them lazily and Kaki starts fine without them. Publishing and service calls move hardware, so they
require approval; reading a topic does not.

Message and service types are written "package/msg/Type" or "package/srv/Type" (std_msgs/msg/String,
geometry_msgs/msg/Twist, std_srvs/srv/Trigger) and their fields as a JSON object.
"""

import importlib
import re
import threading
from typing import List

from tools.registry import Tool, ToolError

TYPE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)/(msg|srv)/([A-Z][A-Za-z0-9_]*)$")
NAME_RE = re.compile(r"^/?[A-Za-z_~][A-Za-z0-9_/~]*$")
MAX_WAIT = 30.0


def _rclpy():
    try:
        import rclpy
    except ImportError:
        raise ToolError("ROS 2 isn't available in this environment.",
                        "Source your ROS 2 setup (e.g. source /opt/ros/jazzy/setup.bash) before starting Kaki.") from None
    return rclpy


def load_type(type_name: str, kind: str):
    """'std_msgs/msg/String' -> the class. Only package/msg|srv/Type names are importable here."""
    m = TYPE_RE.match(type_name or "")
    if not m or m.group(2) != kind:
        raise ToolError(f"'{type_name}' isn't a ROS 2 {kind} type like "
                        + ("std_msgs/msg/String." if kind == "msg" else "std_srvs/srv/Trigger."))
    pkg, sub, cls = m.groups()
    try:
        module = importlib.import_module(f"{pkg}.{sub}")
        return getattr(module, cls)
    except (ImportError, AttributeError):
        raise ToolError(f"ROS 2 type {type_name} isn't installed.", "Source the workspace that provides it.") from None


def _check_name(name: str, what: str):
    if not NAME_RE.match(name or "") or len(name) > 256:
        raise ToolError(f"'{name}' isn't a valid ROS 2 {what} name.")


def fill_fields(obj, fields: dict):
    """Set (possibly nested) message fields from a dict. Unknown fields are an error, not ignored."""
    if not fields:
        return obj
    try:
        from rosidl_runtime_py.set_message import set_message_fields
        set_message_fields(obj, fields)
        return obj
    except ImportError:
        pass
    for key, value in fields.items():
        if key.startswith("_") or not hasattr(obj, key):
            raise ToolError(f"{type(obj).__name__} has no field '{key}'.")
        current = getattr(obj, key)
        if isinstance(value, dict) and not isinstance(current, (dict, str, int, float, bool)):
            fill_fields(current, value)
        else:
            setattr(obj, key, value)
    return obj


def to_plain(msg):
    """A message as plain data for the model."""
    try:
        from rosidl_runtime_py.convert import message_to_ordereddict
        return dict(message_to_ordereddict(msg))
    except ImportError:
        pass
    slots = getattr(msg, "__slots__", None) or getattr(msg, "get_fields_and_field_types", lambda: {})()
    if slots:
        out = {}
        for s in slots:
            k = s.lstrip("_")
            v = getattr(msg, k, None)
            out[k] = to_plain(v) if hasattr(v, "__slots__") else v
        return out
    return str(msg)


class Ros2Bridge:
    """One rclpy node, spun on a background thread, shared by every ROS 2 tool call."""

    def __init__(self, node_name: str = "kaki_bridge", timeout: float = 5.0):
        self.node_name = node_name
        self.timeout = timeout
        self._node = None
        self._executor = None
        self._publishers = {}
        self._lock = threading.Lock()

    def _ensure(self):
        with self._lock:
            if self._node is not None:
                return self._node
            rclpy = _rclpy()
            if not rclpy.ok():
                rclpy.init()
            self._node = rclpy.create_node(self.node_name)
            from rclpy.executors import SingleThreadedExecutor
            self._executor = SingleThreadedExecutor()
            self._executor.add_node(self._node)
            threading.Thread(target=self._executor.spin, daemon=True, name="ros2-spin").start()
            return self._node

    def close(self):
        with self._lock:
            if self._node is None:
                return
            try:
                self._executor.shutdown()
                self._node.destroy_node()
            finally:
                self._node, self._executor, self._publishers = None, None, {}

    def publish(self, topic: str, msg_type: str, fields: dict) -> str:
        _check_name(topic, "topic")
        cls = load_type(msg_type, "msg")
        node = self._ensure()
        key = (topic, msg_type)
        with self._lock:
            pub = self._publishers.get(key)
            if pub is None:
                pub = self._publishers[key] = node.create_publisher(cls, topic, 10)
        pub.publish(fill_fields(cls(), fields or {}))
        return f"Published a {msg_type} on {topic}."

    def read(self, topic: str, msg_type: str, timeout: float = None):
        _check_name(topic, "topic")
        cls = load_type(msg_type, "msg")
        node = self._ensure()
        got, box = threading.Event(), {}

        def on_msg(msg):
            box.setdefault("msg", msg)
            got.set()

        sub = node.create_subscription(cls, topic, on_msg, 10)
        try:
            if not got.wait(min(MAX_WAIT, max(0.1, float(timeout or self.timeout)))):
                raise ToolError(f"Nothing arrived on {topic} in time.", "Check the topic name and that a publisher is running.")
        finally:
            node.destroy_subscription(sub)
        return to_plain(box["msg"])

    def call_service(self, service: str, srv_type: str, fields: dict, timeout: float = None):
        _check_name(service, "service")
        cls = load_type(srv_type, "srv")
        node = self._ensure()
        wait = min(MAX_WAIT, max(0.1, float(timeout or self.timeout)))
        client = node.create_client(cls, service)
        try:
            if not client.wait_for_service(timeout_sec=wait):
                raise ToolError(f"The service {service} isn't available.", "Check that its node is running.")
            future = client.call_async(fill_fields(cls.Request(), fields or {}))
            done = threading.Event()
            future.add_done_callback(lambda _f: done.set())
            if not done.wait(wait):
                raise ToolError(f"{service} didn't answer in time.")
            return to_plain(future.result())
        finally:
            node.destroy_client(client)


def make_tools(bridge_factory) -> List[Tool]:
    fields_schema = {"type": "object", "description": "Message fields as JSON, e.g. {\"data\": \"hello\"}"}
    return [
        Tool("ros2_publish", "Publish one message to a ROS 2 topic (moves/commands a robot).",
             lambda a: bridge_factory().publish(a["topic"], a["msg_type"], a.get("fields") or {}),
             {"type": "object", "properties": {
                 "topic": {"type": "string"}, "msg_type": {"type": "string", "description": "e.g. geometry_msgs/msg/Twist"},
                 "fields": fields_schema}, "required": ["topic", "msg_type"]},
             requires_approval=True, source="ros2", approval_key=lambda a: a.get("topic", ""),
             describe=lambda a: f"ROS 2: publish {a.get('msg_type')} {a.get('fields') or {}} on {a.get('topic')}"),
        Tool("ros2_call_service", "Call a ROS 2 service and return its response.",
             lambda a: bridge_factory().call_service(a["service"], a["srv_type"], a.get("fields") or {}, a.get("timeout")),
             {"type": "object", "properties": {
                 "service": {"type": "string"}, "srv_type": {"type": "string", "description": "e.g. std_srvs/srv/Trigger"},
                 "fields": fields_schema, "timeout": {"type": "number"}}, "required": ["service", "srv_type"]},
             requires_approval=True, source="ros2", approval_key=lambda a: a.get("service", ""),
             describe=lambda a: f"ROS 2: call {a.get('service')} ({a.get('srv_type')}) with {a.get('fields') or {}}"),
        Tool("ros2_read_topic", "Read the next message published on a ROS 2 topic (e.g. a sensor or robot state).",
             lambda a: bridge_factory().read(a["topic"], a["msg_type"], a.get("timeout")),
             {"type": "object", "properties": {
                 "topic": {"type": "string"}, "msg_type": {"type": "string"}, "timeout": {"type": "number"}},
              "required": ["topic", "msg_type"]},
             requires_approval=False, source="ros2"),
    ]
