"""tools/mqtt.py and tools/ros2.py with paho-mqtt and rclpy replaced by fakes (neither is needed)."""
import sys
import threading
import types

import pytest

from core.llm import ToolCall
from tools import build_registry, mqtt, ros2
from tools.registry import ApprovalGate, ToolError, ToolRegistry


# --------------------------------------------------------------------------------------- MQTT
class FakeMsg:
    def __init__(self, topic, payload, retain=False):
        self.topic, self.payload, self.retain = topic, payload.encode(), retain


class FakePahoClient:
    instances = []
    broker = {}            # topic -> retained payload

    def __init__(self, *args, client_id=None):
        self.args, self.client_id = args, client_id
        self.on_connect = self.on_message = None
        self.published, self.subscribed, self.auth, self.tls = [], [], None, False
        self.loop_started = self.disconnected = False
        FakePahoClient.instances.append(self)

    def username_pw_set(self, u, p):
        self.auth = (u, p)

    def tls_set(self):
        self.tls = True

    def connect(self, host, port, keepalive=60):
        self.host, self.port = host, port

    def loop_start(self):
        self.loop_started = True
        rc = 5 if self.auth == ("bad", "creds") else 0
        threading.Timer(0.01, lambda: self.on_connect(self, None, {}, rc)).start()

    def loop_stop(self):
        self.loop_started = False

    def disconnect(self):
        self.disconnected = True

    def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, payload, qos, retain))
        return types.SimpleNamespace(rc=0, wait_for_publish=lambda timeout=None: True)

    def subscribe(self, topic, qos=0):
        self.subscribed.append(topic)
        if topic in self.broker:
            threading.Timer(0.01, lambda: self.on_message(self, None, FakeMsg(topic, self.broker[topic], True))).start()


@pytest.fixture
def fake_paho(monkeypatch):
    FakePahoClient.instances.clear()
    client_mod = types.ModuleType("paho.mqtt.client")
    client_mod.Client = FakePahoClient
    client_mod.CallbackAPIVersion = types.SimpleNamespace(VERSION2="v2")
    paho = types.ModuleType("paho")
    paho_mqtt = types.ModuleType("paho.mqtt")
    paho_mqtt.client = client_mod
    paho.mqtt = paho_mqtt
    monkeypatch.setitem(sys.modules, "paho", paho)
    monkeypatch.setitem(sys.modules, "paho.mqtt", paho_mqtt)
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", client_mod)
    return FakePahoClient


def test_mqtt_publish_uses_v2_api_auth_tls_and_disconnects(fake_paho):
    c = mqtt.MqttClient("broker.local", 8883, "kaki", "pw", tls=True)
    assert c.publish("home/fan/set", "ON", qos=1) == "Published to home/fan/set."
    inst = fake_paho.instances[-1]
    assert inst.args == ("v2",) and inst.auth == ("kaki", "pw") and inst.tls
    assert inst.published == [("home/fan/set", "ON", 1, False)]
    assert inst.disconnected and not inst.loop_started


def test_mqtt_refuses_wildcard_publish_and_bad_login(fake_paho):
    with pytest.raises(ToolError):
        mqtt.MqttClient("b").publish("home/#", "x")
    with pytest.raises(ToolError) as e:
        mqtt.MqttClient("b", username="bad", password="creds").publish("t", "x")
    assert "refused" in str(e.value)


def test_mqtt_read_gets_retained_message_and_times_out_quietly(fake_paho):
    fake_paho.broker["sensors/temp"] = "21.5"
    msgs = mqtt.MqttClient("b").read("sensors/temp", timeout=2)
    assert msgs == [{"topic": "sensors/temp", "payload": "21.5", "retained": True}]
    assert mqtt.MqttClient("b").read("sensors/none", timeout=0.1) == []


def test_mqtt_missing_library_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "paho", None)
    monkeypatch.setitem(sys.modules, "paho.mqtt", None)
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", None)
    with pytest.raises(ToolError) as e:
        mqtt.MqttClient("b").publish("t", "x")
    assert "pip install paho-mqtt" in e.value.hint


def test_mqtt_publish_requires_approval_read_does_not(fake_paho):
    reg = ToolRegistry()
    for t in mqtt.make_tools(lambda: mqtt.MqttClient("b")):
        reg.register(t)
    gate = ApprovalGate()
    assert reg.execute(ToolCall("1", "mqtt_publish", {"topic": "door/open", "payload": "1"}), gate).pending_id
    assert fake_paho.instances == []           # nothing even connected before approval
    assert "No messages" in reg.execute(ToolCall("2", "mqtt_read", {"topic": "x", "timeout": 0.1})).content


# --------------------------------------------------------------------------------------- ROS 2
class FakeNode:
    def __init__(self, name):
        self.name, self.publishers, self.subs, self.clients = name, [], [], []

    def create_publisher(self, cls, topic, qos):
        pub = types.SimpleNamespace(topic=topic, sent=[])
        pub.publish = pub.sent.append
        self.publishers.append(pub)
        return pub

    def create_subscription(self, cls, topic, cb, qos):
        self.subs.append(topic)
        if topic == "/odom":
            msg = cls()
            msg.data = "x=1.0"
            threading.Timer(0.01, lambda: cb(msg)).start()
        return topic

    def destroy_subscription(self, sub):
        self.subs.remove(sub)

    def create_client(self, cls, name):
        fut = types.SimpleNamespace(done_cbs=[])
        fut.add_done_callback = lambda f: (fut.done_cbs.append(f), f(fut))
        fut.result = lambda: types.SimpleNamespace(__slots__=["_success", "_message"], success=True, message="ok")
        client = types.SimpleNamespace(name=name, wait_for_service=lambda timeout_sec: name != "/missing",
                                       call_async=lambda req: (setattr(client, "req", req), fut)[1])
        self.clients.append(client)
        return client

    def destroy_client(self, c):
        pass

    def destroy_node(self):
        pass


@pytest.fixture
def fake_ros(monkeypatch):
    state = {"ok": False, "nodes": []}
    rclpy = types.ModuleType("rclpy")
    rclpy.ok = lambda: state["ok"]
    rclpy.init = lambda: state.update(ok=True)
    rclpy.create_node = lambda name: state["nodes"].append(FakeNode(name)) or state["nodes"][-1]
    executors = types.ModuleType("rclpy.executors")

    class Exec:
        def add_node(self, n): pass
        def spin(self): pass
        def shutdown(self): pass
    executors.SingleThreadedExecutor = Exec
    rclpy.executors = executors

    class String:                                   # like generated ROS messages: slots + properties
        __slots__ = ["_data"]

        def __init__(self):
            self._data = ""

        @property
        def data(self):
            return self._data

        @data.setter
        def data(self, value):
            self._data = value

    class Trigger:
        class Request:
            __slots__ = []
    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.String = String
    std_srvs = types.ModuleType("std_srvs")
    std_srvs_srv = types.ModuleType("std_srvs.srv")
    std_srvs_srv.Trigger = Trigger
    for name, mod in {"rclpy": rclpy, "rclpy.executors": executors, "std_msgs": std_msgs, "std_msgs.msg": std_msgs_msg,
                      "std_srvs": std_srvs, "std_srvs.srv": std_srvs_srv,
                      "rosidl_runtime_py": None, "rosidl_runtime_py.set_message": None,
                      "rosidl_runtime_py.convert": None}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def test_ros2_publish_read_and_service(fake_ros):
    bridge = ros2.Ros2Bridge()
    assert bridge.publish("/chatter", "std_msgs/msg/String", {"data": "hi"}) == "Published a std_msgs/msg/String on /chatter."
    node = fake_ros["nodes"][0]
    assert fake_ros["ok"] and node.name == "kaki_bridge"
    assert node.publishers[0].sent[0].data == "hi"
    bridge.publish("/chatter", "std_msgs/msg/String", {"data": "again"})
    assert len(node.publishers) == 1                     # publisher reused
    assert bridge.read("/odom", "std_msgs/msg/String", timeout=1) == {"data": "x=1.0"}
    assert node.subs == []                               # subscription cleaned up
    assert bridge.call_service("/reset", "std_srvs/srv/Trigger", {}, timeout=1) == {"success": True, "message": "ok"}
    with pytest.raises(ToolError):
        bridge.call_service("/missing", "std_srvs/srv/Trigger", {}, timeout=0.1)
    with pytest.raises(ToolError):
        bridge.read("/quiet", "std_msgs/msg/String", timeout=0.1)


def test_ros2_rejects_bad_types_names_and_fields(fake_ros):
    bridge = ros2.Ros2Bridge()
    for bad in ("os/msg/system", "std_msgs.msg.String", "std_msgs/srv/String", "../x/msg/Y"):
        with pytest.raises(ToolError):
            bridge.publish("/chatter", bad, {})
    with pytest.raises(ToolError):
        bridge.publish("bad topic!", "std_msgs/msg/String", {})
    with pytest.raises(ToolError):
        bridge.publish("/chatter", "std_msgs/msg/String", {"nope": 1})


def test_ros2_without_rclpy_explains_sourcing(monkeypatch):
    monkeypatch.setitem(sys.modules, "rclpy", None)
    with pytest.raises(ToolError) as e:
        ros2.Ros2Bridge().publish("/x", "std_msgs/msg/String", {})
    assert "source" in e.value.hint.lower()


def test_ros2_tools_registered_only_when_enabled_and_available(fake_ros):
    reg, _ = build_registry({"ros2": {"enabled": True}}, ros2_available=lambda: False)
    assert "ros2_publish" not in reg
    reg, _ = build_registry({"ros2": {"enabled": True}}, ros2_available=lambda: True)
    assert {"ros2_publish", "ros2_call_service", "ros2_read_topic"} <= {t.name for t in reg.tools()}
    assert reg.get("ros2_publish").requires_approval and not reg.get("ros2_read_topic").requires_approval
    assert reg.execute(ToolCall("1", "ros2_publish", {"topic": "/cmd_vel", "msg_type": "std_msgs/msg/String"}),
                       ApprovalGate()).pending_id
    assert fake_ros["nodes"] == []                       # nothing touched the robot before approval
