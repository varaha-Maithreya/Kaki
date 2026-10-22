"""
Kaki's structured tool layer. See tools/registry.py for the safety model and README.md for setup.

    registry, mcp = build_registry(settings.tool_config(), reminder_store=store)
    registry.specs()                      # what the LLM sees (native tool calling)
    registry.execute(call, gate)          # validated, approval-gated execution

Integrations are only registered when configured, so the model never sees tools that can't work.
Every optional library (paho-mqtt, rclpy, caldav, mcp) is imported lazily: Kaki starts without them.
"""

from typing import Callable, Optional

from tools.registry import ApprovalGate, PendingAction, Tool, ToolError, ToolRegistry, ToolResult, validate_args

__all__ = ["ApprovalGate", "PendingAction", "Tool", "ToolError", "ToolRegistry", "ToolResult", "validate_args",
           "build_registry", "code_tool"]


def _lazy(factory):
    """Build a client on first use and keep it (factories raise ToolError with a setup hint)."""
    box = {}

    def get():
        if "v" not in box:
            box["v"] = factory()
        return box["v"]
    return get


def code_tool(agent, kit=None) -> Tool:
    """The fallback for anything no structured tool covers: DynamicSkillAgent drafts a script first, so
    the approval prompt shows the exact code that will run (and nothing else ever runs).

    With a skill kit (core/skills.py): a saved skill that fits the request is run instead of writing new
    code, and a script that ran and could be verified is saved as a skill afterwards. Approval is
    unchanged: the person still approves the code that runs."""
    from core.subagents import SkillError

    def prepare(args):
        if kit is not None:
            hit = kit.reusable_for(args["task"])
            if hit is not None:
                required = (hit.input_schema or {}).get("required") or []
                if required and not all(k in (args.get("args") or {}) for k in required):
                    raise ToolError(f"A saved skill already does this: use skill_{hit.name} "
                                    f"(it needs {', '.join(required)}). No new code is needed.")
                return {**args, "_skill": hit.name, "_code": hit.code}
        try:
            return {**args, "_code": agent.draft(args["task"])}
        except SkillError as e:
            raise ToolError(str(e)) from None

    def run(args):
        if args.get("_skill") and kit is not None:
            return kit.run_tool(args["_skill"], dict(args.get("args") or {}))
        try:
            if kit is None:
                return agent.run_code(args["_code"], args["args"]) if args.get("args") else agent.run_code(args["_code"])
            result = agent.run_code_result(args["_code"], args.get("args"))
        except SkillError as e:
            raise ToolError(str(e)) from None
        text = result.as_text()
        if kit is not None:
            try:
                outcome = kit.learner.consider(args["task"], args["_code"], result, args.get("args"),
                                               args.get("verify"), args.get("expect_contains"), args.get("name"))
                if outcome.message:
                    text += "\n" + outcome.message
            except SkillError as e:
                print(f"[Skills] not saved: {e}")
            except Exception as e:
                print(f"[Skills] learning failed: {e!r}")
        return text

    def describe(a):
        if a.get("_skill"):
            return f"Run your saved skill '{a['_skill']}':\n" + a.get("_code", "")
        return "Run this Python script:\n" + a.get("_code", "(not drafted)")

    return Tool(
        "run_python_task",
        "LAST RESORT: write and run a short Python script on this computer for a task no other tool can do "
        "(e.g. checking disk space or reading a local file). The person must approve the script first. "
        "A saved skill that fits is reused instead of writing new code; a script you can confirm worked is "
        "saved as a new skill. Optionally say how you will CONFIRM it worked: `expect_contains` (words its "
        "output must contain) and, for anything that acts on a device, `verify` (a read-only tool to read the "
        "state back, e.g. {\"tool\": \"ha_get_state\", \"arguments\": {\"entity_id\": \"light.kitchen\"}, "
        "\"expect\": {\"state\": \"on\"}}).",
        run,
        {"type": "object", "properties": {
            "task": {"type": "string", "description": "What the script should do"},
            "args": {"type": "object", "description": "Inputs for the script, available to it as ARGS"},
            "expect_contains": {"type": "array", "items": {"type": "string"},
                                "description": "Words the output must contain if it worked"},
            "verify": {"type": "object", "description": "Read-back check: tool, arguments, expect"},
            "name": {"type": "string", "description": "A short snake_case name if it is saved as a skill"}},
         "required": ["task"]},
        requires_approval=True, prepare=prepare, source="code", describe=describe,
    )


def build_registry(config: dict, reminder_store=None, code_agent=None,
                   ros2_available: Optional[Callable[[], bool]] = None, skill_kit=None):
    """
    -> (ToolRegistry, McpManager or None). `config` is Settings.tool_config(). MCP servers are not
    started here (that can take seconds); call mcp.start(registry) on a background thread.
    `skill_kit`: a core.skills.SkillKit; with code execution on, its skills_* tools and one skill_<name>
    tool per saved skill are offered, and run_python_task reuses and saves skills.
    """
    from tools import calendar_caldav, homeassistant, mqtt, reminders, ros2

    config = config or {}
    registry = ToolRegistry()

    if reminder_store is not None:
        for t in reminders.make_tools(lambda: reminder_store):
            registry.register(t)

    ha = config.get("homeassistant") or {}
    if ha.get("url") and ha.get("token"):
        client = _lazy(lambda: homeassistant.HomeAssistantClient(ha["url"], ha["token"]))
        for t in homeassistant.make_tools(client):
            registry.register(t)

    mq = config.get("mqtt") or {}
    if mq.get("host"):
        client = _lazy(lambda: mqtt.MqttClient(mq["host"], mq.get("port") or 0, mq.get("username", ""),
                                               mq.get("password", ""), mq.get("tls", False)))
        for t in mqtt.make_tools(client):
            registry.register(t)

    if (config.get("ros2") or {}).get("enabled"):
        available = ros2_available or _rclpy_importable
        if available():
            bridge = _lazy(ros2.Ros2Bridge)
            for t in ros2.make_tools(bridge):
                registry.register(t)
        else:
            print("[Tools] ROS 2 is enabled but rclpy isn't importable: source your ROS 2 setup before starting Kaki.")

    cal = config.get("calendar") or {}
    if cal.get("url"):
        client = _lazy(lambda: calendar_caldav.CalendarClient(cal["url"], cal.get("username", ""),
                                                              cal.get("password", ""), cal.get("calendar", "")))
        for t in calendar_caldav.make_tools(client):
            registry.register(t)

    if code_agent is not None and getattr(code_agent, "enabled", False):
        registry.register(code_tool(code_agent, skill_kit))
        if skill_kit is not None and skill_kit.enabled:
            for t in skill_kit.tools():
                registry.register(t)

    mcp = None
    servers = config.get("mcp_servers") or []
    if servers:
        from tools.mcp_client import McpManager
        mcp = McpManager(servers)
    return registry, mcp


def _rclpy_importable() -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec("rclpy") is not None
    except (ImportError, ValueError):
        return False
