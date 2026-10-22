"""
The tool layer: every action Kaki can take, described once so any LLM can pick it.

    registry = ToolRegistry()
    registry.register(Tool(
        name="ha_get_state", description="Read one Home Assistant entity's state.",
        parameters={"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
        handler=lambda args: client.get_state(args["entity_id"]),
    ))
    gate = ApprovalGate(confirm=None, auto_approve=["ha_call_service:light.*"])
    result = registry.execute(tool_call, gate)          # ToolResult

Safety model. A tool that changes the physical world, sends a message, or runs code is registered
with requires_approval=True (the default for new tools: forgetting the flag fails closed). Such a
call only runs when
  - the person approves it interactively (the `confirm` callback, e.g. a typed "yes" at the console),
  - the person pre-approved that tool, or one qualifier of it, in Settings (auto_approve), or
  - it is queued as a pending action and approved later from the Kaki app (/api/tools/pending).
Voice is never treated as approval: any nearby audio (a TV, a recording) could spoof it.

Arguments come from the model, which may be steered by prompt injection in anything it has read, so
every handler validates its own inputs and the registry checks them against the JSON schema first.

Above approval sits Kaki's constitution (core/constitution.py): `guard(tool_name, args)` runs before
the approval gate, after prepare() (so drafted code is checked too) and again before an approved
action runs. A call that reaches for Kaki's own project directory, data, settings, keys, process or
local server is refused, and no approval or auto_approve entry can override that.
"""

import fnmatch
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")     # what OpenAI and Anthropic both accept
MAX_RESULT_CHARS = 4000
PENDING_TTL = 15 * 60                              # an unapproved action expires after this
MAX_PENDING = 50


class ToolError(Exception):
    """A failure a person can act on. `hint` says how to fix it (shown in logs and the app)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[[dict], Any]
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    requires_approval: bool = True
    # Optional: a short qualifier for auto_approve patterns, e.g. "light.turn_on" for a HA service call.
    approval_key: Optional[Callable[[dict], str]] = None
    # Optional: runs before approval and may add private "_" fields (e.g. drafted code) so the person
    # approves exactly what will run. Never receives "_" fields from the model.
    prepare: Optional[Callable[[dict], dict]] = None
    # Optional: what the approval prompt shows. Defaults to the tool name and its JSON arguments.
    describe: Optional[Callable[[dict], str]] = None
    source: str = "builtin"                        # "builtin", "mcp:<server>", ...

    def __post_init__(self):
        if not NAME_RE.match(self.name):
            raise ValueError(f"Tool name '{self.name}' must be 1-64 letters, digits, '_' or '-'.")

    def spec(self) -> dict:
        """The neutral spec core/llm.py turns into OpenAI or Anthropic tool definitions."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def key_for(self, args: dict) -> str:
        try:
            return str(self.approval_key(args)) if self.approval_key else ""
        except Exception:
            return ""

    def summary(self, args: dict) -> str:
        if self.describe:
            try:
                return self.describe(args)
            except Exception:
                pass
        shown = {k: v for k, v in args.items() if not k.startswith("_")}
        return f"{self.name}({json.dumps(shown, ensure_ascii=False, default=str)[:1000]})"


@dataclass
class ToolResult:
    ok: bool
    content: str
    tool: str = ""
    pending_id: str = ""             # set when the call is waiting for the person's approval
    denied: bool = False

    def for_model(self) -> str:
        """Tool output goes back to the model as data. Truncated, and labelled when it failed."""
        text = self.content if len(self.content) <= MAX_RESULT_CHARS else self.content[:MAX_RESULT_CHARS] + " ...(truncated)"
        if self.pending_id:
            return f"NOT DONE YET: waiting for the person's approval in the Kaki app (request {self.pending_id}). {text}"
        if self.denied:
            return f"NOT DONE: {text}"
        return text if self.ok else f"ERROR: {text}"


@dataclass
class PendingAction:
    id: str
    tool: str
    args: dict
    summary: str
    created: float

    def public(self) -> dict:
        return {"id": self.id, "tool": self.tool, "summary": self.summary, "created": self.created,
                "arguments": {k: v for k, v in self.args.items() if not k.startswith("_")}}


class ApprovalGate:
    """
    Decides whether an approval-required call may run now. `confirm(tool_name, summary) -> bool` is an
    interactive callback (console prompt); without one, calls are queued for approval from the app.
    `auto_approve` entries are tool names or "tool:pattern" (fnmatch on the tool's approval key),
    e.g. "ha_call_service:light.*" approves light services only. The tool part may itself be a
    pattern: "skill_*" pre-approves every saved skill (the owner's explicit choice).
    """

    def __init__(self, confirm: Optional[Callable[[str, str], bool]] = None, auto_approve: Iterable[str] = (),
                 queue: bool = True):
        self.confirm = confirm
        self.auto_approve = [str(a).strip() for a in auto_approve if str(a).strip()]
        self.queue = queue
        self._pending: "OrderedDict[str, PendingAction]" = OrderedDict()
        self._lock = threading.Lock()

    def pre_approved(self, tool: Tool, args: dict) -> bool:
        key = tool.key_for(args)
        for entry in self.auto_approve:
            name, _, pattern = entry.partition(":")
            if not fnmatch.fnmatchcase(tool.name, name):     # a tool name or a pattern like "skill_*"
                continue
            if not pattern or (key and fnmatch.fnmatchcase(key, pattern)):
                return True
        return False

    # ---- pending queue ----
    def _expire(self):
        cutoff = time.time() - PENDING_TTL
        for pid in [p for p, a in self._pending.items() if a.created < cutoff]:
            del self._pending[pid]

    def enqueue(self, tool: Tool, args: dict, summary: str) -> PendingAction:
        with self._lock:
            self._expire()
            while len(self._pending) >= MAX_PENDING:
                self._pending.popitem(last=False)
            action = PendingAction(uuid.uuid4().hex[:10], tool.name, args, summary, time.time())
            self._pending[action.id] = action
            return action

    def pending(self) -> List[PendingAction]:
        with self._lock:
            self._expire()
            return list(self._pending.values())

    def take(self, pending_id: str) -> Optional[PendingAction]:
        with self._lock:
            self._expire()
            return self._pending.pop(pending_id, None)


def _constitution_guard(tool_name: str, args: dict) -> Optional[str]:
    from core.constitution import check_tool_call
    return check_tool_call(tool_name, args)


class ToolRegistry:
    def __init__(self, guard: Optional[Callable[[str, dict], Optional[str]]] = None):
        self._tools: "OrderedDict[str, Tool]" = OrderedDict()
        self._lock = threading.RLock()
        # The constitution's veto. An extra guard can be added, but the constitution always runs.
        self._extra_guard = guard
        # callback(tool_name, ToolResult) after every call that ran or was refused (Kaki's competence).
        self.listeners: List[Callable[[str, "ToolResult"], None]] = []

    def _guard(self, name: str, args: dict) -> Optional[ToolResult]:
        for check in (_constitution_guard, self._extra_guard):
            if check is None:
                continue
            try:
                reason = check(name, args)
            except Exception as e:                      # a broken guard fails closed
                reason = f"Refused: the safety check failed ({e!r})."
            if reason:
                return ToolResult(False, reason, tool=name, denied=True)
        return None

    def _notify(self, name: str, result: "ToolResult") -> "ToolResult":
        for cb in list(self.listeners):
            try:
                cb(name, result)
            except Exception as e:
                print(f"[Tools] result listener failed: {e!r}")
        return result

    def register(self, tool: Tool, replace: bool = False) -> Tool:
        with self._lock:
            if tool.name in self._tools and not replace:
                raise ValueError(f"A tool named '{tool.name}' is already registered.")
            self._tools[tool.name] = tool
        return tool

    def unregister_source(self, source: str):
        with self._lock:
            for name in [n for n, t in self._tools.items() if t.source == source]:
                del self._tools[name]

    def get(self, name: str) -> Optional[Tool]:
        with self._lock:
            return self._tools.get(name)

    def tools(self) -> List[Tool]:
        with self._lock:
            return list(self._tools.values())

    def specs(self) -> List[dict]:
        return [t.spec() for t in self.tools()]

    def __len__(self):
        return len(self._tools)

    def __contains__(self, name):
        return name in self._tools

    # ---- running tools ----
    def execute(self, call, gate: Optional[ApprovalGate] = None) -> ToolResult:
        """
        Run a model's tool call (a core.llm.ToolCall or {"name", "arguments"}) through validation and
        the approval gate. Never raises: failures come back as ToolResult(ok=False) for the model.
        """
        name = getattr(call, "name", None) or (call.get("name") if isinstance(call, dict) else "")
        raw = getattr(call, "arguments", None)
        if raw is None and isinstance(call, dict):
            raw = call.get("arguments")
        parse_error = getattr(call, "error", "") or ""
        tool = self.get(name or "")
        if tool is None:
            return ToolResult(False, f"There is no tool called '{name}'.", tool=str(name))
        if parse_error:
            return ToolResult(False, parse_error, tool=name)
        # Private "_" fields are only ever set by prepare(), never by the model.
        args = {k: v for k, v in dict(raw or {}).items() if not str(k).startswith("_")}
        problem = validate_args(tool.parameters, args)
        if problem:
            return ToolResult(False, f"Bad arguments for {name}: {problem}", tool=name)
        refused = self._guard(name, args)
        if refused:
            return self._notify(name, refused)

        if tool.prepare:
            try:
                args = tool.prepare(dict(args)) or args
            except ToolError as e:
                return ToolResult(False, _with_hint(e), tool=name)
            except Exception as e:
                print(f"[Tools] {name} prepare failed: {e!r}")
                return ToolResult(False, f"{name} couldn't get ready: {e}", tool=name)
            refused = self._guard(name, args)          # what prepare() added (e.g. drafted code)
            if refused:
                return self._notify(name, refused)

        if tool.requires_approval:
            gate = gate or ApprovalGate(queue=False)
            if not gate.pre_approved(tool, args):
                summary = tool.summary(args)
                if gate.confirm is not None:
                    try:
                        approved = bool(gate.confirm(name, summary))
                    except Exception as e:
                        print(f"[Tools] approval prompt failed: {e!r}")
                        approved = False
                    if not approved:
                        return ToolResult(False, "The person did not approve this action.", tool=name, denied=True)
                elif gate.queue:
                    action = gate.enqueue(tool, args, summary)
                    return ToolResult(False, f"Approval needed for: {summary}", tool=name, pending_id=action.id)
                else:
                    return ToolResult(False, "This action needs approval and nobody is here to give it.",
                                      tool=name, denied=True)
        return self._run(tool, args)

    def run_approved(self, gate: ApprovalGate, pending_id: str) -> ToolResult:
        """Run a queued action the person approved in the app. Unknown or expired ids fail."""
        action = gate.take(pending_id)
        if action is None:
            return ToolResult(False, "That request has expired or was already handled.")
        tool = self.get(action.tool)
        if tool is None:
            return ToolResult(False, f"The tool '{action.tool}' is no longer available.", tool=action.tool)
        refused = self._guard(tool.name, action.args)    # approval never overrides the constitution
        if refused:
            return self._notify(tool.name, refused)
        return self._run(tool, action.args)

    def _run(self, tool: Tool, args: dict) -> ToolResult:
        return self._notify(tool.name, self._call(tool, args))

    def _call(self, tool: Tool, args: dict) -> ToolResult:
        try:
            out = tool.handler(args)
        except ToolError as e:
            return ToolResult(False, _with_hint(e), tool=tool.name)
        except Exception as e:
            print(f"[Tools] {tool.name} failed: {e!r}")
            return ToolResult(False, f"{tool.name} failed: {str(e)[:300]}", tool=tool.name)
        if isinstance(out, ToolResult):
            out.tool = out.tool or tool.name
            return out
        if not isinstance(out, str):
            out = json.dumps(out, ensure_ascii=False, default=str)
        return ToolResult(True, out, tool=tool.name)


def _with_hint(e: ToolError) -> str:
    return f"{e} ({e.hint})" if getattr(e, "hint", "") else str(e)


# ---------------------------------------------------------------------------------------------
# A small JSON-schema check: enough to catch a model's wrong types and missing fields up front.
# ---------------------------------------------------------------------------------------------

_TYPES = {
    "string": str, "boolean": bool, "object": dict, "array": list,
    "integer": int, "number": (int, float), "null": type(None),
}


def _type_ok(value, expected) -> bool:
    if isinstance(expected, list):
        return any(_type_ok(value, e) for e in expected)
    py = _TYPES.get(expected)
    if py is None:
        return True
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, py)


def validate_args(schema: dict, value, path: str = "") -> str:
    """'' if `value` fits `schema`, else a short reason (types, required, enum, additionalProperties)."""
    if not isinstance(schema, dict):
        return ""
    where = path or "arguments"
    expected = schema.get("type")
    if expected and not _type_ok(value, expected):
        return f"{where} should be {expected}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} must be one of {schema['enum']}"
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in value:
                return f"missing '{req}'"
        if schema.get("additionalProperties") is False:
            extra = [k for k in value if k not in props]
            if extra:
                return f"unexpected field '{extra[0]}'"
        for k, v in value.items():
            if k in props:
                problem = validate_args(props[k], v, f"'{k}'")
                if problem:
                    return problem
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            problem = validate_args(schema["items"], item, f"{where}[{i}]")
            if problem:
                return problem
    return ""
