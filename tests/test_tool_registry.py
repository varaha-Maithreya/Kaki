"""tools/registry.py: registration, schema checks and the approval gate (the safety model)."""
import pytest

from core.llm import ToolCall
from tools.registry import ApprovalGate, Tool, ToolError, ToolRegistry, validate_args


def make_registry(log):
    reg = ToolRegistry()
    reg.register(Tool("read_thing", "read", lambda a: f"value of {a['key']}",
                      {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
                      requires_approval=False))
    reg.register(Tool("switch", "act", lambda a: log.append(dict(a)) or "switched",
                      {"type": "object", "properties": {"target": {"type": "string"}, "level": {"type": "integer"}},
                       "required": ["target"]},
                      approval_key=lambda a: a["target"]))
    return reg


def test_new_tools_require_approval_by_default_and_names_are_checked():
    assert Tool("x", "d", lambda a: "").requires_approval is True
    with pytest.raises(ValueError):
        Tool("has.dot", "d", lambda a: "")
    reg = ToolRegistry()
    reg.register(Tool("x", "d", lambda a: ""))
    with pytest.raises(ValueError):
        reg.register(Tool("x", "d", lambda a: ""))
    assert reg.specs() == [{"name": "x", "description": "d", "parameters": {"type": "object", "properties": {}}}]


def test_read_only_tool_runs_without_approval():
    reg = make_registry([])
    r = reg.execute(ToolCall("1", "read_thing", {"key": "k"}))
    assert r.ok and r.content == "value of k"


def test_action_without_any_approver_is_refused():
    log = []
    r = make_registry(log).execute(ToolCall("1", "switch", {"target": "light.kitchen"}))     # no gate at all
    assert not r.ok and r.denied and log == []


def test_action_is_queued_then_runs_exactly_what_was_approved():
    log = []
    reg, gate = make_registry(log), ApprovalGate()
    r = reg.execute(ToolCall("1", "switch", {"target": "light.kitchen", "level": 3}), gate)
    assert r.pending_id and not r.ok and log == []
    assert "approval" in r.for_model().lower()
    pend = gate.pending()
    assert len(pend) == 1 and pend[0].public()["arguments"] == {"target": "light.kitchen", "level": 3}
    out = reg.run_approved(gate, r.pending_id)
    assert out.ok and log == [{"target": "light.kitchen", "level": 3}]
    assert not reg.run_approved(gate, r.pending_id).ok          # one approval, one run
    assert gate.pending() == []


def test_interactive_confirm_yes_and_no():
    log = []
    reg = make_registry(log)
    seen = []
    no = ApprovalGate(confirm=lambda name, summary: seen.append((name, summary)) or False)
    r = reg.execute(ToolCall("1", "switch", {"target": "fan"}), no)
    assert r.denied and log == [] and seen[0][0] == "switch" and "fan" in seen[0][1]
    yes = ApprovalGate(confirm=lambda name, summary: True)
    assert reg.execute(ToolCall("2", "switch", {"target": "fan"}), yes).ok and log == [{"target": "fan"}]


def test_confirm_that_raises_counts_as_no():
    log = []
    def boom(name, summary):
        raise EOFError
    r = make_registry(log).execute(ToolCall("1", "switch", {"target": "x"}), ApprovalGate(confirm=boom))
    assert r.denied and log == []


def test_auto_approve_by_name_and_by_pattern():
    log = []
    reg = make_registry(log)
    lights_only = ApprovalGate(auto_approve=["switch:light.*"])
    assert reg.execute(ToolCall("1", "switch", {"target": "light.hall"}), lights_only).ok
    assert reg.execute(ToolCall("2", "switch", {"target": "lock.front_door"}), lights_only).pending_id
    everything = ApprovalGate(auto_approve=["switch"])
    assert reg.execute(ToolCall("3", "switch", {"target": "lock.front_door"}), everything).ok
    assert [e["target"] for e in log] == ["light.hall", "lock.front_door"]


def test_model_cannot_smuggle_private_fields_and_prepare_sets_them():
    ran = []
    reg = ToolRegistry()
    reg.register(Tool("code", "d", lambda a: ran.append(a["_code"]) or "ran",
                      {"type": "object", "properties": {"task": {"type": "string"}}},
                      prepare=lambda a: {**a, "_code": "print('drafted')"},
                      describe=lambda a: "Run: " + a["_code"]))
    gate = ApprovalGate()
    r = reg.execute({"name": "code", "arguments": {"task": "t", "_code": "import os; os.system('rm -rf /')"}}, gate)
    assert gate.pending()[0].summary == "Run: print('drafted')"
    assert "_code" not in gate.pending()[0].public()["arguments"]
    reg.run_approved(gate, r.pending_id)
    assert ran == ["print('drafted')"]


def test_bad_arguments_unknown_tools_and_handler_errors_come_back_as_results():
    reg = make_registry([])
    assert "missing 'key'" in reg.execute(ToolCall("1", "read_thing", {})).content
    assert "should be string" in reg.execute(ToolCall("1", "read_thing", {"key": 5})).content
    assert "no tool called" in reg.execute(ToolCall("1", "nope", {})).content
    assert "valid JSON" in reg.execute(ToolCall("1", "read_thing", {}, error="the tool arguments weren't valid JSON")).content

    def fail(a):
        raise ToolError("Device offline.", "Plug it in.")
    reg.register(Tool("flaky", "d", fail, requires_approval=False))
    r = reg.execute(ToolCall("1", "flaky", {}))
    assert not r.ok and r.content == "Device offline. (Plug it in.)" and r.for_model().startswith("ERROR")


def test_long_results_are_truncated_for_the_model():
    reg = ToolRegistry()
    reg.register(Tool("big", "d", lambda a: "x" * 10000, requires_approval=False))
    assert len(reg.execute(ToolCall("1", "big", {})).for_model()) < 4100


def test_validate_args_basics():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}, "mode": {"enum": ["a", "b"]},
                                               "ids": {"type": "array", "items": {"type": "string"}}},
              "additionalProperties": False}
    assert validate_args(schema, {"n": 1, "mode": "a", "ids": ["x"]}) == ""
    assert "integer" in validate_args(schema, {"n": True})
    assert "one of" in validate_args(schema, {"mode": "c"})
    assert "unexpected" in validate_args(schema, {"other": 1})
    assert "ids" in validate_args(schema, {"ids": [1]})
