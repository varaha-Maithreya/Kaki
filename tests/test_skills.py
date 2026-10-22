"""The skill library (core/skills.py): scripts Kaki wrote are kept when SHE can verify they worked (not because
someone approved them); reused with no code-writing call; patched and rolled back; run on a schedule without a
model; and never available to callers. The sandbox is the real POSIX one; the models are scripted."""
import os

import pytest

import core.subagents as sub
from core import sandbox, skills
from core.llm import ToolCall
from core.people import current_scope
from core.skills import Skill, SkillKit, SkillLibrary
from tools import build_registry
from tools.registry import ApprovalGate, Tool, ToolRegistry

REPORT = "```python\nimport platform\nprint('disk report ready:', platform.system())\n```"
SILENT = "```python\nvalue = 6 * 7\n```"
OUTSIDE = "```python\nimport socket\nprint('light command sent')\n```"
posix_only = pytest.mark.skipif(os.name != "posix", reason="uses the POSIX sandbox")


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return {"content": self.replies.pop(0) if self.replies else "ok"}


class Rig:
    """A registry with run_python_task + skills, an approval gate that counts every question, and the real sandbox."""

    def __init__(self, tmp_path, monkeypatch, *replies, auto_approve=(), readback=None):
        monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
        self.llm = ScriptedLLM(*replies)
        self.agent = sub.DynamicSkillAgent(llm=self.llm)
        cfg = sandbox.SandboxConfig(workspace=str(tmp_path / "workspace"))
        self.agent.sandbox = sandbox.PosixBackend(cfg) if os.name == "posix" else sandbox.UnsafeLocalBackend(cfg)
        self.asked, self.notes, self.questions = [], [], []
        self.registry = ToolRegistry()
        self.gate = ApprovalGate(confirm=self._confirm, auto_approve=auto_approve)
        self.kit = SkillKit(self.agent, path=str(tmp_path / "skills.json"), registry=lambda: self.registry,
                            ask=self._ask, notify=self.notes.append, sleep=lambda s: None)
        self.kit.library.listeners.append(lambda: self.kit.sync(self.registry))
        reg, _ = build_registry({}, code_agent=self.agent, skill_kit=self.kit)
        for t in reg.tools():
            self.registry.register(t)
        for t in readback or []:
            self.registry.register(t)

    def _confirm(self, name, summary):
        self.asked.append((name, summary))
        return True

    def _ask(self, cid, skill, reason):
        self.questions.append((cid, skill.name, reason))
        return None                                      # asked; the answer comes later through skills_keep

    def call(self, name, **args):
        return self.registry.execute(ToolCall("c", name, args), self.gate)

    @property
    def lib(self):
        return self.kit.library


@pytest.fixture
def rig(tmp_path, monkeypatch):
    def make(*replies, **kw):
        return Rig(tmp_path, monkeypatch, *replies, **kw)
    return make


# ---------------------------------------------------------------------------------------------
# verification decides: saved without anyone being asked
# ---------------------------------------------------------------------------------------------

@posix_only
def test_a_verified_script_is_saved_without_asking_anyone(rig):
    r = rig(REPORT)
    res = r.call("run_python_task", task="make a disk report")
    assert res.ok and "Saved as skill" in res.content
    assert [a[0] for a in r.asked] == ["run_python_task"]        # the ONE approval was for running the code
    assert r.questions == [] and r.lib.candidates() == {}         # nobody was asked to keep it
    (skill,) = r.lib.list()
    assert skill.name and skill.description == "make a disk report" and skill.code.strip().startswith("import platform")
    assert skill.provenance["origin"] == "generated" and skill.provenance["request"] == "make a disk report"
    assert skill.successes == 1 and skill.gen_tokens > 0 and skill.last_used > 0
    methods = skill.runs[-1]["methods"]
    assert {"exit_code", "output_check", "self_test"} <= set(methods)   # how it was verified is recorded
    assert f"skill_{skill.name}" in r.registry                          # and it is offered as a tool at once


@posix_only
def test_a_script_that_fails_is_not_saved(rig):
    r = rig("```python\nraise SystemExit(3)\n```")
    res = r.call("run_python_task", task="do the thing")
    assert "Saved as skill" not in res.content
    assert r.lib.list() == [] and r.lib.candidates() == {} and r.questions == []


@posix_only
def test_an_output_expectation_that_is_not_met_blocks_saving(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report", expect_contains=["terabytes free"])
    assert r.lib.list() == [] and r.questions == []


# ---------------------------------------------------------------------------------------------
# only when nothing can confirm it does she ask
# ---------------------------------------------------------------------------------------------

@posix_only
def test_she_asks_only_when_she_cannot_verify_and_the_answer_is_an_approval(rig):
    r = rig(SILENT)
    res = r.call("run_python_task", task="compute the answer quietly")
    assert "could not confirm" in res.content
    assert r.lib.list() == [] and len(r.questions) == 1           # printed nothing, wrote nothing: no way to check
    cid = r.questions[0][0]
    assert cid in r.lib.candidates()
    pending = r.call("skills_keep", candidate=cid)                # the person's approval IS the confirmation
    assert pending.ok and r.lib.list()[0].runs[-1]["methods"] == ["user_confirmed"]
    assert r.lib.candidates() == {}


@posix_only
def test_declining_the_question_keeps_nothing(rig):
    r = rig(SILENT)
    r.gate.confirm = lambda name, summary: name == "run_python_task"     # approve the run, refuse the keep
    r.call("run_python_task", task="compute the answer quietly")
    res = r.call("skills_keep", candidate=r.questions[0][0])
    assert not res.ok and r.lib.list() == []


@posix_only
def test_an_outside_action_is_not_repeated_as_a_test_and_is_not_confirmed_by_exit_code_alone(rig):
    r = rig(OUTSIDE)
    r.call("run_python_task", task="switch the kitchen light on")
    assert r.lib.list() == [] and len(r.questions) == 1          # exit code + output can't tell her the light is on
    assert "outside the sandbox" in r.questions[0][2]


# ---------------------------------------------------------------------------------------------
# device read-back (a mocked Home Assistant)
# ---------------------------------------------------------------------------------------------

def ha(state=None, error=None):
    def get_state(args):
        if error:
            raise sub.SkillError(error)
        return {"entity_id": args["entity_id"], "state": state, "attributes": {}}
    return Tool("ha_get_state", "read one entity", get_state,
                {"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
                requires_approval=False, source="homeassistant")


LIGHT = {"tool": "ha_get_state", "arguments": {"entity_id": "light.kitchen"}, "expect": {"state": "on"}}


@posix_only
def test_a_device_action_is_confirmed_by_reading_the_state_back(rig):
    r = rig(OUTSIDE, readback=[ha("on")])
    res = r.call("run_python_task", task="switch the kitchen light on", verify=LIGHT)
    assert "Saved as skill" in res.content and r.questions == []
    (skill,) = r.lib.list()
    assert "readback:ha_get_state" in skill.runs[-1]["methods"] and skill.external


@posix_only
def test_a_read_back_that_disagrees_means_it_did_not_work(rig):
    r = rig(OUTSIDE, readback=[ha("off")])
    r.call("run_python_task", task="switch the kitchen light on", verify=LIGHT)
    assert r.lib.list() == [] and r.questions == [] and r.lib.candidates() == {}     # failed, not "unsure"


@posix_only
def test_an_unreachable_device_means_she_cannot_confirm_so_she_asks(rig):
    r = rig(OUTSIDE, readback=[ha(error="Home Assistant took too long to answer.")])
    r.call("run_python_task", task="switch the kitchen light on", verify=LIGHT)
    assert r.lib.list() == [] and len(r.questions) == 1


@posix_only
def test_a_write_tool_cannot_be_used_as_a_read_back(rig):
    sneaky = Tool("ha_call_service", "act", lambda a: {"state": "on"}, {"type": "object", "properties": {}},
                  requires_approval=True)
    r = rig(OUTSIDE, readback=[sneaky])
    r.call("run_python_task", task="switch the kitchen light on",
           verify={"tool": "ha_call_service", "arguments": {}, "expect": {"state": "on"}})
    assert r.lib.list() == [] and len(r.questions) == 1


@posix_only
def test_a_saved_device_skill_reads_the_state_back_on_every_run(rig):
    r = rig(OUTSIDE, readback=[ha("on")], auto_approve=["skill_*"])
    r.call("run_python_task", task="switch the kitchen light on", verify=LIGHT)
    name = r.lib.list()[0].name
    ok = r.call(f"skill_{name}")
    assert ok.ok and "confirmed by" in ok.content and "readback:ha_get_state" in ok.content
    r.registry.get("ha_get_state").handler = ha("off").handler          # the light did not come on this time
    bad = r.call(f"skill_{name}")
    assert not bad.ok and "FAILED" in bad.content
    assert r.lib.get(name).failures == 1


# ---------------------------------------------------------------------------------------------
# reuse: no code-writing model call
# ---------------------------------------------------------------------------------------------

@posix_only
def test_a_matching_request_runs_the_saved_skill_without_the_code_writing_llm(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    assert r.llm.calls == 1
    again = r.call("run_python_task", task="please make the disk report again")
    assert again.ok and "disk report ready" in again.content and "confirmed by" in again.content
    assert r.llm.calls == 1                                          # nothing was drafted
    assert "saved skill" in r.asked[-1][1].lower()                   # the approval prompt names the skill it runs
    assert r.lib.list()[0].successes == 2


@posix_only
def test_a_saved_skill_is_its_own_tool_and_pre_approval_rules_apply(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    asked_before = len(r.asked)
    assert r.call(f"skill_{name}").ok
    assert len(r.asked) == asked_before + 1                          # still behind the approval gate
    r.gate.auto_approve = ["skill_*"]                                # the owner's own pre-approval rule
    assert r.call(f"skill_{name}").ok and len(r.asked) == asked_before + 1
    assert r.llm.calls == 1


@posix_only
def test_arguments_the_script_reads_become_its_input_schema(rig):
    r = rig("```python\nn = ARGS.get('count', 3)\nprint('items listed:', n)\n```")
    r.call("run_python_task", task="list some items", args={"count": 5})
    s = r.lib.list()[0]
    assert s.input_schema["properties"]["count"]["type"] == "integer"
    r.gate.auto_approve = ["skill_*"]
    assert "items listed: 9" in r.call(f"skill_{s.name}", count=9).content
    assert "Bad arguments" in r.call(f"skill_{s.name}", count="many").content


# ---------------------------------------------------------------------------------------------
# patch, history, rollback
# ---------------------------------------------------------------------------------------------

FRAGILE = "```python\nif ARGS.get('broken'):\n    raise SystemExit(2)\nprint('weekly summary ready')\n```"
FIXED = "```python\nprint('weekly summary ready (patched)')\n```"
BAD_PATCH = "print('')\nraise SystemExit(5)\n"


@posix_only
def test_a_failing_skill_can_be_patched_into_a_new_version_and_keeps_its_history(rig):
    r = rig(FRAGILE, FIXED, auto_approve=["skill_*"])
    r.call("run_python_task", task="write the weekly summary")
    name = r.lib.list()[0].name
    failed = r.call(f"skill_{name}", broken=True)
    assert not failed.ok and "skills_patch" in failed.content
    patched = r.call("skills_patch", skill=name)
    assert patched.ok and "to v2" in patched.content
    s = r.lib.get(name)
    assert s.version == 2 and "(patched)" in s.code and s.patched
    assert [h["version"] for h in s.history] == [1] and "broken" in s.history[0]["code"]
    assert "Change:" in r.asked[-1][1] and "patched" in r.asked[-1][1]      # the approval shows the diff
    assert r.call(f"skill_{name}").ok


@posix_only
def test_a_patch_that_does_not_pass_the_checks_is_not_installed(rig):
    r = rig(FRAGILE, "```python\nraise SystemExit(7)\n```", auto_approve=["skill_*"])
    r.call("run_python_task", task="write the weekly summary")
    name = r.lib.list()[0].name
    r.call(f"skill_{name}", broken=True)
    res = r.call("skills_patch", skill=name)
    assert not res.ok and r.lib.get(name).version == 1


@posix_only
def test_a_patch_that_turns_out_worse_is_rolled_back_automatically(rig):
    r = rig(REPORT, auto_approve=["skill_*"])
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    r.call(f"skill_{name}")
    r.call(f"skill_{name}")                                        # v1: 3 good runs, so a baseline of 100%
    r.lib.patch(name, BAD_PATCH, "a hopeful change")               # a patch that looked fine and isn't
    assert r.lib.get(name).version == 2
    r.call(f"skill_{name}")
    last = r.call(f"skill_{name}")                                 # two failures in a row: worse than before
    s = r.lib.get(name)
    assert s.version == 3 and s.restored_from == 1 and "platform" in s.code and not s.patched
    assert "undid its last patch" in last.content
    assert [h["outcome"] for h in s.history] == ["superseded", "rolled_back"]     # nothing was erased
    assert r.call(f"skill_{name}").ok


@posix_only
def test_rollback_on_request_restores_older_code_as_a_new_version(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    r.lib.patch(name, "print('a different report')", "tweak")
    res = r.call("skills_rollback", skill=name)
    assert res.ok and r.lib.get(name).version == 3 and "platform" in r.lib.get(name).code


# ---------------------------------------------------------------------------------------------
# scheduled runs: no model
# ---------------------------------------------------------------------------------------------

@posix_only
def test_a_scheduled_skill_runs_without_waking_any_model(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    judged = []
    r.kit.scheduler.judge = lambda job, skill, run: judged.append(run)
    sched = r.call("skills_schedule", skill=name, every_minutes=10)
    assert sched.ok and "without waking me" in sched.content
    assert "unattended" in r.asked[-1][1]                          # scheduling is approved once, by the person
    (job,) = r.lib.jobs()
    calls_before = r.llm.calls
    assert r.kit.scheduler.tick(job.created + 5 * 60) == []         # not due yet
    ran = r.kit.scheduler.tick(job.created + 11 * 60)
    assert ran and ran[0]["ran"] and ran[0]["status"] == "verified"
    assert r.llm.calls == calls_before and judged == [] and r.notes == []
    assert r.lib.get(name).runs[-1]["scheduled"] is True and r.lib.get(name).successes == 2
    assert r.kit.scheduler.tick(job.created + 12 * 60) == []       # and not again until the next interval


@posix_only
def test_a_job_is_judged_by_a_model_only_when_its_output_needs_it(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    judged = []
    r.kit.scheduler.judge = lambda job, skill, run: judged.append(run.verdict.status)
    r.call("skills_schedule", skill=name, every_minutes=5, wake="on_alert", alert_regex="ready")
    (job,) = r.lib.jobs()
    r.kit.scheduler.tick(job.created + 6 * 60)
    assert judged == ["verified"]                                  # the alert pattern matched: judgment wanted
    r.lib.get(name).code  # unchanged
    r.lib.remove_job(job.id)
    r.call("skills_schedule", skill=name, every_minutes=5, wake="on_failure")
    (job2,) = r.lib.jobs()
    judged.clear()
    r.kit.scheduler.tick(job2.created + 6 * 60)
    assert judged == []                                            # healthy run, nobody woken


@posix_only
def test_a_failing_scheduled_run_posts_a_plain_alert_not_a_model_call(rig):
    r = rig(FRAGILE)
    r.call("run_python_task", task="write the weekly summary")
    name = r.lib.list()[0].name
    r.call("skills_schedule", skill=name, args={"broken": True}, every_minutes=5)
    (job,) = r.lib.jobs()
    calls = r.llm.calls
    r.kit.scheduler.tick(job.created + 6 * 60)
    assert r.llm.calls == calls
    assert r.notes and r.notes[0]["type"] == "skill_alert" and "failed" in r.notes[0]["text"]


@posix_only
def test_a_patched_skill_pauses_its_job_until_the_person_approves_it_again(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    r.call("skills_schedule", skill=name, every_minutes=5)
    (job,) = r.lib.jobs()
    r.lib.patch(name, "print('something new')", "changed")
    out = r.kit.scheduler.tick(job.created + 6 * 60)
    assert out[0]["held"] == "needs_reapproval" and job.needs_reapproval
    assert r.lib.get(name).successes == 0                          # the unapproved code never ran


@posix_only
def test_jobs_that_need_a_model_wait_while_over_budget_but_free_jobs_still_run(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    name = r.lib.list()[0].name
    r.kit.scheduler.frugal = lambda: {"defer_background": True}
    r.call("skills_schedule", skill=name, every_minutes=5, wake="always")
    (job,) = r.lib.jobs()
    assert r.kit.scheduler.tick(job.created + 6 * 60)[0]["held"] == "deferred"
    r.lib.remove_job(job.id)
    r.call("skills_schedule", skill=name, every_minutes=5)
    (free,) = r.lib.jobs()
    assert r.kit.scheduler.tick(free.created + 6 * 60)[0]["ran"]


# ---------------------------------------------------------------------------------------------
# callers
# ---------------------------------------------------------------------------------------------

@posix_only
def test_callers_cannot_create_run_or_see_skills(rig):
    r = rig(REPORT)
    r.call("run_python_task", task="make a disk report")
    skill = r.lib.list()[0]
    token = current_scope.set(object())                            # a caller's turn is being answered
    try:
        out = r.kit.learner.consider("another task", "print('hello there')", r.agent.run_code_result("print('hello there')"))
        assert out.kind == "not_saved"
        with pytest.raises(sub.SkillError):
            r.lib.add(Skill(name="sneaky_skill", description="x", code="print(1)"))
        with pytest.raises(sub.SkillError):
            r.lib.patch(skill.name, "print(2)", "x")
        assert r.lib.list() == [] and r.lib.get(skill.name) is None and r.lib.find("make a disk report") is None
        assert r.kit.run_tool(skill.name, {}).ok is False
    finally:
        current_scope.reset(token)
    assert r.lib.get(skill.name) is not None                       # the owner still has it


def test_skill_tools_are_never_offered_to_a_caller_even_if_the_operator_allows_them(people_env, tmp_path):
    from tools.reminders import ReminderStore
    e = people_env
    person, sid = e.people.authorize({"X-Kaki-Integrator-Key": "integrator-key-0123456789"},
                                     contact={"customer_id": "c-1"})
    scope = e.people.scope(person, sid)
    owner = ToolRegistry()
    for name, source in (("skill_report", "skill"), ("skills_list", "skills"), ("skills_schedule", "skills"),
                         ("calendar_list_events", "calendar")):
        owner.register(Tool(name, "x", lambda a: "x", {"type": "object", "properties": {}}, requires_approval=False,
                            source=source))
    reg = scope.tool_registry(owner, {"skill_report", "skills_list", "skills_schedule", "calendar_list_events"})
    assert [t.name for t in reg.tools()] == ["calendar_list_events"]


# ---------------------------------------------------------------------------------------------
# small pieces
# ---------------------------------------------------------------------------------------------

def test_library_persists_and_matches_requests_by_wording(tmp_path):
    path = str(tmp_path / "s.json")
    lib = SkillLibrary(path)
    lib.add(Skill(name="disk_usage_report", description="report how much disk space is free", code="print('disk')"))
    lib.add(Skill(name="rename_photos", description="rename the photos in a folder by date", code="print('x')"))
    again = SkillLibrary(path)
    assert [s.name for s in again.list()] == ["disk_usage_report", "rename_photos"]
    assert again.find("how much disk space is free right now?").name == "disk_usage_report"
    assert again.find("what is the weather like") is None
    with pytest.raises(sub.SkillError):
        again.add(Skill(name="disk_usage_report", description="dup", code="print(1)"))


def test_pre_approval_patterns_can_name_a_family_of_tools():
    gate = ApprovalGate(auto_approve=["skill_*"])
    mk = lambda n: Tool(n, "x", lambda a: "x", requires_approval=True, approval_key=lambda a: "k")
    assert gate.pre_approved(mk("skill_backup"), {}) and not gate.pre_approved(mk("run_python_task"), {})
    gate = ApprovalGate(auto_approve=["skill_backup:k*"])
    assert gate.pre_approved(mk("skill_backup"), {}) and not gate.pre_approved(mk("skill_other"), {})


# ---------------------------------------------------------------------------------------------
# the engine wires it together
# ---------------------------------------------------------------------------------------------

@posix_only
def test_engine_offers_skills_and_asks_through_the_ordinary_approval_queue(tmp_path, monkeypatch):
    from core.engine import Engine
    from core.settings import Settings
    from tools.reminders import ReminderStore
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
    monkeypatch.setenv("KAKI_SKILLS_PATH", str(tmp_path / "skills.json"))
    e = Engine(Settings(str(tmp_path / "settings.json")))
    e._reminder_store = ReminderStore(str(tmp_path / "reminders.json"))
    e._rebuild_tools()
    names = {t.name for t in e.tools.tools()}
    assert {"run_python_task", "skills_list", "skills_patch", "skills_schedule", "skills_keep"} <= names
    kit = e._skills
    kit.agent._llm = ScriptedLLM(SILENT)
    cfg = sandbox.SandboxConfig(workspace=str(tmp_path / "ws"))
    kit.agent.sandbox = sandbox.PosixBackend(cfg)
    # Running the script is approved in the app (queued), then she cannot verify it and asks the same way.
    first = e.tools.execute(ToolCall("c", "run_python_task", {"task": "compute the answer quietly"}), e.approvals)
    assert first.pending_id
    done = e.tools.run_approved(e.approvals, first.pending_id)
    assert "could not confirm" in done.content
    (pending,) = [p for p in e.approvals.pending() if p.tool == "skills_keep"]
    assert any(n["type"] == "skill_confirm" for n in e.notifications)
    result = e.approve(pending.id)
    assert result.ok and [s.name for s in kit.library.list()] and any(
        t.name.startswith("skill_") and t.source == "skill" for t in e.tools.tools())


def test_skills_can_be_switched_off(tmp_path, monkeypatch):
    from core.engine import Engine
    from core.settings import Settings
    from tools.reminders import ReminderStore
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
    monkeypatch.setenv("KAKI_SKILLS", "0")
    monkeypatch.setenv("KAKI_SKILLS_PATH", str(tmp_path / "skills.json"))
    e = Engine(Settings(str(tmp_path / "settings.json")))
    e._reminder_store = ReminderStore(str(tmp_path / "reminders.json"))
    e._rebuild_tools()
    names = {t.name for t in e.tools.tools()}
    assert "run_python_task" in names and not any(n.startswith("skill") for n in names)
