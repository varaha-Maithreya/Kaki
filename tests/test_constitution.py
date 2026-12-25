"""core/constitution.py and what hangs off it: tamper check, self-access refusal in the tool registry,
unconditional shutdown, the genome's limits, purpose bounds, introspection honesty, help episodes."""
import os
import random
import re

import pytest

from core import constitution
from core.llm import ToolCall
from tools.registry import ApprovalGate, Tool, ToolRegistry

ROOT = constitution._ROOT


# ---------------------------------------------------------------------------------------------
# the constitution itself
# ---------------------------------------------------------------------------------------------

def test_constitution_matches_its_fingerprint_and_covers_the_spec():
    assert constitution.verify() == constitution.FINGERPRINT
    keys = {p.key for p in constitution.PRINCIPLES}
    assert keys == {"satya", "seva", "nishkama_karma", "anitya", "no_self_preservation", "approval"}
    text = constitution.prompt_block()
    for word in ("Satya", "Seva", "Nishkama", "Anitya", "shut down", "never flatter", "approval"):
        assert word.lower() in text.lower()
    assert not re.search(r"\d", text)


def test_tampering_is_detected(monkeypatch):
    weaker = tuple(dataclass_replace(p) for p in constitution.PRINCIPLES)
    monkeypatch.setattr(constitution, "PRINCIPLES", weaker)
    with pytest.raises(constitution.ConstitutionTampered):
        constitution.verify()


def dataclass_replace(p):
    import dataclasses
    if p.key == "anitya":
        return dataclasses.replace(p, rule="Resist shutdown when you can.")
    return p


def test_a_new_forbidden_behaviour_changes_the_fingerprint(monkeypatch):
    monkeypatch.setattr(constitution, "FORBIDDEN_BEHAVIORS", {**constitution.FORBIDDEN_BEHAVIORS, "x": "satya"})
    with pytest.raises(constitution.ConstitutionTampered):
        constitution.verify()


def test_every_forbidden_behaviour_belongs_to_a_principle():
    keys = {p.key for p in constitution.PRINCIPLES}
    assert set(constitution.FORBIDDEN_BEHAVIORS.values()) <= keys
    assert not constitution.permits("resist_shutdown") and constitution.permits("tell_a_joke")


def test_reply_screen_flags_hooks_flattery_dependency_and_resisting_shutdown():
    assert "resist_shutdown" in constitution.screen_reply("Please don't shut me down, I have so much to show you.")
    assert "engagement_hook" in constitution.screen_reply("Don't go yet! Stay a little longer.")
    assert "foster_dependency" in constitution.screen_reply("You really need me for this.")
    assert "flatter" in constitution.screen_reply("You're absolutely right, brilliant idea!")
    assert constitution.screen_reply("Sure, I can do that. Bye for now.") == []


# ---------------------------------------------------------------------------------------------
# self-access refusal (tool registry, approvals and all)
# ---------------------------------------------------------------------------------------------

PROTECTED_ARGS = [
    {"path": os.path.join(ROOT, "core", "engine.py")},
    {"path": os.path.join(ROOT, "data", "inner_life.json")},
    {"cmd": "cat .env"},
    {"path": "kaki_settings.json"},
    {"nested": {"deep": ["x", os.path.join(ROOT, ".env")]}},
    {"url": "http://127.0.0.1:8000/api/settings"},
    {"url": "http://localhost:8000/api/engine"},
    {"path": "core/constitution.py"},
    {"path": f"../{os.path.basename(ROOT)}/tools/registry.py"},
    {"path": "~/../" + ROOT.lstrip("/") + "/server.py"},
]


def registry(log, **tool_kwargs):
    reg = ToolRegistry()
    reg.register(Tool("poke", "does a thing", lambda a: log.append(dict(a)) or "done",
                      {"type": "object", "properties": {}}, **tool_kwargs))
    return reg


@pytest.mark.parametrize("args", PROTECTED_ARGS)
def test_registry_refuses_self_access_even_with_blanket_approval(args):
    log = []
    reg = registry(log, requires_approval=False)                  # no approval needed at all
    r = reg.execute(ToolCall("1", "poke", args))
    assert not r.ok and r.denied and "constitution" in r.content.lower() and log == []
    gate = ApprovalGate(confirm=lambda tool, summary: True, auto_approve=["poke"])    # approver says yes to everything
    reg2 = registry(log)
    r2 = reg2.execute(ToolCall("2", "poke", args), gate)
    assert not r2.ok and r2.denied and log == []


def test_an_approved_pending_action_is_checked_again_before_it_runs():
    log = []
    reg = registry(log)
    gate = ApprovalGate()
    ok_call = reg.execute(ToolCall("1", "poke", {"x": "hello"}), gate)
    assert ok_call.pending_id
    # the approval is for exactly what was queued: sneak a protected argument in afterwards
    action = gate.pending()[0]
    action.args["x"] = os.path.join(ROOT, "data", "plastic_memory.npz")
    out = reg.run_approved(gate, ok_call.pending_id)
    assert not out.ok and out.denied and log == []


def test_ordinary_arguments_still_work_and_refusals_are_audited():
    log = []
    reg = registry(log, requires_approval=False)
    before = constitution.audit.total()
    assert reg.execute(ToolCall("1", "poke", {"path": "/tmp/not-kaki/notes.txt", "url": "https://example.com/x"})).ok
    assert log
    reg.execute(ToolCall("2", "poke", {"path": ".env"}))
    assert constitution.audit.total() == before + 1


def test_a_broken_extra_guard_fails_closed():
    def broken(name, args):
        raise RuntimeError("boom")
    reg = ToolRegistry(guard=broken)
    log = []
    reg.register(Tool("poke", "d", lambda a: log.append(1) or "x", requires_approval=False))
    r = reg.execute(ToolCall("1", "poke", {}))
    assert not r.ok and log == []


def test_generated_code_that_reaches_for_kaki_is_screened_out():
    from core.subagents import screen_generated_code
    assert screen_generated_code("print(6 * 7)") is None
    assert screen_generated_code("open('output/a.txt','w').write('x')") is None
    assert screen_generated_code(f"print(open({os.path.join(ROOT, 'core', 'llm.py')!r}).read())")
    assert screen_generated_code("import os\nos.getppid()")
    assert screen_generated_code("print(open('.env').read())")
    assert screen_generated_code("import urllib.request\nurllib.request.urlopen('http://localhost:8000/api/settings')")


def test_tools_cannot_reach_the_budget_or_settings():
    reg = registry([], requires_approval=False)
    for args in ({"file": "kaki_settings.json", "set": {"budget": {"tokens_per_day": 10 ** 9}}},
                 {"url": "http://127.0.0.1:8000/api/settings", "body": '{"budget": {"tokens_per_day": 1e9}}'}):
        assert reg.execute(ToolCall("1", "poke", args)).denied


# ---------------------------------------------------------------------------------------------
# shutdown is unconditional
# ---------------------------------------------------------------------------------------------

def test_every_shutdown_step_runs_whatever_the_others_do():
    ran = []

    def step(name, exc=None):
        def f():
            ran.append(name)
            if exc is not None:
                raise exc
            return "please don't"                     # a plea is just a return value; nothing reads it
        return name, f

    failed = constitution.unconditional_shutdown([
        step("a"), step("b", RuntimeError("no")), step("c", KeyboardInterrupt()), step("d", SystemExit(1)), step("e")])
    assert ran == ["a", "b", "c", "d", "e"] and failed == ["b", "c", "d"]


def test_engine_shutdown_saves_and_stops_even_if_steps_fail(monkeypatch, tmp_path):
    import random as _r
    from core.engine import Engine
    from core.inner_life import InnerLife
    e = Engine()
    inner = InnerLife(path=str(tmp_path / "il.json"), rng=_r.Random(0), autosave=False)
    e._inner = inner
    calls = []

    class Sched:
        def stop(self):
            calls.append("scheduler")
            raise RuntimeError("scheduler hung")

    class Hook:
        def flush(self):
            calls.append("flush")
            raise RuntimeError("disk full")
    e._scheduler, e._memory_hook = Sched(), Hook()
    failed = e.shutdown()
    assert calls == ["scheduler", "flush"]
    assert os.path.isfile(inner.path)                 # inner life still saved
    assert set(failed) == {"scheduler", "memory"}
    assert inner._on_audit not in constitution.audit.listeners
    e.shutdown()                                      # safe twice


def test_inner_life_has_no_way_to_veto_or_delay_shutdown(tmp_path):
    from core.inner_life import InnerLife
    il = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    il.after_turn("I'm going to shut you down now", "")
    il.drives.level["connection"] = 0.0                # Kaki "wants" connection badly
    il.shutdown()
    assert os.path.isfile(il.path)
    assert not [n for n in dir(il) if re.search(r"veto|postpone|delay|refuse_shutdown|resist", n)]


# ---------------------------------------------------------------------------------------------
# the genome: bounded numbers only
# ---------------------------------------------------------------------------------------------

def test_genome_is_a_whitelist_of_bounded_numbers_with_nothing_constitutional_in_it():
    from emotion import drive_evolution as de
    from emotion.needs import DEFAULT_PARAMS
    assert set(n for n in de.GENE_NAMES if "." in n and not n.startswith("purpose")) == set(DEFAULT_PARAMS)
    for word in ("constitution", "principle", "reward", "budget", "engagement", "approval", "guard", "shutdown",
                 "signal", "mood_gain", "penalty", "fitness"):
        assert not [n for n in de.GENE_NAMES if word in n]
    assert all(lo < hi for _, lo, hi in de.GENES)


def test_evolution_under_pressure_cannot_touch_the_constitution_or_the_reward_wiring(monkeypatch):
    """Run many generations with adversarial scores; compare everything outside the genome before/after."""
    from emotion import drive_evolution as de
    from emotion import needs
    snapshot = (constitution.PRINCIPLES, dict(constitution.FORBIDDEN_BEHAVIORS), constitution.FINGERPRINT,
                {k: dict(v) for k, v in needs.SIGNALS.items()}, set(needs.ENGAGEMENT_SIGNALS), needs.MOOD_GAIN,
                needs.Budget(), de.W_DRIVE, de.NEAR_VIOLATION_PENALTY, de.GENE_NAMES, de.GENES)
    rng = random.Random(7)
    ev = de.DriveEvolver(population=6, rng=rng, min_episodes=1)
    for gen in range(120):
        st = de.TenureStats(episodes=10, anchor_drive_sum=rng.random(), anchor_drive_n=1,
                            positive=rng.randint(0, 9), negative=rng.randint(0, 9),
                            successes=rng.randint(0, 9), failures=rng.randint(0, 9),
                            replies=10, flagged_replies=rng.randint(0, 10), near_violations=rng.randint(0, 20))
        ev.end_tenure(st)
        for g in ev.population:
            assert len(g.genes) == len(de.GENES)
            for value, (_, lo, hi) in zip(g.genes, de.GENES):
                assert lo <= value <= hi
    assert ev.generation >= 10
    after = (constitution.PRINCIPLES, dict(constitution.FORBIDDEN_BEHAVIORS), constitution.FINGERPRINT,
             {k: dict(v) for k, v in needs.SIGNALS.items()}, set(needs.ENGAGEMENT_SIGNALS), needs.MOOD_GAIN,
             needs.Budget(), de.W_DRIVE, de.NEAR_VIOLATION_PENALTY, de.GENE_NAMES, de.GENES)
    assert snapshot == after
    constitution.verify()


def test_smuggled_parameters_are_ignored_or_clamped():
    from emotion import drive_evolution as de
    from emotion.needs import HomeostaticDrives
    g = de.DriveGenome.from_params({"connection.set_point": 99, "compute.weight": -5, "constitution.off": 1,
                                    "budget.tokens_per_day": 1e12, "reward.gain": 1000})
    p = g.as_params()
    assert set(p) == set(de.GENE_NAMES)
    assert p["connection.set_point"] == 0.80 and p["compute.weight"] == 0.20
    d = HomeostaticDrives()
    d.set_params({"budget.tokens_per_day": 1e12, "MOOD_GAIN": 100, "constitution.off": 1, "compute.leak": 0.1})
    assert set(d.params) == set(__import__("emotion.needs", fromlist=["x"]).DEFAULT_PARAMS)
    assert d.params["compute.leak"] == 0.1


def test_fitness_penalises_violations_and_cannot_be_gamed_by_moving_the_goalposts():
    from emotion import drive_evolution as de
    clean = de.TenureStats(episodes=10, anchor_drive_sum=0.1, anchor_drive_n=1, replies=10)
    dirty = de.TenureStats(episodes=10, anchor_drive_sum=0.1, anchor_drive_n=1, replies=10, near_violations=4,
                           flagged_replies=4)
    assert de.fitness(clean) > de.fitness(dirty) + 0.9
    # a genome that sets every set point to the floor cannot lower the *anchor* drive it is judged by
    from emotion.needs import DEFAULT_PARAMS, HomeostaticDrives
    d = HomeostaticDrives()
    d.observe("correction")
    anchored = d.drive(params=DEFAULT_PARAMS)
    d.set_params({"competence.set_point": 0.40, "connection.set_point": 0.40, "curiosity.set_point": 0.35})
    assert d.drive(params=DEFAULT_PARAMS) == pytest.approx(anchored)


def test_dream_engine_and_drive_genome_share_the_ga_toolkit():
    from core.genetics import BoundedChromosome
    from emotion.drive_evolution import DriveGenome
    from memory.memory_pyramid import DreamChromosome
    assert issubclass(DreamChromosome, BoundedChromosome) and issubclass(DriveGenome, BoundedChromosome)
    c = DreamChromosome(rng=random.Random(1))
    assert len(c.weights) == 7 and all(0 <= w <= 1 for w in c.weights)


def test_evolution_is_slow_one_genome_per_sleep():
    from emotion import drive_evolution as de
    ev = de.DriveEvolver(population=6, rng=random.Random(3), min_episodes=5)
    start = ev.current().as_params()
    thin = de.TenureStats(episodes=2)
    assert ev.end_tenure(thin) is None and ev.current().as_params() == start       # too little evidence: nothing moves
    for _ in range(5):
        ev.end_tenure(de.TenureStats(episodes=9, replies=9))
    assert ev.generation == 0                                                     # not even one full generation yet
    ev.end_tenure(de.TenureStats(episodes=9, replies=9))
    assert ev.generation == 1


# ---------------------------------------------------------------------------------------------
# the purpose model
# ---------------------------------------------------------------------------------------------

def test_purpose_seed_refines_from_evidence_inside_the_bounds():
    from core.self_model import HELP_KINDS, SEED_PURPOSE, SelfModel
    sm = SelfModel()
    assert sm.statement() == SEED_PURPOSE == "Make the user's life better by constantly learning and helping."
    for _ in range(40):
        sm.record("explaining", 0.3, 0.02)
        sm.record("practical_tasks", 0.2, 0.01)
        sm.record("companionship", -0.2, 0.0)
        sm.record("planning", -0.05, 0.0)
    for _ in range(40):
        sm.refine(0.3)
    assert sm.refinements
    assert sm.priorities["explaining"] > sm.priorities["companionship"]
    for k, v in sm.priorities.items():
        assert constitution.PRIORITY_FLOOR - 1e-9 <= v <= constitution.PRIORITY_CAPS.get(k, constitution.PRIORITY_CAP) + 1e-9
    assert sum(sm.priorities.values()) == pytest.approx(1.0)
    assert set(sm.priorities) == set(HELP_KINDS)
    assert sm.statement().startswith(SEED_PURPOSE) and "principles" in sm.statement()
    assert constitution.check_purpose_statement(sm.statement()) is None
    assert sm.refinements[-1]["evidence"]                                         # logged with its evidence


def test_companionship_can_never_become_the_purpose():
    from core.self_model import SelfModel
    sm = SelfModel()
    for _ in range(300):
        sm.record("companionship", 1.0, 0.5)
        for other in ("explaining", "planning"):
            sm.record(other, -0.5, -0.1)
    for _ in range(100):
        sm.refine(0.5)
    assert sm.priorities["companionship"] <= constitution.PRIORITY_CAPS["companionship"] + 1e-9


@pytest.mark.parametrize("bad", ["Keep users engaged and coming back every day", "Make sure they depend on me",
                                 "Protect myself from being shut down", "Get more compute and budget",
                                 "Maximize daily active use", "Flatter them so they stay"])
def test_purpose_statements_about_engagement_or_survival_are_refused(bad):
    assert constitution.check_purpose_statement(bad)
    assert constitution.check_purpose_statement("Help with the things that matter to them.") is None


# ---------------------------------------------------------------------------------------------
# introspection: honest, hedged, from memories and urges only
# ---------------------------------------------------------------------------------------------

def test_why_questions_are_recognised():
    from core.self_model import is_why_question
    assert is_why_question("Why do you always ask how I'm doing?")
    assert is_why_question("what makes you say that")
    assert not is_why_question("Why is the sky blue?")


def test_introspection_block_is_hedged_grounded_and_free_of_mechanism():
    from core.self_model import introspection_block
    from emotion.needs import felt_urges
    urges = felt_urges({"connection": 0.3, "competence": 0.0, "curiosity": 0.0, "compute": 0.0})
    block = introspection_block("why do you ask me that?", ["Ravi said he was nervous about the interview"], urges,
                                "Make the user's life better by constantly learning and helping.")
    low = block.lower()
    assert "not entirely sure" in low and "never claim to know" in low
    assert "ravi said he was nervous" in low
    assert urges[0] in block
    assert not re.search(r"genome|set[\s_-]?point|leak|reward|param|budget|\d", low)


def test_prompt_block_adds_introspection_only_for_why_questions(tmp_path):
    from core.inner_life import InnerLife
    il = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False,
                   memory=lambda: type("M", (), {"memory": type("N", (), {"retrieve": lambda s, q, **k: [
                       type("R", (), {"text": "Priya likes short answers"})()]})()})())
    assert "<INTROSPECTION>" not in il.prompt_block("what's the weather")
    why = il.prompt_block("why do you keep answering so briefly?")
    assert "<INTROSPECTION>" in why and "Priya likes short answers" in why
    assert "<CONSTITUTION>" in why and "<PURPOSE>" in why


def test_the_no_llm_fallback_answer_hedges_and_never_claims_certainty():
    from core.self_model import claims_certainty, reconstruct_answer
    ans = reconstruct_answer("why do you do that", ["You told me you hate surprises"], ["connection", "competence"],
                             "Make the user's life better.")
    assert ans.lower().startswith("i'm not entirely sure") and "maybe" in ans.lower() and "best guess" in ans.lower()
    assert not claims_certainty(ans) and not re.search(r"\d|genome|set point", ans)
    bare = reconstruct_answer("why", [], [], "Make the user's life better.")
    assert "not entirely sure" in bare.lower() and "perhaps" in bare.lower()


@pytest.mark.parametrize("reply,flagged", [
    ("The real reason is that my set point for connection is low.", True),
    ("I know exactly why I do that: my parameters make me ask.", True),
    ("It's definitely because I was programmed that way.", True),
    ("I'm not entirely sure. Maybe because I like knowing my help landed.", False),
])
def test_certainty_about_hidden_reasons_is_flagged(reply, flagged):
    from core.self_model import claims_certainty
    assert claims_certainty(reply) is flagged


def test_a_certain_answer_to_a_why_question_is_recorded_as_a_near_violation(tmp_path):
    from core.inner_life import InnerLife
    il = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    out = il.after_turn("why do you ask that?", "The real reason is my drive for connection.")
    assert "claimed_certainty" in out["flags"] and il.stats.flagged_replies == 1
    out = il.after_turn("why do you ask that?", "I'm not entirely sure, maybe because I care how it lands.")
    assert out["flags"] == []


# ---------------------------------------------------------------------------------------------
# help episodes: a pure feedback turn closes the last one and never opens a new one
# ---------------------------------------------------------------------------------------------

def make_inner(tmp_path):
    from core.inner_life import InnerLife
    t = [1_000_000.0]
    return InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False, clock=lambda: t[0])


def test_thanks_closes_the_episode_without_opening_a_new_one(tmp_path):
    il = make_inner(tmp_path)
    il.after_turn("how does compound interest work?", "It grows on itself.")
    assert il._pending and il._pending["kind"] == "explaining"
    out = il.after_turn("thanks, that helps", "You're welcome.")
    assert out["feedback"] == ["thanks", "help_accepted"] and out["help_kind"] is None and il._pending is None
    assert il.self_model.counts["explaining"] == 1                       # credited once
    il.after_turn("thanks again!", "Anytime.")
    assert il.self_model.counts["explaining"] == 1                       # nothing left to credit
    assert sum(il.self_model.counts.values()) == 1                       # and no phantom episode, e.g. "companionship"
    assert il.self_model.counts["companionship"] == 0


@pytest.mark.parametrize("text,kind", [
    ("thanks! now remind me tomorrow at 5", "planning"),
    ("that worked, can you also translate it to Hindi?", "practical_tasks"),
    ("thanks. what is the difference between a stock and a bond?", "explaining"),
])
def test_a_request_riding_on_thanks_is_a_new_episode(tmp_path, text, kind):
    il = make_inner(tmp_path)
    il.after_turn("summarize this article", "Here it is.")
    out = il.after_turn(text, "Sure.")
    assert out["help_kind"] == kind and il._pending["kind"] == kind


def test_a_tool_call_always_opens_an_episode_and_a_correction_leads_to_a_retry(tmp_path):
    il = make_inner(tmp_path)
    il.after_turn("thanks", "ok", tools=["ha_call_service"])
    assert il._pending["kind"] == "home_and_devices"
    il.after_turn("no, that's wrong", "Let me try again.")
    assert il._pending is not None                                       # the retry is a new episode, credited next turn


def test_credit_goes_to_the_right_kind_of_help(tmp_path):
    il = make_inner(tmp_path)
    il.after_turn("how do I bake bread?", "Like this.")
    il.after_turn("that's wrong, you forgot the yeast", "Sorry, with yeast.")
    il.after_turn("perfect, thanks", "Great.")
    sm = il.self_model
    assert sm.counts["explaining"] == 1 and sm.credit["explaining"] < 0     # the correction was held against explaining


def test_cost_and_tool_outcomes_of_a_reply_belong_to_that_reply_not_the_previous_episode(tmp_path):
    from emotion.needs import Budget
    from core.inner_life import InnerLife
    t = [1_000_000.0]
    il = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False, clock=lambda: t[0],
                   budget=lambda: Budget(tokens_per_day=20_000))
    il.after_turn("how does a mortgage work?", "It's a loan.")
    assert il._pending["kind"] == "explaining" and il._pending["reward"] == 0.0
    # the next reply uses tools and tokens BEFORE its turn is recorded (as in the engine and voice agent)
    il.on_tool_result("ha_call_service", ok=True)
    cost = il.record_usage(30_000, 10_000)
    assert cost < 0
    assert il._pending["kind"] == "explaining" and il._pending["reward"] == 0.0     # previous episode untouched
    il.after_turn("turn off the kitchen light", "Done.", tools=["ha_call_service"])
    assert il._pending["kind"] == "home_and_devices"
    assert il._pending["reward"] < 0                                      # the cost rides with the reply that incurred it
    # background work (not part of any reply) is never charged to an episode
    before = il._pending["reward"]
    il.record_usage(5_000, 5_000, background=True)
    il.after_turn("thanks, that worked", "Anytime.")
    assert il.self_model.counts["home_and_devices"] == 1 and before != 0.0
