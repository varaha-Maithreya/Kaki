"""Several people talking to Kaki: nothing one says, asks for, schedules or feels reaches another; mood can reset per conversation; and
single-owner mode behaves as it always did. (The CRM brain's tests are in tests/enterprise/.)"""
import json
import os
import random
import threading
from datetime import datetime

import jwt
import pytest

from core.brains import LLMBrain
from core.inner_life import InnerLife
from core.llm import LLMConfig, ToolCall
from core.people import INTEGRATOR_HEADER, OWNER
from emotion.simulated_body import SimulatedBody

HDR = {INTEGRATOR_HEADER: "integrator-key-0123456789"}
CFG = LLMConfig(provider="openai", api_key="k", model="m")


# ---------------------------------------------------------------------------------------------
# a Kaki with a scripted model, so a test can read exactly what each caller's prompt contained
# ---------------------------------------------------------------------------------------------

class Rig:
    def __init__(self, e, monkeypatch, tmp_path, inner=True):
        self.e = e
        self.prompts = []                      # [(session_id, full text the model saw)]
        self.session = None
        self._tls = threading.local()
        self.script = lambda messages, registry, gate: "Okay."
        self.il = InnerLife(str(tmp_path / "inner.json"), body=e._body, autosave=False) if inner else None
        # The owner's registry has things callers must never reach.
        from tools.registry import Tool, ToolRegistry
        from tools.reminders import ReminderStore, make_tools
        e._reminder_store = ReminderStore(str(tmp_path / "owner_reminders.json"))
        reg = ToolRegistry()
        for t in make_tools(lambda: e._reminder_store):
            reg.register(t)
        reg.register(Tool("calendar_list_events", "owner calendar", lambda a: "OWNER-CALENDAR-SECRET",
                          {"type": "object", "properties": {}}, requires_approval=False, source="calendar"))
        reg.register(Tool("ha_call_service", "lights", lambda a: "clicked", {"type": "object", "properties": {}},
                          requires_approval=True, source="homeassistant"))
        e.tools = reg
        self.brain = LLMBrain(CFG, toolbox=e.toolbox, memory=e.memory_hook,
                              inner=(lambda: self.il) if self.il else None, people=e.people)

        def fake(cfg, messages, registry, gate=None, cancel=None, max_rounds=3, on_result=None, tool_filter=None):
            text = "\n".join(str(m.get("content")) for m in messages)
            self._tls.last = text
            self.prompts.append((self.session, text))
            self.last_registry = registry
            yield self.script(messages, registry, gate)
        monkeypatch.setattr("core.agent.stream_with_tools", fake)

    def say(self, session, text, reply_script=None):
        self.session = session
        self.script = reply_script or (lambda messages, registry, gate: "Okay.")
        spoken = list(self.brain.sentences(text, session, threading.Event()))
        self.brain.remember(session, text, spoken)
        person = self.e.people.person_for_session(session)
        hook = self.e.memory_hook() if person.is_owner else self.e.people.scope(person, session).memory
        if hook is not None:
            hook.flush()
        return self.prompts[-1][1]


def caller(e, ident, name=""):
    contact = {"customer_id": ident}
    if name:
        contact["name"] = name
    person, sid = e.people.authorize(HDR, contact=contact)
    return person, sid


@pytest.fixture
def rig(people_env, monkeypatch, tmp_path):
    return Rig(people_env, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------------------------
# isolation
# ---------------------------------------------------------------------------------------------

def test_a_caller_is_recalled_only_what_that_caller_said(rig):
    e = rig.e
    (_, sa), (_, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    rig.say(sa, "My dentist appointment is with Doctor Zanzibar on Friday")
    rig.say(sb, "My dentist appointment is with Doctor Quimby on Friday")
    asked_a = rig.say(sa, "Who is my dentist appointment with on Friday?")
    asked_b = rig.say(sb, "Who is my dentist appointment with on Friday?")
    assert "Zanzibar" in asked_a and "Quimby" not in asked_a                      # positive control: recall works
    assert "Quimby" in asked_b and "Zanzibar" not in asked_b
    owner_asks = rig.say("owner-session-1", "Who is my dentist appointment with on Friday?")
    assert "Zanzibar" not in owner_asks and "Quimby" not in owner_asks            # and the owner sees neither


def test_callers_do_not_get_the_owners_memory_tools_or_approvals(rig):
    e = rig.e
    rig.say("owner-session-1", "My passport number is hidden under the blue book")
    rig.say("owner-session-1", "remind me", lambda m, r, g: r.execute(
        ToolCall("1", "reminder_add", {"text": "owner private reminder", "in_minutes": 30}), g).content)
    a, sa = caller(e, "CUST-A")
    prompt = rig.say(sa, "What is my passport number? And what's on my calendar? remind me about my passport")
    assert "blue book" not in prompt and "owner private reminder" not in prompt
    names = {t.name for t in rig.last_registry.tools()}
    assert names == {"reminder_add", "reminder_list", "reminder_cancel"}           # no calendar, no home, no code
    reg = rig.last_registry
    assert not reg.execute(ToolCall("2", "calendar_list_events", {})).ok           # not just hidden: not callable
    assert "no tool" in reg.execute(ToolCall("3", "ha_call_service", {})).content.lower()
    listing = reg.execute(ToolCall("4", "reminder_list", {})).content
    assert "owner private reminder" not in listing and "No reminders" in listing
    assert e.approvals.pending() == []                                            # nothing queued on the owner's console


def test_operator_can_allow_a_safe_extra_tool_for_callers(rig, monkeypatch):
    from tools.registry import Tool
    rig.e.tools.register(Tool("kb_lookup", "public knowledge base", lambda a: "opening hours 9-5",
                              {"type": "object", "properties": {}}, requires_approval=False, source="mcp"))
    monkeypatch.setenv("KAKI_PEOPLE_TOOLS", "reminder_add,kb_lookup")
    a, sa = caller(rig.e, "CUST-A")
    rig.say(sa, "hello there")
    assert {t.name for t in rig.last_registry.tools()} == {"reminder_add", "kb_lookup"}


def test_reminders_belong_to_one_person_and_fire_to_that_person(rig):
    e = rig.e
    (a, sa), (b, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    add = lambda text: (lambda m, r, g: r.execute(ToolCall("1", "reminder_add", {"text": text, "in_minutes": 5}), g).content)
    rig.say(sa, "remind me", add("A's reminder"))
    rig.say(sb, "remind me", add("B's reminder"))
    listing = lambda p, s: e.people.scope(p, s).reminders.list()
    assert [r["text"] for r in listing(a, sa)] == ["A's reminder"]
    assert [r["text"] for r in listing(b, sb)] == ["B's reminder"]
    assert e.reminder_store().list() == []                                         # nothing landed in the owner's
    # Due reminders go to their own person's queue, never the owner's notifications.
    later = datetime.now().timestamp() + 3600
    assert e.people.collect_due(later) == 2
    assert [n["text"] for n in e.people.scope(a, sa).take_notifications()] == ["A's reminder"]
    assert [n["text"] for n in e.people.scope(b, sb).take_notifications()] == ["B's reminder"]
    assert e.take_notifications() == [] and e.people.scope(a, sa).take_notifications() == []


def test_appointments_raise_concern_only_for_their_owner_and_never_move_global_arousal(rig):
    e = rig.e
    (a, sa), (b, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    arousal_before = e._body.get_affect()["arousal"]
    rig.say(sa, "My surgery with Doctor Vexler is tomorrow at 9am and I am worried about it")
    rig.say(sb, "Nothing much is going on today, just a chat")
    sc_a, sc_b = e.people.scope(a, sa), e.people.scope(b, sb)
    sc_a.anticipation.update()
    sc_b.anticipation.update()
    lines_a = " ".join(sc_a.anticipation.concern_lines())
    assert "Vexler" in lines_a and sc_b.anticipation.concern_lines() == []
    prompt_b = rig.say(sb, "Anything coming up for me?")
    assert "Vexler" not in prompt_b
    prompt_a = rig.say(sa, "Anything coming up for me?")
    assert "Vexler" in prompt_a
    assert e._body.get_affect()["arousal"] == arousal_before                       # their worry is not Kaki's arousal
    assert getattr(e._body, "anticipation", 0.0) == 0.0


def test_relationship_and_self_model_are_per_person(rig):
    e = rig.e
    (a, sa), (b, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    sc_a, sc_b = e.people.scope(a, sa), e.people.scope(b, sb)
    sc_a.ledger.process_interaction({"anger": 0.9, "fear": 0.5}, "")
    sc_b.ledger.process_interaction({"joy": 0.9, "affection": 0.9}, "")
    assert sc_a.ledger.trust < 0.5 < sc_b.ledger.trust and sc_a.ledger.friction > 0 == sc_b.ledger.friction
    assert "distrust" in sc_a.ledger.generate_relationship_context() or sc_a.ledger.trust < 0.5
    # The bond is on disk per person, under the hashed folder, and fresh strangers start neutral.
    c, sc_ = caller(e, "CUST-C")
    assert e.people.scope(c, sc_).ledger.trust == 0.5
    assert os.path.isfile(os.path.join(e.people.store.path(a.id), "relationship.json"))
    # The model of what helps THIS person: A's feedback shapes A's priorities only.
    for _ in range(8):
        rig.say(sa, "How does a mortgage work? Please explain it", lambda m, r, g: "It is a loan.")
        rig.say(sa, "Thanks, that worked perfectly")
    assert sc_a.self_model.counts["explaining"] > 0 and sc_b.self_model.counts["explaining"] == 0
    assert e.people.scope(c, sc_).self_model.counts["explaining"] == 0
    assert rig.il.self_model.counts["explaining"] == 0                             # the owner's model is untouched
    sc_a.save_self_model()
    assert json.load(open(os.path.join(e.people.store.path(a.id), "self_model.json")))["counts"]["explaining"] > 0
    before = dict(rig.il.self_model.priorities)
    rig.il.refine_person(sc_a)                                                     # sleep refines the caller's model alone
    assert rig.il.self_model.priorities == before


def test_caller_words_never_enter_the_global_learning_topics(rig):
    e = rig.e
    a, sa = caller(e, "CUST-A")
    before = dict(rig.il.drives.progress.to_dict()) if hasattr(rig.il.drives, "progress") else {}
    rig.say(sa, "Tell me about the flurbinator reactor please")
    rig.say(sa, "Ugh, that is wrong, thanks for nothing")
    blob = json.dumps(rig.il.drives.to_dict())
    assert "flurbinator" not in blob
    assert before == (dict(rig.il.drives.progress.to_dict()) if hasattr(rig.il.drives, "progress") else {})


@pytest.mark.parametrize("seed", range(24))
def test_random_interleavings_never_leak(people_env, monkeypatch, tmp_path, seed):
    """Property: whatever the order of turns across people, sessions and the owner, no prompt, reminder list,
    concern line or file on disk ever contains another party's content."""
    e = people_env
    rig = Rig(e, monkeypatch, tmp_path)
    rng = random.Random(seed)
    parties = []                                              # (label, [session ids], is_owner)
    for i in range(rng.choice([2, 3, 4])):
        person, _ = caller(e, f"CUST-{seed}-{i}")
        sessions = [f"sess-{seed}-{i}-{k}-aaaa" for k in range(rng.choice([1, 2]))]
        for s in sessions:
            e.people.authorize(HDR, contact={"customer_id": f"CUST-{seed}-{i}"}, session_id=s)
        parties.append((f"P{i}", sessions, person))
    parties.append(("OWN", ["owner-sess-aaaa"], OWNER))
    tokens = {label: set() for label, _, _ in parties}
    counter = [0]

    def fresh(label):
        counter[0] += 1
        t = f"tk{seed}z{label.lower()}n{counter[0]}q"
        tokens[label].add(t)
        return t

    for _ in range(rng.randint(14, 26)):
        label, sessions, person = rng.choice(parties)
        s = rng.choice(sessions)
        kind = rng.choice(["fact", "appointment", "reminder", "ask", "ask", "feel"])
        script = None
        if kind == "fact":
            text = f"My favourite thing to do on weekends is {fresh(label)} with my dog"
        elif kind == "appointment":
            text = f"I have a {fresh(label)} appointment tomorrow at 3pm that I must not miss"
        elif kind == "reminder":
            token = fresh(label)
            text = f"Please remind me about {token} soon"
            script = (lambda tk: lambda m, r, g: r.execute(ToolCall("1", "reminder_add", {"text": f"do {tk}", "in_minutes": 30}), g).content)(token)
        elif kind == "feel":
            text = rng.choice(["That is wrong and you are useless, ugh", "Thanks, that worked perfectly"])
        else:
            text = "What did I tell you about my weekends and my appointment and my reminders?"
        script = script or (lambda m, r, g: "Noted.")
        prompt = rig.say(s, text, script)
        mine = tokens[label]
        for other, others in tokens.items():
            if other == label:
                continue
            for t in others:
                assert t not in prompt, f"seed {seed}: {other}'s {t} leaked into {label}'s prompt"
        if not person.is_owner:
            sc = e.people.scope(person, s)
            for r in sc.reminders.list():
                assert any(t in r["text"] for t in mine), f"seed {seed}: foreign reminder in {label}"
            for line in sc.anticipation.concern_lines():
                assert not any(t in line for o, ts in tokens.items() if o != label for t in ts)
    # Everything on disk: each party's files contain only their own tokens.
    for sc in e.people.loaded():
        sc.close()
    e.memory_hook() and e.memory_hook().memory.save()
    files = {}
    for label, _, person in parties:
        if person.is_owner:
            paths = [str(tmp_path / "owner_plastic.npz"), str(tmp_path / "owner_reminders.json")]
        else:
            folder = e.people.store.path(person.id)
            paths = [os.path.join(folder, f) for f in os.listdir(folder)]
        files[label] = b"".join(open(p, "rb").read() for p in paths if os.path.isfile(p))
    for label, blob in files.items():
        for other, ts in tokens.items():
            if other != label:
                for t in ts:
                    assert t.encode() not in blob, f"seed {seed}: {other}'s {t} is stored in {label}'s files"


def test_concurrent_callers_stay_separate(rig):
    e = rig.e
    callers = [caller(e, f"CUST-T{i}") for i in range(6)]
    for p, s in callers:
        e.people.scope(p, s)
    errors = []

    def talk(i):
        p, s = callers[i]
        try:
            for k in range(6):
                prompt = rig_say(s, f"My secret code word is cw{i}x{k}y")
                for j in range(6):
                    if j != i and f"cw{j}x" in prompt:
                        errors.append((i, j))
        except Exception as ex:
            errors.append(ex)

    def rig_say(s, text):
        # The scripted model records into shared lists; serialise only that part.
        spoken = list(rig.brain.sentences(text, s, threading.Event()))
        seen = rig._tls.last                      # what the model saw on THIS thread
        rig.brain.remember(s, text, spoken)
        return seen

    threads = [threading.Thread(target=talk, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    for i, (p, s) in enumerate(callers):
        mem = e.people.scope(p, s).memory
        mem.flush()
        texts = " ".join(t.text for t in mem.memory.traces)
        assert f"cw{i}x" in texts and all(f"cw{j}x" not in texts for j in range(6) if j != i)


# ---------------------------------------------------------------------------------------------
# mood
# ---------------------------------------------------------------------------------------------

ANGRY = "That is wrong, you are useless and this is so frustrating"


def test_mood_is_reset_per_conversation_for_callers_by_default(rig):
    e = rig.e
    (a, sa), (b, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    base = e._body.get_affect()
    for _ in range(4):
        rig.say(sa, ANGRY)
    assert e._body.get_affect() == base                                            # Kaki's own mood was not touched
    sc_a, sc_b = e.people.scope(a, sa), e.people.scope(b, sb)
    angry = sc_a.mood(sa, "reset_per_conversation")[0].get_affect()["valence"]
    assert angry < SimulatedBody.BASE_VALENCE                                      # inside A's conversation, she felt it
    rig.say(sb, "Hello, I would like to ask about my order")
    calm = sc_b.mood(sb, "reset_per_conversation")[0].get_affect()
    assert calm == {"valence": SimulatedBody.BASE_VALENCE, "arousal": SimulatedBody.BASE_AROUSAL}
    assert sc_b.mood(sb, "reset_per_conversation")[0] is not sc_a.mood(sa, "reset_per_conversation")[0]
    # A new conversation by the same angry caller starts calm again.
    a2s = "second-session-aaaa"
    e.people.authorize(HDR, contact={"customer_id": "CUST-A"}, session_id=a2s)
    fresh = sc_a.mood(a2s, "reset_per_conversation")[0].get_affect()
    assert fresh["valence"] == SimulatedBody.BASE_VALENCE
    # No conversation body is ever written to disk.
    assert sc_a.mood(sa, "reset_per_conversation")[0].state_file is None


def test_mood_can_be_global(rig):
    e = rig.e
    e.settings.update({"people": {"mood": "global"}})
    (_, sa), (b, sb) = caller(e, "CUST-A"), caller(e, "CUST-B")
    base = e._body.get_affect()["valence"]
    for _ in range(4):
        rig.say(sa, ANGRY)
    after_a = e._body.get_affect()["valence"]
    assert after_a < base                                                          # the global mood took the hit...
    assert e.people.scope(b, sb).affect(sb, "global")["valence"] == after_a        # ...and the next caller inherits it


def test_the_owners_mood_stays_continuous(rig):
    e = rig.e
    base = e._body.get_affect()["valence"]
    for _ in range(4):
        rig.say("owner-session-1", ANGRY)
    assert e._body.get_affect()["valence"] < base                                  # unchanged single-owner behaviour


# ---------------------------------------------------------------------------------------------
# single-owner mode is unchanged
# ---------------------------------------------------------------------------------------------

def test_without_a_person_everything_is_exactly_the_owners_path(rig):
    e = rig.e
    prompt = rig.say("default-session", "I keep my spare key under the third flowerpot")
    assert "<CALLER>" not in prompt and "RELATIONSHIP" not in prompt
    assert rig.last_registry is e.tools                                            # the owner's own registry, untouched
    assert "default-session" in rig.brain._sessions and not any(isinstance(k, tuple) for k in rig.brain._sessions)
    assert len([t for t in e.memory_hook().memory.traces if t.source != "origin"]) == 1 and e.people.loaded() == []   # no person scope was ever created
    assert not os.path.exists(e.people.store.root) or os.listdir(e.people.store.root) == []
    again = rig.say("default-session", "Where do I keep my spare key under the flowerpot?")
    assert "third flowerpot" in again
    assert rig.il._pending is not None                                            # the owner path still tracks episodes


def test_an_unconfigured_people_manager_leaves_brains_as_before(people_env, monkeypatch, tmp_path):
    brain = LLMBrain(CFG)                                                          # no people argument at all
    seen = []

    def fake(cfg, messages, registry, gate=None, cancel=None, max_rounds=3, on_result=None, tool_filter=None):
        seen.append(messages)
        yield "hi"
    monkeypatch.setattr("core.agent.stream_with_tools", fake)
    assert list(brain.sentences("hello", "some-session-1", threading.Event())) == ["hi"]
    brain.remember("some-session-1", "hello", ["hi"])
    assert list(brain._sessions) == ["some-session-1"]
