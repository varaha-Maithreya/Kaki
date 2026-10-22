"""memory/plastic_memory.py: sparse codes, the three-factor rule, viscosity, forgetting, sleep, and wiring."""
import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

import core.agent as agent_mod
from core.engine import Engine
from core.llm import LLMConfig
from core.settings import Settings
from memory.embeddings import HashingEmbedder
from memory.memory_pyramid import MemoryGraph, PyramidNode
from memory.plastic_memory import (EmotionGatedMemory, PlasticConfig, PlasticMemory, SleepGate, appraisal_ok,
                                   surprise_signal)
from tools.reminders import ReminderScheduler, ReminderStore

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HOUR = 3600.0
T0 = 1_700_000_000.0
TEXT = "నేను రేపు హైదరాబాద్ వెళ్తున్నాను, then dinner with Amma"


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def make(clock=None, path=None, **cfg):
    return PlasticMemory(path=path, config=PlasticConfig(**cfg), embedder=HashingEmbedder(), clock=clock or Clock())


def index_of(pm, trace_id):
    return next(i for i, t in enumerate(pm.traces) if t.id == trace_id)


# ---------------------------------------------------------------------- sparse codes
def _code_in_fresh_process(seed: str):
    code = ("import json; from memory.embeddings import HashingEmbedder; "
            "from memory.plastic_memory import PlasticMemory; "
            "pm = PlasticMemory(embedder=HashingEmbedder()); "
            f"print(json.dumps(pm.encode_text({TEXT!r}).tolist()))")
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, check=True)
    return json.loads(out.stdout)


def test_sparse_code_is_identical_across_processes():
    a, b = _code_in_fresh_process("1"), _code_in_fresh_process("98765")
    here = make().encode_text(TEXT).tolist()
    assert a == b == here
    cfg = PlasticConfig()
    assert len(here) == cfg.k and here == sorted(set(here)) and 0 <= here[0] and here[-1] < cfg.n_cells


def test_sparse_codes_separate_unrelated_and_overlap_related_texts():
    pm = make()
    ov = lambda a, b: len(np.intersect1d(pm.encode_text(a), pm.encode_text(b))) / pm.cfg.k
    assert ov("going to Hyderabad tomorrow", "I am going to Hyderabad tomorrow by train") > 0.4
    assert ov("my cat likes warm milk", "going to Hyderabad tomorrow") < 0.1


# ---------------------------------------------------------------------- three-factor rule
def test_arousal_and_surprise_raise_plasticity_and_calm_is_normal():
    pm = make()
    assert pm.plasticity(-0.6, 0.0) == pm.plasticity(0.0, 0.0) == 1.0           # calm: the normal rate
    assert pm.plasticity(0.8, 0.0) > 1.0 and pm.plasticity(0.0, 0.9) > 1.0
    assert pm.plasticity(0.8, 0.9) > pm.plasticity(0.8, 0.0)
    # Viscosity resists change; arousal softens that resistance for the moment.
    assert pm.learning_rate(5.0) < pm.learning_rate(0.0)
    calm_ratio = pm.learning_rate(5.0, 0.0, 0.0) / pm.learning_rate(0.0, 0.0, 0.0)
    aroused_ratio = pm.learning_rate(5.0, 0.9, 0.9) / pm.learning_rate(0.0, 0.9, 0.9)
    assert aroused_ratio > calm_ratio


def test_neutral_valence_encodes_weakly_and_salient_strongly():
    pm = make()
    assert pm.salience(0.0) == pytest.approx(pm.cfg.salience_floor)
    assert pm.salience(0.9) == pm.salience(-0.9) > 0.9
    weak = pm.write("the bus was a bit late today", valence=0.0, arousal=0.0, surprise=0.0)
    strong = pm.write("my sister Divya got into IIT", valence=0.9, arousal=0.0, surprise=0.0)
    negative = pm.write("our old dog Tommy passed away", valence=-0.9, arousal=0.0, surprise=0.0)
    assert pm.strength(strong.id) > 4 * pm.strength(weak.id)
    assert pm.strength(negative.id) == pytest.approx(pm.strength(strong.id))      # sign doesn't matter
    excited = pm.write("we won the cricket final", valence=0.3, arousal=0.9, surprise=0.8)
    calm = pm.write("we watched the cricket replay", valence=0.3, arousal=-0.5, surprise=0.0)
    assert excited.rate > calm.rate and pm.strength(excited.id) > pm.strength(calm.id)


def test_flat_ablation_ignores_affect():
    pm = make(emotion_gating=False, hardening=False)
    a = pm.write("the bus was a bit late today", valence=0.0, arousal=-0.5)
    b = pm.write("my sister Divya got into IIT", valence=0.9, arousal=0.9)
    assert pm.strength(a.id) == pytest.approx(pm.strength(b.id))


def test_novelty_is_the_surprise_when_none_is_given():
    pm = make()
    first = pm.write("Kiran started a new job at the bakery", valence=0.5)
    assert first.novelty == 1.0 and first.surprise == 1.0
    again = pm.write("Kiran started a new job at the bakery", valence=0.5)
    assert again.action == "reinforced" and again.id == first.id and again.surprise == pytest.approx(0.0)


# ---------------------------------------------------------------------- viscosity
def test_retrieval_hardens_the_traces_it_uses():
    pm = make()
    tr = pm.write("Amma's birthday is on the ninth of November", valence=0.7, arousal=0.4)
    assert pm.get(tr.id).viscosity == 0.0
    pm.retrieve("when is Amma's birthday", reinforce=False)
    assert pm.get(tr.id).viscosity == 0.0
    hits = pm.retrieve("when is Amma's birthday")
    assert hits and hits[0].id == tr.id
    nu1 = pm.get(tr.id).viscosity
    pm.retrieve("Amma's birthday is on the ninth of November")
    assert 0 < nu1 < pm.get(tr.id).viscosity <= pm.cfg.viscosity_max
    assert pm.get(tr.id).uses == 2


def test_strong_conflicting_surprise_softens_a_hardened_trace():
    pm = make()
    old = pm.write("my favourite colour is blue", valence=0.6, arousal=0.2)
    for _ in range(6):
        pm.retrieve("my favourite colour is blue")
    hard = pm.get(old.id).viscosity
    assert hard > 2.0
    before = pm.strength(old.id)

    # A mild nudge (low surprise) neither softens nor supersedes it.
    mild = pm.write("my favourite colour is green", valence=0.1, arousal=0.0, surprise=0.2)
    assert mild.action == "new" and pm.get(old.id).viscosity == hard and not pm.get(old.id).superseded_by

    # A real shock about the same thing melts its viscosity and depresses it; the new version wins.
    new = pm.write("my favourite colour is red", valence=0.1, arousal=0.6, surprise=0.95)
    assert new.action == "rewrote" and old.id in new.softened
    o = pm.get(old.id)
    assert o.viscosity < 0.75 * hard and o.superseded_by == new.id
    assert pm.strength(old.id) < before
    top = pm.retrieve("my favourite colour is red", top_k=1, reinforce=False)[0]
    assert top.id == new.id


def test_keyed_rewrite_derives_surprise_from_disagreement():
    pm = make()
    old = pm.write("4B", key="Ravi's flat number", valence=0.0)
    same = pm.write("4B", key="Ravi's flat number", valence=0.0)
    assert same.action == "reinforced" and same.id == old.id
    new = pm.write("12C on the third floor", key="Ravi's flat number", valence=0.0)
    assert new.action == "rewrote" and new.surprise > 0.5
    assert pm.retrieve("Ravi's flat number", top_k=1, reinforce=False)[0].text == "12C on the third floor"


# ---------------------------------------------------------------------- forgetting and capacity
def test_hardened_traces_decay_much_slower():
    clock = Clock()
    pm = make(clock)
    soft = pm.write("we talked about the rainy weather", valence=0.8, surprise=0.0)
    hard = pm.write("Divya got her driving licence", valence=0.8, surprise=0.0)
    pm.get(hard.id).viscosity = 6.0
    s0, h0 = pm.strength(soft.id), pm.strength(hard.id)
    assert s0 == pytest.approx(h0)
    clock.t += 72 * HOUR
    pm.retrieve("nothing in particular", reinforce=False)          # any access applies decay
    s1, h1 = pm.strength(soft.id), pm.strength(hard.id)
    assert s1 < 0.3 * s0 and h1 > 0.7 * h0


def test_weak_unhardened_traces_are_forgotten():
    clock = Clock()
    pm = make(clock)
    weak = pm.write("the bus was a bit late", valence=0.0, surprise=0.0)
    keep = pm.write("Amma is coming to visit in December", valence=0.9, arousal=0.5)
    clock.t += 7 * 24 * HOUR
    pm.retrieve("bus", reinforce=False)
    assert pm.get(weak.id) is None and pm.get(keep.id) is not None
    assert pm.stats["forgotten"] == 1


def test_capacity_evicts_the_weakest_least_salient_first():
    pm = make(capacity=5)
    salient = [pm.write(f"important family news number {i}: {w}", valence=0.9, arousal=0.5).id
               for i, w in enumerate(("wedding", "new baby", "graduation"))]
    for i in range(10):
        pm.write(f"idle chatter about item{i} and gadget{i * 7}", valence=0.0, arousal=-0.3, surprise=0.0)
    assert len(pm) == 5 and pm.stats["evicted"] == 8
    assert all(pm.get(i) is not None for i in salient)


# ---------------------------------------------------------------------- persistence
def test_persistence_round_trip(tmp_path):
    path = str(tmp_path / "pm.npz")
    clock = Clock()
    pm = make(clock, path=path)
    a = pm.write("Amma loves jasmine flowers", valence=0.8, arousal=0.3)
    b = pm.write("the wifi password is on the fridge", valence=0.0)
    pm.attach_reply(a.id, "Let's get her some this weekend!")
    pm.retrieve("Amma jasmine")
    pm.consolidate()
    assert os.path.isfile(path) and not os.path.exists(path + ".tmp")

    again = make(clock, path=path)
    assert [t.id for t in again.traces] == [t.id for t in pm.traces]
    assert np.array_equal(again.codes, pm.codes) and np.allclose(again.W, pm.W)
    assert again.get(a.id).viscosity == pytest.approx(pm.get(a.id).viscosity)
    assert again.get(a.id).reply == "Let's get her some this weekend!"
    assert again.last_consolidated == pm.last_consolidated
    hit = again.retrieve("Amma jasmine", top_k=1, reinforce=False)[0]
    assert hit.id == a.id and again.get(b.id) is not None


def test_changed_embedder_re_encodes_stored_memories(tmp_path):
    path = str(tmp_path / "pm.npz")
    pm = make(path=path)
    a = pm.write("Kiran is learning the violin", valence=0.7)

    class Other(HashingEmbedder):
        name = "other"

        def __init__(self):
            super().__init__(dim=256)

    moved = PlasticMemory(path=path, embedder=Other(), clock=Clock())
    assert moved.get(a.id) is not None and moved.kemb.shape[1] == 256
    assert moved.retrieve("Kiran violin", top_k=1, reinforce=False)[0].id == a.id


def test_unreadable_file_starts_empty(tmp_path):
    path = tmp_path / "pm.npz"
    path.write_bytes(b"not a numpy file")
    assert len(make(path=str(path))) == 0


# ---------------------------------------------------------------------- sleep
def test_consolidation_merges_duplicates_and_hardens_salient_and_useful_traces():
    clock = Clock()
    pm = make(clock)
    a = pm.write("we are going to Goa for the holidays", valence=0.7, arousal=0.4)
    b = pm.write("we are going to Goa for the holidays!", valence=0.5, reinforce=False)   # near-duplicate
    neutral = pm.write("the printer needs new ink", valence=0.0, surprise=0.0)
    useful = pm.write("the gate code is 4471", valence=0.0, surprise=0.0)
    for _ in range(3):
        pm.retrieve("what is the gate code", reinforce=True)
    nu_useful0 = pm.get(useful.id).viscosity
    assert len(pm) == 4

    report = pm.consolidate()
    assert report["merged"] == 1 and len(pm) == 3
    survivor = pm.get(a.id) or pm.get(b.id)
    assert survivor.merged == 1
    assert survivor.viscosity > pm.get(neutral.id).viscosity            # salient hardens more
    assert pm.get(useful.id).viscosity > nu_useful0                      # so does repeatedly useful
    assert pm.get(useful.id).viscosity > pm.get(neutral.id).viscosity
    assert pm.last_consolidated == clock.t

    # Nothing new since the last sleep: nothing is replayed again.
    assert pm.consolidate()["replayed"] == 0


def test_consolidation_weakens_superseded_traces_and_protects_pyramid_twins():
    pm = make()
    graph = MemoryGraph()
    node = PyramidNode("lvl0_x", 0, "User said: our dog Bruno is very sick", [0.0], {}, set())
    graph.add_node(node)
    sick = pm.write("our dog Bruno is very sick", valence=-0.9, arousal=0.7, pyramid_id="lvl0_x")
    pm.get(sick.id).viscosity = 3.0
    old = pm.write("the meeting is on Monday", valence=0.4)
    pm.write("the meeting is on Friday now", valence=0.0, arousal=0.5, surprise=0.9)
    assert pm.get(old.id).superseded_by
    before = pm.strength(old.id)
    accessed = node.access_count

    report = pm.consolidate(pyramid=graph)
    assert pm.strength(old.id) < before
    assert report["protected"] == 1 and node.access_count == accessed + 1


# ---------------------------------------------------------------------- idle hook
def test_sleep_gate_rate_limits():
    gate = SleepGate(every_s=600, idle_s=60)
    assert gate.due(now=10_000, last_sleep=0, last_activity=9_000)
    assert not gate.due(now=10_000, last_sleep=9_700, last_activity=9_000)      # slept 5 minutes ago
    assert not gate.due(now=10_000, last_sleep=0, last_activity=9_990)          # someone just spoke
    assert not gate.due(now=10_000, last_sleep=0, last_activity=9_000, busy=True)


def _engine(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("KAKI_PLASTIC_PATH", str(tmp_path / "pm.npz"))
    monkeypatch.setenv("KAKI_PLASTIC_CONSOLIDATE_MINUTES", "10")
    monkeypatch.setenv("KAKI_PLASTIC_IDLE_SECONDS", "60")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    e = Engine(Settings(str(tmp_path / "s.json")))
    e._body = type("Body", (), {"get_affect": lambda self: {"valence": 0.1, "arousal": -0.2}})()
    return e


def test_engine_sleeps_when_idle_and_rate_limits(tmp_path, monkeypatch):
    e = _engine(tmp_path, monkeypatch)
    hook = e.memory_hook()
    assert hook is e.memory_hook()                                  # shared, built once
    hook.observe("Divya got into IIT", affect={"valence": 0.9, "arousal": 0.6})
    now = e._last_activity + 30
    assert e.maybe_consolidate(now=now) is None                     # idle for only 30 s
    now = e._last_activity + 120
    report = e.maybe_consolidate(now=now)
    assert report is not None and report["replayed"] == 1
    assert e.maybe_consolidate(now=now + 60) is None                # slept a minute ago
    assert e.maybe_consolidate(now=now + 11 * 60) is not None       # ten minutes later, again
    monkeypatch.setattr(Engine, "busy", property(lambda self: True))
    assert e.maybe_consolidate(now=now + 60 * 60) is None           # never while a reply streams


def test_idle_hook_marks_activity_and_scheduler_tick_runs_background_work(tmp_path, monkeypatch):
    e = _engine(tmp_path, monkeypatch)
    e._last_activity = 0
    e._run_idle_actions()                                           # the pipeline's on_idle
    assert e._last_activity > 0
    ticks = []
    sched = ReminderScheduler(ReminderStore(str(tmp_path / "r.json")), lambda r: None, interval=0.01,
                              on_tick=lambda: ticks.append(1))
    sched.start()
    deadline = threading.Event()
    deadline.wait(0.2)
    sched.stop()
    assert ticks


def test_feature_toggle(tmp_path, monkeypatch):
    e = _engine(tmp_path, monkeypatch, KAKI_PLASTIC_MEMORY="0")
    assert e.memory_hook() is None and e.maybe_consolidate() is None
    e.settings.update({"memory": {"emotion_gated": True}})            # the GUI setting wins over env
    assert e.memory_hook() is not None
    with pytest.raises(ValueError):
        e.settings.update({"memory": {"consolidate_minutes": 0}})
    with pytest.raises(ValueError):
        e.settings.update({"memory": {"emotion_gated": "yes"}})


# ---------------------------------------------------------------------- wiring
def test_surprise_signal_uses_appraisal_or_falls_back_to_novelty():
    zeros = {"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0}
    assert not appraisal_ok(zeros) and surprise_signal(zeros, 0.7) == 0.7
    assert surprise_signal(dict(zeros, surprise=0.9, joy=0.2), 0.1) == pytest.approx(0.9)
    assert surprise_signal(dict(zeros, joy=0.6, sadness=0.6), 0.0) == pytest.approx(0.6)    # bittersweet conflict


def test_turn_recalls_before_learning_with_appraisal_signals():
    pm = make()
    hook = EmotionGatedMemory(pm)
    first_ctx, first = hook.turn("Bruno the dog is very sick", {"valence": -0.8, "arousal": 0.7},
                                 {"sadness": 0.9, "fear": 0.4, "surprise": 0.8}, pyramid_id="lvl0_a")
    assert first_ctx == "" and first.surprise == pytest.approx(0.8)
    assert pm.get(first.id).pyramid_id == "lvl0_a"
    ctx, second = hook.turn("how is Bruno the dog doing", {"valence": 0.0, "arousal": 0.0}, {"surprise": 0.0})
    assert "<EMOTIONAL_MEMORY>" in ctx and "Bruno the dog is very sick" in ctx and "felt bad" in ctx
    assert second.id != first.id


def test_web_brain_recalls_into_the_system_prompt_and_learns_each_turn(tmp_path, monkeypatch):
    from core.brains import LLMBrain
    seen = []

    def fake_chat(cfg, messages, cancel=None):
        seen.append(messages)
        yield "Oh no, I hope Bruno feels better soon."

    monkeypatch.setattr(agent_mod, "stream_chat", fake_chat)
    e = _engine(tmp_path, monkeypatch)
    brain = LLMBrain(LLMConfig(provider="openai", api_key="k", model="m"), memory=e.memory_hook)

    list(brain.sentences("my dog Bruno is very sick", "s1", threading.Event()))
    assert "EMOTIONAL_MEMORY" not in seen[0][0]["content"]
    brain.remember("s1", "my dog Bruno is very sick", ["Oh no, I hope Bruno feels better soon."])
    e.memory_hook().flush()
    tr = e.memory_hook().memory.traces[0]
    assert tr.text == "my dog Bruno is very sick" and tr.reply.startswith("Oh no")

    list(brain.sentences("is Bruno the dog any better?", "s2", threading.Event()))
    system = seen[1][0]["content"]
    assert "<EMOTIONAL_MEMORY>" in system and "my dog Bruno is very sick" in system

    # Turned off: no recall, no learning.
    e.settings.update({"memory": {"emotion_gated": False}})
    list(brain.sentences("is Bruno the dog any better?", "s3", threading.Event()))
    assert "EMOTIONAL_MEMORY" not in seen[2][0]["content"]


def test_web_appraisal_is_opt_in_and_moves_the_body(tmp_path, monkeypatch):
    e = _engine(tmp_path, monkeypatch, KAKI_PLASTIC_APPRAISE="1")
    e._body = None
    monkeypatch.chdir(tmp_path)                     # SimulatedBody's state file is relative to cwd

    class FakeHelper:
        def chat(self, messages, tools=None):
            return {"content": json.dumps({"emotions": {"joy": 0.9, "affection": 0.5, "surprise": 0.7},
                                           "entities": ["Divya"]})}

    monkeypatch.setattr(Engine, "helper_llm", lambda self: FakeHelper())
    hook = e.memory_hook()
    base = e._affect()["valence"]
    res = hook.observe("Divya got into IIT!")
    assert res.surprise == pytest.approx(0.7)
    assert e._affect()["valence"] > base
