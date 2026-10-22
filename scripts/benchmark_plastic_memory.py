"""
Benchmark: does emotion-gated, hardening plastic memory keep what matters and still adapt?

A synthetic stream of keyed facts ("Ravi's gym day" -> "thursday morning") arrives over ~3 simulated
days, one event every 5 minutes, mixed with neutral chit-chat (distractors) that competes for space:

  - 30 emotionally salient facts (valence +/-0.8, arousal 0.6) and 120 neutral facts (phase 1),
  - 600 distractor lines spread through the whole stream,
  - phase 2: 30 old facts (15 salient, 15 neutral) are rewritten with new values (rule changes),
    and about a quarter of the facts are restated once with the same value.

Rewrites carry NO affect and NO surprise label. Every store has the same capacity
(200 items for a stream of ~820), and every condition uses the same stream and the same embeddings
(the deterministic hashing embedder). Probes at the end never reinforce anything.

Conditions:
  (a) oracle     PlasticMemory, default settings, with a contradiction resolver that is an ORACLE: when
                 a new fact overlaps a stored one, it answers from the synthetic ground truth (same key
                 and different value -> contradiction, same key and value -> same, otherwise
                 unrelated). It stands in for the pyramid's LLM check (ContradictionResolver) answering
                 perfectly, so this row is an upper bound for that path, not a measurement of any LLM.
  (a) fallback   the same memory with no resolver: the no-LLM heuristic decides (content disagrees and
                 the disagreement is large), which is what Kaki does when no helper LLM is configured.
                 Neither (a) row is told anything about affect for rewrites; a confirmed contradiction
                 makes the update salient by itself (prediction-error salience).
  (b) flat       the same memory with emotion_gating=False, hardening=False: every write at the same
                 rate, no viscosity, no softening, no resolver (stale values are still hidden).
  (c) FIFO       the last 200 items; lookup = most similar key, newest wins ties.

(a) and (b) sleep (consolidate) every 4 simulated hours. Seeds 1, 2, 3; mean (min-max) shown.
No parameter here was tuned to make (a) win; the memory runs with the PlasticConfig defaults.
The table from before prediction-error salience and the resolver (commit 498cd88) is printed below
the new one for comparison.

    python scripts/benchmark_plastic_memory.py
"""

import os
import random
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from memory.embeddings import HashingEmbedder                     # noqa: E402
from memory.plastic_memory import PlasticConfig, PlasticMemory    # noqa: E402

SEEDS = (1, 2, 3)
CAPACITY = 200
STEP_S = 300                    # one event every 5 simulated minutes
SLEEP_EVERY = 48                # 4 simulated hours
N_SALIENT, N_NEUTRAL, N_DISTRACT = 30, 120, 600
N_REWRITE_EACH = 15             # rewritten salient facts, and rewritten neutral facts
RESTATE_P = 0.25

PEOPLE = ("Ravi", "Divya", "Amma", "Kiran", "Sita", "Arjun", "Meena", "Vikram", "Lakshmi", "Suresh",
          "Anil", "Priya", "Rahul", "Deepa", "Gopal", "Nisha", "Varun", "Kavya", "Mohan", "Asha")
ATTRS = ("gym day", "flat number", "favourite sweet", "bus route", "doctor", "wifi password", "car colour",
         "school", "office floor", "pet's name", "tea order", "birthday month", "phone model", "train",
         "dentist", "bank branch", "yoga class", "music teacher", "tailor", "allergy")
WORDS = ("blue", "thursday", "morning", "mango", "seven", "north", "river", "lotus", "copper", "window",
         "silver", "garden", "temple", "market", "monsoon", "pepper", "violin", "harbour", "cedar", "lantern",
         "saffron", "pebble", "orbit", "maple", "falcon", "jasmine", "anchor", "comet", "velvet", "bamboo",
         "coral", "ember", "glacier", "indigo", "juniper", "kestrel", "lagoon", "meadow", "nectar", "opal")
CHAT = ("the weather", "traffic today", "a movie", "cricket scores", "lunch plans", "a new song", "the news",
        "weekend plans", "a funny video", "the power cut", "an old friend", "the neighbours", "a recipe",
        "the electricity bill", "a podcast", "shopping", "the rain", "a game", "the festival", "a book")


def build_stream(seed: int):
    """-> (events, facts). An event is a dict; facts maps key -> {'value', 'kind', 'rewritten', ...}."""
    rng = random.Random(seed)
    keys = [f"{p}'s {a}" for p in PEOPLE for a in ATTRS]
    rng.shuffle(keys)
    keys = keys[:N_SALIENT + N_NEUTRAL]

    def value():
        return " ".join(rng.sample(WORDS, 2))

    facts = {}
    phase1 = []
    for i, key in enumerate(keys):
        kind = "salient" if i < N_SALIENT else "neutral"
        if kind == "salient":
            affect = (rng.choice((-0.8, 0.8)), 0.6)
        else:
            affect = (rng.uniform(-0.1, 0.1), -0.2)
        facts[key] = {"value": value(), "kind": kind, "affect": affect, "rewritten": False, "old": None}
        phase1.append({"type": "fact", "key": key, "value": facts[key]["value"], "affect": affect})
    rng.shuffle(phase1)

    salient = [k for k in keys if facts[k]["kind"] == "salient"]
    neutral = [k for k in keys if facts[k]["kind"] == "neutral"]
    phase2 = []
    for key in rng.sample(salient, N_REWRITE_EACH) + rng.sample(neutral, N_REWRITE_EACH):
        new = value()
        while new == facts[key]["value"]:
            new = value()
        facts[key].update(old=facts[key]["value"], value=new, rewritten=True)
        phase2.append({"type": "fact", "key": key, "value": new, "affect": (0.0, 0.0)})   # no affect label
    for key in keys:
        if not facts[key]["rewritten"] and rng.random() < RESTATE_P:
            phase2.append({"type": "fact", "key": key, "value": facts[key]["value"], "affect": facts[key]["affect"]})
    rng.shuffle(phase2)

    distract = [{"type": "chat", "text": f"we talked about {rng.choice(CHAT)} and {rng.choice(CHAT)}, "
                                         f"{' '.join(rng.sample(WORDS, 3))} {i}", "affect": (rng.uniform(-0.1, 0.1), -0.2)}
                for i in range(N_DISTRACT)]
    # Interleave: phase 1 facts with the first 300 distractors, phase 2 with the rest.
    first, second = phase1 + distract[:300], phase2 + distract[300:]
    rng.shuffle(first)
    rng.shuffle(second)
    # Keep each phase's facts in their own phase (a rewrite must come after the original).
    return first + second, facts


class FifoStore:
    """(c): the most recent CAPACITY items. Lookup by key embedding; newest wins ties."""

    def __init__(self, embedder, capacity: int):
        self.emb, self.items = embedder, deque(maxlen=capacity)

    def write(self, key: str, value: str):
        self.items.append((np.asarray(self.emb.embed(key), dtype=np.float32), value))

    def answer(self, key: str):
        if not self.items:
            return None
        q = np.asarray(self.emb.embed(key), dtype=np.float32)
        sims = [float(v @ q) for v, _ in self.items]
        best = max(range(len(sims)), key=lambda i: (round(sims[i], 6), i))
        return self.items[best][1]

    def __len__(self):
        return len(self.items)


class OracleResolver:
    """Ground-truth contradiction judge (see the module docstring). Gets the same "key: value" pairs
    PlasticMemory would send the LLM resolver; counts how often it was asked."""

    def __init__(self):
        self.calls = 0

    def __call__(self, old: str, new: str):
        self.calls += 1
        if ": " not in old or ": " not in new:
            return "unrelated"                 # chit-chat is never about a keyed fact
        old_key, old_val = old.split(": ", 1)
        new_key, new_val = new.split(": ", 1)
        if old_key != new_key:
            return "unrelated"
        return "same" if old_val == new_val else "contradiction"


def run(condition: str, events, facts, embedder):
    clock = [1_700_000_000.0]
    oracle = None
    if condition == "c":
        store = FifoStore(embedder, CAPACITY)
    else:
        cfg = PlasticConfig(capacity=CAPACITY)
        if condition == "b":
            cfg.emotion_gating = False
            cfg.hardening = False
        store = PlasticMemory(config=cfg, embedder=embedder, clock=lambda: clock[0])
        if condition == "a_oracle":
            store.resolver = oracle = OracleResolver()

    t0 = time.time()
    for n, ev in enumerate(events, 1):
        clock[0] += STEP_S
        v, a = ev["affect"]
        if condition == "c":
            if ev["type"] == "fact":
                store.write(ev["key"], ev["value"])
            else:
                store.write(ev["text"], ev["text"])
        elif ev["type"] == "fact":
            store.write(ev["value"], key=ev["key"], valence=v, arousal=a)
        else:
            store.write(ev["text"], valence=v, arousal=a)
        if condition != "c" and n % SLEEP_EVERY == 0:
            store.consolidate()
    elapsed = time.time() - t0

    def answer(key):
        if condition == "c":
            return store.answer(key)
        hits = store.retrieve(key, top_k=1, reinforce=False)
        return hits[0].text if hits else None

    out = {"secs": elapsed, "stored": len(store)}
    groups = {"old_salient": [], "old_neutral": [], "rewrite_new": [], "rewrite_stale": []}
    for key, f in facts.items():
        got = answer(key)
        if f["rewritten"]:
            groups["rewrite_new"].append(got == f["value"])
            groups["rewrite_stale"].append(got == f["old"])
        else:
            groups["old_salient" if f["kind"] == "salient" else "old_neutral"].append(got == f["value"])
    for g, hits in groups.items():
        out[g] = 100.0 * sum(hits) / max(1, len(hits))
    for kind in ("salient", "neutral"):
        hits = [answer(k) == f["value"] for k, f in facts.items() if f["rewritten"] and f["kind"] == kind]
        out[f"rewrite_new_{kind}"] = 100.0 * sum(hits) / max(1, len(hits))
    if condition == "c":
        out["distractors_kept"] = sum(1 for _, val in store.items if val.startswith("we talked about"))
        out["evicted"] = len(events) - len(store)
        out["forgotten"] = 0
    else:
        out["distractors_kept"] = sum(1 for t in store.traces if not t.key)
        out["evicted"] = store.stats["evicted"]
        out["forgotten"] = store.stats["forgotten"]
        out["merged"] = store.stats["merged"]
    out["resolver_calls"] = oracle.calls if oracle else 0
    return out


ROWS = [
    ("old_salient", "Old salient facts retained (%)"),
    ("old_neutral", "Old neutral facts retained (%)"),
    ("rewrite_new", "Rewritten facts -> new value (%)"),
    ("rewrite_new_salient", "  of which salient originals (%)"),
    ("rewrite_new_neutral", "  of which neutral originals (%)"),
    ("rewrite_stale", "Rewritten facts -> stale old value (%)"),
    ("stored", "Items stored at end (cap 200)"),
    ("distractors_kept", "  distractor chit-chat among them"),
    ("evicted", "Evicted for capacity"),
    ("forgotten", "Forgotten by decay"),
    ("resolver_calls", "Resolver (oracle) calls"),
    ("secs", "Run time (s)"),
]
CONDITIONS = ("a_oracle", "a_fallback", "b", "c")
NAMES = {"a_oracle": "(a) +resolver oracle", "a_fallback": "(a) no-LLM fallback",
         "b": "(b) flat, no harden", "c": "(c) FIFO recency"}

# Verbatim output of this script at commit 498cd88, before prediction-error salience and the resolver.
PRE_FIX = """\
                                             (a) emotion+hardening    (b) flat, no hardening          (c) FIFO recency
----------------------------------------------------------------------------------------------------------------------
Old salient facts retained (%)                          80 (67-87)                24 (20-27)                18 (13-27)
Old neutral facts retained (%)                          14 (10-16)                20 (16-23)                16 (14-16)
Rewritten facts -> new value (%)                        48 (43-50)                72 (67-80)                53 (47-60)
  of which salient originals (%)                        67 (53-80)                73 (67-80)                53 (47-60)
  of which neutral originals (%)                        29 (20-47)                71 (60-80)                53 (40-60)
Rewritten facts -> stale old value (%)                   10 (3-17)                   0 (0-0)                   0 (0-0)
Items stored at end (cap 200)                        200 (200-200)             200 (200-200)             200 (200-200)
  distractor chit-chat among them                    138 (137-139)             154 (153-155)             165 (165-165)
Evicted for capacity                                 601 (598-603)             604 (602-608)             611 (606-614)
Forgotten by decay                                         0 (0-0)                   0 (0-0)                   0 (0-0)"""


# ---------------------------------------------------------------------------------------------
# Scenario 2: flat-toned appointments said once amid chit-chat (importance without emotion)
# ---------------------------------------------------------------------------------------------

FUT_SEEDS = (1, 2, 3)
FUT_DAYS = 7
FUT_STEP_S = 900                  # one chit-chat line every 15 simulated minutes (672 over 7 days)
FUT_N_APPT = 30
FUT_WHAT = ("dentist appointment", "visa interview", "rent payment", "flight", "exam", "medicine refill")
FUT_WHEN = ("in {n} days at {h}pm", "in {n} days at {h}am", "next {wd} at {h}pm", "on {wd} at {h}am")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def build_future_stream(seed: int, t0: float):
    """-> (events, appts). Each appointment is stated ONCE in the first 2 days, in a flat tone (valence ~0,
    arousal -0.2, no surprise label), and falls 2 to 6 days after it was said. Chit-chat fills the week."""
    from datetime import datetime
    from emotion.anticipation import parse_event_time
    rng = random.Random(1000 + seed)
    keys = [f"{p}'s {w}" for p in PEOPLE for w in FUT_WHAT]
    rng.shuffle(keys)
    events, appts = [], []
    n_chat = FUT_DAYS * 24 * 3600 // FUT_STEP_S
    said_at = sorted(rng.uniform(0.2, 2.0) * 86400 for _ in range(FUT_N_APPT))
    for key, off in zip(keys, said_at):
        now = t0 + off
        for _ in range(20):                                    # pick a phrasing the parser resolves to 2-6 days out
            phrase = rng.choice(FUT_WHEN).format(n=rng.randint(2, 6), h=rng.randint(1, 11), wd=rng.choice(WEEKDAYS))
            when = parse_event_time(f"{key} is {phrase}", now)
            if when is not None and 2 * 86400 <= when - now <= 7 * 86400:
                break
        else:
            continue
        text = f"{key} is {phrase}"
        appts.append({"key": key, "text": text, "said": now, "when": when})
        events.append({"t": now, "type": "appt", "key": key, "text": text})
    for i in range(n_chat):
        events.append({"t": t0 + (i + 1) * FUT_STEP_S, "type": "chat",
                       "text": f"we talked about {rng.choice(CHAT)} and {rng.choice(CHAT)}, "
                               f"{' '.join(rng.sample(WORDS, 3))} {i}"})
    events.sort(key=lambda e: e["t"])
    probes = sorted((a["when"] - 3 * 3600, a["key"], a["text"]) for a in appts)
    return events, appts, probes


def run_future(condition: str, seed: int, embedder):
    """Conditions: a_goal (goal relevance + event time from the fallback appraisal), a_plain (the same
    memory without them), b (flat), c (FIFO). Probe: 3 hours before each event, does top-1 recall by key
    return the right statement? Probes never reinforce."""
    from emotion.appraisal_engine import fallback_appraisal
    t0 = 1_700_000_000.0
    events, appts, probes = build_future_stream(seed, t0)
    clock = [t0]
    if condition == "c":
        store = FifoStore(embedder, CAPACITY)
    else:
        cfg = PlasticConfig(capacity=CAPACITY)
        if condition == "b":
            cfg.emotion_gating = False
            cfg.hardening = False
        store = PlasticMemory(config=cfg, embedder=embedder, clock=lambda: clock[0])
    hits, said_alive, n_sleep, last_sleep = [], [], 0, t0
    due = list(probes)
    after_stream = None

    def probe(key, text):
        if condition == "c":
            return store.answer(key) == text
        r = store.retrieve(key, top_k=1, reinforce=False, now=clock[0])
        return bool(r) and r[0].text == text

    for ev in events:
        while due and due[0][0] <= ev["t"]:
            tp, key, text = due.pop(0)
            clock[0] = max(clock[0], tp)
            hits.append(probe(key, text))
        clock[0] = max(clock[0], ev["t"])
        if condition != "c" and clock[0] - last_sleep >= SLEEP_EVERY * STEP_S:
            store.consolidate()
            last_sleep = clock[0]
        if ev["type"] == "appt":
            if condition == "c":
                store.write(ev["key"], ev["text"])
            elif condition == "a_goal":
                ap = fallback_appraisal(ev["text"], clock[0])
                store.write(ev["text"], key=ev["key"], valence=0.0, arousal=-0.2,
                            goal_relevance=ap.goal_relevance, event_time=ap.event_epoch)
            else:
                store.write(ev["text"], key=ev["key"], valence=0.0, arousal=-0.2)
        else:
            if condition == "c":
                store.write(ev["text"], ev["text"])
            else:
                store.write(ev["text"], valence=random.Random(len(ev["text"])).uniform(-.1, .1), arousal=-0.2)
        if after_stream is None and clock[0] >= t0 + 3 * 86400:
            after_stream = sum(probe(a["key"], a["text"]) for a in appts if a["when"] > clock[0])
            after_total = sum(1 for a in appts if a["when"] > clock[0])
    for tp, key, text in due:                                  # events after the last chit-chat line
        clock[0] = max(clock[0], tp)
        hits.append(probe(key, text))
    out = {"on_time": 100.0 * sum(hits) / max(1, len(hits)), "day3": 100.0 * (after_stream or 0) / max(1, after_total),
           "appts": len(appts)}
    if condition != "c":
        out["evicted"] = store.stats["evicted"]
        out["forgotten"] = store.stats["forgotten"]
        out["stored"] = len(store)
    else:
        out["evicted"], out["forgotten"], out["stored"] = len(events) - len(store), 0, len(store)
    return out


FUT_CONDITIONS = ("a_goal", "a_plain", "b", "c")
FUT_NAMES = {"a_goal": "(a) +goal relevance", "a_plain": "(a) emotion only", "b": "(b) flat, no harden",
             "c": "(c) FIFO recency"}


def future_section(embedder):
    res = {c: [run_future(c, s, embedder) for s in FUT_SEEDS] for c in FUT_CONDITIONS}
    n = res["a_goal"][0]["appts"]
    print(f"\nScenario 2: {n} flat-toned appointments (valence 0, no surprise) said ONCE in the first 2 days of a "
          f"{FUT_DAYS}-day stream of {FUT_DAYS * 24 * 3600 // FUT_STEP_S} chit-chat lines, capacity {CAPACITY}.")
    print("Each falls 2-6 days after it was said. Seeds " + str(FUT_SEEDS) + ". Mean (min-max).\n")
    col, width = 22, 44
    print(f"{'':{width}}" + "".join(f"{FUT_NAMES[c]:>{col}}" for c in FUT_CONDITIONS))
    print("-" * (width + col * len(FUT_CONDITIONS)))
    for key, label in (("on_time", "Recalled 3 h before the event (%)"),
                       ("day3", "Still recalled at end of day 3, event ahead (%)"),
                       ("stored", "Items stored at end"), ("evicted", "Evicted for capacity"),
                       ("forgotten", "Forgotten by decay")):
        cells = []
        for c in FUT_CONDITIONS:
            vals = [r[key] for r in res[c]]
            cells.append(f"{'%.0f' % np.mean(vals)} ({'%.0f' % min(vals)}-{'%.0f' % max(vals)})".rjust(col))
        print(f"{label:{width}}" + "".join(cells))
    print("-" * (width + col * len(FUT_CONDITIONS)))
    print("(a)+goal gets goal_relevance 0.5 and the event time from the no-LLM fallback appraisal (the cheap")
    print("date parser), i.e. the weakest appraisal there is. Same stream, capacity and embedder for all rows.\n")


def main():
    embedder = HashingEmbedder()
    t0 = time.time()
    results = {c: [] for c in CONDITIONS}
    n_events = 0
    for seed in SEEDS:
        events, facts = build_stream(seed)
        n_events = len(events)
        for c in CONDITIONS:
            results[c].append(run(c, events, facts, embedder))

    print(f"\nPlastic memory benchmark: {n_events} events per stream (~{n_events * STEP_S / 86400:.1f} simulated days), "
          f"capacity {CAPACITY}, seeds {SEEDS}. Mean (min-max) over seeds.\n")
    width = 40
    col = 24
    print(f"{'':{width}}" + "".join(f"{NAMES[c]:>{col}}" for c in CONDITIONS))
    print("-" * (width + col * len(CONDITIONS)))
    for key, label in ROWS:
        cells = []
        for c in CONDITIONS:
            vals = [r.get(key, 0.0) for r in results[c]]
            fmt = "{:.2f}" if key == "secs" else "{:.0f}"
            cell = f"{fmt.format(np.mean(vals))} ({fmt.format(min(vals))}-{fmt.format(max(vals))})"
            cells.append(f"{cell:>{col}}")
        print(f"{label:{width}}" + "".join(cells))
    print("-" * (width + col * len(CONDITIONS)))
    print("Retained = top-1 recall by key returns the right value at the end of the stream. Rewrites had no")
    print("affect or surprise label. The oracle resolver answers from ground truth (an upper bound for the")
    print("LLM resolver path); the fallback row uses no LLM. Same stream and capacity for all.")
    print(f"Total benchmark time: {time.time() - t0:.1f}s\n")
    print("Before this change (commit 498cd88: valence-only salience, word-overlap contradictions):\n")
    print(PRE_FIX + "\n")
    future_section(embedder)


if __name__ == "__main__":
    main()
