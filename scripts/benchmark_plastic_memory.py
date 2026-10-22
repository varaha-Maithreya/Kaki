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


if __name__ == "__main__":
    main()
