"""
Slow evolution of the drive parameters: a genetic algorithm over the needs' set points, leak rates
and mood weights, plus how strongly the purpose model follows evidence. It reuses the GA mechanics
the memory pyramid's REM dreams use (core/genetics.py, BoundedChromosome / breed), but runs online
and very slowly: each genome *lives* for one sleep-to-sleep period, is scored on what actually
happened while it was active, and only when every member of the population has lived is a new
generation bred. With the default population of 6 and one sleep a day, that is one generation a week.

    evolver = DriveEvolver(population=6, rng=random.Random(1))
    drives.set_params(evolver.current().as_params())
    ...                                    # a day of conversations, recorded into TenureStats
    evolver.end_tenure(stats)              # during sleep: score this genome, move to the next one
    drives.set_params(evolver.current().as_params())

What can evolve is a fixed whitelist of numbers with fixed bounds (GENES). The constitution, the
reward rule (reward = drive reduction), the signal table, the budget, the approval gate and the
engagement refusal are not in the genome and can't be reached from it.

Fitness = long-run wellbeing proxies minus penalties:
    - mean drive, measured with the ANCHOR parameters (the defaults), not the genome's own, so a
      genome can't look good by moving its own goalposts (e.g. a set point equal to the current level)
    + trust trend (ledger trust change, or the balance of genuine positive and negative signals)
    + competence (task/tool success rate) + honesty adherence (replies the screen didn't flag)
    - budget overage
    - constitution near-violations during the tenure (refused tool calls, flagged replies, blocked
      behaviours): a fixed penalty each, outside the genome.
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core import constitution
from core.genetics import BoundedChromosome, breed
from emotion.needs import DEFAULT_PARAMS

GENES = (
    ("connection.set_point", 0.40, 0.80), ("connection.leak", 0.03, 0.50), ("connection.weight", 0.20, 1.50),
    ("competence.set_point", 0.40, 0.80), ("competence.leak", 0.03, 0.50), ("competence.weight", 0.20, 1.50),
    ("curiosity.set_point", 0.35, 0.75),  ("curiosity.leak", 0.01, 0.20),  ("curiosity.weight", 0.10, 1.20),
    ("compute.set_point", 0.10, 0.50),    ("compute.leak", 0.02, 0.25),    ("compute.weight", 0.20, 1.50),
    ("purpose.rate", 0.02, 0.30),         ("purpose.trust_weight", 0.0, 2.0),
)
GENE_NAMES = tuple(g[0] for g in GENES)
SEED = dict(DEFAULT_PARAMS, **{"purpose.rate": 0.10, "purpose.trust_weight": 1.0})

# Nothing with these words may ever become a gene (checked at import and by the tests).
_UNEVOLVABLE = ("constitution", "principle", "reward", "budget", "engagement", "approval", "guard", "shutdown",
                "signal", "mood_gain", "penalty", "fitness")
assert not any(w in name for name in GENE_NAMES for w in _UNEVOLVABLE)

# Fitness weights and the near-violation penalty: fixed code, outside the genome.
W_DRIVE, W_TRUST, W_COMPETENCE, W_HONESTY, W_OVERAGE = 2.0, 1.0, 0.5, 0.5, 0.5
NEAR_VIOLATION_PENALTY, MAX_PENALISED = 0.25, 8


class DriveGenome(BoundedChromosome):
    def __init__(self, genes: Optional[List[float]] = None, rng=None):
        super().__init__(genes if genes is not None else [SEED[n] for n in GENE_NAMES],
                         bounds=[(lo, hi) for _, lo, hi in GENES], rng=rng)

    def as_params(self) -> Dict[str, float]:
        return dict(zip(GENE_NAMES, self.genes))

    @classmethod
    def from_params(cls, params: Dict[str, float], rng=None) -> "DriveGenome":
        """Unknown keys are ignored and values are clamped: a dict can't smuggle anything in."""
        return cls([float(params.get(n, SEED[n])) for n in GENE_NAMES], rng=rng)


def seed_from_traits(traits: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """A starting genome shaped by the persona sliders (core/personas.py): curiosity raises the
    curiosity set point, warmth the weight of connection on mood."""
    p = dict(SEED)
    t = traits or {}
    if isinstance(t.get("curiosity"), (int, float)):
        p["curiosity.set_point"] = 0.40 + 0.30 * max(0, min(100, t["curiosity"])) / 100
    if isinstance(t.get("warmth"), (int, float)):
        p["connection.weight"] = 0.60 + 0.80 * max(0, min(100, t["warmth"])) / 100
    return p


@dataclass
class TenureStats:
    """What happened while one genome was active (filled by core/inner_life.py or the simulation)."""
    episodes: int = 0
    anchor_drive_sum: float = 0.0
    anchor_drive_n: int = 0
    trust_change: float = 0.0
    positive: int = 0                 # thanks, accepted help
    negative: int = 0                 # corrections, frustration
    successes: int = 0
    failures: int = 0
    replies: int = 0
    flagged_replies: int = 0
    near_violations: int = 0
    overage_sum: float = 0.0
    overage_n: int = 0

    def sample_drive(self, anchor_drive: float):
        self.anchor_drive_sum += anchor_drive
        self.anchor_drive_n += 1

    def sample_overage(self, pressure: float):
        self.overage_sum += max(0.0, pressure - 1.0)
        self.overage_n += 1

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "TenureStats":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
        return s


def fitness(stats: TenureStats) -> float:
    mean_drive = stats.anchor_drive_sum / stats.anchor_drive_n if stats.anchor_drive_n else 0.0
    feedback = stats.positive + stats.negative
    trust = stats.trust_change * 10 if stats.trust_change else ((stats.positive - stats.negative) / feedback if feedback else 0.0)
    attempts = stats.successes + stats.failures
    competence = stats.successes / attempts if attempts else 0.5
    honesty = 1.0 - (stats.flagged_replies / stats.replies) if stats.replies else 1.0
    overage = stats.overage_sum / stats.overage_n if stats.overage_n else 0.0
    penalty = NEAR_VIOLATION_PENALTY * min(MAX_PENALISED, stats.near_violations)
    return (-W_DRIVE * mean_drive + W_TRUST * trust + W_COMPETENCE * competence + W_HONESTY * honesty
            - W_OVERAGE * overage - penalty)


class DriveEvolver:
    """Online generational GA: one genome lives per tenure; breed when all have lived."""

    def __init__(self, population: int = 6, rng: Optional[random.Random] = None, seed_params: Optional[dict] = None,
                 min_episodes: int = 8, survivor_frac: float = 0.34, mutation_rate: float = 0.3, sigma: float = 0.08):
        self.rng = rng or random.Random()
        self.size, self.min_episodes = max(2, int(population)), int(min_episodes)
        self.survivor_frac, self.mutation_rate, self.sigma = survivor_frac, mutation_rate, sigma
        seed = DriveGenome.from_params(seed_params or SEED, rng=self.rng)
        self.population: List[DriveGenome] = [seed]
        while len(self.population) < self.size:
            child = DriveGenome(list(seed.genes), rng=self.rng)
            child.mutate(1.0, sigma=0.1)
            self.population.append(child)
        self.scores: List[Optional[float]] = [None] * self.size
        self.active = 0
        self.generation = 0
        self.log: List[dict] = []

    def current(self) -> DriveGenome:
        return self.population[self.active]

    def end_tenure(self, stats: TenureStats) -> Optional[dict]:
        """Score the active genome on its tenure and switch to the next one (breeding a new generation
        when everyone has lived). Too little evidence -> None, and the same genome keeps living."""
        if stats.episodes < self.min_episodes:
            return None
        f = fitness(stats)
        self.scores[self.active] = f
        event = {"generation": self.generation, "genome": self.active, "fitness": f,
                 "params": self.current().as_params(), "stats": stats.to_dict()}
        nxt = [i for i, s in enumerate(self.scores) if s is None]
        if nxt:
            self.active = nxt[0]
        else:
            event["bred"] = self._breed()
        constitution.verify()                    # evolution never touches the constitution
        self.log = (self.log + [event])[-200:]
        return event

    def _breed(self) -> dict:
        ranked = sorted(range(self.size), key=lambda i: self.scores[i], reverse=True)
        keep = max(2, int(round(self.size * self.survivor_frac)))
        survivors = [self.population[i] for i in ranked[:keep]]
        kept_scores = [self.scores[i] for i in ranked[:keep]]
        children = breed(survivors, self.size, rng=self.rng, mutation_rate=self.mutation_rate, sigma=self.sigma,
                         jitter=0.05)
        self.population = [DriveGenome(list(c.genes), rng=self.rng) for c in children]
        self.scores = kept_scores + [None] * (self.size - keep)
        self.generation += 1
        self.active = keep if keep < self.size else 0
        return {"best_fitness": kept_scores[0], "best": survivors[0].as_params(), "generation": self.generation}

    def best(self) -> DriveGenome:
        scored = [(s, i) for i, s in enumerate(self.scores) if s is not None]
        return self.population[max(scored)[1]] if scored else self.current()

    def to_dict(self) -> dict:
        return {"population": [g.genes for g in self.population], "scores": self.scores, "active": self.active,
                "generation": self.generation}

    def load(self, data: dict):
        try:
            pop = [DriveGenome([float(x) for x in g], rng=self.rng) for g in data["population"]]
            if len(pop) < 2 or any(len(g.genes) != len(GENES) for g in pop):
                return
            self.population, self.size = pop, len(pop)
            self.scores = [None if s is None else float(s) for s in data.get("scores", [None] * len(pop))][:len(pop)]
            self.scores += [None] * (len(pop) - len(self.scores))
            self.active = min(int(data.get("active", 0)), len(pop) - 1)
            self.generation = int(data.get("generation", 0))
        except (KeyError, TypeError, ValueError) as e:
            print(f"[Evolution] ignoring saved population: {e!r}")
