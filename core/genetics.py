"""
A small genetic-algorithm toolkit shared by the memory pyramid's REM dreams (DreamChromosome /
GeneticDreamEngine in memory/memory_pyramid.py) and the evolution of Kaki's drive parameters
(emotion/drive_evolution.py).

    chrom = BoundedChromosome([0.2, 0.7], bounds=[(0, 1), (0, 1)])
    child = chrom.crossover(other)       # gene-wise pick + small jitter, clamped to bounds
    child.mutate(0.15)                   # sigma=None: re-draw the gene uniformly (REM spike)
    child.mutate(0.3, sigma=0.1)         # sigma: gaussian step, a fraction of each gene's range
    best_fitness, best = evolve(population, fitness, generations=15)

Genes are plain floats inside fixed bounds. A chromosome never holds anything else, so whatever
evolves can only ever be a number inside a range that the code set.
"""

import random as _random
from typing import Callable, List, Optional, Sequence, Tuple

Bounds = Sequence[Tuple[float, float]]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class BoundedChromosome:
    """A fixed-length list of float genes, each kept inside its (low, high) bounds."""

    def __init__(self, genes: Optional[List[float]] = None, bounds: Bounds = (), rng=None):
        self.rng = rng or _random
        self.bounds = [tuple(map(float, b)) for b in bounds]
        if genes:
            if self.bounds and len(genes) != len(self.bounds):
                raise ValueError(f"expected {len(self.bounds)} genes, got {len(genes)}")
            if not self.bounds:
                self.bounds = [(0.0, 1.0)] * len(genes)
            self.genes = [_clamp(float(g), lo, hi) for g, (lo, hi) in zip(genes, self.bounds)]
        else:
            self.genes = [self.rng.uniform(lo, hi) for lo, hi in self.bounds]

    def _spawn(self, genes: List[float]) -> "BoundedChromosome":
        return type(self)(genes, rng=self.rng) if type(self) is not BoundedChromosome else \
            BoundedChromosome(genes, self.bounds, rng=self.rng)

    def mutate(self, mutation_rate: float = 0.15, sigma: Optional[float] = None):
        """Each gene mutates with probability `mutation_rate`: re-drawn uniformly (sigma=None), or
        moved by a gaussian step of sigma x its range. Always clamped back into bounds."""
        for i, (lo, hi) in enumerate(self.bounds):
            if self.rng.random() < mutation_rate:
                if sigma is None:
                    self.genes[i] = self.rng.uniform(lo, hi)
                else:
                    self.genes[i] = _clamp(self.genes[i] + self.rng.gauss(0.0, sigma * (hi - lo)), lo, hi)

    def crossover(self, other: "BoundedChromosome", jitter: float = 0.1) -> "BoundedChromosome":
        """Gene-wise pick from either parent plus uniform jitter (a fraction of the gene's range)."""
        child = []
        for g1, g2, (lo, hi) in zip(self.genes, other.genes, self.bounds):
            inherited = g1 if self.rng.random() > 0.5 else g2
            child.append(_clamp(inherited + self.rng.uniform(-jitter, jitter) * (hi - lo), lo, hi))
        return self._spawn(child)


def breed(survivors: List[BoundedChromosome], size: int, rng=None, mutation_rate: float = 0.15,
          sigma: Optional[float] = None, jitter: float = 0.1) -> List[BoundedChromosome]:
    """Survivors carry over unchanged (elitism); the rest are mutated crossovers of random survivors."""
    rng = rng or _random
    next_gen = list(survivors)
    while len(next_gen) < size:
        p1, p2 = rng.choice(survivors), rng.choice(survivors)
        child = p1.crossover(p2, jitter=jitter)
        child.mutate(mutation_rate, sigma=sigma)
        next_gen.append(child)
    return next_gen


def evolve(population: List[BoundedChromosome], fitness: Callable[[BoundedChromosome], float],
           generations: int, survivor_frac: float = 0.3, stop_at: Optional[float] = None, rng=None,
           mutation_rate: float = 0.15, sigma: Optional[float] = None) -> Tuple[float, BoundedChromosome]:
    """
    Classic generational GA: score, keep the top `survivor_frac`, refill by crossover + mutation.
    Stops early once the best fitness exceeds `stop_at`. -> (best fitness, best chromosome) of the
    last generation that was scored.
    """
    size = len(population)
    scored = []
    for _ in range(generations):
        scored = sorted(((fitness(c), c) for c in population), key=lambda x: x[0], reverse=True)
        if stop_at is not None and scored[0][0] > stop_at:
            break
        survivors = [c for _, c in scored[:max(1, int(size * survivor_frac))]]
        population = breed(survivors, size, rng=rng, mutation_rate=mutation_rate, sigma=sigma)
    if not scored:
        scored = sorted(((fitness(c), c) for c in population), key=lambda x: x[0], reverse=True)
    return scored[0]
