"""Real-coded genetic algorithm for path-reranking weights.

The GA only sees development data.  Candidate pools are generated once (A* +
MCTS under LLM guidance), then a small population searches for weights that
maximise exact answer-set accuracy plus a small F1 tie-breaker.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .features import Candidate
from .search import FEATURES, dot

Bounds = tuple[float, float]


@dataclass
class EvalResult:
    exact: int
    total: int
    f1: float
    fitness: float


def pick(cands: list[Candidate], weights: list[float] | tuple[float, ...]) -> Candidate:
    return max(cands, key=lambda c: (dot(c.features, weights), c.support, c.seq))


def evaluate_weights(
    pools: list[list[Candidate]],
    answer_sets: list[set[str]],
    indices: list[int],
    weights: list[float] | tuple[float, ...],
) -> EvalResult:
    exact = 0
    f1 = 0.0
    for i in indices:
        c = pick(pools[i], weights)
        gold = answer_sets[i]
        if set(c.answer_set) == gold:
            exact += 1
        inter = len(set(c.answer_set) & gold)
        denom = len(c.answer_set) + len(gold)
        f1 += 2 * inter / denom if denom else 0.0
    n = len(indices)
    acc = exact / n if n else 0.0
    macro_f1 = f1 / n if n else 0.0
    return EvalResult(exact, n, macro_f1, acc + 0.15 * macro_f1)


def _tournament(rng: random.Random, scored: list[tuple[float, list[float]]], k: int = 3) -> list[float]:
    return max(rng.sample(scored, k), key=lambda x: x[0])[1]


def optimize(
    pools: list[list[Candidate]],
    answer_sets: list[set[str]],
    train_idx: list[int],
    val_idx: list[int],
    *,
    seed: int = 1,
    population_size: int = 40,
    generations: int = 50,
    bounds: Bounds = (0.0, 2.5),
    mcts_prior_weights: list[float] | None = None,
    feature_mask: list[bool] | None = None,
) -> dict:
    """Return the best-on-validation individual and per-generation history.

    Initial population includes two transparent heuristic seeds so the GA is
    never worse than a hand-designed starting point on the training split.
    """
    rng = random.Random(seed)
    mask = feature_mask or [True] * len(FEATURES)
    lo, hi = bounds

    def clamp(w: list[float]) -> list[float]:
        return [max(lo, min(hi, x)) if mask[j] else 0.0 for j, x in enumerate(w)]

    seeds = [
        [0.3, 0.7, 0.15, 1.2, 0.3, 0.1],
        [0.6, 0.9, 0.1, 0.0, 0.0, 0.1],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]
    pop = [clamp(s) for s in seeds]
    while len(pop) < population_size:
        pop.append(clamp([rng.uniform(lo, hi) for _ in FEATURES]))

    history: list[dict] = []
    best_val: tuple[float, dict] | None = None
    for gen in range(generations):
        scored: list[tuple[float, list[float]]] = []
        for w in pop:
            tr = evaluate_weights(pools, answer_sets, train_idx, w)
            scored.append((tr.fitness, w))
        scored.sort(key=lambda x: x[0], reverse=True)
        train_best = evaluate_weights(pools, answer_sets, train_idx, scored[0][1])
        val_best = evaluate_weights(pools, answer_sets, val_idx, scored[0][1])
        rec = {
            "generation": gen,
            "train_exact": train_best.exact,
            "train_fitness": round(train_best.fitness, 6),
            "val_exact": val_best.exact,
            "val_f1": round(val_best.f1, 6),
            "best_weights": [round(x, 6) for x in scored[0][1]],
        }
        history.append(rec)
        if best_val is None or val_best.fitness > best_val[0]:
            best_val = (
                val_best.fitness,
                {
                    "weights": [round(x, 6) for x in scored[0][1]],
                    "val_exact": val_best.exact,
                    "val_total": val_best.total,
                    "val_f1": round(val_best.f1, 6),
                    "train_exact": train_best.exact,
                    "train_total": train_best.total,
                    "train_f1": round(train_best.f1, 6),
                    "generation": gen,
                },
            )
        # Elitism plus tournament selection and blend crossover.
        new_pop = [x[1][:] for x in scored[:2]]
        while len(new_pop) < population_size:
            a = _tournament(rng, scored)
            b = _tournament(rng, scored)
            alpha = rng.uniform(-0.1, 0.6)
            child = [alpha * x + (1 - alpha) * y for x, y in zip(a, b)]
            child = [g + rng.gauss(0.0, 0.15) if rng.random() < 0.25 else g for g in child]
            new_pop.append(clamp(child))
        pop = new_pop
    assert best_val is not None
    return {
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "bounds": list(bounds),
        "feature_mask": mask,
        "best": best_val[1],
        "history": history,
    }
