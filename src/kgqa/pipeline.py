"""Frozen inference pipeline and shared evaluation helpers.

Final configuration (chosen on development data only):
* retrieval memory: 400 training questions, TF-IDF bigrams
* search prior: LLM chain guidance (0.8 * llm_action + 0.2 * lexical)
* A*: branch_root=2, branch_leaf=2
* MCTS: 3 PUCT simulations, reward from the initial LLM/no-retrieval weights
* reranker: GA weights learned on 300 dev questions, selected on 100 dev
* calibration: temperature scaling fitted on 100 held-out dev questions
* abstention threshold: 0.85
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .data import Graph, gold_sequences, load_graph, load_samples
from .features import Candidate, build_candidates, load_guidance
from .ga import pick
from .retrieval import TfidfRetriever
from .search import astar, action_priors, dot, mcts, stable_seed

ROOT = Path(__file__).resolve().parents[2]

FINAL_WEIGHTS = [0.196178, 1.690483, 2.351557, 1.323692, 0.946966, 0.395976]
INITIAL_WEIGHTS = [0.6, 0.9, 0.1, 0.0, 0.0, 0.1]
INITIAL_HYBRID_WEIGHTS = [0.3, 0.7, 0.15, 1.2, 0.3, 0.1]
LEXICAL_BASELINE_WEIGHTS = [0.0, 0.0, 1.0, 0.0, 0.0, 0.2]
MCTS_REWARD_WEIGHTS = [0.6, 0.9, 0.1, 0.0, 0.0, 0.1]
MEMORY_SIZE = 400
RETRIEVAL_K = 12
ASTAR_BRANCH = 2
MCTS_SIMULATIONS = 3
MCTS_C_PUCT = 1.25
CALIBRATION_TEMPERATURE = 0.2
ABSTAIN_THRESHOLD = 0.85


@dataclass
class PreparedCase:
    sample: dict
    candidates: list[Candidate]
    guidance: dict | None


@dataclass
class SearchTrace:
    astar: object
    mcts: object | None
    pool: list[Candidate]


def build_retriever(graph: Graph, memory_size: int = MEMORY_SIZE) -> TfidfRetriever:
    memory = load_samples("train_memory")[:memory_size]
    for d in memory:
        d["gold_sequences"] = sorted(gold_sequences(graph, d))
    return TfidfRetriever(memory)


def build_context(samples: list[dict], graph: Graph, retriever: TfidfRetriever, guidance: dict | None = None) -> list[PreparedCase]:
    out = []
    for s in samples:
        g = guidance.get(s["id"]) if guidance else None
        out.append(PreparedCase(s, build_candidates(graph, s, g, retriever), g))
    return out


def search_case(case: PreparedCase, *, branch: int = ASTAR_BRANCH, simulations: int = MCTS_SIMULATIONS) -> SearchTrace:
    cs = case.candidates
    priors = action_priors(cs, "llm")
    a = astar(cs, priors, branch_root=branch, branch_leaf=branch)
    m = None
    seqs = set(a.sequences)
    if simulations > 0:
        m = mcts(
            cs,
            priors,
            lambda c: dot(c.features, MCTS_REWARD_WEIGHTS),
            simulations=simulations,
            c_puct=MCTS_C_PUCT,
            seed=stable_seed(case.sample["id"]),
        )
        seqs |= m.sequences
    pool = [c for c in cs if c.seq in seqs]
    return SearchTrace(a, m, pool)


def temperature_confidence(pool: list[Candidate], weights: list[float], temperature: float) -> tuple[float, float]:
    """Top-1 confidence at the calibrated and raw temperatures."""
    scores = sorted((dot(c.features, weights) for c in pool), reverse=True)
    if not scores:
        return 0.0, 0.0
    m = scores[0]
    def sm(t: float) -> float:
        z = [math.exp((s - m) / t) for s in scores]
        return z[0] / sum(z)
    return sm(temperature), sm(1.0)


def predict_pool(pool: list[Candidate], weights: list[float], *, temperature: float = CALIBRATION_TEMPERATURE, threshold: float = ABSTAIN_THRESHOLD) -> dict:
    c = pick(pool, weights)
    conf, raw_conf = temperature_confidence(pool, weights, temperature)
    return {
        "choice": c,
        "raw_score": dot(c.features, weights),
        "confidence": conf,
        "raw_confidence": raw_conf,
        "abstain": conf < threshold,
    }


def evaluate_predictions(cases: list[PreparedCase], predictions: list[dict], *, gold_graph: Graph | None = None) -> dict:
    exact = 0
    f1 = 0.0
    for case, p in zip(cases, predictions):
        gold = set(case.sample["answers"])
        pred = set(p["choice"].answer_set)
        exact += pred == gold
        inter = len(pred & gold)
        denom = len(pred) + len(gold)
        f1 += 2 * inter / denom if denom else 0.0
    n = len(cases)
    return {"exact": exact, "total": n, "accuracy": exact / n, "macro_f1": f1 / n}
