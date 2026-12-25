"""Breadth-first enumeration, A*-style heuristic search and lightweight MCTS.

The search space is a two-level tree of *relation-action prefixes*.  A terminal
prefix (a1, a2) stands for all concrete knowledge-graph paths
topic --a1--> mid --a2--> answer.  This macro-state formulation keeps a
course-scale experiment reproducible while still letting us measure how many
KG paths are instantiated.
"""
from __future__ import annotations

import heapq
import hashlib
import math
import random
from dataclasses import dataclass, field

from .features import Candidate

FEATURES = ["llm_exact", "llm_action", "lexical", "retrieval_pos", "retrieval_contrast", "log_support"]


def stable_seed(text: str) -> int:
    """Deterministic seed across Python processes (built-in hash is salted)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 99991


def dot(features: dict[str, float], weights: list[float] | tuple[float, ...]) -> float:
    return sum(w * features.get(f, 0.0) for w, f in zip(weights, FEATURES))


def normalize_weights(weights: list[float]) -> list[float]:
    s = sum(max(0.0, w) for w in weights)
    if s <= 0:
        return [1.0 / len(weights)] * len(weights)
    return [max(0.0, w) / s for w in weights]


def action_priors(candidates: list[Candidate], mode: str) -> dict[str, float]:
    """Action-level heuristic derived from candidate-level evidence."""
    if not candidates:
        return {}
    actions = sorted({a for c in candidates for a in c.seq})
    out: dict[str, float] = {}
    for a in actions:
        cs = [c for c in candidates if a in c.seq]
        llm = max(c.features["llm_action"] for c in cs)
        llm_exact = max(c.features["llm_exact"] for c in cs)
        lex = max(c.features["lexical"] for c in cs)
        retr = max(c.features["retrieval_pos"] for c in cs)
        contrast = max(c.features["retrieval_contrast"] for c in cs)
        if mode == "lexical":
            p = lex
        elif mode == "llm":
            p = 0.8 * llm + 0.2 * lex
        elif mode == "llm_exact":
            p = 0.65 * max(llm_exact, llm) + 0.15 * llm + 0.2 * lex
        elif mode == "hybrid":
            # Search guidance combines LLM semantics and contrastive retrieval.
            p = 0.45 * llm + 0.40 * retr + 0.05 * contrast + 0.10 * lex
        else:
            raise ValueError(mode)
        out[a] = min(1.0, max(0.0, p))
    return out


@dataclass
class SearchResult:
    algorithm: str
    sequences: set[tuple[str, str]]
    stats: dict = field(default_factory=dict)


def bfs(candidates: list[Candidate]) -> SearchResult:
    seqs = {c.seq for c in candidates}
    return SearchResult(
        "bfs",
        seqs,
        {
            "expanded_states": len(seqs),
            "generated_terminals": len(seqs),
            "examined_paths": sum(c.support for c in candidates),
            "unique_sequences": len(seqs),
        },
    )


def astar(
    candidates: list[Candidate],
    priors: dict[str, float],
    *,
    branch_root: int = 4,
    branch_leaf: int = 4,
) -> SearchResult:
    """A*-style best-first search on relation-prefix macro states.

    f(prefix) = g + h, where the semantic edge cost is 1 - action_prior and h
    is the remaining depth times the cheapest possible next semantic step.
    Since action priors are learned/guided scores, this is not guaranteed
    admissible; the paper calls it A*-style rather than optimal A*.
    """
    by_root: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_root.setdefault(c.seq[0], []).append(c)
    child_actions: dict[tuple[str, ...], list[str]] = {}
    child_actions[()] = sorted(by_root, key=lambda a: (-priors.get(a, 0.0), a))[:branch_root]
    for a1, cs in by_root.items():
        acts = sorted({c.seq[1] for c in cs}, key=lambda a: (-priors.get(a, 0.0), a))
        child_actions[(a1,)] = acts[:branch_leaf]

    counter = 0
    heap: list[tuple[float, int, tuple[str, ...], float]] = []
    h0 = 2.0 * (1.0 - max((priors.get(a, 0.0) for a in child_actions[()]), default=0.0))
    heapq.heappush(heap, (h0, counter, (), 0.0))
    counter += 1
    popped_internal = 0
    generated_terminals: set[tuple[str, str]] = set()
    seen_prefix: set[tuple[str, ...]] = set()
    while heap:
        f, _, prefix, g = heapq.heappop(heap)
        if prefix in seen_prefix:
            continue
        seen_prefix.add(prefix)
        if len(prefix) == 2:
            generated_terminals.add((prefix[0], prefix[1]))
            continue
        popped_internal += 1
        # At depth 1 only actions with at least one executable candidate are kept.
        legal = child_actions.get(prefix, [])
        if len(prefix) == 1:
            legal = [
                a for a in legal
                if any(c.seq == (prefix[0], a) for c in by_root.get(prefix[0], []))
            ]
        optimistic_next = max((priors.get(a, 0.0) for a in legal), default=0.0)
        for a in legal:
            ng = g + (1.0 - priors.get(a, 0.0))
            nprefix = prefix + (a,)
            remaining = 2 - len(nprefix)
            nh = remaining * (1.0 - optimistic_next)
            heapq.heappush(heap, (ng + nh, counter, nprefix, ng))
            counter += 1
    terminal_candidates = [c for c in candidates if c.seq in generated_terminals]
    return SearchResult(
        "astar",
        generated_terminals,
        {
            "expanded_states": popped_internal,
            "generated_terminals": len(generated_terminals),
            "examined_paths": sum(c.support for c in terminal_candidates),
            "unique_sequences": len(generated_terminals),
        },
    )


@dataclass
class MCTSNode:
    prefix: tuple[str, ...]
    n: int = 0
    w: float = 0.0
    children: list[tuple[str, ...]] = field(default_factory=list)


def mcts(
    candidates: list[Candidate],
    priors: dict[str, float],
    score_fn,
    *,
    simulations: int = 32,
    c_puct: float = 1.25,
    seed: int = 12345,
    reward_clip: tuple[float, float] | None = None,
) -> SearchResult:
    """Small PUCT-style MCTS over the same two-level prefix tree.

    Each simulation samples a path through the relation-prefix tree.  The
    terminal reward is the normalised semantic/structural score of that
    relation sequence.  MCTS explores branches that A*'s beam may prune.
    """
    rng = random.Random(seed)
    by_root: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_root.setdefault(c.seq[0], []).append(c)
    # legal children for every reachable prefix
    child_actions: dict[tuple[str, ...], list[str]] = {(): sorted(by_root)}
    for a1, cs in by_root.items():
        child_actions.setdefault((a1,), sorted({c.seq[1] for c in cs}))
    c_by_seq = {c.seq: c for c in candidates}
    raw = {c.seq: float(score_fn(c)) for c in candidates}
    if reward_clip is None:
        lo, hi = min(raw.values()), max(raw.values())
        span = hi - lo
    else:
        lo, hi = reward_clip
        span = hi - lo
    if span <= 1e-12:
        norm = {s: 0.5 for s in raw}
    else:
        norm = {s: max(0.0, min(1.0, (v - lo) / span)) for s, v in raw.items()}

    all_prefixes = set(child_actions) | {c.seq for c in candidates}
    nodes: dict[tuple[str, ...], MCTSNode] = {pref: MCTSNode(pref) for pref in all_prefixes}

    def prior_distribution(prefix: tuple[str, ...]) -> dict[str, float]:
        acts = child_actions.get(prefix, [])
        vals = {a: max(0.01, priors.get(a, 0.01)) for a in acts}
        z = sum(vals.values()) or 1.0
        return {a: v / z for a, v in vals.items()}

    visits = 0
    for _ in range(simulations):
        prefix: tuple[str, ...] = ()
        while len(prefix) < 2:
            node = nodes[prefix]
            acts = child_actions.get(prefix, [])
            if not acts:
                break
            dist = prior_distribution(prefix)
            unexplored = [a for a in acts if nodes[prefix + (a,)].n == 0]
            if unexplored:
                # optimistically try high-prior unexplored actions first
                a = max(unexplored, key=lambda x: (dist[x], -rng.random()))
            else:
                denom = 1.0 + node.n
                best_val = -1e18
                best_a = None
                for a in acts:
                    ch = nodes[prefix + (a,)]
                    q = ch.w / ch.n if ch.n else 0.0
                    u = c_puct * dist[a] * math.sqrt(max(1, node.n)) / (1.0 + ch.n)
                    val = q + u + rng.random() * 1e-9
                    if val > best_val:
                        best_val, best_a = val, a
                a = best_a
            prefix = prefix + (a,)
        if len(prefix) != 2 or prefix not in norm:
            continue
        visits += 1
        reward = norm[prefix]
        for i in range(1, len(prefix) + 1):
            nd = nodes[prefix[:i]]
            nd.n += 1
            nd.w += reward
    visited_terminals = {p for p in nodes if len(p) == 2 and nodes[p].n > 0}
    term_rows = sorted(
        ((p, nodes[p].n, nodes[p].w / nodes[p].n) for p in visited_terminals),
        key=lambda x: (-x[1], -x[2], x[0]),
    )
    return SearchResult(
        "mcts",
        set(visited_terminals),
        {
            "expanded_states": visits,
            "generated_terminals": len(visited_terminals),
            "examined_paths": sum(c_by_seq[s].support for s in visited_terminals),
            "unique_sequences": len(visited_terminals),
            "terminal_visits": {f"{a}>{b}": n for (a, b), n, _ in term_rows},
        },
    )
