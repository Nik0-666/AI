"""Candidate relation-sequence features used by all search variants."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from .data import ACTIONS, ACTION_CODES, Graph, gold_sequences, sequence_support
from .retrieval import TfidfRetriever

LEXICON: dict[str, tuple[str, ...]] = {
    "starred_actors": (
        "star", "stars", "starred", "starring", "actor", "actors", "actress",
        "actresses", "acted", "acting", "cast", "appeared", "appears", "appear",
        "co-star", "costar", "together",
    ),
    "directed_by": ("direct", "directed", "directing", "director", "directors"),
    "written_by": (
        "write", "wrote", "written", "writing", "writer", "writers", "screenwriter",
        "screenwriters", "screenplay", "script", "scripts",
    ),
    "has_genre": ("genre", "genres", "type", "types", "kind", "kinds"),
    "has_tags": ("tag", "tags", "tagged", "keyword", "keywords", "theme", "themes"),
    "release_year": ("year", "years", "when", "release", "released", "date", "dates"),
    "in_language": ("language", "languages", "spoken", "speak"),
}


def lexical_action_scores(question: str) -> dict[str, float]:
    """A deliberately simple, non-LLM lexical heuristic (direction is ignored)."""
    text = re.sub(r"\[[^\]]+\]", " ", question.lower())
    words = set(re.findall(r"[a-z]+(?:-[a-z]+)?", text))
    base_scores: dict[str, float] = {}
    for rel, keys in LEXICON.items():
        base_scores[rel] = 1.0 if any(k in words for k in keys) else 0.0
    return {a: base_scores[ACTIONS[a][0]] for a in ACTION_CODES}


def chain_features(chains: list[tuple[str, str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    """Return LLM exact-chain score and max action scores from parsed chains."""
    exact: dict[tuple[str, str], float] = {}
    for a, b, s in chains:
        exact[(a, b)] = max(exact.get((a, b), 0.0), float(s))
    act: dict[str, float] = {a: 0.0 for a in ACTION_CODES}
    for a, b, s in chains:
        act[a] = max(act[a], float(s))
        act[b] = max(act[b], float(s))
    return {f"{a}>{b}": s for (a, b), s in exact.items()}, act


def load_guidance(sample_name: str) -> dict[str, dict]:
    path = None
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    path = root / "cache" / "guidance" / f"{sample_name}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


@dataclass
class Candidate:
    seq: tuple[str, str]
    support: int
    answer_set: frozenset[str]
    features: dict[str, float]

    def get(self, name: str) -> float:
        return self.features[name]


def build_candidates(
    graph: Graph,
    sample: dict,
    guidance: dict | None,
    retriever: TfidfRetriever | None,
    *,
    retrieval_k: int = 12,
) -> list[Candidate]:
    q = sample["question"]
    topic = sample["topic"]
    lex = lexical_action_scores(q)
    fvexact, fvact = ({}, {a: 0.0 for a in ACTION_CODES})
    if guidance:
        fvexact, fvact = chain_features([(a, b, s) for a, b, s in guidance.get("chains", [])])

    nbs = retriever.retrieve(q, k=retrieval_k) if retriever is not None else []
    supports = sequence_support(graph, sample)
    candidates: list[Candidate] = []
    for seq, support in supports.items():
        a, b = seq
        # paths/answers for this relation sequence
        ends: set[str] = set()
        for mid in graph.action_neighbors(topic, a):
            ends.update(graph.action_neighbors(mid, b))
        ends.discard(topic)  # co-actor/co-writer cycles return the topic itself
        exact = fvexact.get(f"{a}>{b}", 0.0)
        actmean = 0.5 * (fvact.get(a, 0.0) + fvact.get(b, 0.0))
        feats = {
            "llm_exact": float(exact),
            "llm_action": float(actmean),
            "lexical": 0.5 * (lex.get(a, 0.0) + lex.get(b, 0.0)),
            "retrieval_pos": 0.0,
            "retrieval_contrast": 0.0,
            "log_support": math.log1p(support),
        }
        if nbs:
            ev = retriever.evidence(nbs, seq)
            feats["retrieval_pos"] = ev["retrieval_pos"]
            feats["retrieval_contrast"] = ev["retrieval_contrast"]
        candidates.append(Candidate(seq, support, frozenset(ends), feats))
    return candidates


def build_candidates_for_samples(
    graph: Graph,
    samples: list[dict],
    guidance: dict[str, dict] | None,
    retriever: TfidfRetriever | None,
) -> list[dict]:
    """Return list of {id, question, topic, answers, candidates, gold...} as dicts."""
    out = []
    for s in samples:
        cs = build_candidates(graph, s, (guidance or {}).get(s["id"]), retriever)
        gold_ans = set(s["answers"])
        out.append(
            {
                "id": s["id"],
                "question": s["question"],
                "topic": s["topic"],
                "answers": s["answers"],
                "gold_sequences": sorted([list(x) for x in gold_sequences(graph, s)]),
                "candidates": [
                    {
                        "seq": list(c.seq),
                        "support": c.support,
                        "answer_set": sorted(c.answer_set),
                        "features": c.features,
                    }
                    for c in cs
                ],
                "_gold_set": gold_ans,
            }
        )
    return out
