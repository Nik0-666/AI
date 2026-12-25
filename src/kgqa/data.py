"""MetaQA loading and the 14 relation actions used for two-hop search."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "metaqa"
SAMPLES = ROOT / "data" / "samples"

# action code -> (base relation, inverse?, English gloss)
ACTIONS: dict[str, tuple[str, bool, str]] = {
    "S+": ("starred_actors", False, "movie -> actor(s)"),
    "S-": ("starred_actors", True, "actor -> movies they acted in"),
    "D+": ("directed_by", False, "movie -> director(s)"),
    "D-": ("directed_by", True, "director -> movies they directed"),
    "W+": ("written_by", False, "movie -> writer(s)"),
    "W-": ("written_by", True, "writer -> movies they wrote"),
    "G+": ("has_genre", False, "movie -> genre(s)"),
    "G-": ("has_genre", True, "genre -> movies of that genre"),
    "T+": ("has_tags", False, "movie -> tag(s)"),
    "T-": ("has_tags", True, "tag -> movies with that tag"),
    "Y+": ("release_year", False, "movie -> release year"),
    "Y-": ("release_year", True, "release year -> movies released that year"),
    "L+": ("in_language", False, "movie -> language(s)"),
    "L-": ("in_language", True, "language -> movies in that language"),
}
ACTION_CODES = list(ACTIONS)
_FWD = {rel: a for a, (rel, inv, _) in ACTIONS.items() if not inv}
_REV = {rel: a for a, (rel, inv, _) in ACTIONS.items() if inv}


@dataclass
class Graph:
    adj: dict[str, dict[str, list[str]]]
    entities: set[str]

    def action_neighbors(self, node: str, action: str) -> list[str]:
        return self.adj.get(node, {}).get(action, [])


def load_graph(path: Path | None = None) -> Graph:
    path = path or (META / "kb" / "kb.txt")
    raw: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    entities: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            s, r, o = line.rstrip("\n").split("|")
            entities.add(s)
            entities.add(o)
            if r in _FWD:
                raw[s][_FWD[r]].add(o)
                raw[o][_REV[r]].add(s)
    adj = {e: {a: sorted(ns) for a, ns in d.items()} for e, d in raw.items()}
    return Graph(adj=adj, entities=entities)


def parse_question(sample: dict) -> dict:
    """Return a copy with a clean question (topic entity kept as typed)."""
    out = dict(sample)
    m = re.search(r"\[([^\]]+)\]", sample["question"])
    if not m:
        raise ValueError(f"No bracketed topic entity: {sample['question']!r}")
    out["topic"] = m.group(1)
    out["question_clean"] = sample["question"].replace("[", "").replace("]", "")
    return out


def load_samples(name: str) -> list[dict]:
    path = SAMPLES / f"{name}.jsonl"
    return [parse_question(json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def candidate_sequences(graph: Graph, topic: str) -> list[tuple[str, str]]:
    """All relation sequences (length 2) executable from topic (possibly empty)."""
    if topic not in graph.adj:
        return []
    out = []
    for a1, n1 in graph.adj[topic].items():
        for m in n1:
            for a2 in graph.adj.get(m, {}):
                out.append((a1, a2))
    return sorted(set(out))


def answer_paths(graph: Graph, topic: str, seq: tuple[str, str]) -> list[tuple[str, str, str]]:
    """Instantiated two-hop paths for a relation sequence: (mid, answer, second action)."""
    out = []
    for m in graph.action_neighbors(topic, seq[0]):
        for a in graph.action_neighbors(m, seq[1]):
            out.append((m, a, seq[1]))
    return out


def sequences_to_answers(graph: Graph, topic: str, sequences: set[tuple[str, str]] | list[tuple[str, str]]) -> set[str]:
    ans: set[str] = set()
    for seq in sequences:
        for m in graph.action_neighbors(topic, seq[0]):
            ans.update(graph.action_neighbors(m, seq[1]))
    return ans


def gold_sequences(graph: Graph, sample: dict) -> set[tuple[str, str]]:
    """Relation sequences that connect the topic to at least one gold answer."""
    answers = set(sample["answers"])
    found: set[tuple[str, str]] = set()
    t = sample["topic"]
    for a1, mids in graph.adj.get(t, {}).items():
        for m in mids:
            for a2, ends in graph.adj.get(m, {}).items():
                if any(x in answers for x in ends):
                    found.add((a1, a2))
    return found


def sequence_support(graph: Graph, sample: dict) -> dict[tuple[str, str], int]:
    """Number of concrete two-hop paths for every relation sequence."""
    out: dict[tuple[str, str], int] = {}
    t = sample["topic"]
    for a1, mids in graph.adj.get(t, {}).items():
        for m in mids:
            for a2, ends in graph.adj.get(m, {}).items():
                out[(a1, a2)] = out.get((a1, a2), 0) + len(ends)
    return out
