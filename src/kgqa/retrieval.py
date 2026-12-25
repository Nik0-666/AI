"""TF-IDF retrieval over training questions with positive/negative evidence.

The retriever never sees the test answers.  Each memory item carries the set of
gold relation sequences derived from the public training split only.  For a
candidate sequence we compute a retrieval support score (positive neighbours)
and a contrast score (positive minus negative evidence).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]+\]", " <entity> ", text.lower())
    return _TOKEN_RE.findall(text)


def ngram_features(text: str) -> Counter:
    toks = tokenize(text)
    feats: Counter = Counter(toks)
    for i in range(len(toks) - 1):
        feats[toks[i] + "_" + toks[i + 1]] += 1
    return feats


@dataclass
class Neighbor:
    index: int
    similarity: float
    gold_sequences: frozenset[tuple[str, str]]


class TfidfRetriever:
    def __init__(self, docs: list[dict], *, use_bigrams: bool = True):
        self.docs = docs
        self.use_bigrams = use_bigrams
        n = len(docs)
        self.n = n
        df: Counter = Counter()
        raw_counts: list[Counter] = []
        for d in docs:
            feats = ngram_features(d["question"]) if use_bigrams else Counter(tokenize(d["question"]))
            raw_counts.append(feats)
            df.update(feats.keys())
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors: list[dict[str, float]] = []
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, counts in enumerate(raw_counts):
            vec = {}
            norm2 = 0.0
            for t, tf in counts.items():
                w = (1.0 + math.log(tf)) * self.idf.get(t, 0.0)
                if w:
                    vec[t] = w
                    norm2 += w * w
            norm = math.sqrt(norm2) or 1.0
            vec = {t: w / norm for t, w in vec.items()}
            self.vectors.append(vec)
            for t, w in vec.items():
                self.postings[t].append((idx, w))
        self.gold = [frozenset(d["gold_sequences"]) for d in docs]

    def query_vector(self, text: str) -> dict[str, float]:
        feats = ngram_features(text) if self.use_bigrams else Counter(tokenize(text))
        vec = {}
        norm2 = 0.0
        for t, tf in feats.items():
            if t not in self.idf:
                continue
            w = (1.0 + math.log(tf)) * self.idf[t]
            vec[t] = w
            norm2 += w * w
        norm = math.sqrt(norm2) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def retrieve(self, question: str, k: int = 12) -> list[Neighbor]:
        qv = self.query_vector(question)
        scores: dict[int, float] = defaultdict(float)
        for t, qw in qv.items():
            for idx, dw in self.postings.get(t, ()):
                scores[idx] += qw * dw
        top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Neighbor(i, float(s), self.gold[i]) for i, s in top]

    def evidence(self, neighbors: list[Neighbor], sequence: tuple[str, str]) -> dict[str, float]:
        """Positive and negative retrieval evidence for a candidate sequence."""
        total = sum(n.similarity for n in neighbors)
        if total <= 0:
            return {"retrieval_pos": 0.0, "retrieval_neg": 0.0, "retrieval_contrast": 0.0}
        pos = sum(n.similarity for n in neighbors if sequence in n.gold_sequences)
        neg = total - pos
        return {
            "retrieval_pos": pos / total,
            "retrieval_neg": neg / total,
            "retrieval_contrast": (pos - neg) / total,
        }
