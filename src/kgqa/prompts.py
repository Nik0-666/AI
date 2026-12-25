"""Prompting for free relation-level semantic guidance (no answer generation)."""
from __future__ import annotations

import json
import re

from .data import ACTIONS, ACTION_CODES

PROMPT_VERSION = "relguide-v1"

SYSTEM_PROMPT = """You are a relation-level semantic guide for TWO-HOP movie knowledge-graph QA. The entity inside [brackets] is the start entity.
Rate each relation action from 0 to 10 for its usefulness as one step of a two-step path starting at that entity to the answer. Direction matters.

Actions (start -> end):
S+: movie -> its actor(s)
S-: actor -> the movies they acted in
D+: movie -> its director(s)
D-: director -> the movies they directed
W+: movie -> its writer(s)
W-: writer -> the movies they wrote
G+: movie -> its genre(s)
G-: genre -> movies in that genre
T+: movie -> its tag(s)
T-: tag -> movies with that tag
Y+: movie -> its release year
Y-: release year -> movies released that year
L+: movie -> its language(s)
L-: language -> movies in that language

Return ONLY one JSON object with every label S+, S-, D+, D-, W+, W-, G+, G-, T+, T-, Y+, Y-, L+, L- mapped to an integer score. No explanation and no markdown."""


def action_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


CHAIN_PROMPT_VERSION = "changuide-v2"

CHAIN_SYSTEM_PROMPT = """You plan a TWO-HOP path in a movie knowledge graph. The entity in [brackets] is the starting entity. Choose up to 5 most likely chains of exactly two actions that lead from the start entity to a valid answer. Pay close attention to direction.

Actions (start -> end):
S+: movie -> actor(s)
S-: actor -> movies they acted in
D+: movie -> director(s)
D-: director -> movies they directed
W+: movie -> writer(s)
W-: writer -> movies they wrote
G+: movie -> genre(s)
G-: genre -> movies in that genre
T+: movie -> tag(s)
T-: tag -> movies with that tag
Y+: movie -> release year
Y-: release year -> movies released that year
L+: movie -> language(s)
L-: language -> movies in that language

Direction examples:
- "when were the movies directed by [X] released" (X is a director): D- then Y+.
- "who starred in the movies written by [X]" (X is a writer): W- then S+.
- "the actor [X] starred together with who" (X is an actor): S- then S+.
- "which films share the screenwriter with [X]" (X is a movie): W+ then W-.

Return ONLY JSON of this form, best chain first:
{"chains": [["W-", "Y+"], ["D-", "Y+"]], "scores": [8, 6]}"""


def chain_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": CHAIN_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def parse_chain_response(text: str) -> list[tuple[str, str, float]]:
    """Parse ordered two-action chains and normalized scores (0..1)."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
    if not isinstance(data, dict):
        raise ValueError(f"Could not parse chain JSON: {text[:300]!r}")
    chains = data.get("chains", [])
    scores = data.get("scores", [])
    out: list[tuple[str, str, float]] = []
    valid = set(ACTION_CODES)
    for i, ch in enumerate(chains):
        if not (isinstance(ch, (list, tuple)) and len(ch) == 2):
            continue
        a, b = str(ch[0]).upper(), str(ch[1]).upper()
        if a not in valid or b not in valid:
            continue
        try:
            s = float(scores[i]) / 10.0
        except Exception:
            s = max(0.0, 1.0 - 0.15 * i)
        out.append((a, b, max(0.0, min(1.0, s))))
    if not out:
        # Also accept {"chains": [["W-", "Y+", 8], ...]}
        for ch in chains:
            if isinstance(ch, (list, tuple)) and len(ch) >= 2:
                a, b = str(ch[0]).upper(), str(ch[1]).upper()
                if a in valid and b in valid:
                    s = float(ch[2]) / 10.0 if len(ch) > 2 else 0.5
                    out.append((a, b, max(0.0, min(1.0, s))))
    if not out:
        raise ValueError(f"No valid chains in: {text[:300]!r}")
    return out


def parse_action_scores(text: str) -> dict[str, float]:
    """Parse JSON robustly; returns normalized scores 0..1 for all 14 actions."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
    out: dict[str, float] = {a: 0.0 for a in ACTION_CODES}
    found = 0
    if isinstance(data, dict):
        for k, v in data.items():
            key = str(k).strip().upper()
            if key in out:
                try:
                    val = float(v)
                except (TypeError, ValueError):
                    continue
                out[key] = max(0.0, min(1.0, val / 10.0))
                found += 1
    if found < 8:
        for k, v in re.findall(r"([SDWGTYL][+-])\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", raw, flags=re.I):
            key = k.upper()
            if key in out:
                out[key] = max(0.0, min(1.0, float(v) / 10.0))
                found += 1
    if found < 8:
        raise ValueError(f"Could not parse relation scores from: {text[:300]!r}")
    return out


def relation_table_text() -> str:
    return "\n".join(f"{a}: {g}" for a, (_, _, g) in ACTIONS.items())
