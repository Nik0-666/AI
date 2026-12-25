"""Run the frozen baselines, ablations and calibration evaluation.

Writes machine-readable results under results/.  No API calls are made here:
all LLM guidance responses are read from cache/guidance.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.data import gold_sequences, load_graph, load_samples  # noqa: E402
from kgqa.features import load_guidance  # noqa: E402
from kgqa.ga import pick  # noqa: E402
from kgqa.llm import USAGE_PATH  # noqa: E402
from kgqa.pipeline import (  # noqa: E402
    ABSTAIN_THRESHOLD,
    ASTAR_BRANCH,
    CALIBRATION_TEMPERATURE,
    FINAL_WEIGHTS,
    INITIAL_HYBRID_WEIGHTS,
    INITIAL_WEIGHTS,
    LEXICAL_BASELINE_WEIGHTS,
    MCTS_SIMULATIONS,
    MEMORY_SIZE,
    SearchTrace,
    build_context,
    build_retriever,
    predict_pool,
    search_case,
)
from kgqa.search import dot  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
NO_RETRIEVAL_GA_WEIGHTS = [0.11407, 1.808201, 2.244502, 0.0, 0.0, 0.0]
FINAL_NO_RETRIEVAL = [FINAL_WEIGHTS[0], FINAL_WEIGHTS[1], FINAL_WEIGHTS[2], 0.0, 0.0, FINAL_WEIGHTS[5]]


def macro_metrics(cases, predictions: list[dict]) -> dict:
    n = len(cases)
    exact = 0
    f1 = 0.0
    for case, p in zip(cases, predictions):
        gold = set(case.sample["answers"])
        pred = set(p["choice"].answer_set)
        exact += pred == gold
        inter = len(pred & gold)
        denom = len(pred) + len(gold)
        f1 += 2 * inter / denom if denom else 0.0
    return {"n": n, "exact": exact, "accuracy": exact / n, "macro_f1": f1 / n}


def trace_metrics(cases, traces) -> dict:
    n = len(cases)
    evaluated = []
    seqs = []
    states = []
    for tr, case in zip(traces, cases):
        evaluated.append(sum(c.support for c in tr.pool))
        seqs.append(len(tr.pool))
        states.append(tr.astar.stats["expanded_states"] + (tr.mcts.stats["expanded_states"] if tr.mcts else 0))
    return {
        "avg_evaluated_paths": statistics.mean(evaluated),
        "avg_candidate_sequences": statistics.mean(seqs),
        "avg_search_states": statistics.mean(states),
    }


def make_predictions(cases, traces, weights, *, temperature: float = CALIBRATION_TEMPERATURE, threshold: float = ABSTAIN_THRESHOLD) -> list[dict]:
    out = []
    for case, tr in zip(cases, traces):
        p = predict_pool(tr.pool, weights, temperature=temperature, threshold=threshold)
        out.append(p)
    return out


def reliability(labels: list[bool], confs: list[float], threshold: float, n_bins: int = 10) -> dict:
    n = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        z = [(c, y) for c, y in zip(confs, labels) if (lo <= c < hi) or (b == n_bins - 1 and c >= hi)]
        if z:
            mean_c = sum(c for c, _ in z) / len(z)
            mean_y = sum(1 for _, y in z if y) / len(z)
            ece += len(z) / n * abs(mean_c - mean_y)
    brier = sum((c - (1.0 if y else 0.0)) ** 2 for c, y in zip(confs, labels)) / n
    answered = [i for i, c in enumerate(confs) if c >= threshold]
    wrong = [i for i, y in enumerate(labels) if not y]
    answered_wrong = [i for i in answered if not labels[i]]
    return {
        "n": n,
        "accuracy": sum(labels) / n,
        "mean_confidence": sum(confs) / n,
        "ece_10bin": ece,
        "brier": brier,
        "threshold": threshold,
        "coverage": len(answered) / n,
        "answered_n": len(answered),
        "answered_accuracy": sum(labels[i] for i in answered) / len(answered) if answered else None,
        "abstain_n": n - len(answered),
        "abstain_errors": len(wrong) - len(answered_wrong),
        "errors_total": len(wrong),
        "errors_remaining": len(answered_wrong),
    }


def main() -> None:
    graph = load_graph()
    retriever = build_retriever(graph, MEMORY_SIZE)
    results: dict = {
        "config": {
            "memory_size": MEMORY_SIZE,
            "astar_branch": ASTAR_BRANCH,
            "mcts_simulations": MCTS_SIMULATIONS,
            "calibration_T": CALIBRATION_TEMPERATURE,
            "abstain_threshold": ABSTAIN_THRESHOLD,
            "final_weights": FINAL_WEIGHTS,
            "final_no_retrieval_weights": FINAL_NO_RETRIEVAL,
            "initial_weights": INITIAL_WEIGHTS,
            "initial_hybrid_weights": INITIAL_HYBRID_WEIGHTS,
            "no_retrieval_ga_weights": NO_RETRIEVAL_GA_WEIGHTS,
        },
        "development": {},
        "test": {},
    }
    if USAGE_PATH.exists():
        results["llm_usage"] = json.loads(USAGE_PATH.read_text(encoding="utf-8"))

    for sample_name in ["dev_opt", "dev_cal", "test"]:
        samples = load_samples(sample_name)
        guidance = load_guidance(sample_name)
        cases = build_context(samples, graph, retriever, guidance)
        print(sample_name, "cases", len(cases), flush=True)

        # Search traces are independent of the reranker weights.
        union_traces = [search_case(c, branch=ASTAR_BRANCH, simulations=MCTS_SIMULATIONS) for c in cases]
        astar_traces = [search_case(c, branch=ASTAR_BRANCH, simulations=0) for c in cases]
        all_pool_traces = []
        from kgqa.search import bfs

        for c in cases:
            r = bfs(c.candidates)
            all_pool_traces.append(SearchTrace(r, None, c.candidates))

        # Variant definitions: name -> (traces, weights)
        variants = {
            "BFS-Lexical": (all_pool_traces, LEXICAL_BASELINE_WEIGHTS),
            "BFS-FinalWeights": (all_pool_traces, FINAL_WEIGHTS),
            "AStar-LLM": (astar_traces, INITIAL_WEIGHTS),
            "HybridFixed": (union_traces, INITIAL_WEIGHTS),
            "HybridGA-NoRetrieval": (union_traces, NO_RETRIEVAL_GA_WEIGHTS),
            "Full": (union_traces, FINAL_WEIGHTS),
            # one-component-out ablations of Full
            "Abl-NoMCTS": (astar_traces, FINAL_WEIGHTS),
            "Abl-NoRetrieval": (union_traces, FINAL_NO_RETRIEVAL),
            "Abl-NoGA-initialHybrid": (union_traces, INITIAL_HYBRID_WEIGHTS),
        }

        dataset_rows = {}
        predictions_for_file = {}
        for name, (trs, w) in variants.items():
            preds = make_predictions(cases, trs, w, temperature=1.0, threshold=-1.0)  # raw top-1 predictions
            mm = macro_metrics(cases, preds)
            tm = trace_metrics(cases, trs)
            dataset_rows[name] = {**mm, **tm}
            predictions_for_file[name] = preds
            print(name, dataset_rows[name], flush=True)

        if sample_name == "test":
            results["test"] = dataset_rows
        else:
            results["development"][sample_name] = dataset_rows

        # Full + calibration / selective prediction.
        full_preds = make_predictions(cases, union_traces, FINAL_WEIGHTS)
        labels = [set(p["choice"].answer_set) == set(c.sample["answers"]) for c, p in zip(cases, full_preds)]
        confs = [p["confidence"] for p in full_preds]
        raw_confs = [p["raw_confidence"] for p in full_preds]
        results.setdefault("reliability", {})[sample_name] = {
            "raw": reliability(labels, raw_confs, threshold=-1.0),
            "calibrated": reliability(labels, confs, threshold=ABSTAIN_THRESHOLD),
        }

        # Write per-question details for the full model.
        path_lines = []
        for c, tr, p in zip(cases, union_traces, full_preds):
            gold = set(c.sample["answers"])
            ans = set(p["choice"].answer_set)
            path_lines.append(
                {
                    "id": c.sample["id"],
                    "question": c.sample["question"],
                    "topic": c.sample["topic"],
                    "gold": sorted(gold),
                    "predicted": sorted(ans),
                    "chosen_sequence": list(p["choice"].seq),
                    "correct": ans == gold,
                    "confidence": p["confidence"],
                    "raw_confidence": p["raw_confidence"],
                    "abstain": p["abstain"],
                    "raw_score": p["raw_score"],
                    "features": p["choice"].features,
                    "astar_sequences": [list(x) for x in sorted(tr.astar.sequences)],
                    "mcts_sequences": [list(x) for x in sorted(tr.mcts.sequences)] if tr.mcts else [],
                    "examined_paths": sum(x.support for x in tr.pool),
                    "candidate_sequences": len(tr.pool),
                }
            )
        (OUT / f"predictions_{sample_name}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in path_lines), encoding="utf-8"
        )

    # Development-only GA logs produced earlier.
    for src, dst in [
        ("cache/ga_union2_sims3_results.json", "ga_full.json"),
        ("cache/ga_union2_sims3_noret_results.json", "ga_no_retrieval.json"),
    ]:
        p = ROOT / src
        if p.exists():
            (OUT / dst).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    (OUT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "metrics.json")


if __name__ == "__main__":
    main()
