"""Create fixed, reproducible evaluation samples from the official MetaQA splits.

No question is selected by model performance; indices come from seeded random
sampling.  The 500-question test set is held out from prompt development, GA
weight search and calibration.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "metaqa"
OUT = ROOT / "data" / "samples"


def read_split(split: str) -> list[tuple[str, list[str]]]:
    path = META / "2-hop" / "vanilla" / f"qa_{split}.txt"
    rows: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        q, a = line.split("\t")
        rows.append((q, [x for x in a.split("|") if x]))
    return rows


def make_rows(split: str, indices: list[int]) -> list[dict]:
    rows = read_split(split)
    out: list[dict] = []
    for i in sorted(indices):
        q, answers = rows[i]
        m = re.search(r"\[([^\]]+)\]", q)
        if not m:
            raise ValueError(f"no bracketed topic in {split}:{i}: {q}")
        out.append(
            {
                "id": f"{split}-{i}",
                "split": split,
                "index": i,
                "question": q,
                "topic": m.group(1),
                "answers": answers,
            }
        )
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Dev is partitioned into two disjoint parts:
    #   dev_opt: prompt debugging, GA fitness and model selection
    #   dev_cal: small-sample probability calibration (never used for GA)
    dev_idx = list(range(len(read_split("dev"))))
    rng = random.Random(20261225)
    rng.shuffle(dev_idx)
    dev_opt = make_rows("dev", dev_idx[:400])
    dev_cal = make_rows("dev", dev_idx[400:500])
    # Fixed random test sample; untouched until final evaluation.
    test_idx = list(range(len(read_split("test"))))
    rng2 = random.Random(20261226)
    rng2.shuffle(test_idx)
    test = make_rows("test", test_idx[:500])
    # Retrieval memory is drawn from the training split only.
    train_idx = list(range(len(read_split("train"))))
    rng3 = random.Random(20261227)
    rng3.shuffle(train_idx)
    memory = make_rows("train", train_idx[:8000])

    for name, rows in {
        "dev_opt": dev_opt,
        "dev_cal": dev_cal,
        "test": test,
        "train_memory": memory,
    }.items():
        write_jsonl(OUT / f"{name}.jsonl", rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
