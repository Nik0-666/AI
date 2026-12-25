"""Fetch/cached relation guidance for a fixed sample (one API call per question)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.data import load_samples  # noqa: E402
from kgqa.llm import Budget, QwenClient  # noqa: E402
from kgqa.prompts import CHAIN_PROMPT_VERSION, chain_messages, parse_chain_response  # noqa: E402

OUT = ROOT / "cache" / "guidance"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="dev_opt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=100)
    args = ap.parse_args()

    samples = load_samples(args.sample)
    if args.limit:
        samples = samples[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{args.sample}.jsonl"
    existing: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["id"]] = row
    todo = [s for s in samples if s["id"] not in existing]
    print(f"sample={args.sample} total={len(samples)} cached={len(existing)} todo={len(todo)}", flush=True)

    budget = Budget()
    client = QwenClient(budget=budget)

    def work(s: dict) -> dict:
        rec = client.chat(
            chain_messages(s["question"]),
            max_tokens=args.max_tokens,
            prompt_version=CHAIN_PROMPT_VERSION,
            response_format={"type": "json_object"},
            metadata={"qid": s["id"]},
        )
        d = rec["response"]
        text = d["choices"][0]["message"].get("content", "")
        parsed = [(a, b, sc) for a, b, sc in parse_chain_response(text)]
        return {
            "id": s["id"],
            "question": s["question"],
            "chains": [[a, b, sc] for a, b, sc in parsed],
            "usage": d.get("usage", {}),
            "model": d.get("model"),
            "prompt_version": CHAIN_PROMPT_VERSION,
            "cache_key": rec.get("cache_key"),
            "raw_text": text,
        }

    t0 = time.time()
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, s): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                row = fut.result()
                existing[row["id"]] = row
            except Exception as exc:
                errors += 1
                print(f"[ERR] {s['id']}: {type(exc).__name__}: {exc}", flush=True)
            if i % 10 == 0 or i == len(todo):
                print(f"done {i}/{len(todo)} elapsed={time.time()-t0:.1f}s errors={errors}", flush=True)

    # deterministic order, original sample order
    rows = [existing[s["id"]] for s in samples if s["id"] in existing]
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("wrote", out_path, "rows", len(rows), "errors", errors)
    print("budget", budget.read())


if __name__ == "__main__":
    main()
