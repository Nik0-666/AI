"""Local web demo server for Hybrid-KGQA (standard library only).

Run from the project root:
    python -m kgqa.webapp --port 8765
Then open http://127.0.0.1:8765/ .

The demo uses cached LLM guidance for the fixed examples, so opening it does
not spend API tokens.  New questions can be enabled with KGQA_ALLOW_LIVE_LLM=1
and a configured QWEN_API_KEY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.data import ACTIONS, Graph, load_graph, load_samples, parse_question  # noqa: E402
from kgqa.features import build_candidates  # noqa: E402
from kgqa.llm import Budget, QwenClient  # noqa: E402
from kgqa.pipeline import (  # noqa: E402
    ABSTAIN_THRESHOLD,
    ASTAR_BRANCH,
    CALIBRATION_TEMPERATURE,
    FINAL_WEIGHTS,
    MCTS_SIMULATIONS,
    build_retriever,
    predict_pool,
    search_case,
)
from kgqa.prompts import CHAIN_PROMPT_VERSION, chain_messages, parse_chain_response  # noqa: E402
from kgqa.search import dot  # noqa: E402

WEB = ROOT / "web"
EXAMPLE_IDS = [
    "test-9",
    "test-21",
    "test-35",
    "test-88",
    "test-186",
    "test-354",
    "test-3014",
    "test-5341",
]
EXAMPLE_TAGS = {
    "test-9": "正常 · 演员→编剧",
    "test-21": "正常 · 编剧→年份",
    "test-35": "正常 · 演员→合演演员",
    "test-88": "正常 · 演员→类型",
    "test-186": "正常 · 同导演电影",
    "test-354": "正常 · 同编剧电影",
    "test-3014": "拒答案例 · 置信度不足",
    "test-5341": "困难案例 · 高置信错误",
}

ACTION_LABELS = {
    "S+": ("电影 → 演员", "出演"),
    "S-": ("演员 → 参演电影", "反向出演"),
    "D+": ("电影 → 导演", "执导"),
    "D-": ("导演 → 执导电影", "反向执导"),
    "W+": ("电影 → 编剧", "编剧"),
    "W-": ("编剧 → 编剧电影", "反向编剧"),
    "G+": ("电影 → 类型", "类型"),
    "G-": ("类型 → 电影", "反向类型"),
    "T+": ("电影 → 标签", "标签"),
    "T-": ("标签 → 电影", "反向标签"),
    "Y+": ("电影 → 上映年份", "上映年份"),
    "Y-": ("年份 → 电影", "反向年份"),
    "L+": ("电影 → 语言", "语言"),
    "L-": ("语言 → 电影", "反向语言"),
}


def _seq_text(seq) -> str:
    return f"{seq[0]} → {seq[1]}"


def _triple_for_step(action: str, current: str, nxt: str) -> dict:
    rel, inverse, _ = ACTIONS[action]
    if inverse:
        return {"subject": nxt, "relation": rel, "object": current, "action": action}
    return {"subject": current, "relation": rel, "object": nxt, "action": action}


def build_paths(graph: Graph, topic: str, seq: tuple[str, str], limit: int = 6) -> list[dict]:
    out = []
    for mid in graph.action_neighbors(topic, seq[0]):
        for ans in graph.action_neighbors(mid, seq[1]):
            triples = [_triple_for_step(seq[0], topic, mid), _triple_for_step(seq[1], mid, ans)]
            out.append({"answer": ans, "triples": triples})
            if len(out) >= limit:
                return out
    return out


class DemoState:
    def __init__(self):
        print("Loading MetaQA graph...", flush=True)
        self.graph = load_graph()
        print("Building 400-question TF-IDF retrieval memory...", flush=True)
        self.retriever = build_retriever(self.graph)
        self.samples: dict[str, dict] = {}
        self.guidance: dict[str, dict] = {}
        for name in ["test", "dev_opt", "dev_cal"]:
            for s in load_samples(name):
                s["_sample_name"] = name
                self.samples[s["id"]] = s
            gp = ROOT / "cache" / "guidance" / f"{name}.jsonl"
            if gp.exists():
                for line in gp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        self.guidance[r["id"]] = r
        self.by_question = {s["question"]: sid for sid, s in self.samples.items()}
        self.cache: dict[str, dict] = {}
        self.live_guidance: dict[str, dict] = {}
        print(
            f"Ready: {len(self.samples)} cached questions, {len(self.guidance)} guidance rows",
            flush=True,
        )

    def examples(self) -> list[dict]:
        out = []
        for sid in EXAMPLE_IDS:
            s = self.samples[sid]
            out.append({"id": sid, "question": s["question"], "tag": EXAMPLE_TAGS.get(sid, "")})
        return out

    def _guidance_for(self, question: str, sample_id: str | None) -> tuple[dict | None, str]:
        if sample_id and sample_id in self.guidance:
            return self.guidance[sample_id], "cache"
        qkey = hashlib.sha1(question.encode("utf-8")).hexdigest()
        if qkey in self.live_guidance:
            return self.live_guidance[qkey], "live-cache"
        if os.environ.get("KGQA_ALLOW_LIVE_LLM") != "1":
            raise ValueError("演示已锁定为本地缓存题目；新问题请设置 KGQA_ALLOW_LIVE_LLM=1 并配置 QWEN_API_KEY。")
        client = QwenClient(budget=Budget())
        rec = client.chat(
            chain_messages(question),
            max_tokens=100,
            prompt_version=CHAIN_PROMPT_VERSION,
            response_format={"type": "json_object"},
            metadata={"source": "web-demo"},
        )
        text = rec["response"]["choices"][0]["message"].get("content", "")
        parsed = parse_chain_response(text)
        g = {"id": "live-" + qkey, "question": question, "chains": [[a, b, s] for a, b, s in parsed]}
        self.live_guidance[qkey] = g
        return g, "live"

    def analyze(self, question: str | None = None, sample_id: str | None = None) -> dict:
        question = (question or "").strip()
        if not question and sample_id:
            s = self.samples.get(sample_id)
            if not s:
                raise ValueError("未知示例编号")
            question = s["question"]
        if not question:
            raise ValueError("请输入问题，并用 [方括号] 标出起始实体。")

        sid = sample_id or self.by_question.get(question)
        s = self.samples.get(sid) if sid else None
        if s is None:
            if "[" not in question or "]" not in question:
                raise ValueError("请用 [方括号] 标出知识图谱中的起始实体，例如 [The Road]。")
            s = parse_question({"id": "live", "question": question, "answers": []})
            if s["topic"] not in self.graph.entities:
                raise ValueError(f"实体“{s['topic']}”不在知识图谱中。")
        ck = s["question"]
        if ck in self.cache:
            return self.cache[ck]

        guidance, guidance_source = self._guidance_for(question, sid if sid in self.guidance else None)
        cs = build_candidates(self.graph, s, guidance, self.retriever)
        if not cs:
            raise ValueError("没有找到从起始实体出发的两跳关系路径。")
        from kgqa.pipeline import PreparedCase

        case = PreparedCase(s, cs, guidance)
        trace = search_case(case, branch=ASTAR_BRANCH, simulations=MCTS_SIMULATIONS)
        pred = predict_pool(trace.pool, FINAL_WEIGHTS, temperature=CALIBRATION_TEMPERATURE, threshold=ABSTAIN_THRESHOLD)
        chosen = pred["choice"]
        pool = trace.pool
        ranked = sorted(pool, key=lambda c: (dot(c.features, FINAL_WEIGHTS), c.support, c.seq), reverse=True)

        # Candidate list for the UI.
        max_score = max(dot(c.features, FINAL_WEIGHTS) for c in pool) or 1.0
        candidates = []
        for c in ranked[:5]:
            candidates.append(
                {
                    "sequence": list(c.seq),
                    "sequence_text": _seq_text(c.seq),
                    "score": round(dot(c.features, FINAL_WEIGHTS), 4),
                    "score_norm": round(max(0.0, dot(c.features, FINAL_WEIGHTS) / max_score), 4),
                    "support": c.support,
                    "n_answers": len(c.answer_set),
                    "answers": sorted(c.answer_set)[:8],
                    "selected": c.seq == chosen.seq,
                }
            )

        # Retrieval evidence for the chosen sequence.
        neighbors = self.retriever.retrieve(question, k=10)
        pos = [n for n in neighbors if chosen.seq in n.gold_sequences][:3]
        neg = [n for n in neighbors if chosen.seq not in n.gold_sequences][:2]

        def nrow(n):
            doc = self.retriever.docs[n.index]
            return {
                "question": doc["question"],
                "similarity": round(n.similarity, 4),
                "gold_sequence_count": len(n.gold_sequences),
            }

        llm_chains = (guidance or {}).get("chains", [])
        all_answers = sorted(chosen.answer_set)
        result = {
            "id": s.get("id"),
            "question": question,
            "topic": s["topic"],
            "answer": all_answers[:60],
            "answer_total": len(all_answers),
            "answer_text": "、".join(all_answers[:60]) + (" …" if len(all_answers) > 60 else ""),
            "abstain": pred["abstain"],
            "confidence": round(pred["confidence"], 4),
            "raw_confidence": round(pred["raw_confidence"], 4),
            "raw_score": round(pred["raw_score"], 4),
            "threshold": ABSTAIN_THRESHOLD,
            "temperature": CALIBRATION_TEMPERATURE,
            "sequence": list(chosen.seq),
            "sequence_text": _seq_text(chosen.seq),
            "steps": [
                {"action": a, "label": ACTION_LABELS[a][0], "gloss": ACTIONS[a][2]} for a in chosen.seq
            ],
            "paths": build_paths(self.graph, s["topic"], chosen.seq, limit=6),
            "candidates": candidates,
            "features": {k: round(v, 4) for k, v in chosen.features.items()},
            "positive_evidence": [nrow(n) for n in pos],
            "negative_evidence": [nrow(n) for n in neg],
            "llm_chains": llm_chains[:5],
            "guidance_source": guidance_source,
            "stats": {
                "pool_sequences": len(pool),
                "examined_paths": sum(c.support for c in pool),
                "bfs_paths": sum(c.support for c in cs),
                "astar_sequences": len(trace.astar.sequences),
                "mcts_sequences": len(trace.mcts.sequences) if trace.mcts else 0,
                "mcts_visits": trace.mcts.stats.get("expanded_states", 0) if trace.mcts else 0,
                "all_sequences": len(cs),
                "search_saved_ratio": round(1 - sum(c.support for c in pool) / max(1, sum(c.support for c in cs)), 4),
            },
            "verified_grounded": all(a in self.graph.entities for a in chosen.answer_set),
        }
        self.cache[ck] = result
        return result


STATE: DemoState | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "HybridKGQA/1.0"

    def log_message(self, fmt, *args):  # compact logs
        print("[web]", self.address_string(), fmt % args, flush=True)

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, {"ok": True, "provider": "cached-demo", "questions": len(STATE.samples)})
            return
        if path == "/api/examples":
            self._json(200, {"examples": STATE.examples()})
            return
        if path == "/" or path == "/index.html":
            path = "/index.html"
        rel = path.lstrip("/")
        if ".." in rel or rel.startswith("api"):
            self._send(404, b"not found", "text/plain")
            return
        p = WEB / rel
        if not p.exists() or not p.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        suffix = p.suffix.lower()
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
        }.get(suffix, "application/octet-stream")
        self._send(200, p.read_bytes(), ctype)

    def do_POST(self):
        if urlparse(self.path).path != "/api/query":
            self._send(404, b"not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            out = STATE.analyze(question=payload.get("question"), sample_id=payload.get("id"))
            self._json(200, {"ok": True, "data": out})
        except Exception as exc:
            self._json(400, {"ok": False, "error": str(exc)})


def main():
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    STATE = DemoState()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
