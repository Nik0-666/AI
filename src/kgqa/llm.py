"""Small, auditable client for the Qwen AI platform API with a hard token budget.

Design choices for cost control:
* one call per question (re-used by A*, MCTS, GA and retrieval);
* no hidden chain-of-thought (`enable_thinking=false`);
* short JSON output, at most 160 completion tokens;
* persistent on-disk response cache and token accounting;
* the process refuses to send a request when the budget cannot cover it.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache" / "llm"
USAGE_PATH = ROOT / "cache" / "usage.json"
DEFAULT_BASE_URL = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.7-flash"
# Official list price (CNY / million tokens) for qwen3.7-flash, input<=32k tier.
INPUT_PRICE_PER_M = 0.20
OUTPUT_PRICE_PER_M = 0.80


class BudgetExceeded(RuntimeError):
    pass


def load_api_key() -> str:
    key = os.environ.get("QWEN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    if key:
        return key.strip()
    for p in (
        Path.cwd() / ".secrets" / "qwen_api_key.txt",
        ROOT / ".secrets" / "qwen_api_key.txt",
        ROOT.parent / ".secrets" / "qwen_api_key.txt",
    ):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise RuntimeError("Set QWEN_API_KEY or put the key in .secrets/qwen_api_key.txt")


class Budget:
    """A tiny JSON-backed budget counter, safe for threads inside one process."""

    def __init__(self, path: Path = USAGE_PATH, max_tokens: int | None = None, max_calls: int | None = None):
        self.path = path
        self.max_tokens = max_tokens or int(os.environ.get("QWEN_MAX_TOKENS", "400000"))
        # 500 test + 400 dev + 100 calibration + manual probes, with headroom.
        self.max_calls = max_calls or int(os.environ.get("QWEN_MAX_CALLS", "1100"))
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(
                json.dumps(
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cny": 0.0,
                        "note": "",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def read(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def check(self, prompt_tokens_est: int, max_completion: int) -> None:
        with self.lock:
            u = self.read()
            if u["calls"] + 1 > self.max_calls:
                raise BudgetExceeded(f"call budget exhausted: {u['calls']}/{self.max_calls}")
            if u["total_tokens"] + prompt_tokens_est + max_completion > self.max_tokens:
                raise BudgetExceeded(
                    f"token budget exhausted: {u['total_tokens']} + ~{prompt_tokens_est}+{max_completion} > {self.max_tokens}"
                )

    def add(self, prompt_tokens: int, completion_tokens: int) -> dict:
        with self.lock:
            u = self.read()
            u["calls"] += 1
            u["prompt_tokens"] += prompt_tokens
            u["completion_tokens"] += completion_tokens
            u["total_tokens"] += prompt_tokens + completion_tokens
            u["estimated_cny"] = round(
                u["prompt_tokens"] / 1e6 * INPUT_PRICE_PER_M
                + u["completion_tokens"] / 1e6 * OUTPUT_PRICE_PER_M,
                6,
            )
            self.path.write_text(json.dumps(u, ensure_ascii=False, indent=2), encoding="utf-8")
            return u


class QwenClient:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        budget: Budget | None = None,
        cache_dir: Path = CACHE_DIR,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = load_api_key()
        self.budget = budget or Budget()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(payload: dict) -> str:
        serial = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serial.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / (key + ".json")

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 120,
        temperature: float = 0.0,
        prompt_version: str = "v1",
        response_format: dict | None = None,
        metadata: dict | None = None,
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "enable_thinking": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        cache_key = self._key({"prompt_version": prompt_version, "payload": payload})
        cpath = self._cache_path(cache_key)
        if cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            cached["_cache_hit"] = True
            return cached

        # Conservative pre-flight estimate: about 1 Chinese char = 0.7 token is
        # too optimistic for English, so use 1.2 tokens per whitespace token.
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        prompt_est = int(prompt_chars * 0.9) + 30
        self.budget.check(prompt_est, max_tokens)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "kgqa-course-project/1.0",
            },
        )
        last_err: Exception | None = None
        data: dict | None = None
        for attempt in range(2):  # one retry at most; failed 4xx calls do not consume tokens
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.load(resp)
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", "replace")[:500]
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except Exception as exc:  # network timeout etc.
                last_err = exc
            time.sleep(min(2.0 * (attempt + 1), 4.0))
        if data is None:
            raise RuntimeError(f"LLM call failed: {last_err}")

        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        if pt <= 0 or ct <= 0:
            raise RuntimeError(f"Unexpected usage payload: {usage}")
        self.budget.add(pt, ct)
        record = {
            "response": data,
            "metadata": metadata or {},
            "cache_key": cache_key,
            "prompt_version": prompt_version,
        }
        tmp = cpath.with_suffix(".json.part")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cpath)
        out = dict(record)
        out["_cache_hit"] = False
        return out
