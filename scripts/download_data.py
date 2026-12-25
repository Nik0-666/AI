"""Download the public MetaQA vanilla text data used in this project.

Uses the Hugging Face mirror first (works when huggingface.co is unreachable),
then falls back to the official Hugging Face dataset URL.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "metaqa"
FILES = [
    "kb/kb.txt",
    "2-hop/vanilla/qa_train.txt",
    "2-hop/vanilla/qa_dev.txt",
    "2-hop/vanilla/qa_test.txt",
]
BASES = [
    "https://hf-mirror.com/datasets/camazlucas/MetaQA/resolve/main/",
    "https://huggingface.co/datasets/camazlucas/MetaQA/resolve/main/",
]


def download(rel: str) -> None:
    dest = DATA / rel
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for base in BASES:
        url = base + urllib.request.quote(rel)
        try:
            print(f"[get ] {rel} <- {base}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            print(f"[ok  ] {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:  # try next mirror
            last_err = exc
            print(f"[fail] {base}: {type(exc).__name__}: {exc}", file=sys.stderr)
    raise RuntimeError(f"Could not download {rel}") from last_err


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        download(rel)
    for rel in FILES:
        p = DATA / rel
        print(hashlib.sha256(p.read_bytes()).hexdigest(), rel)


if __name__ == "__main__":
    main()
