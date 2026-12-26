"""Record a real screen demo of the running Hybrid-KGQA web application.

This uses Playwright to open the local web app in an isolated headless Edge
browser, actually selects questions, clicks the button, waits for the backend
response, and scrolls through the rendered result.  Playwright writes the
screen video to WebM; FFmpeg then converts it to a browser-playable MP4.

Optional tools are installed locally (not required to run the app):
    python -m pip install --target .video-tools playwright imageio-ffmpeg
    $env:PYTHONPATH = ".video-tools"
    $env:PLAYWRIGHT_BROWSERS_PATH = ".video-tools/pw-browsers"
    python -m playwright install ffmpeg
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".video-tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(TOOLS / "pw-browsers"))

import imageio_ffmpeg  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = ROOT / "paper" / "Hybrid-KGQA_1min_demo.mp4"
VIEW = {"width": 1280, "height": 720}


def wait_url(url: str, seconds: float = 30) -> None:
    deadline = time.time() + seconds
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception as exc:
            last = exc
        time.sleep(0.3)
    raise RuntimeError(f"Server did not become ready: {last}")


def smooth_scroll(page, *, selector: str | None = None, y: int | None = None, wait_ms: int = 1600):
    if selector:
        page.evaluate(
            """(sel) => document.querySelector(sel)?.scrollIntoView({behavior:'smooth', block:'start'})""",
            selector,
        )
    else:
        page.evaluate("(y) => window.scrollTo({top: y, behavior: 'smooth'})", y or 0)
    page.wait_for_timeout(wait_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    # Reuse an already-running local server if present; otherwise start one.
    server = None
    try:
        urllib.request.urlopen(base + "/api/health", timeout=2).read()
    except Exception:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONIOENCODING"] = "utf-8"
        server = subprocess.Popen(
            [sys.executable, "-m", "kgqa.webapp", "--port", str(args.port)],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        wait_url(base + "/api/health")

    tmp_parent = ROOT / ".tmp"
    tmp_parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="kgqa-screen-", dir=str(tmp_parent)))
    video_dir = work / "raw"
    video_dir.mkdir()
    raw_video = None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=EDGE,
                headless=True,
                args=["--disable-gpu", "--no-sandbox", "--disable-crash-reporter"],
            )
            context = browser.new_context(
                viewport=VIEW,
                screen=VIEW,
                record_video_dir=str(video_dir),
                record_video_size=VIEW,
                device_scale_factor=1,
                locale="zh-CN",
                color_scheme="light",
            )
            page = context.new_page()
            page.goto(base + "/", wait_until="networkidle", timeout=60_000)
            page.wait_for_function(
                "document.querySelectorAll('#example-select option').length >= 8", timeout=30_000
            )
            page.wait_for_timeout(1200)

            # --- Case 1: normal question, actual click and backend response ---
            page.select_option("#example-select", "test-9")
            page.wait_for_timeout(1000)
            page.click("#run-btn")
            page.wait_for_selector("#results:not([hidden])", timeout=30_000)
            page.wait_for_function(
                "document.querySelector('#answer-text').textContent.includes('Adrian Mitchell')", timeout=30_000
            )
            page.wait_for_timeout(4200)

            smooth_scroll(page, selector=".path-panel", wait_ms=1800)
            page.wait_for_timeout(3200)

            smooth_scroll(page, selector=".evidence-panel", wait_ms=1800)
            page.wait_for_timeout(3300)

            smooth_scroll(page, selector=".telemetry-panel", wait_ms=1500)
            page.wait_for_timeout(2600)

            # --- Case 2: low-confidence question -> abstention screen ---
            smooth_scroll(page, y=0, wait_ms=1500)
            page.select_option("#example-select", "test-3014")
            page.wait_for_timeout(900)
            page.click("#run-btn")
            page.wait_for_function(
                "document.querySelector('#answer-label').textContent.includes('暂不作答')", timeout=30_000
            )
            page.wait_for_timeout(4200)

            smooth_scroll(page, selector=".path-panel", wait_ms=1800)
            page.wait_for_timeout(2800)

            smooth_scroll(page, y=0, wait_ms=1400)
            page.wait_for_timeout(2000)

            video = page.video
            context.close()
            browser.close()
            raw_video = Path(video.path())
            print("raw video", raw_video, raw_video.stat().st_size)

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        target = OUT
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-i", str(raw_video),
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-vf", "fps=25", str(target),
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        print("ffmpeg rc", r.returncode, r.stdout.decode("utf-8", "replace")[-600:])
        if r.returncode != 0:
            raise RuntimeError("ffmpeg conversion failed")
        secs = imageio_ffmpeg.count_frames_and_secs(str(target))
        meta = next(imageio_ffmpeg.read_frames(str(target)))
        print("final video", target, target.stat().st_size, "frames/seconds", secs, "meta", meta)
        if secs[1] > 60:
            raise RuntimeError(f"demo exceeds 60s: {secs[1]}")
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
