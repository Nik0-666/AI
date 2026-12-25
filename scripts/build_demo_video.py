"""Compose a <=1 minute demo clip from real screenshots of the local web app.

Requires the optional package imageio-ffmpeg (only for producing the MP4):
    python -m pip install --target .video-tools imageio-ffmpeg
The clip stitched here uses the actual UI captures in results/screenshots,
not mock-ups; it is a short narrated slide capture of demo states because the
course demo is capped at 1 minute.
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "results" / "screenshots"
OUT = ROOT / "paper" / "Hybrid-KGQA_1min_demo.mp4"
sys.path.insert(0, str(ROOT / ".video-tools"))
import imageio_ffmpeg  # type: ignore  # noqa: E402

W, H = 1280, 720
FPS = 24
REG = r"C:\Windows\Fonts\msyh.ttc"
BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
INK = "#13223C"
MUTED = "#61748E"
BLUE = "#2B5ED4"
TEAL = "#129B94"
PALE = "#F2F7FD"
LINE = "#D6E2F0"


def F(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)


def wrap(d, text, font, width):
    lines, cur = [], ""
    for token in text.split(" "):
        test = (cur + " " + token).strip()
        if d.textlength(test, font=font) <= width:
            cur = test
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if d.textlength(token, font=font) <= width:
            cur = token
        else:
            for ch in token:
                if d.textlength(cur + ch, font=font) > width and cur:
                    lines.append(cur)
                    cur = ch
                else:
                    cur += ch
    if cur:
        lines.append(cur)
    return lines


def shadow_card(base, im, x, y, width, height=None, radius=18):
    """Paste a screenshot as a rounded card with a soft shadow."""
    im = im.convert("RGB")
    if height is None:
        height = int(im.height * width / im.width)
    im = im.resize((width, height), Image.LANCZOS)
    mask = Image.new("L", (width, height), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
    # shadow
    sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle((x + 7, y + 12, x + width + 7, y + height + 12), radius=radius, fill=(28, 64, 120, 55))
    sh = sh.filter(ImageFilter.GaussianBlur(18))
    base.alpha_composite(sh)
    base.paste(im, (x, y), mask)
    d = ImageDraw.Draw(base)
    d.rounded_rectangle((x, y, x + width - 1, y + height - 1), radius=radius, outline="#C8D8EC", width=2)
    return height


def gradient(w, h, c1, c2):
    a = tuple(int(c1[i:i+2], 16) for i in (1, 3, 5))
    b = tuple(int(c2[i:i+2], 16) for i in (1, 3, 5))
    import numpy as np
    x = np.linspace(0, 1, w)[None, :, None]
    y = np.linspace(0, 1, h)[:, None, None]
    t = 0.65 * x + 0.35 * y
    arr = (np.array(a)[None, None, :] * (1 - t) + np.array(b)[None, None, :] * t).astype("uint8")
    return Image.fromarray(arr, "RGB").convert("RGBA")


def add_brand(d):
    d.rounded_rectangle((34, 18, 65, 49), radius=10, fill="#2B5ED4")
    d.text((49, 33), "H", font=F(23, True), fill="white", anchor="mm")
    d.text((75, 33), "Hybrid-KGQA", font=F(19, True), fill=INK, anchor="lm")
    d.text((1240, 33), "1 分钟 DEMO", font=F(14), fill="#7D8EA5", anchor="rm")


def ambient_bg():
    bg = gradient(W, H, "#F8FBFF", "#ECF4FC").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    # subtle decoration
    od.ellipse((975, -170, 1380, 235), fill=(120, 168, 240, 22))
    od.ellipse((-150, 590, 250, 990), fill=(60, 183, 173, 18))
    bg = Image.alpha_composite(bg, overlay)
    d = ImageDraw.Draw(bg)
    d.rectangle((0, 0, W, 67), fill="#FAFDFF")
    d.line((0, 67, W, 67), fill="#DCE7F4", width=1)
    add_brand(d)
    return bg


def slide_title():
    im = gradient(W, H, "#173B77", "#0F5364")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((-200, 450, 320, 980), fill=(255, 255, 255, 14))
    od.ellipse((970, -180, 1480, 310), fill=(85, 219, 207, 22))
    im = Image.alpha_composite(im, overlay)
    d = ImageDraw.Draw(im)
    d.text((74, 88), "人工智能 · 期末课程项目 / A 路线", font=F(19), fill="#B8D0F2")
    d.text((72, 146), "Hybrid-KGQA", font=F(82, True), fill="white")
    d.text((76, 260), "让每一步推理，都有迹可循。", font=F(35, True), fill="#B9E6E0")
    d.text((76, 332), "融合 A* / MCTS、遗传算法与大模型语义引导的\n知识图谱多跳问答", font=F(27), fill="#E5EEFF", spacing=8)
    chips = ["A* 启发式搜索", "MCTS 分支探索", "遗传算法重排", "LLM 语义引导", "对比检索", "小样本校准"]
    x, y = 76, 458
    for c in chips:
        tw = d.textlength(c, font=F(18))
        d.rounded_rectangle((x, y, x + tw + 28, y + 38), radius=19, fill="#2A5A92", outline="#5D87BA", width=1)
        d.text((x + 14, y + 19), c, font=F(18), fill="#EAF3FF", anchor="lm")
        x += int(tw + 38)
        if x > 1150:
            x, y = 76, 506
    d.text((76, 644), "答案来自知识图谱 · 路径可逐跳回溯 · 低置信度时拒答", font=F(19), fill="#9DBAE2")
    return im.convert("RGB")


def slide_text(tag, title, bullets):
    im = ambient_bg()
    d = ImageDraw.Draw(im)
    d.text((52, 108), tag, font=F(25, True), fill=TEAL)
    d.text((52, 148), title, font=F(36, True), fill=INK)
    y = 240
    for i, b in enumerate(bullets):
        d.ellipse((55, y + 7, 68, y + 20), fill=BLUE if i == 0 else "#82A7D2")
        lines = wrap(d, b, F(20), 255)
        for ln in lines:
            d.text((82, y), ln, font=F(20), fill="#405874")
            y += 30
        y += 13
    return im.convert("RGB")


def slide_top():
    base = slide_text("01  /  ASK", "先从一句话开始", [
        "选择 held-out 测试样例 test-9",
        "点击“开始推理”",
        "输出 3 位编剧，校准置信度 99.7%",
        "答案与路径都来自知识图谱",
    ]).convert("RGBA")
    shot = Image.open(SHOTS / "crop_top.png")
    shadow_card(base, shot, 365, 52, 880)
    return base.convert("RGB")


def slide_path():
    base = slide_text("02  /  REASON", "推理过程有迹可循", [
        "关系链：S- → W+",
        "先找演员参演的电影，再找编剧",
        "候选关系链按特征得分排序",
        "LLM 只给语义先验，不生成答案",
    ]).convert("RGBA")
    shot = Image.open(SHOTS / "crop_path.png")
    shadow_card(base, shot, 365, 150, 880)
    return base.convert("RGB")


def slide_evidence():
    base = slide_text("03  /  EVIDENCE", "证据与搜索开销", [
        "TF-IDF 对比检索给出正例/反例证据",
        "大模型语义、检索、词面、路径支持共同重排",
        "该例评估 7 条路径，BFS 需 10 条",
        "测试集平均评估路径减少 74.7%",
    ]).convert("RGBA")
    shot = Image.open(SHOTS / "crop_evidence.png")
    shadow_card(base, shot, 365, 150, 880)
    return base.convert("RGB")


def slide_abstain():
    base = slide_text("04  /  ABSTAIN", "证据不足，就拒答", [
        "test-3014：置信度 60.1%",
        "低于拒答阈值 0.85",
        "系统显示“证据不足·暂不作答”",
        "仍展示候选答案与证据，便于诊断",
    ]).convert("RGBA")
    shot = Image.open(SHOTS / "crop_abstain.png")
    shadow_card(base, shot, 365, 52, 880)
    return base.convert("RGB")


def slide_close():
    im = gradient(W, H, "#173B77", "#0F5364")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((900, 380, 1480, 960), fill=(86, 220, 208, 25))
    im = Image.alpha_composite(im, overlay)
    d = ImageDraw.Draw(im)
    d.text((70, 80), "结果与交付", font=F(20), fill="#AFC9EF")
    d.text((68, 124), "一门课的尺度，也把每一步说清楚。", font=F(42, True), fill="white")
    metrics = [
        ("495 / 500", "测试集答案集精确匹配"),
        ("74.7%", "平均评估路径相比 BFS 的减少"),
        ("0.0069", "校准后 ECE（校准前 0.125）"),
    ]
    x = 70
    for val, lab in metrics:
        d.rounded_rectangle((x, 260, x + 350, 448), radius=22, fill="#24518B", outline="#5F87BA", width=1)
        d.text((x + 26, 305), val, font=F(48, True), fill="white")
        d.text((x + 26, 378), lab, font=F(17), fill="#C6DAF4")
        x += 385
    d.text((70, 520), "代码 · 论文 · 实验脚本 · README  →  见课程 GitHub 仓库", font=F(26, True), fill="#B5E6E0")
    d.text((70, 580), "脚本：python -m kgqa.webapp --port 8765  ·  演示数据：本地缓存，无需再次调用 API", font=F(17), fill="#A9C3E8")
    return im.convert("RGB")


def add_progress(base, t, total):
    im = base.copy()
    d = ImageDraw.Draw(im)
    d.rectangle((0, 704, W, H), fill="#EDF3FB")
    d.rectangle((0, 704, int(W * t / total), 710), fill="#39B8AE")
    mm = int(t // 60)
    ss = int(t % 60)
    d.text((1240, 711), f"{mm:02d}:{ss:02d} / 00:55", font=F(14), fill="#6D819A", anchor="ra")
    return im


def main():
    scenes = [
        (slide_title(), 5),
        (slide_top(), 12),
        (slide_path(), 11),
        (slide_evidence(), 11),
        (slide_abstain(), 11),
        (slide_close(), 5),
    ]
    total = sum(d for _, d in scenes)
    assert total <= 60
    preview_dir = ROOT / "paper" / "demo_previews"
    preview_dir.mkdir(exist_ok=True)
    for i, (img, _) in enumerate(scenes, 1):
        img.save(preview_dir / f"slide{i}.png")
    frames_total = total * FPS
    out = OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "medium",
        "-movflags", "+faststart", str(out),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    starts = []
    acc = 0.0
    for _, dur in scenes:
        starts.append(acc)
        acc += dur
    for n in range(frames_total):
        t = n / FPS
        idx = max(i for i, st in enumerate(starts) if t >= st)
        dur = scenes[idx][1]
        local = t - starts[idx]
        frame = scenes[idx][0].convert("RGB")
        # 0.45 s cross fade at scene boundaries
        if idx > 0 and local < 0.45:
            a = local / 0.45
            frame = Image.blend(scenes[idx - 1][0].convert("RGB"), frame, a)
        frame = add_progress(frame, t, total)
        p.stdin.write(frame.tobytes())
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(err)
    print("wrote", out, out.stat().st_size, "bytes", total, "seconds")


if __name__ == "__main__":
    main()
