"""Build paper figures from the saved metrics and a real UI screenshot."""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SHOTS = ROOT / "results" / "screenshots"
REG = r"C:\Windows\Fonts\msyh.ttc"
BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

INK = "#13223C"
MUTED = "#65758C"
BLUE = "#2B5ED4"
TEAL = "#138F8C"
PALE = "#F6F9FD"
LINE = "#D8E2EF"


def F(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD if bold else REG, size)


def text_center(d, xy, text, font, fill=INK, anchor="mm", spacing=6):
    lines = text.split("\n")
    heights = [d.textbbox((0, 0), ln, font=font)[3] for ln in lines]
    total = sum(heights) + spacing * (len(lines) - 1)
    y = xy[1] - total / 2
    for ln, h in zip(lines, heights):
        d.text((xy[0], y + h / 2), ln, font=font, fill=fill, anchor=anchor)
        y += h + spacing


def box(d, x, y, w, h, title, sub="", *, fill="#FFFFFF", border=LINE, accent=BLUE,
        title_size=26, sub_size=18, radius=18, width=2):
    d.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=fill, outline=border, width=width)
    if accent:
        d.rounded_rectangle((x, y + 16, x + 7, y + h - 16), radius=4, fill=accent)
    if sub:
        text_center(d, (x + w / 2, y + h * 0.36), title, F(title_size, True), INK)
        text_center(d, (x + w / 2, y + h * 0.70), sub, F(sub_size), MUTED, spacing=5)
    else:
        text_center(d, (x + w / 2, y + h / 2), title, F(title_size, True), INK)
    return (x, y, w, h)


def arrow(d, p1, p2, *, color=BLUE, width=5, head=17, dashed=False):
    x1, y1 = p1
    x2, y2 = p2
    ang = math.atan2(y2 - y1, x2 - x1)
    if dashed:
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 18))
        for i in range(0, n, 2):
            a = i / n
            b = min(1.0, (i + 1.1) / n)
            d.line([(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a),
                    (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)], fill=color, width=width)
    else:
        d.line([p1, p2], fill=color, width=width)
    # arrow head
    bx = x2 - head * math.cos(ang)
    by = y2 - head * math.sin(ang)
    px = -math.sin(ang) * head * 0.46
    py = math.cos(ang) * head * 0.46
    d.polygon([(x2, y2), (bx + px, by + py), (bx - px, by - py)], fill=color)


def framework():
    W, H = 1800, 1050
    im = Image.new("RGB", (W, H), "#F7FAFD")
    d = ImageDraw.Draw(im)
    d.text((42, 36), "Hybrid-KGQA", font=F(22, True), fill=BLUE)
    d.text((230, 36), "A 路线 · 混合路径搜索与轻量幻觉抑制框架", font=F(22), fill=MUTED)
    d.line([(40, 79), (1760, 79)], fill="#D9E4F1", width=2)

    box(d, 40, 118, 270, 116, "输入问题", "含 [起始实体] 的\n2-hop 英文问题", accent="#6B87AF", title_size=25, sub_size=17)
    box(d, 380, 118, 420, 116, "大模型语义引导", "qwen3.7-flash · 非思考模式\n每题 1 次，输出候选关系链分数", accent=BLUE, sub_size=17)
    box(d, 870, 102, 390, 92, "A* 启发式搜索", "关系前缀宏状态 · 限宽 2", accent="#3D6FDB", title_size=24, sub_size=17)
    box(d, 870, 236, 390, 92, "MCTS 分支探索", "PUCT · 3 次模拟 · 补充分支", accent="#2A8BB8", title_size=24, sub_size=17)
    box(d, 1300, 153, 450, 108, "候选关系链池", "A* ∪ MCTS\n按关系序列去重", accent="#1A9A92", title_size=25, sub_size=17)

    box(d, 40, 425, 270, 134, "训练检索记忆", "train_memory 400 题\n仅用于训练问题检索", accent="#6B87AF", title_size=24, sub_size=17)
    box(d, 380, 425, 390, 134, "对比检索增强", "TF-IDF（词 + bigram）\n正例 / 反例证据 → 支持与对比分", accent=TEAL, title_size=24, sub_size=17)
    box(d, 870, 415, 390, 144, "多特征重排", "LLM 完整链 / 动作分 · 词面匹配\n检索正 / 负 · 路径支持度\n→ GA 权重线性融合", accent="#416BD2", title_size=24, sub_size=16.5)

    box(d, 380, 635, 390, 112, "小样本置信度校准", "dev_cal 100 题 · 温度缩放 T=0.2\n置信度 < 0.85 → 拒答", accent="#C27D28", title_size=24, sub_size=16.5)
    box(d, 870, 635, 390, 112, "答案 · 路径 · 置信度", "所有答案均为 KG 实体\n逐跳可回溯 / 不编造事实", accent="#138F8C", title_size=24, sub_size=17)

    # main arrows
    arrow(d, (310, 176), (372, 176))
    arrow(d, (800, 153), (862, 146))
    arrow(d, (800, 205), (862, 281))
    d.text((805, 231), "语义先验", font=F(15), fill=MUTED)
    arrow(d, (1260, 149), (1302, 165))
    arrow(d, (1260, 282), (1302, 240))
    # pool -> rerank (elbow)
    d.line([(1510, 261), (1510, 342), (1190, 342), (1190, 415)], fill=BLUE, width=5)
    arrow(d, (1190, 380), (1190, 415))
    # rerank -> calibration (left-down)
    d.line([(870, 470), (800, 470), (800, 690), (770, 690)], fill=BLUE, width=5)
    arrow(d, (820, 690), (770, 690))
    # retrieval -> rerank
    arrow(d, (770, 492), (870, 492))
    # memory -> retrieval
    arrow(d, (310, 492), (380, 492))
    # calibration -> output
    arrow(d, (770, 691), (870, 691))

    # offline strip
    d.rounded_rectangle((40, 805, 1760, 1010), radius=18, fill="#F0F4FA", outline="#CFDDEC", width=2)
    d.text((65, 824), "离线开发与选择（仅 dev；不使用 test 标签）", font=F(20, True), fill="#39526F")
    for (x, w, t, s) in [
        (66, 385, "遗传算法优化", "dev_opt 300 题\n种群 40 · 50 代"),
        (486, 365, "模型选择", "dev_opt 100 题\n按验证集选权重"),
        (886, 400, "校准与拒答阈值", "dev_cal 100 题\nT=0.2 · τ=0.85"),
        (1320, 390, "固定测试集", "test 500 题\n只做最终评估"),
    ]:
        d.rounded_rectangle((x, 866, x + w, 982), radius=12, fill="white", outline="#D7E2EF", width=2)
        d.text((x + 16, 875), t, font=F(19, True), fill="#29496C")
        d.multiline_text((x + 16, 908), s, font=F(16), fill=MUTED, spacing=4)
    arrow(d, (270, 802), (270, 755), color="#758EAB", width=4, dashed=True)
    d.text((285, 780), "GA 权重", font=F(14), fill="#6F83A0")
    arrow(d, (690, 802), (690, 752), color="#758EAB", width=4, dashed=True)
    d.text((705, 780), "T / τ", font=F(14), fill="#6F83A0")

    out = FIG / "fig1_framework.png"
    im.save(out, quality=95)
    return out


def results():
    W, H = 1800, 1030
    im = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(im)
    methods = [
        ("BFS\n词面启发式", 41.4, 603.1, "#9FB0C4"),
        ("A*\n+ LLM 语义引导", 92.6, 71.5, "#386DD5"),
        ("A*+MCTS+LLM\n+GA（无检索）", 96.4, 152.7, "#3393BE"),
        ("完整系统", 99.0, 152.7, "#129B94"),
        ("BFS 全候选\n+最终重排（上界）", 99.4, 603.1, "#BCC8D8"),
    ]
    d.text((54, 36), "同一条固定测试集上的准确率与搜索成本", font=F(32, True), fill=INK)
    d.text((56, 86), "test = 500 题 · 平均评估路径为候选池中具体 KG 两跳路径的去重条数", font=F(18), fill=MUTED)
    top, bottom = 185, 890
    row_h = (bottom - top) / len(methods)
    # Left panel: accuracy
    lx0, lx1 = 420, 945
    rx0, rx1 = 1170, 1700
    for x0, x1, title, maximum, fmt in [
        (lx0, lx1, "答案集精确匹配率", 100.0, lambda v: f"{v:.1f}%"),
        (rx0, rx1, "平均评估路径数", 650.0, lambda v: f"{v:.1f}"),
    ]:
        d.text((x0, 141), title, font=F(21, True), fill="#3B5472")
        for tick in range(5):
            v = maximum * tick / 4
            xx = x0 + (x1 - x0) * tick / 4
            d.line([(xx, top), (xx, bottom)], fill="#EAF0F7", width=1)
            d.text((xx, bottom + 27), fmt(v), font=F(15), fill="#8998AA", anchor="mm")
    for i, (label, acc, path, color) in enumerate(methods):
        cy = top + row_h * (i + 0.5)
        d.multiline_text((55, cy - 23), label, font=F(18, True), fill="#274567", spacing=4)
        # accuracy bar
        bw = (lx1 - lx0) * acc / 100
        d.rounded_rectangle((lx0, cy - 16, lx0 + max(bw, 4), cy + 16), radius=8, fill=color)
        d.text((lx0 + max(bw, 4) + 10, cy), f"{acc:.1f}%", font=F(19, True), fill=color, anchor="lm")
        # path bar
        pw = (rx1 - rx0) * path / 650
        d.rounded_rectangle((rx0, cy - 16, rx0 + max(pw, 4), cy + 16), radius=8, fill=color)
        d.text((rx0 + max(pw, 4) + 10, cy), f"{path:.1f}", font=F(19, True), fill=color, anchor="lm")
    # highlight full method
    cy = top + row_h * 3.5
    d.rounded_rectangle((45, cy - 35, 1755, cy + 35), radius=12, outline="#B4E1DA", width=2)
    out = FIG / "fig2_results.png"
    im.save(out, quality=95)
    return out


def calibration():
    rows = [json.loads(l) for l in (ROOT / "results" / "predictions_test.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    rel = metrics["reliability"]["test"]
    W, H = 1750, 880
    im = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(im)
    d.text((50, 34), "测试集置信度校准与拒答结果", font=F(32, True), fill=INK)
    d.text((52, 83), "温度缩放只在 dev_cal 100 题上拟合；test 500 题用于最终评估", font=F(18), fill=MUTED)

    # reliability diagram (left)
    ax0, ay0, ax1, ay1 = 110, 165, 890, 740

    def X(v):
        return ax0 + (ax1 - ax0) * v

    def Y(v):
        return ay1 - (ay1 - ay0) * v

    d.rectangle((ax0, ay0, ax1, ay1), fill="#FAFCFF", outline="#D6E2F0", width=2)
    for t in range(5):
        v = t / 4
        d.line([(X(v), ay0), (X(v), ay1)], fill="#EEF3F9", width=1)
        d.line([(ax0, Y(v)), (ax1, Y(v))], fill="#EEF3F9", width=1)
        d.text((X(v), ay1 + 24), f"{v:.2f}", font=F(14), fill="#8494A8", anchor="mm")
        d.text((ax0 - 22, Y(v)), f"{v:.2f}", font=F(14), fill="#8494A8", anchor="mm")
    d.line([(X(0), Y(0)), (X(1), Y(1))], fill="#A6B7CC", width=2)
    d.text((705, 596), "理想校准", font=F(14), fill="#8999AC")

    def bins(key):
        out = []
        for b in range(10):
            lo, hi = b / 10, (b + 1) / 10
            z = [r for r in rows if lo <= r[key] < hi or (b == 9 and r[key] >= hi)]
            if z:
                out.append((sum(r[key] for r in z) / len(z), sum(1 for r in z if r["correct"]) / len(z), len(z)))
        return out

    for key, color, label in [("raw_confidence", "#CF873D", "校准前"), ("confidence", "#159C96", "校准后")]:
        pts = bins(key)
        for j in range(len(pts) - 1):
            d.line([(X(pts[j][0]), Y(pts[j][1])), (X(pts[j + 1][0]), Y(pts[j + 1][1]))], fill=color, width=3)
        for x, y, cnt in pts:
            rad = 4 + min(11, math.sqrt(cnt) * 1.2)
            d.ellipse((X(x) - rad, Y(y) - rad, X(x) + rad, Y(y) + rad), fill=color, outline="white", width=2)
    # legend
    d.line([(112, 800), (150, 800)], fill="#CF873D", width=4)
    d.text((160, 800), "校准前（T=1）", font=F(17), fill="#52657C", anchor="lm")
    d.line([(350, 800), (388, 800)], fill="#159C96", width=4)
    d.text((398, 800), "校准后（T=0.2）", font=F(17), fill="#52657C", anchor="lm")
    d.text((555, 800), "点大小 = 该置信度区间内题数", font=F(15), fill="#8999AC", anchor="lm")
    d.text(((ax0 + ax1) / 2, 838), "预测置信度", font=F(18), fill="#52657C", anchor="mm")
    d.text((34, 450), "准确率", font=F(18), fill="#52657C", anchor="mm")

    # right: ECE/Brier bars and selective prediction card
    rx0, ry0 = 1010, 190
    d.text((rx0, 155), "误差指标（越低越好）", font=F(21, True), fill="#3B5472")
    # bars
    for idx, (name, rawv, calv, maxv) in enumerate([
        ("ECE", rel["raw"]["ece_10bin"], rel["calibrated"]["ece_10bin"], 0.14),
        ("Brier", rel["raw"]["brier"], rel["calibrated"]["brier"], 0.035),
    ]):
        by = ry0 + idx * 150
        d.text((rx0, by), name, font=F(18, True), fill="#334F70")
        # raw bar
        bw = 470 * rawv / maxv
        d.rounded_rectangle((rx0 + 90, by + 32, rx0 + 90 + max(bw, 3), by + 58), radius=6, fill="#D8B392")
        d.text((rx0 + 100 + max(bw, 3), by + 45), f"{rawv:.4f}", font=F(16), fill="#9D6C3F", anchor="lm")
        # cal bar
        bw2 = 470 * calv / maxv
        d.rounded_rectangle((rx0 + 90, by + 68, rx0 + 90 + max(bw2, 3), by + 94), radius=6, fill="#5BBAB1")
        d.text((rx0 + 100 + max(bw2, 3), by + 81), f"{calv:.4f}", font=F(16), fill="#168B83", anchor="lm")
    d.rectangle((rx0 + 4, 478, rx0 + 22, 495), fill="#D8B392")
    d.text((rx0 + 28, 486), "校准前", font=F(14), fill="#8494A8", anchor="lm")
    d.rectangle((rx0 + 118, 478, rx0 + 136, 495), fill="#5BBAB1")
    d.text((rx0 + 142, 486), "校准后", font=F(14), fill="#8494A8", anchor="lm")

    # selective result card
    d.rounded_rectangle((rx0, 535, 1680, 815), radius=18, fill="#F3FAF9", outline="#C7E8E2", width=2)
    d.text((rx0 + 24, 555), "小样本校准后的拒答", font=F(21, True), fill="#176F68")
    lines = [
        ("阈值 τ", f"{rel['calibrated']['threshold']:.2f}"),
        ("覆盖率", f"{rel['calibrated']['coverage']*100:.1f}%  ({rel['calibrated']['answered_n']}/500)"),
        ("已作答准确率", f"{rel['calibrated']['answered_accuracy']*100:.2f}%"),
        ("拒答 / 其中原本会答错", f"{rel['calibrated']['abstain_n']} 题 / {rel['calibrated']['abstain_errors']} 题"),
        ("剩余错误", f"{rel['calibrated']['errors_remaining']} 题"),
    ]
    for j, (a, b) in enumerate(lines):
        d.text((rx0 + 26, 603 + j * 37), a, font=F(17), fill="#557784")
        d.text((rx0 + 410, 603 + j * 37), b, font=F(17, True), fill="#1F4D58", anchor="ra")
    out = FIG / "fig4_calibration.png"
    im.save(out, quality=95)
    return out


def crop_screenshot():
    src = SHOTS / "demo_test9_full.png"
    if not src.exists():
        return None
    im = Image.open(src).convert("RGB")
    # remove excess blank at the bottom while keeping a small margin
    dest = SHOTS / "demo_test9.png"
    im.save(dest, quality=95)
    # The full screenshot is ~1.5 pages tall; the paper uses the top crop
    # (hero + input + answer + metrics) as a compact system interface figure.
    out = im.crop((0, 0, im.width, min(im.height, 1045)))
    out.save(FIG / "fig3_system.png", quality=95)
    return dest


def main():
    for fn in [framework, results, calibration]:
        p = fn()
        print("wrote", p)
    print("screenshot", crop_screenshot())


if __name__ == "__main__":
    main()
