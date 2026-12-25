"""Build the Chinese course paper DOCX from the frozen experiment results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG = PAPER / "figures"
OUT_DOCX = PAPER / "Hybrid-KGQA_人工智能期末课程论文.docx"
META = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
COVER = json.loads((PAPER / "cover.json").read_text(encoding="utf-8"))

BODY_SIZE = 10.5
LINE = 1.32


def set_run_font(run, *, size=BODY_SIZE, bold=False, east="宋体", latin="Times New Roman", color=None, italic=False):
    run.font.name = latin
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def fmt_para(p, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3, line=LINE, first_indent=True, keep=False, left=None, hanging=None):
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if first_indent:
        pf.first_line_indent = Pt(BODY_SIZE * 2)
    if left is not None:
        pf.left_indent = Cm(left)
    if hanging is not None:
        pf.first_line_indent = Cm(-hanging)
    pf.keep_with_next = keep
    pf.widow_control = True
    return p


def add_body(doc, text, *, first_indent=True, size=BODY_SIZE, before=0, after=2.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, color=None):
    p = doc.add_paragraph()
    fmt_para(p, align=align, before=before, after=after, first_indent=first_indent)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, color=color)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=10, after=4, line=1.15, first_indent=False, keep=True)
    r = p.add_run(text)
    set_run_font(r, size=14.5, bold=True, east="黑体", latin="Times New Roman")
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=2, line=1.15, first_indent=False, keep=True)
    r = p.add_run(text)
    set_run_font(r, size=11.5, bold=True, east="黑体", latin="Times New Roman")
    return p


def add_caption(doc, text, before=2, after=8):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after, line=1.1, first_indent=False)
    r = p.add_run(text)
    set_run_font(r, size=9, east="宋体", latin="Times New Roman")
    return p


def add_note(doc, text):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=1, after=6, line=1.1, first_indent=False)
    r = p.add_run(text)
    set_run_font(r, size=8.5, east="宋体", latin="Times New Roman", color="5B6B80")
    return p


def add_figure(doc, filename: str, width_cm: float, caption: str):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=2, line=1.0, first_indent=False, keep=True)
    run = p.add_run()
    run.add_picture(str(FIG / filename), width=Cm(width_cm))
    add_caption(doc, caption, before=0, after=7)


def shade_cell(cell, fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_cell_margins(cell, top=55, start=80, bottom=55, end=80):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    mar = tcPr.first_child_found_in("w:tcMar")
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tcPr.append(mar)
    for tag, val in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)


def set_table_borders(table, color="CBD9E8", size=4):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def set_table_no_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def set_cell_bottom_border(cell, color="203A5F", size=8):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    tcPr.append(borders)


def add_table(doc, caption: str, headers: list[str], rows: list[list[str]], widths: list[float], *, align_first_left=True, font_size=9.0):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=8, after=3, line=1.1, first_indent=False, keep=True)
    r = p.add_run(caption)
    set_run_font(r, size=9.0, east="宋体", latin="Times New Roman")
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)
    for ci, h in enumerate(headers):
        cell = tbl.rows[0].cells[ci]
        cell.width = Cm(widths[ci])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell)
        shade_cell(cell, "E9F1FB")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        run = p.add_run(h)
        set_run_font(run, size=font_size, bold=True, east="黑体", latin="Times New Roman")
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cell = tbl.rows[ri].cells[ci]
            cell.width = Cm(widths[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (ci == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            run = p.add_run(str(val))
            set_run_font(run, size=font_size, east="宋体", latin="Times New Roman")
    # repeat header row if a table crosses pages
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return tbl


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("第 ")
    set_run_font(r, size=8.5, east="宋体", color="7C899A")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), " PAGE ")
    run_el = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "17"); rpr.append(sz)
    color = OxmlElement("w:color"); color.set(qn("w:val"), "7C899A"); rpr.append(color)
    run_el.append(rpr)
    t = OxmlElement("w:t")
    t.text = "1"
    run_el.append(t)
    fld.append(run_el)
    p._p.append(fld)
    r2 = p.add_run(" 页")
    set_run_font(r2, size=8.5, east="宋体", color="7C899A")


def cover_page(doc):
    sec = doc.sections[0]
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=16, after=10, line=1.0, first_indent=False)
    p.add_run().add_picture(str(PAPER / "assets" / "scau_logo.png"), width=Cm(9.0))

    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=16, after=22, line=1.15, first_indent=False)
    r = p.add_run("《人工智能》期末课程论文")
    set_run_font(r, size=23, bold=True, east="宋体")

    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=2, line=1.3, first_indent=False)
    r = p.add_run("融合 A*／MCTS、遗传算法与大模型语义引导的")
    set_run_font(r, size=19, bold=True, east="黑体", color="143B76")
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=6, line=1.3, first_indent=False)
    r = p.add_run("知识图谱多跳问答方法")
    set_run_font(r, size=19, bold=True, east="黑体", color="143B76")
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=28, line=1.15, first_indent=False)
    r = p.add_run("Hybrid-KGQA: Knowledge-Graph Multi-hop Question Answering\nwith Hybrid Search, Retrieval and Calibration")
    set_run_font(r, size=9.5, east="Times New Roman", latin="Times New Roman", color="50627D")

    fields = [
        ("学    院", COVER["college"]),
        ("专    业", COVER["major"]),
        ("姓    名", COVER["name"]),
        ("学    号", COVER["student_id"]),
        ("指导教师", COVER["teacher"]),
        ("Github 网址", COVER["github"]),
        ("拟投期刊", COVER["journal"]),
        ("提交日期", COVER["date"]),
    ]
    tbl = doc.add_table(rows=len(fields), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_no_borders(tbl)
    for i, (label, value) in enumerate(fields):
        row = tbl.rows[i]
        row.height = Cm(0.88)
        left, right = row.cells
        left.width = Cm(3.1)
        right.width = Cm(10.7)
        left.paragraphs[0].paragraph_format.space_after = Pt(0)
        right.paragraphs[0].paragraph_format.space_after = Pt(0)
        left.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
        right.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = left.paragraphs[0].add_run(label + "：")
        set_run_font(r, size=13, bold=True, east="宋体")
        r = right.paragraphs[0].add_run(value)
        set_run_font(r, size=12, east="宋体")
        set_cell_bottom_border(right)
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=18, after=0, line=1.0, first_indent=False)
    r = p.add_run("2026 年秋季学期 · 人工智能选修课")
    set_run_font(r, size=10, east="宋体", color="63758C")


def abstract(doc):
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=3, line=1.15, first_indent=False, keep=True)
    r = p.add_run("摘　要")
    set_run_font(r, size=10.5, bold=True, east="黑体")

    abstract_text = (
        "针对知识图谱多跳问答中的路径搜索空间大、关系方向易混淆以及大模型可能给出无依据答案等问题，"
        "本文设计并实现了一个面向 MetaQA 2-hop 的混合路径搜索问答系统。系统以关系动作前缀为宏状态，"
        "先由大模型给出候选关系链语义先验，再由 A* 启发式搜索和轻量 MCTS 联合生成候选；随后融合词面、"
        "对比检索与路径支持特征，用遗传算法优化重排权重，并用独立小样本上的温度缩放校准置信度，在置信度不足时拒答。"
        "实验采用 400 条训练题作为检索记忆、400 条开发题、100 条独立校准题和 500 条固定测试题。"
        "测试集答案集精确匹配率为 99.0%，宏平均 F1 为 0.9933；平均实例化路径数 152.65，较 BFS 的 603.12 减少 74.7%。"
        "校准使期望校准误差由 0.125 降至 0.0069；系统在 4/500 题上拒答，其中 2 题原本会答错。"
        "结果表明，在模板化较强的电影领域数据集上，将大模型限制在关系层语义引导、并配合可追溯检索与校准，"
        "能够以较低的 token 成本获得可靠且可解释的两跳问答结果。"
    )
    add_body(doc, abstract_text, first_indent=True, size=9.5, after=4)

    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, line=1.3, first_indent=False)
    r = p.add_run("关键词：")
    set_run_font(r, size=9.5, bold=True, east="黑体")
    r = p.add_run("知识图谱问答；多跳推理；A* 搜索；蒙特卡洛树搜索；遗传算法；大模型语义引导；置信度校准")
    set_run_font(r, size=9.5, east="宋体")


def body(doc):
    # Body title and author line
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=5, line=1.22, first_indent=False)
    r = p.add_run("融合 A*／MCTS、遗传算法与大模型语义引导的知识图谱多跳问答方法")
    set_run_font(r, size=16, bold=True, east="黑体")

    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=10, line=1.15, first_indent=False)
    r = p.add_run(f"{COVER['name']}　（学号：{COVER['student_id']}）　指导教师：{COVER['teacher']}")
    set_run_font(r, size=10, east="宋体")

    abstract(doc)

    add_h1(doc, "一、引言")
    add_body(doc,
        "知识图谱以三元组形式组织事实，为多跳问答提供了结构化依据。MetaQA 是其中的代表性电影领域数据集，"
        "包含 1、2、3-hop 子集，其中 2-hop 问题要求系统从给定起点出发选择两个关系动作并读出终点实体[1]。"
        "这类问题看起来只有“两步”，但可执行的路径数量并不小：在本文固定测试集的 500 道题上，"
        "每题平均有 603.1 条具体二跳路径和 8.11 个可执行的关系动作序列。若不加区分地枚举并排序，"
        "不仅计算量上升，大量语义相近但关系方向不同的候选也会干扰最终选择。"
    )
    add_body(doc,
        "大语言模型（LLM）能够理解问题表述和关系语义，适合为搜索提供先验；但若让模型直接生成答案，"
        "很容易出现脱离知识图谱的无依据内容。同时，在“同一导演”“共同执导”“共同编剧”等需要区分正向与反向关系的表述上，"
        "单次语义判断也可能不可靠。在 400 道开发题上，把模型返回的首条关系链直接实例化并读出答案，"
        "只有 79.0% 的题得到精确答案集。另一方面，检索增强生成[6]与对比学习[7]提示我们，"
        "相似问题以及正例、反例可以提供额外的判别信号；校准研究则说明，模型分数不能直接当作正确概率，需要后处理[5]。"
    )
    add_body(doc,
        "受经典启发式搜索[2,3]和进化优化[4]的启发，本文将两跳问答组织为关系动作空间中的路径规划问题："
        "用 LLM 给出关系链语义先验，用 A* 做有引导的候选搜索，用少量 MCTS 模拟补充分歧分支，"
        "再用 TF-IDF 对比检索和遗传算法重排候选，最后在独立的小样本开发集上做温度缩放与拒答。"
        "本文主要回答三个问题：RQ1，在有限开发数据和有限 token 预算下，混合搜索能否保持高准确率并降低路径评估量？"
        "RQ2，对比检索和遗传算法是否带来可测增益？RQ3，小样本校准能否改善置信度并减少过度自信的错误？"
    )
    add_body(doc,
        "本文的贡献是：（1）给出一个完整可复现的 A 路线实现，包含 A*、MCTS、遗传算法、大模型语义引导、"
        "对比检索和小样本校准六个环节；（2）在 MetaQA 2-hop 的 500 题固定测试集上达到 99.0% 的答案集精确匹配，"
        "同时将平均实例化路径数相比 BFS 减少约 74.7%；（3）通过消融、校准曲线与错误案例，分析各模块的收益与局限。"
        "需要说明的是，本文是课程项目规模的研究性实现，目标不是刷新排行榜，而是透明地验证这些模块在特定小样本设置下能否协同工作。"
    )

    add_h1(doc, "二、相关工作")
    add_h2(doc, "2.1 知识图谱多跳问答")
    add_body(doc,
        "知识图谱问答通常包含实体识别与链接、关系或路径选择、答案排序等步骤。MetaQA[1] 用模板从电影知识图谱生成 1/2/3-hop 问题，"
        "并提供 vanilla 文本，其二跳结构清晰，适合检验路径推理。已有方法既有基于嵌入或神经网络的语义匹配，"
        "也有显式枚举路径的符号推理。前者依赖向量表示与训练数据，后者更透明、容易追溯。本文以显式路径搜索为主，"
        "不训练大规模神经网络，只将 LLM 用于关系级语义引导，便于看清每个模块的作用。"
    )
    add_h2(doc, "2.2 启发式搜索、蒙特卡洛树搜索与遗传算法")
    add_body(doc,
        "A* 用已走代价 g 与剩余启发式 h 进行最佳优先搜索，在状态空间较大时能减少无效扩展[2]。"
        "蒙特卡洛树搜索（MCTS）用随机模拟估计节点价值，并以树置信上界在探索和利用之间权衡[3]，"
        "适合分支多、估值不确定的规划问题。遗传算法通过选择、交叉和变异在离散或连续参数空间中搜索较优解[4]。"
        "本文对这三种方法做了课程规模的轻量适配：A* 的状态是关系动作前缀，MCTS 的树深只有 2，"
        "遗传算法只优化 6 维重排权重。"
    )
    add_h2(doc, "2.3 检索增强、语义引导与置信度校准")
    add_body(doc,
        "检索增强生成（RAG）将外部证据引入生成过程，以缓解参数记忆的局限[6]；对比学习则通过拉近正样本、"
        "推远负样本学习更有判别力的表示[7]。本文不训练稠密编码器，而是用 TF-IDF 检索训练问题，"
        "把邻居对候选关系链的“支持”和“反对”作为对比特征。Guo 等[5]指出深度模型经常过度自信，"
        "温度缩放是简单有效的后处理。本文借鉴该思路，在 100 条独立校准题上拟合分数温度，"
        "并把低于阈值的样本转为拒答，以降低无依据作答的风险。"
    )

    add_h1(doc, "三、方法设计")
    add_h2(doc, "3.1 问题定义")
    add_body(doc,
        "设知识图谱 G=(E,R)，问题 q 的起点实体为 e0（由方括号标出），答案为实体集合 Y(q)。"
        "把每类关系的正向和反向扩充为有向动作 a∈A。本文使用 7 类关系得到 14 个动作：S±、D±、W±、G±、T±、Y±、L±，"
        "分别表示演员、导演、编剧、类型、标签、年份和语言的正向/反向关系。一个二跳关系链 s=(a1,a2) 从 e0 可执行，"
        "当且仅当存在具体路径 e0 —a1→ e1 —a2→ e2；记 C(s) 为所有这样的终点 e2 组成的集合，并去掉 e0 自身，"
        "因为共同演员、共同编剧等二跳路径可能回到起点。系统对 q 选出 s*，输出 C(s*) 及置信度。"
    )
    add_body(doc,
        "因此，一个两跳问答实例可以理解为“选择一条或几条能覆盖答案集的正确关系链”。"
        "关系链的数量由动作空间限定，但每条关系链对应的实体路径数可能很多，这正是搜索剪枝和路径成本度量的入口。"
    )

    add_h2(doc, "3.2 总体框架")
    add_body(doc,
        "系统框架如图 1 所示。输入问题首先进入大模型关系层语义引导，得到候选关系链及分数；"
        "这些分数既作为 A* 与 MCTS 的动作先验，也作为候选特征。A* 与 MCTS 分别从同一关系动作前缀树上产生候选关系链，"
        "合并去重后进入多特征重排。重排特征包括 LLM 链级与动作级分数、词面匹配、对比检索正/负证据和路径支持度，"
        "权重由遗传算法在开发集上优化。候选得分经过温度缩放得到置信度；低于阈值时系统拒答。"
        "检索记忆、遗传算法、校准温度和拒答阈值都只由开发数据产生，测试集不参与选择。"
    )
    add_figure(doc, "fig1_framework.png", 16.0,
               "图 1　Hybrid-KGQA 的方法框架。蓝色为在线推理路径，灰色虚线为只在开发数据上进行的离线和选模步骤。")

    add_h2(doc, "3.3 大模型关系层语义引导")
    add_body(doc,
        "给定问题 q，系统只调用一次大模型。提示词给出 14 个有向动作的简短释义，要求模型按可能性从高到低返回至多 5 条二跳关系链及 0～10 分。"
        "输出被封装成一个 JSON 对象，例如 {\"chains\":[[\"W-\",\"Y+\"],…],\"scores\":[8,…]}；"
        "解析器在解析失败时会退回到正则匹配，仅保留合法的动作链。设模型返回的链集合为 L(q)，"
        "对链 s=(a1,a2) 定义链级分数 f_exact(s) 为 L(q) 中完全相同的链的归一化分数（若不存在则为 0）；"
        "定义动作级分数 f_action(s)=(g(a1)+g(a2))/2，其中 g(a) 是包含动作 a 的返回链的最高分。"
        "前者表达“模型是否直接提出了这条链”，后者表达“两个动作在模型看来是否合理”。"
    )
    add_body(doc,
        "值得强调的是，模型不直接生成答案，也不充当事实来源。答案集 C(s) 始终从知识图谱的邻接表逐跳读出，"
        "这从结构上避免了 LLM 凭空编造答案实体。预实验中，相比让模型对 14 个动作分别打出 0～10 分的方案，"
        "直接返回有序候选关系链更能保持方向信息；这也是最终采用链式打分的原因。"
    )

    add_h2(doc, "3.4 A* 与 MCTS 混合候选搜索")
    add_body(doc,
        "把关系动作前缀 p 作为 A* 的宏状态。动作先验定义为 π(a)=0.8·g(a)+0.2·ℓ(a)，其中 g(a) 是 LLM 动作分，"
        "ℓ(a) 是词面匹配分。设前缀已包含的动作集合为 p，已走代价为 g(p)=Σ(1−π(a))；"
        "设 L(p) 为当前前缀下仍可执行的下一个动作集合，剩余启发式为 h(p)=(2−|p|)(1−max_{a∈L(p)}π(a))。"
        "每次从优先队列中取出 f=g+h 最小的前缀，并在根节点和每个前缀处只保留先验最高的 b=2 个动作，"
        "以避免无意义的候选扩张。由于 π 来自语义模型且使用了限宽，h 不保证可采纳，本文将其称为 A* 式启发式最佳优先搜索，"
        "不宣称得到最优路径。终端前缀即候选关系链，随后通过图谱邻接表实例化具体路径。"
    )
    add_body(doc,
        "MCTS 在同一关系动作前缀树上补充探索。设结点为前缀 s，边为下一个关系动作 a；在当前结点用先验归一化得到 P(s,a)，"
        "按 PUCT 分数 Q(s,a)+c·P(s,a)·√N(s)/(1+N(s,a)) 选择动作，其中探索系数 c=1.25。"
        "模拟到达二跳终端后，以初始无检索权重 w0=(0.6,0.9,0.1,0,0,0.1) 对特征打分并做最小—最大归一化，"
        "作为终局奖励回传。每次只运行 3 次模拟，将访问过的终端关系链与 A* 的结果取并集。"
        "这样做是因为两跳可执行关系链平均只有 8.11 个，少量模拟已足以覆盖主要分支；更多模拟带来的增量有限，反而增加路径成本。"
    )

    add_h2(doc, "3.5 对比检索与遗传算法重排")
    add_body(doc,
        "检索记忆库由 400 条训练题组成。对每条训练题，利用其训练答案在图谱上反查出能得到金标答案的关系序列集合 G_i。"
        "给定问题 q，用 TF-IDF（词 unigram 与 bigram）在记忆库中检索余弦相似度最高的 12 条训练题，记相似度为 sim_i。"
        "对候选关系链 s，定义检索正支持 f_pos(s)=Σ_i sim_i·1[s∈G_i]/Σ_i sim_i，"
        "以及对比检索分 f_contrast(s)=2f_pos(s)−1。前者衡量相似训练题中有多少支持该链，"
        "后者把“支持”与“不支持”的差别显式放在同一维度上，模仿对比学习中的正负样本对照思想[7]。"
    )
    add_body(doc,
        "除 LLM 链级/动作级分数外，本文还使用词面匹配分 f_lex(s)（问题词与关系关键词的重合程度）"
        "以及路径支持度 f_support(s)=ln(1+N(s))，其中 N(s) 为该关系链在图谱中可实例化的二跳路径数。"
        "于是每条候选链的得分为 z(s)=wᵀf(s)，其中 f(s)=(f_exact,f_action,f_lex,f_pos,f_contrast,f_support)。"
        "权重 w 由实数编码遗传算法搜索：种群 40，迭代 50 代，采用 3 元锦标赛选择、混合交叉和高斯变异，"
        "每代保留 2 个精英个体。适应度为 300 条开发题上的精确匹配率加 0.15 倍宏平均 F1；"
        "余下 100 条开发题用于选择验证集上最好的个体，测试集不参与。最终得到的权重为"
        " w=(0.196,1.690,2.352,1.324,0.947,0.396)。"
    )

    add_h2(doc, "3.6 小样本置信度校准与拒答")
    add_body(doc,
        "对某道题最终候选池中的得分 z1≥z2≥…，把校准后的最高置信度写为 p=exp(z1/T)/Σ_j exp(zj/T)。"
        "温度 T 在 100 条独立校准题上按负对数似然选择，得到 T=0.2。需要指出，T 小于 1 是因为未经校准的 softmax"
        "在本设置下明显欠自信；它只改变分数映射，不改变候选排序，因而不会改变 top-1 答案集。"
        "拒答阈值按开发集上覆盖率不低于 95% 且已作答错误尽量少的原则选取为 τ=0.85：当 p<τ 时系统输出“证据不足，暂不作答”。"
        "所有最终答案都是图谱实体，无不在图谱中的实体；拒答的作用是降低“自信地答错”的风险，而不是提高潜在准确率。"
    )

    add_h1(doc, "四、系统实现")
    add_h2(doc, "4.1 系统架构与接口")
    add_body(doc,
        "项目使用 Python 3.12 标准库实现，不依赖 Flask、PyTorch 或 GPU。知识图谱在启动时读入内存，"
        "表示为 adj[实体][有向动作]=邻居列表；检索、搜索、重排、校准和前端各由一个模块负责。"
        "后端提供三个接口：/api/health 返回服务状态，/api/examples 返回预置示例，/api/query 接收一条问题并返回答案、置信度、"
        "关系链、图谱路径、候选打分、检索证据和搜索统计。前端用原生 HTML/CSS/JavaScript 实现，无外部脚本或 CDN。"
        "为方便演示，服务会为用户选择的示例题目加载本地缓存中的 LLM 语义分数；只有显式开启在线模式且缓存不存在时才发起新的 API 请求。"
    )
    add_body(doc,
        "系统会从知识图谱中读取每条候选关系链对应的具体路径，并在返回结果前检查所有答案实体都属于图谱节点。"
        "图 3 是浏览器界面的实际运行截图：用户选择或输入问题后，页面展示最终答案、校准置信度、推理关系链、"
        "支撑三元组、候选链排序、检索正反例和搜索统计。若置信度低于 0.85，页面会切换为“证据不足·暂不作答”，同时仍显示候选答案供诊断。"
        "此外，仓库中的 4 项冒烟测试覆盖图加载、金标路径、搜索与预测，均通过。"
    )
    add_figure(doc, "fig3_system.png", 15.3,
               "图 3　Hybrid-KGQA 前端实际运行界面（测试样例 test-9：Clifford Rose 参演电影的编剧）。")

    add_h2(doc, "4.2 Token 预算、缓存与复现")
    add_body(doc,
        "大模型调用使用千问 AI 平台北京地域的 OpenAI 兼容接口，模型为 qwen3.7-flash，显式设置 enable_thinking=false、temperature=0、"
        "max_tokens=100。每道题只调用一次，A*、MCTS 和遗传算法重排共用本次返回的关系链分数；"
        "没有在搜索的每个节点或每个 MCTS 模拟中重复调用模型。响应以 prompt 版本、完整消息和请求体的 SHA-256 为键缓存，"
        "并在 cache/usage.json 中累计实际 token 数。预算检查会在调用前拒绝超出上限的请求。"
    )
    add_body(doc,
        "本实验对 1000 道题各调用一次，加上 11 次提示词探测与连通性测试，共 1011 次调用；输入 360,470 tokens，"
        "输出 29,312 tokens，合计 389,782 tokens。以平台公开的 qwen3.7-flash 价格估算，约合人民币 0.0955 元（以实际账单为准）[8]。"
        "这个成本水平说明，在课程项目规模下，把大模型限制在“一次一题的关系链先验”完全可行，不需要购买 GPU 或部署本地模型。"
        "代码、固定样本切分、缓存校验脚本、实验脚本与图表生成脚本都留在仓库中；只有 .secrets/ 与 cache/ 被 .gitignore 排除，"
        "以避免把 API key 或调用记录误提交。"
    )

    add_h1(doc, "五、实验与分析")
    add_h2(doc, "5.1 数据与实验协议")
    add_body(doc,
        "实验使用 MetaQA 2-hop vanilla 文本与配套电影知识图谱：图谱含 134,741 条三元组、43,234 个实体和 9 类关系，"
        "其中 7 类关系展开为 14 个有向动作；2-hop 原始划分含 118,980 条训练题、14,872 条开发题和 14,872 条测试题。"
        "为贴近课程的小样本设定并控制 API 消耗，本文从训练题中随机取 400 条作为检索记忆库；从开发集中随机取 400 条作 dev_opt"
        "（其中 300 条用于遗传算法训练、100 条用于验证选模），另取 100 条作 dev_cal；从测试集中随机取 500 条作为最终测试。"
        "全部使用固定随机种子，测试集不参与提示词、权重、温度和阈值的任何选择。具体设置见表 1。"
    )
    t1 = [
        ["知识图谱", "134,741 条三元组；43,234 个实体；7 类关系扩展为 14 个有向动作"],
        ["原始 2-hop 划分", "训练 118,980；开发 14,872；测试 14,872"],
        ["检索记忆库", "从训练题随机取 400 条；TF-IDF 词 + bigram；top-12 邻居"],
        ["开发集 dev_opt", "400 条：300 条用于 GA 训练，100 条用于验证选择"],
        ["校准集 dev_cal", "另 100 条开发题：仅用于温度 T 与拒答阈值选择"],
        ["固定测试集", "500 条测试题：仅在最终配置冻结后评估"],
    ]
    add_table(doc, "表 1　数据、样本与实验协议", ["项目", "设置"], t1, [3.2, 13.4])
    add_note(doc, "注：本文的 dev_opt 与 dev_cal 不相交；三组随机采样使用固定种子。图谱中的评分与投票数两列未纳入 14 个动作。")

    add_h2(doc, "5.2 评价指标与对比方法")
    add_body(doc,
        "主要指标为答案集精确匹配率（Exact Match，简称 Exact）：将候选关系链实例化所得的答案集合去掉主题实体后，"
        "必须与金标答案集合完全相等才算正确，这比“命中任意一个答案”更严格。辅以逐题 F1 的宏平均（Macro-F1），"
        "以及平均评估路径数（对候选池中所有关系链对应的具体二跳路径条数去重求和）。后者度量搜索实际触及的图谱路径规模，"
        "而不是实际运行时延。置信度评价使用 10 等分箱的期望校准误差（ECE）与 Brier 分数；拒答评价报告覆盖率、"
        "已作答准确率和被拒答但原本会答错的题数。"
    )
    add_body(doc,
        "对比方法按路线逐级增加组件：BFS 加词面启发式（无 LLM、检索和训练）；A* 加 LLM 语义引导（初始权重，无 MCTS、检索）；"
        "A*+MCTS+LLM+GA（不启用检索特征）；完整系统（再加入对比检索特征并按最终 GA 权重重排）。"
        "另给出 BFS 全部候选加最终重排的上界参考，用来看剪枝搜索为准确率付出的代价。"
    )

    add_h2(doc, "5.3 主结果")
    main_rows = []
    main = META["test"]
    names = [
        ("BFS-Lexical", "BFS + 词面启发式"),
        ("AStar-LLM", "A* + LLM 语义引导"),
        ("HybridGA-NoRetrieval", "A*+MCTS+LLM+GA（无检索）"),
        ("Full", "完整系统"),
        ("BFS-FinalWeights", "BFS 全部候选 + 最终重排（上界参考）"),
    ]
    for key, label in names:
        r = main[key]
        main_rows.append([label, f"{r['exact']}/{r['n']} ({r['accuracy']*100:.1f}%)", f"{r['macro_f1']:.4f}", f"{r['avg_evaluated_paths']:.1f}"])
    add_table(doc, "表 2　固定测试集上的主结果（test=500）", ["方法", "Exact", "Macro-F1", "平均评估路径"], main_rows, [7.0, 3.1, 3.0, 3.5])
    add_figure(doc, "fig2_results.png", 15.5, "图 2　主结果：准确率（左）与平均评估路径数（右）。完整系统以约四分之一的路径评估量达到与 BFS 上界参考相近的准确率。")
    add_body(doc,
        "表 2 与图 2 给出测试集主结果。词面 BFS 的 Exact 只有 41.4%，说明仅靠关系关键词无法区分方向与问题意图；"
        "加入 LLM 语义引导后，A* 在平均只评估 71.5 条路径的情况下达到 92.6%。加入无检索的 GA 重排后达到 96.4%；"
        "完整系统的 Exact 为 495/500（99.0%），Macro-F1 为 0.9933，平均评估路径为 152.65，比 BFS 上界参考的 603.12 少 74.7%。"
        "BFS 全部候选加最终重排得到 497/500（99.4%），比完整系统多 2 题，但需要约 4 倍的路径评估量；"
        "两者的 95% Wilson 置信区间高度重叠（完整系统约 97.7%～99.6%，上界参考约 98.3%～99.8%），0.4 个百分点不宜过度解读。"
        "因此更准确的结论是：在几乎不牺牲准确率的前提下，混合搜索显著减少了需要实例化与排序的图谱路径规模。"
    )

    add_h2(doc, "5.4 消融分析")
    ablation_rows = []
    for key, label in [
        ("Full", "完整系统"),
        ("Abl-NoMCTS", "去掉 MCTS（仅 A* 候选）"),
        ("Abl-NoRetrieval", "去掉对比检索特征"),
        ("Abl-NoGA-initialHybrid", "去掉 GA（用初始人工权重）"),
    ]:
        r = main[key]
        ablation_rows.append([label, f"{r['exact']}/{r['n']}", f"{r['macro_f1']:.4f}", f"{r['avg_evaluated_paths']:.1f}"])
    add_table(doc, "表 3　在完整系统上逐项去掉组件的消融结果（test=500）", ["设置", "Exact", "Macro-F1", "平均评估路径"], ablation_rows, [7.3, 3.0, 3.1, 3.2])
    add_body(doc,
        "从表 3 看，去掉对比检索特征会让 Exact 从 495 降到 480（−15 题，−3.0 个百分点），是当前轻量设置下最大的单模块增益；"
        "去掉 GA 权重会降到 493，去掉 MCTS 会降到 494。MCTS 和 GA 的绝对增量只有 1～2 题，不宜声称它们有统计学上的显著作用。"
        "进一步的观察是：在 A* 后直接运行 MCTS 但沿用初始纯 LLM 权重时，Exact 为 459/500，反而低于只用 A* 的 463/500；"
        "经过 GA 优化后，含 MCTS 的候选池可以达到 495/500。这说明“生成更多候选”本身不是收益，候选扩展需要与重排权重、"
        "检索特征共同调整；这也是本文将遗传算法放在混合搜索之后、而不是孤立优化的原因。"
    )
    add_body(doc,
        "对比 BFS 与 A* 还可以看到搜索策略的价值：BFS 全部候选加最终重排虽达到 99.4%，但平均评估 603.1 条路径；"
        "完整系统只评估 152.65 条。消融中的“无 MCTS”只评估 71.5 条路径，Exact 为 494/500，说明在目标以准确率为主时，"
        "A* 单独已经相当强；MCTS 更像补充探索的保险，而不是决定性组件。这个结果与两跳动作空间较小（平均 8.11 条可执行关系链）"
        "的事实一致。"
    )

    add_h2(doc, "5.5 置信度校准与拒答")
    rel = META["reliability"]["test"]
    cal_rows = [
        ["校准前（T=1）", f"{rel['raw']['ece_10bin']:.4f}", f"{rel['raw']['brier']:.4f}", f"{rel['raw']['coverage']*100:.1f}%", f"{rel['raw']['answered_accuracy']*100:.2f}%"],
        ["校准后（T=0.2，τ=0.85）", f"{rel['calibrated']['ece_10bin']:.4f}", f"{rel['calibrated']['brier']:.4f}", f"{rel['calibrated']['coverage']*100:.1f}%", f"{rel['calibrated']['answered_accuracy']*100:.2f}%"],
    ]
    add_table(doc, "表 4　测试集置信度校准与选择性作答", ["设置", "ECE↓", "Brier↓", "覆盖率", "已作答准确率"], cal_rows, [4.0, 2.8, 2.8, 3.3, 3.7])
    add_body(doc,
        "表 4 与图 4 显示，未经校准的 top-1 softmax 平均置信度为 0.866，而实际准确率为 0.990，说明它明显欠自信，ECE 为 0.1251。"
        "温度缩放后平均置信度为 0.996，ECE 降至 0.0069，Brier 分数从 0.0301 降至 0.0077。校准没有改变 top-1 答案，"
        "因为温度只做单调缩放；它的作用在于让分数可以解释为近似正确概率，并支持阈值决策。"
        "阈值 τ=0.85 时，500 题中 496 题作答（覆盖率 99.2%），已作答准确率 99.40%；4 次拒答中有 2 次原本会答错，"
        "剩余 3 个错误仍是高置信错误。换言之，拒答减少了部分风险，但并没有消除高置信错误。"
    )
    add_body(doc,
        "需要警惕的是，T=0.2 与 τ=0.85 都只在 100 条 dev_cal 题上选出，样本较小；如果测试分布更复杂，温度可能需要重新拟合。"
        "在 400 条 dev_opt 上，校准后 ECE 也从 0.135 降到 0.008，说明方向具有一致性，但仍不能把这一结果外推到其他数据集。"
    )
    add_figure(doc, "fig4_calibration.png", 14.5, "图 4　测试集可靠性图（左）及校准前后的 ECE、Brier 对比（右）。温度 T 只在 dev_cal 上拟合。")

    add_h2(doc, "5.6 错误分析")
    add_body(doc,
        "完整系统在 500 道测试题上共有 5 个错误，其中 2 个被拒答，3 个以高置信度答错。典型错误包括："
        "问题“what genres are the films directed by [Anthony Hopkins] in”被选成了“参演电影→类型”（S-→G+）而不是“执导电影→类型”（D-→G+），"
        "预测出大量类型且置信度只有 0.601，系统正确地拒答；问题“the screenwriter [Nicholas Jarecki] co-wrote movies with who”"
        "被选成 W-→D+，把共同编剧误判为导演关系，置信度 0.614，也被拒答。"
        "另外三例是高置信错误，例如“who are film co-directors of [Jack Gold]”选择了 D-→S+，输出演员而不是共同导演；"
        "“which films share the same director of [Two Girls and a Guy]”选择了 D+→W-（同编剧）而非 D+→D-（同导演），"
        "置信度接近 1.0。"
    )
    add_body(doc,
        "这些错误集中在“同一/共同导演、编剧、演员”这类需要区分关系方向和关系角色的表述上：词面关键词往往同时命中多个关系，"
        "LLM 也可能把“共同执导”理解成“参演”或“执导”；而本文没有使用实体类型、关系约束或答案类型检查。"
        "另一方面，2 个被拒答案例是模型低置信度时暴露出来的，说明校准确实捕捉到了部分不确定性；"
        "但仍有 3 个错误获得高置信度，提示仅靠分数校准不能替代更好的关系语义建模。"
    )

    add_h1(doc, "六、问题与改进")
    add_h2(doc, "6.1 研究局限")
    add_body(doc,
        "第一，本文只处理 MetaQA 2-hop 电影领域问题，关系动作空间只有 14 个，可执行关系链平均 8.11 条，搜索树很浅；"
        "在这种设定下，A* 的限宽搜索已经接近穷举上界，MCTS 的增量自然有限，不能据此推断它在 3-hop 或开放域问题上的价值。"
        "第二，检索记忆库只取 400 条训练题，是为了突出小样本条件并控制 API 调用；MetaQA 原始训练题有 118,980 条，"
        "如果使用全部数据或神经检索器，结果可能改变。第三，MetaQA 的模板化问法强烈，TF-IDF 检索在 400 条记忆上已经很强，"
        "这可能高估了检索增强在真实开放问题上的收益。"
    )
    add_body(doc,
        "第四，LLM 只给出关系链先验，没有利用实体类型、问题焦点、答案数量或路径一致性等约束，方向错误仍会出现；"
        "第五，100 条校准题和 300 条 GA 训练题规模较小，权重和温度存在过拟合风险，测试集 500 题也只能给出较宽的置信区间。"
        "第六，本文的“平均评估路径数”衡量的是确定性搜索实际实例化的路径规模，不等同于运行时间；实际系统还会受到网络延迟、"
        "缓存命中和 Python 解释开销影响。"
    )
    add_h2(doc, "6.2 改进方向")
    add_body(doc,
        "后续可以从四个方向改进：其一，扩展到 3-hop、NTM 释义问法和中文知识图谱，验证 MCTS 与遗传算法在更大搜索空间中的价值；"
        "其二，加入实体类型与问题焦点约束，并训练成对关系分类器或更强的重排器，专门处理“共同导演/共同编剧/同演员”等易混关系；"
        "其三，使用更大的检索记忆库和稠密对比检索，评估不同记忆规模下的收益曲线；其四，采用更大规模的独立校准集、"
        "保形预测或风险控制方法，并把“拒答”扩展为“请求澄清”或“返回带置信区间的答案集”。"
    )
    add_body(doc,
        "在系统层面，可以把目前的标准库文件接口部署为可配置的服务，使用批量推理或本地小模型降低大规模调用成本；"
        "也可以增加人工反馈入口，把用户纠正过的关系链写入小规模校准集，持续修正温度和拒答阈值。"
    )

    add_h1(doc, "七、结论")
    add_body(doc,
        "本文面向 MetaQA 2-hop 知识图谱问答，实现了一个融合 A*、MCTS、遗传算法、大模型语义引导、对比检索和小样本校准的轻量混合系统。"
        "在 500 条固定测试题上，系统的答案集精确匹配率达到 99.0%，平均评估路径数比 BFS 减少 74.7%；"
        "对比检索、GA 和置信度校准均带来了可测的增益，温度缩放将 ECE 从 0.125 降至 0.0069，4 次拒答中有 2 次避免了原本的错误。"
        "同时，消融显示 MCTS 在两跳场景中的增益较小，错误主要来自关系方向歧义和回答集合边界。"
    )
    add_body(doc,
        "本项目的经验是：在课程级小样本场景里，与其让大模型自由生成，不如把它放在关系层做语义引导，让答案始终由知识图谱提供；"
        "同时要用独立开发集训练和校准重排，而不是把最终答案寄托在单次模型判断上。对于更复杂的多跳问题，"
        "还需要更强的语义建模、类型约束和更严格的可靠性评估。"
    )

    add_h1(doc, "数据与代码可用性")
    add_body(doc,
        f"课程项目的源代码、固定样本切分、实验脚本、图表和缓存校验材料见 GitHub 仓库：{COVER['github']}。"
        "MetaQA 数据来自文献[1]的公开数据集，本实验使用 2-hop vanilla 子集；数据许可为 Creative Commons Public License Attribution 3.0 Unported。"
    )

    # References
    refs = [
        "[1] ZHANG Y, DAI H, KOZAREVA Z, et al. Variational reasoning for question answering with knowledge graph[C]//Proceedings of the 32nd AAAI Conference on Artificial Intelligence. 2018: 6069–6076.",
        "[2] HART P E, NILSSON N J, RAPHAEL B. A formal basis for the heuristic determination of minimum cost paths[J]. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100–107.",
        "[3] KOCSIS L, SZEPESVÁRI C. Bandit based Monte-Carlo planning[C]//Machine Learning: ECML 2006. Berlin: Springer, 2006: 282–293.",
        "[4] HOLLAND J H. Adaptation in Natural and Artificial Systems[M]. Ann Arbor: University of Michigan Press, 1975.",
        "[5] GUO C, PLEISS G, SUN Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning. PMLR, 2017: 1321–1330.",
        "[6] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems. 2020, 33: 9459–9474.",
        "[7] GAO T, YAO X, CHEN D. SimCSE: Simple contrastive learning of sentence embeddings[C]//Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing. 2021: 6894–6910.",
        "[8] 千问AI平台. 模型价格[EB/OL]. https://platform.qianwenai.com/docs/developer-guides/getting-started/model-prices (访问日期：2026-12-25).",
    ]
    p = doc.add_paragraph()
    fmt_para(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6, line=1.15, first_indent=False, keep=True)
    r = p.add_run("参 考 文 献")
    set_run_font(r, size=14.5, bold=True, east="黑体")
    for ref in refs:
        p = doc.add_paragraph()
        fmt_para(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=2, line=1.12, first_indent=False, left=0.75, hanging=0.75)
        r = p.add_run(ref)
        set_run_font(r, size=9.0, east="宋体", latin="Times New Roman")


def build(output: Path = OUT_DOCX):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.1)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.header_distance = Cm(1.1)
    sec.footer_distance = Cm(1.1)
    sec.different_first_page_header_footer = True
    add_page_number_footer(sec)

    # Normal style default: Chinese Song, English Times New Roman.
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(BODY_SIZE)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    doc.core_properties.title = "融合 A*／MCTS、遗传算法与大模型语义引导的知识图谱多跳问答方法"
    doc.core_properties.subject = "人工智能期末课程论文"
    doc.core_properties.author = COVER["name"]

    cover_page(doc)
    doc.add_page_break()
    body(doc)
    doc.save(str(output))
    print("wrote", output, "bytes", output.stat().st_size)


if __name__ == "__main__":
    build()
