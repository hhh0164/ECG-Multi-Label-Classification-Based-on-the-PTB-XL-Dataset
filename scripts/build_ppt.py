#!/usr/bin/env python
"""生成汇报 PPT（万晶宇 整合版）。

读取 ``outputs/final/`` 的最终评估产物，生成 ``report/02_汇报PPT.pptx``（11 页，16:9）。
用法::

    python scripts/build_ppt.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.label_mapping import LABELS as _SOURCE_LABELS  # noqa: E402

OUT = REPO_ROOT / "outputs" / "final"
DATA = REPO_ROOT / "outputs" / "data"
FIG = REPO_ROOT / "outputs" / "figures"
REPORT_DIR = REPO_ROOT / "report"

LABELS = list(_SOURCE_LABELS)
LABEL_DESC = {"NORM": "正常", "MI": "心肌梗死", "STTC": "ST-T 改变", "CD": "传导异常", "HYP": "肥厚"}

NAVY = RGBColor(0x14, 0x2D, 0x50)
BLUE = RGBColor(0x2F, 0x6F, 0xB0)
LIGHT_BLUE = RGBColor(0xEA, 0xF2, 0xFB)
ORANGE = RGBColor(0xEF, 0x6C, 0x00)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
RED = RGBColor(0xC6, 0x28, 0x28)
GRAY = RGBColor(0x55, 0x5F, 0x6B)
LIGHT_GRAY = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_run_font(run, size: float = 16, bold: bool = False, color: RGBColor = GRAY,
                 name: str = "Microsoft YaHei") -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    r_pr = run._r.get_or_add_rPr()
    ea = r_pr.find(qn("a:ea"))
    if ea is None:
        ea = r_pr.makeelement(qn("a:ea"), {})
        r_pr.append(ea)
    ea.set("typeface", name)
    latin = r_pr.find(qn("a:latin"))
    if latin is not None:
        latin.set("typeface", name)


def add_textbox(slide, left: float, top: float, width: float, height: float, text: str = "",
                size: float = 16, bold: bool = False, color: RGBColor = GRAY,
                align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing: float = 1.15) -> Any:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        set_run_font(run, size=size, bold=bold, color=color)
    return box


def add_bullets(slide, left: float, top: float, width: float, height: float,
                items: Sequence[str], size: float = 16, color: RGBColor = GRAY,
                bullet: str = "• ", space_after: float = 6, line_spacing: float = 1.15) -> Any:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = bullet + item
        set_run_font(run, size=size, color=color)
    return box


def add_rect(slide, left: float, top: float, width: float, height: float,
             fill: RGBColor, line: RGBColor | None = None, radius: bool = False) -> Any:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    if radius:
        shape.adjustments[0] = 0.08
    return shape


def add_title(slide, title: str, section: str | None = None) -> None:
    add_rect(slide, 0, 0, 13.333, 0.82, NAVY)
    add_rect(slide, 0, 0.82, 13.333, 0.055, ORANGE)
    add_textbox(slide, 0.45, 0.14, 11.6, 0.58, title, size=23, bold=True, color=WHITE,
                anchor=MSO_ANCHOR.MIDDLE)
    if section:
        add_textbox(slide, 11.9, 0.18, 1.05, 0.45, section, size=11, color=RGBColor(0xBF, 0xD3, 0xEC),
                    align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 0.45, 1.03, 12.45, 0.018, RGBColor(0xD5, 0xDC, 0xE3))


def add_footer(slide, page: int, total: int = 11) -> None:
    add_rect(slide, 0.45, 7.12, 12.45, 0.012, RGBColor(0xD5, 0xDC, 0xE3))
    add_textbox(slide, 0.45, 7.16, 8.5, 0.25, "PTB-XL ECG 多标签分类（NORM / MI / STTC / CD / HYP）",
                size=9, color=RGBColor(0x8A, 0x94, 0x9E))
    add_textbox(slide, 11.7, 7.16, 1.2, 0.25, f"{page} / {total}", size=9,
                color=RGBColor(0x8A, 0x94, 0x9E), align=PP_ALIGN.RIGHT)


def add_image_fit(slide, path: Path, left: float, top: float, width: float | None = None,
                  height: float | None = None) -> None:
    if not path.is_file():
        add_textbox(slide, left, top, width or 2.0, 0.4, f"[缺少图片 {path.name}]", size=10, color=RED)
        return
    with Image.open(path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    if width is not None and height is None:
        height = width / aspect
    elif height is not None and width is None:
        width = height * aspect
    if width is None or height is None:
        width, height = 3.0, 3.0 / aspect
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))


def add_table(slide, headers: Sequence[str], rows: Sequence[Sequence[Any]], left: float, top: float,
              width: float, height: float, col_widths: Sequence[float] | None = None,
              font_size: float = 12, header_size: float = 12, first_col_bold: bool = False,
              highlight_rows: set[int] | None = None, header_fill: RGBColor = NAVY) -> Any:
    row_count = len(rows) + 1
    shape = slide.shapes.add_table(row_count, len(headers), Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    table.first_row = True
    table.horz_banding = False
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(width * cw / total)
    for i, header in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Pt(4)
        cell.margin_right = Pt(4)
        cell.margin_top = Pt(2)
        cell.margin_bottom = Pt(2)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = str(header)
        set_run_font(run, size=header_size, bold=True, color=WHITE)
    highlight_rows = highlight_rows or set()
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xF3, 0xE0) if r_idx in highlight_rows else (
                LIGHT_GRAY if r_idx % 2 == 0 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Pt(4)
            cell.margin_right = Pt(4)
            cell.margin_top = Pt(1)
            cell.margin_bottom = Pt(1)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            bold = (r_idx in highlight_rows) or (first_col_bold and c_idx == 0)
            set_run_font(run, size=font_size, bold=bold,
                         color=NAVY if bold else RGBColor(0x33, 0x3D, 0x48))
    return table


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def new_slide(prs: Presentation, background: RGBColor = WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = background
    return slide


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUT / "metrics_summary.json").read_text(encoding="utf-8"))
    threshold_analysis = json.loads((OUT / "threshold_analysis.json").read_text(encoding="utf-8"))
    dataset_summary = json.loads((DATA / "dataset_summary.json").read_text(encoding="utf-8"))
    data_stats = pd.read_csv(DATA / "data_stats.csv").set_index("label").loc[LABELS]
    metrics_test = pd.read_csv(OUT / "metrics_test.csv").set_index("label").loc[LABELS + ["macro", "micro"]]
    conf = pd.read_csv(OUT / "confusion_matrices" / "confusion_test.csv").set_index("label").loc[LABELS]
    errors = pd.read_csv(OUT / "error_cases" / "error_cases.csv")
    comparison = pd.read_csv(OUT / "model_comparison.csv").set_index("experiment")
    thresholds = summary["thresholds"]
    test_macro = metrics_test.loc["macro"]
    test_micro = metrics_test.loc["micro"]
    val_macro = summary["metrics"]["val"]["macro"]
    test_metrics = summary["metrics"]["test"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # -----------------------------------------------------------------
    # Slide 1: Cover
    # -----------------------------------------------------------------
    slide = new_slide(prs, NAVY)
    add_rect(slide, 0, 0, 0.22, 7.5, ORANGE)
    add_textbox(slide, 0.9, 1.35, 11.5, 0.5, "PTB-XL v1.0.3  ·  12 导联 ECG 多标签分类",
                size=18, color=RGBColor(0xBF, 0xD3, 0xEC))
    add_textbox(slide, 0.9, 1.95, 11.8, 1.8,
                "基于 PTB-XL 的 12 导联心电图\n五类诊断超类多标签分类",
                size=38, bold=True, color=WHITE, line_spacing=1.12)
    add_rect(slide, 0.9, 4.08, 2.2, 0.06, ORANGE)
    add_textbox(slide, 0.9, 4.35, 11.6, 0.55,
                "NORM  ·  MI  ·  STTC  ·  CD  ·  HYP", size=22, bold=True,
                color=RGBColor(0xFF, 0xB7, 0x4A))
    add_textbox(slide, 0.9, 5.25, 11.6, 0.5,
                "ECGResNet1D wide（exp13） ·  9.65 M 参数 ·  测试集 macro-AUROC 0.9288",
                size=16, color=RGBColor(0xD9, 0xE4, 0xF2))
    add_textbox(slide, 0.9, 6.15, 11.6, 0.9,
                "周硕：数据与标签　|　王恒：模型与训练　|　万晶宇：评估、错误分析与文档\n"
                "2026 年 12 月 23 日　·　课程作业汇报",
                size=13, color=RGBColor(0xBF, 0xD3, 0xEC), line_spacing=1.3)
    add_notes(slide, "开场（约 15 秒）：本组基于 PTB-XL v1.0.3 完成 12 导联 ECG 五类诊断超类多标签分类。"
                     "标签顺序固定 NORM/MI/STTC/CD/HYP，最终模型 exp13 测试 macro-AUROC 0.9288。")

    # -----------------------------------------------------------------
    # Slide 2: Background & task definition
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "研究背景与任务定义", "01")
    add_textbox(slide, 0.55, 1.25, 5.9, 0.4, "为什么是多标签分类？", size=18, bold=True, color=NAVY)
    add_bullets(slide, 0.55, 1.75, 5.9, 3.6, [
        "ECG 是临床最常用的无创心脏电活动检查；单条 12 导联、10 s 记录可同时存在多种诊断表现。",
        "例如心肌梗死（MI）与 ST-T 改变（STTC）常同时出现，类别并非互斥，不能用 softmax 多分类。",
        "PTB-XL v1.0.3 提供 21,799 条 10 s 记录与结构化 SCP-ECG 诊断陈述，适合多标签建模。",
        "评价不只看 Accuracy：采用每类 AUROC / AUPRC / Precision / Recall / F1，以及 macro / micro 汇总。",
    ], size=15, space_after=8)
    add_rect(slide, 6.75, 1.25, 5.95, 5.55, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_textbox(slide, 7.05, 1.42, 5.35, 0.4, "任务形式化", size=18, bold=True, color=NAVY)
    add_textbox(slide, 7.05, 1.9, 5.35, 0.4, "输入：x ∈ R^(12 × 1000)  （12 导联 × 100 Hz × 10 s）",
                size=14.5, color=GRAY)
    add_textbox(slide, 7.05, 2.35, 5.35, 0.4, "输出：5 个独立 sigmoid 概率  p_c = σ(f_θ(x)_c)",
                size=14.5, color=GRAY)
    add_textbox(slide, 7.05, 2.95, 5.35, 0.4, "五类诊断超类（固定顺序）", size=14, bold=True, color=NAVY)
    chips = [("NORM", "正常"), ("MI", "心肌梗死"), ("STTC", "ST-T 改变"), ("CD", "传导异常"), ("HYP", "肥厚")]
    y = 3.45
    for name, desc in chips:
        add_rect(slide, 7.15, y, 1.05, 0.43, NAVY, radius=True)
        add_textbox(slide, 7.15, y + 0.03, 1.05, 0.35, name, size=13, bold=True, color=WHITE,
                    align=PP_ALIGN.CENTER)
        add_textbox(slide, 8.35, y + 0.03, 4.0, 0.35, f"{desc}", size=13, color=GRAY)
        y += 0.52
    add_textbox(slide, 7.05, 6.05, 5.4, 0.6,
                "评价口径：AUROC/AUPRC 与阈值无关；P/R/F1 需先选定阈值。\n"
                "模型选择只看验证集 macro-AUROC；测试集只做最终评估。",
                size=12.5, color=BLUE, line_spacing=1.25)
    add_footer(slide, 2)
    add_notes(slide, "背景与任务（约 1 分钟）：ECG 是多标签任务，模型对 5 类超类分别输出独立 sigmoid 概率。"
                     "指标以每类 AUROC/AUPRC/P/R/F1 与 macro/micro 为主，测试集严格留作最终评估。")

    # -----------------------------------------------------------------
    # Slide 3: Dataset & label mapping
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "数据集与标签映射", "02")
    add_textbox(slide, 0.55, 1.25, 5.7, 0.4, "PTB-XL v1.0.3（100 Hz）", size=18, bold=True, color=NAVY)
    add_bullets(slide, 0.55, 1.75, 5.8, 4.3, [
        "21,799 条记录，18,869 名患者；每条 12 导联、10 s、100 Hz（1000 采样点）。",
        "scp_statements.csv 共 71 个 SCP 代码，其中 diagnostic=1 的 44 个映射到五个超类。",
        "非诊断代码（节律/形态等）占代码实例 49.64%，正确丢弃；411 条无诊断代码记录保留为全 0 标签。",
        "默认忽略 likelihood：代码出现即阳性，与 PTB-XL 官方示例一致。",
        "单条输入张量 [12, 1000]，float32；全项目统一导联顺序与标签顺序。",
    ], size=14.5, space_after=8)
    add_textbox(slide, 6.7, 1.25, 6.1, 0.4, "五个超类的阳性分布", size=18, bold=True, color=NAVY)
    rows = []
    for label in LABELS:
        rows.append([
            label, LABEL_DESC[label], f"{int(data_stats.loc[label, 'positives']):,}",
            f"{float(data_stats.loc[label, 'ratio']) * 100:.2f}%",
        ])
    add_table(slide, ["超类", "含义", "阳性记录数", "占比"], rows,
              left=6.7, top=1.78, width=6.05, height=2.35,
              col_widths=[1.2, 2.0, 1.7, 1.2], font_size=13, header_size=13,
              first_col_bold=True)
    add_rect(slide, 6.7, 4.45, 6.05, 2.3, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_textbox(slide, 7.0, 4.65, 5.5, 0.4, "映射示例（记录 → 五维标签）", size=14.5, bold=True, color=NAVY)
    add_textbox(slide, 7.0, 5.1, 5.5, 1.45,
                "scp_codes = {LVH:50, NDT:100, IVCD:100, SR:0}\n"
                "  → LVH→HYP，NDT→STTC，IVCD→CD，SR 非诊断丢弃\n"
                "  → y = [0, 0, 1, 1, 1]（STTC, CD, HYP）\n"
                "scp_codes = {NORM:100} → y = [1, 0, 0, 0, 0]",
                size=12, color=GRAY, line_spacing=1.35)
    add_footer(slide, 3)
    add_notes(slide, "数据与标签（约 1.5 分钟）：数据来自 PTB-XL v1.0.3，100 Hz；标签只用 44 个 diagnostic=1 的 SCP 代码，"
                     "映射到 NORM/MI/STTC/CD/HYP。注意 411 条无诊断代码记录保留为全 0，这是后续错误分析中标签噪声的重要来源。")

    # -----------------------------------------------------------------
    # Slide 4: Label distribution & co-occurrence
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "标签分布、共现与多标签特征", "02")
    add_image_fit(slide, DATA / "label_distribution.png", 0.35, 1.28, width=6.35)
    add_image_fit(slide, DATA / "label_cooccurrence.png", 7.75, 1.22, width=4.85)
    add_rect(slide, 0.45, 5.52, 12.45, 1.35, LIGHT_GRAY, radius=True)
    add_bullets(slide, 0.7, 5.65, 12.0, 1.1, [
        "类别不平衡：NORM 43.64% vs HYP 12.15%（约 3.6:1）；多标签记录 5,144 条（23.60%），最多 4 个标签。",
        "共现：MI–CD 1,794 条、STTC–HYP 1,509 条、MI–STTC 1,339 条；NORM 与 MI/HYP 几乎互斥，NORM–CD 415 条（轻度传导异常但大致正常）。",
    ], size=13.0, space_after=4)
    add_footer(slide, 4)
    add_notes(slide, "标签分布（约 1 分钟）：NORM 最多（43.64%），HYP 最少（12.15%），不平衡会影响小类召回；"
                     "多标签记录占 23.6%，共现结构（MI-CD、STTC-HYP）提示可利用标签相关性。")

    # -----------------------------------------------------------------
    # Slide 5: Preprocessing & split
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "预处理与数据划分", "03")
    add_textbox(slide, 0.55, 1.25, 6.1, 0.4, "预处理流程", size=18, bold=True, color=NAVY)
    add_bullets(slide, 0.55, 1.78, 6.2, 3.9, [
        "读取 records100/（wfdb）；逐条校验采样率 100 Hz、导联顺序与形状。",
        "逐导联 z-score：x' = (x − μ_c)/σ_c；μ_c、σ_c 仅由训练集 17,418 条拟合，保存为 normalization.json。",
        "胸导联 V1–V6 标准差 0.23–0.34 mV，明显大于肢体导联 0.14–0.17 mV → 逐导联归一化必要。",
        "未做重采样、滤波或去基线漂移；训练时可选数据增强（噪声、幅值、时移、导联置零、时间遮挡）。",
    ], size=14.5, space_after=8)
    add_textbox(slide, 7.0, 1.25, 5.7, 0.4, "官方 strat_fold 划分与防泄漏", size=18, bold=True, color=NAVY)
    split = dataset_summary["split_sizes"]
    split_rows = [
        ["训练集", "1–8", f"{split['train']['records']:,}", f"{split['train']['patients']:,}"],
        ["验证集", "9", f"{split['val']['records']:,}", f"{split['val']['patients']:,}"],
        ["测试集", "10", f"{split['test']['records']:,}", f"{split['test']['patients']:,}"],
    ]
    add_table(slide, ["集合", "fold", "记录数", "患者数"], split_rows,
              left=7.0, top=1.8, width=5.7, height=1.9,
              col_widths=[1.5, 0.9, 1.7, 1.6], font_size=13, header_size=13)
    add_rect(slide, 7.0, 4.0, 5.7, 2.6, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_bullets(slide, 7.25, 4.2, 5.2, 2.25, [
        "患者集合两两交集：train∩val = train∩test = val∩test = 0；无患者跨集合（leakage_check.json）。",
        "测试集只用于最终评估；归一化参数与 pos_weight 只来自训练集；阈值只能在验证集选择。",
        "划分文件 split.csv 是训练、评估、错误分析的唯一来源。",
    ], size=13, space_after=5)
    add_footer(slide, 5)
    add_notes(slide, "预处理与划分（约 1 分钟）：归一化只用训练集拟合，采用官方 fold 1–8/9/10，患者不跨集合；"
                     "测试集只用于最终评估，阈值选择只在验证集上进行。")

    # -----------------------------------------------------------------
    # Slide 6: Model architecture
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "主模型：ECGResNet1D wide（exp13）", "04")
    add_image_fit(slide, FIG / "model_architecture.png", 1.37, 1.1, width=10.6)
    add_rect(slide, 0.45, 5.98, 12.45, 0.98, LIGHT_GRAY, radius=True)
    add_bullets(slide, 0.7, 6.05, 12.0, 0.88, [
        "9.65 M 参数：多尺度 stem（k=15/7/3）+ 4 个 stage × 2 个 SE-ResBlock（96→192→384→768）+ GAP‖GMP + MLP 头。",
        "SE 通道注意力（reduction=8）、Stochastic Depth（最大 0.20）、Dropout 0.40；5 个独立 sigmoid 输出（非 softmax）。",
    ], size=12.8, space_after=2)
    add_footer(slide, 6)
    add_notes(slide, "模型结构（约 1.5 分钟，王恒主讲）：ECGResNet1D wide，9.65M 参数。多尺度 stem 适配 QRS/P/T 等不同时间尺度；"
                     "SE 做通道重标定，DropPath 与 Dropout 抑制过拟合；GAP+GMP 兼顾整体形态与局部异常；输出 5 个独立 sigmoid。")

    # -----------------------------------------------------------------
    # Slide 7: Training & comparison
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "训练设置与对比实验", "04")
    add_rect(slide, 0.45, 1.22, 5.15, 5.7, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_textbox(slide, 0.7, 1.38, 4.7, 0.4, "exp13 训练设置", size=17, bold=True, color=NAVY)
    add_bullets(slide, 0.7, 1.85, 4.7, 4.85, [
        "损失：BCEWithLogitsLoss，label_smoothing=0.03，pos_weight 关闭。",
        "优化器：AdamW，lr=7e-4，weight_decay=0.03；4 epoch warmup + 余弦退火。",
        "Batch 128，AMP fp16；EMA decay=0.999；梯度裁剪 5.0。",
        "早停：验证集 macro-AUROC，patience=15；最佳 epoch 24（val AUROC 0.9344）。",
        "增强：噪声 σ=0.06、幅值 0.85–1.15、时移 ±120 点、导联置零 0.12、时间遮挡 12%。",
        "硬件：RTX 4060 Laptop 8 GB；PyTorch 2.11.0+cu128；Python 3.14。",
    ], size=12.6, space_after=6)
    add_textbox(slide, 5.9, 1.22, 7.0, 0.4, "主要对比实验（验证集 macro-AUROC 排序）", size=17, bold=True, color=NAVY)
    desc_map = {
        "exp1_cnn1d_baseline": "CNN1D 基线（38 K）",
        "exp2_ecg_resnet1d": "ECGResNet1D（4.30 M）",
        "exp3_ecg_resnet1d_posweight": "+ pos_weight",
        "exp4_ecg_resnet1d_augment": "+ 数据增强",
        "exp5_ecg_resnet1d_regularized": "+ 强正则/收缩容量",
        "exp6_ecg_resnet1d_moe": "+ 时间维 MoE",
        "exp8_ecg_resnet1d_posweight_smooth": "+ pos_weight + 平滑",
        "exp12_ecg_resnet1d_mixup": "+ mixup",
        "exp14_ecgfounder_finetune": "ECGFounder 微调",
        "exp13_ecg_resnet1d_wide": "加宽 + 强正则（最终）",
    }
    order = [e for e in desc_map if e in comparison.index]
    comp_rows = []
    for exp in order:
        row = comparison.loc[exp]
        comp_rows.append([
            exp.split("_")[0], desc_map[exp],
            f"{row['val_macro_auroc']:.4f}", f"{row['test_macro_auroc']:.4f}",
            f"{row['test_macro_auprc']:.4f}",
        ])
    highlight = {i for i, e in enumerate(order) if e.startswith("exp13")}
    add_table(slide, ["实验", "变量", "验证 AUROC", "测试 AUROC", "测试 AUPRC"], comp_rows,
              left=5.9, top=1.72, width=7.0, height=4.2,
              col_widths=[1.0, 3.0, 1.5, 1.5, 1.5], font_size=10.5, header_size=10.5,
              highlight_rows=highlight)
    add_rect(slide, 5.9, 6.08, 7.0, 0.84, RGBColor(0xFF, 0xF3, 0xE0), radius=True)
    add_textbox(slide, 6.1, 6.16, 6.65, 0.7,
                "关键结论：数据增强是最大单一增益（exp4 +1.08 点）；MoE 无显著收益；"
                "exp13 按验证集 macro-AUROC 0.9344 选为最终模型。",
                size=12.2, color=NAVY, line_spacing=1.2)
    add_footer(slide, 7)
    add_notes(slide, "训练与对比（约 1.5 分钟，王恒主讲）：最终 exp13 使用强正则与数据增强，按验证集 macro-AUROC 选型。"
                     "重要发现：单纯加容量会过拟合（exp2 低于 exp1）；数据增强带来最大提升；MoE 对照无显著收益；"
                     "exp13 加宽+强正则达到 0.9344。")

    # -----------------------------------------------------------------
    # Slide 8: Main results
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "主要结果：最终模型 exp13（测试集 fold 10）", "05")
    add_textbox(slide, 0.5, 1.2, 6.4, 0.4, "每类指标（验证集逐类 F1 最优阈值）", size=16.5, bold=True, color=NAVY)
    rows = []
    for label in LABELS + ["macro", "micro"]:
        r = metrics_test.loc[label]
        rows.append([
            label, f"{r['auroc']:.4f}", f"{r['auprc']:.4f}", f"{r['precision']:.4f}",
            f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{int(r['support']):,}",
        ])
    add_table(slide, ["标签", "AUROC", "AUPRC", "Precision", "Recall", "F1", "support"], rows,
              left=0.5, top=1.65, width=6.35, height=3.45,
              col_widths=[0.9, 0.95, 0.95, 1.05, 0.95, 0.9, 0.9], font_size=11.5, header_size=11.5,
              highlight_rows={5, 6})
    add_rect(slide, 0.5, 5.3, 6.35, 1.55, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_textbox(slide, 0.72, 5.42, 5.95, 1.35,
                f"macro-AUROC {test_macro['auroc']:.4f}　·　macro-AUPRC {test_macro['auprc']:.4f}\n"
                f"macro-F1 {test_macro['f1']:.4f}　·　micro-F1 {test_micro['f1']:.4f}\n"
                f"验证集 macro-AUROC {val_macro['auroc']:.4f}；Exact Match {test_metrics['exact_match_ratio']:.4f}；"
                f"Hamming Acc {test_metrics['hamming_accuracy']:.4f}",
                size=12.2, color=NAVY, line_spacing=1.35)
    add_image_fit(slide, OUT / "metrics_per_class_test.png", 7.25, 1.22, width=5.55)
    add_textbox(slide, 7.15, 4.38, 5.8, 2.55,
                "怎么读：\n"
                "• NORM 最强（AUROC 0.9499 / F1 0.8642）；STTC 在病理类中 AUROC 最高（0.9405）。\n"
                "• HYP 最难（AUROC 0.9030 / AUPRC 0.6635 / F1 0.6065），阳性仅 262 条。\n"
                "• CD 精确率最高（0.8103）但召回 0.6976；NORM 的 FP 最多（179）。\n"
                "• micro-AUROC 0.9385 高于 macro 0.9288 → macro 指标对小类更公平。",
                size=12.2, color=GRAY, line_spacing=1.22)
    add_footer(slide, 8)
    add_notes(slide, "主要结果（约 1.5 分钟，万晶宇主讲）：最终模型测试集 macro-AUROC 0.9288、AUPRC 0.8201；"
                     "阈值化后 macro-F1 0.7473、micro-F1 0.7782。NORM 最好，HYP 最难；macro 与 micro 一起看。")

    # -----------------------------------------------------------------
    # Slide 9: Threshold selection & confusion matrices
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "阈值选择与混淆矩阵", "05")
    add_textbox(slide, 0.5, 1.18, 12.3, 0.38,
                "阈值只在验证集 fold 9 上按每类 F1 最大搜索，固定后用于测试集 fold 10；默认 0.5 作为对照。",
                size=14, color=GRAY)
    add_image_fit(slide, OUT / "threshold_selection_val.png", 0.92, 1.52, width=11.5)
    add_image_fit(slide, OUT / "confusion_matrices" / "confusion_test_all.png", 0.77, 3.74, width=11.8)
    # small threshold table on lower left is too crowded; use a key takeaway strip instead
    add_rect(slide, 0.5, 6.36, 12.35, 0.68, LIGHT_GRAY, radius=True)
    add_textbox(slide, 0.7, 6.43, 12.0, 0.58,
                f"选定阈值：NORM {thresholds['NORM']:.3f}、MI {thresholds['MI']:.3f}、STTC {thresholds['STTC']:.3f}、"
                f"CD {thresholds['CD']:.3f}、HYP {thresholds['HYP']:.3f}。"
                f"相对 0.5 阈值：测试 macro-F1 0.7259 → 0.7473（+2.14 点），Recall 0.6889 → 0.7758，Precision 0.7975 → 0.7257。",
                size=11.2, color=NAVY, line_spacing=1.15)
    add_footer(slide, 9)
    add_notes(slide, "阈值与混淆矩阵（约 1 分钟，万晶宇主讲）：阈值只使用验证集按每类 F1 选，固定后用于测试。"
                     "HYP 阈值降至 0.150，召回明显提升但精确率下降；macro-F1 从 0.7259 提升到 0.7473。"
                     "混淆矩阵按真实行归一化，可见 HYP FN 较多、NORM FP 较多。")

    # -----------------------------------------------------------------
    # Slide 10: Error analysis
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "错误案例分析（8 个案例，测试集）", "06")
    add_image_fit(slide, OUT / "error_cases" / "ecg_01186.png", 0.25, 1.18, width=3.85)
    add_image_fit(slide, OUT / "error_cases" / "ecg_10766.png", 4.72, 1.18, width=3.85)
    add_image_fit(slide, OUT / "error_cases" / "ecg_08872.png", 9.19, 1.18, width=3.85)
    add_textbox(slide, 0.25, 4.1, 3.85, 0.6,
                "ECG 1186：NORM → MI/STTC/HYP\n报告提示 IMI 50，标签噪声 + 过度诊断",
                size=10.8, color=GRAY, align=PP_ALIGN.CENTER)
    add_textbox(slide, 4.72, 4.1, 3.85, 0.6,
                "ECG 10766：STTC/CD/HYP → NORM\n三标签全部漏诊，多标签失败",
                size=10.8, color=GRAY, align=PP_ALIGN.CENTER)
    add_textbox(slide, 9.19, 4.1, 3.85, 0.6,
                "ECG 8872：无诊断代码 → MI/STTC/HYP\n全 0 标签噪声（报告有 ST-T 异常）",
                size=10.8, color=GRAY, align=PP_ALIGN.CENTER)
    add_rect(slide, 0.45, 5.02, 12.45, 1.9, LIGHT_GRAY, radius=True)
    add_bullets(slide, 0.7, 5.12, 6.0, 1.8, [
        "错误规模：850/2,198 条（38.67%）至少 1 个标签错；FN 543、FP 739。",
        "类别不平衡：HYP 召回 0.6794、精确率 0.5477；单标签 HYP 漏诊率 42.9%。",
        "标签噪声：忽略 likelihood、411 条全 0 标签、报告与 SCP 不一致。",
    ], size=12.0, space_after=3)
    add_bullets(slide, 6.75, 5.05, 6.05, 1.85, [
        "超类粒度粗：MI/STTC/CD 各含多种亚型，形态重叠（案例 4656）。",
        "共现利用不足：STTC+HYP、MI+CD 共现常见，但案例 10563 漏诊共现标签。",
        "改进：likelihood 敏感性分析、全 0 记录降权、代价敏感/标签相关性建模。",
    ], size=12.0, space_after=3)
    add_footer(slide, 10)
    add_notes(slide, "错误分析（约 1.5 分钟，万晶宇主讲）：展示 3 个代表案例，完整 8 个在 outputs/final/error_cases/。"
                     "错误来源分四类：类别不平衡（HYP）、标签噪声（likelihood/全0/报告不一致）、超类粒度粗、共现利用不足。"
                     "改进建议：标签清洗、全0记录降权、代价敏感与标签相关性建模。")

    # -----------------------------------------------------------------
    # Slide 11: Limitations & summary
    # -----------------------------------------------------------------
    slide = new_slide(prs)
    add_title(slide, "局限性、结论与展望", "07")
    add_rect(slide, 0.45, 1.25, 6.05, 5.6, LIGHT_BLUE, line=RGBColor(0xBA, 0xD0, 0xE8), radius=True)
    add_textbox(slide, 0.7, 1.4, 5.55, 0.4, "局限性与风险", size=17, bold=True, color=NAVY)
    add_bullets(slide, 0.7, 1.88, 5.55, 4.75, [
        "单次官方划分（fold 9/10）：seed 43/44 验证 AUROC 0.9299/0.9310，波动约 ±0.005。",
        "最终为单模型，未用集成/TTA；王恒的 TTA/集成仅为开发记录。",
        "HYP 阈值较低（0.1503），精确率降至 0.5477；若重视精确率需重新选择代价敏感阈值。",
        "未使用年龄、性别、SCP 亚类等辅助信息；对 HYP 与共现标签可能有益。",
        "标签规则忽略 likelihood、411 条全 0 标签构成标签噪声，限制模型上限。",
        "仅用于课程教学与研究，不构成医疗诊断工具。",
    ], size=13.0, space_after=6)
    add_rect(slide, 6.85, 1.25, 6.0, 5.6, RGBColor(0xFF, 0xF3, 0xE0), line=RGBColor(0xF2, 0xC9, 0x9A), radius=True)
    add_textbox(slide, 7.1, 1.4, 5.5, 0.4, "结论与后续工作", size=17, bold=True, color=NAVY)
    add_bullets(slide, 7.1, 1.88, 5.5, 4.75, [
        "完成数据—标签—模型—评估—错误分析全流程，修复最终口径并统一 README/报告/PPT 数字。",
        "exp13 测试 macro-AUROC 0.9288 / macro-AUPRC 0.8201；验证集阈值后 macro-F1 0.7473。",
        "所有指标可由 scripts/evaluate.py 从预测 CSV 独立复算；测试集只用于最终评估。",
        "后续：likelihood 敏感性分析、全 0 记录处理、类别不平衡与标签相关性建模、多种子稳健评估。",
        "交付：01_实验报告.docx、02_汇报PPT.pptx、03_项目代码（README、requirements、评估脚本与产物）。",
    ], size=13.0, space_after=7)
    add_footer(slide, 11)
    add_notes(slide, "总结（约 1 分钟）：实验完成全流程，最终模型 exp13 测试 macro-AUROC 0.9288、macro-AUPRC 0.8201；"
                     "阈值在验证集选择后 macro-F1 0.7473。局限主要是单次划分、单模型与标签噪声；后续可从标签清洗、"
                     "类别不平衡、标签相关性与多种子评估改进。感谢聆听，欢迎提问。")

    out_path = REPORT_DIR / "02_汇报PPT.pptx"
    prs.save(out_path)
    print(f"written: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
