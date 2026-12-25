#!/usr/bin/env python
"""生成 Word 实验报告（万晶宇 整合版）。

读取 ``outputs/final/`` 下的最终评估产物与周硕/王恒的统计数据，生成
``report/01_实验报告.docx``。用法::

    python scripts/build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.label_mapping import LABELS as _SOURCE_LABELS  # noqa: E402

OUT = REPO_ROOT / "outputs" / "final"
DATA = REPO_ROOT / "outputs" / "data"
FIG = REPO_ROOT / "outputs" / "figures"
REPORT_DIR = REPO_ROOT / "report"

LABELS = list(_SOURCE_LABELS)
LABEL_DESC = {
    "NORM": "正常心电图",
    "MI": "心肌梗死",
    "STTC": "ST-T 改变",
    "CD": "传导异常",
    "HYP": "肥厚相关异常",
}


# ---------------------------------------------------------------------------
# 文档样式工具
# ---------------------------------------------------------------------------
def set_run_font(run, size: float = 10.5, bold: bool = False, color: RGBColor | None = None,
                 east: str = "宋体", latin: str = "Times New Roman") -> None:
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)


def set_paragraph_format(paragraph, first_line: bool = True, space_after: float = 3,
                         line_spacing: float = 1.15) -> None:
    pf = paragraph.paragraph_format
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if first_line:
        pf.first_line_indent = Pt(21)


def add_body_paragraph(doc, text: str, bold: bool = False, italic: bool = False,
                       align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line: bool = True,
                       size: float = 10.0) -> Any:
    p = doc.add_paragraph()
    p.alignment = align
    set_paragraph_format(p, first_line=first_line)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    run.italic = italic
    return p


def add_heading(doc, text: str, level: int = 1) -> Any:
    size = {1: 13.5, 2: 11.5, 3: 10.5}.get(level, 10.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(10 if level == 1 else 6)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, size=size, bold=True, east="黑体")
    return p


def add_caption(doc, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(2)
    pf.space_after = Pt(6)
    run = p.add_run(text)
    set_run_font(run, size=8.3, color=RGBColor(80, 80, 80))
    return p


def add_figure(doc, path: Path, caption: str, width_in: float = 6.2) -> None:
    if not path.is_file():
        add_caption(doc, f"[缺少图片：{path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Inches(width_in))
    add_caption(doc, caption)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top: int = 40, bottom: int = 40, left: int = 70, right: int = 70) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_table(doc, headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None = None,
              col_widths: Sequence[float] | None = None, font_size: float = 8.3,
              first_col_left: bool = False, header_fill: str = "DCE6F1") -> None:
    if caption:
        add_caption(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(header))
        set_run_font(run, size=font_size, bold=True)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade_cell(hdr[i], header_fill)
        set_cell_margins(hdr[i])
    # 表头跨页重复
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)

    for row_data in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row_data):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (first_col_left and i == 0) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(value))
            set_run_font(run, size=font_size)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[i])
    if col_widths:
        for row in table.rows:
            for i, width in enumerate(col_widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_bullets(doc, items: Sequence[str], size: float = 10.0) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.2
        run = p.add_run(item)
        set_run_font(run, size=size)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("PTB-XL ECG 多标签分类实验报告　第 ")
    set_run_font(run, size=8, color=RGBColor(120, 120, 120))
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run2 = p.add_run()
    set_run_font(run2, size=8, color=RGBColor(120, 120, 120))
    run2._r.append(fld_begin)
    run2._r.append(instr)
    run2._r.append(fld_end)
    run3 = p.add_run(" 页")
    set_run_font(run3, size=8, color=RGBColor(120, 120, 120))


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    add_page_number_footer(section)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.0)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    return doc


def f4(value: float) -> str:
    return f"{float(value):.4f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUT / "metrics_summary.json").read_text(encoding="utf-8"))
    threshold_analysis = json.loads((OUT / "threshold_analysis.json").read_text(encoding="utf-8"))
    dataset_summary = json.loads((DATA / "dataset_summary.json").read_text(encoding="utf-8"))
    normalization = json.loads((DATA / "normalization.json").read_text(encoding="utf-8"))
    pos_weight = json.loads((DATA / "pos_weight.json").read_text(encoding="utf-8"))
    data_stats = pd.read_csv(DATA / "data_stats.csv").set_index("label").loc[LABELS]
    cooccur = pd.read_csv(DATA / "label_cooccurrence.csv", index_col=0).loc[LABELS, LABELS]
    metrics_test = pd.read_csv(OUT / "metrics_test.csv").set_index("label").loc[LABELS + ["macro", "micro"]]
    metrics_val = pd.read_csv(OUT / "metrics_val.csv").set_index("label").loc[LABELS + ["macro", "micro"]]
    conf = pd.read_csv(OUT / "confusion_matrices" / "confusion_test.csv").set_index("label").loc[LABELS]
    errors = pd.read_csv(OUT / "error_cases" / "error_cases.csv")
    comparison = pd.read_csv(OUT / "model_comparison.csv").set_index("experiment")
    test_macro = metrics_test.loc["macro"]
    test_micro = metrics_test.loc["micro"]
    val_macro = metrics_val.loc["macro"]
    ref_test_macro = summary["reference_threshold_0.5"]["test"]["macro"]
    ref_test_micro = summary["reference_threshold_0.5"]["test"]["micro"]
    thresholds = summary["thresholds"]
    test_metrics = summary["metrics"]["test"]

    doc = setup_document()

    # =====================================================================
    # 封面
    # =====================================================================
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("课程作业实验报告")
    set_run_font(run, size=14, bold=True, east="黑体", color=RGBColor(70, 90, 120))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(40)
    run = p.add_run("基于 PTB-XL 的 12 导联心电图\n五类诊断超类多标签分类")
    set_run_font(run, size=24, bold=True, east="黑体", color=RGBColor(20, 45, 80))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run("ECG Multi-Label Classification with PTB-XL")
    set_run_font(run, size=12, east="Times New Roman", color=RGBColor(90, 110, 140))

    for _ in range(4):
        doc.add_paragraph()

    cover_rows = [
        ("数据集", "PTB-XL v1.0.3（100 Hz，12 导联，10 s）"),
        ("标签顺序", "NORM / MI / STTC / CD / HYP"),
        ("最终模型", "exp13_ecg_resnet1d_wide（ECGResNet1D wide）"),
        ("小组成员", "周硕（数据与标签）、王恒（模型与训练）、万晶宇（评估、错误分析与文档）"),
        ("提交日期", "2026 年 12 月 23 日"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in cover_rows:
        cells = table.add_row().cells
        cells[0].width = Cm(3.0)
        cells[1].width = Cm(11.5)
        p0 = cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = p0.add_run(k)
        set_run_font(run, size=10.5, bold=True, east="黑体")
        p1 = cells[1].paragraphs[0]
        run = p1.add_run(v)
        set_run_font(run, size=10.5)

    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("（请补充班级、学号、姓名；提交压缩包按“班级_学号_姓名_PTBXL_ECG多标签分类.zip”命名）")
    set_run_font(run, size=8.5, color=RGBColor(140, 140, 140))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("本报告仅用于课程教学与研究，不构成医疗诊断工具。")
    set_run_font(run, size=8.5, color=RGBColor(140, 140, 140))

    doc.add_page_break()

    # =====================================================================
    # 摘要
    # =====================================================================
    add_heading(doc, "摘要", 1)
    add_body_paragraph(
        doc,
        "针对 PTB-XL v1.0.3 12 导联 100 Hz 心电图五类诊断超类（NORM、MI、STTC、CD、HYP）"
        "多标签分类任务，本文完成了标签构建、数据划分、模型训练、最终评估与错误分析。"
        "依据 scp_statements.csv 中 diagnostic=1 的 44 个 SCP 代码映射得到五维标签，"
        "采用官方 strat_fold 划分训练/验证/测试集（17,418 / 2,183 / 2,198 条），"
        "并验证三个集合的患者交集为空；逐导联 z-score 归一化参数仅由训练集拟合。"
        "主模型采用加宽版 ECGResNet1D（9.65 M 参数），由多尺度 stem、4 个 SE 残差 stage、"
        "GAP+GMP 双池化与 MLP 分类头组成，使用 BCEWithLogitsLoss、AdamW、EMA、"
        "数据增强与基于验证集 macro-AUROC 的早停训练。在 15 组对比实验（含结构、"
        "类别权重、增强、正则、MoE、输入采样率、随机种子与 ECGFounder 对照）基础上，"
        "按验证集 macro-AUROC 选定 exp13（0.9344）。测试集 fold 10 上 exp13 的 "
        "macro-AUROC 为 0.9288、macro-AUPRC 为 0.8201；在验证集逐类 F1 最优阈值"
        "（固定后用于测试集）下，macro-F1 为 0.7473、micro-F1 为 0.7782。"
        "本文进一步给出每类 2×2 混淆矩阵、8 个错误预测案例，并从类别不平衡、"
        "标签噪声、超类粒度与共现标签等角度讨论模型局限性。"
    )
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run("关键词：")
    set_run_font(run, size=10.5, bold=True, east="黑体")
    run = p.add_run("PTB-XL；心电图；多标签分类；ECGResNet1D；阈值选择；错误分析")
    set_run_font(run, size=10.5)

    doc.add_page_break()

    # =====================================================================
    # 1 项目背景与任务定义
    # =====================================================================
    add_heading(doc, "1 项目背景与任务定义", 1)
    add_heading(doc, "1.1 研究背景", 2)
    add_body_paragraph(
        doc,
        "心电图（ECG）是临床评估心脏电活动最常用的无创检查之一。单条 12 导联 ECG 记录中，"
        "同一患者可能同时存在多种诊断表现，例如心肌梗死相关改变与 ST-T 改变共存，"
        "因此本任务本质上是多标签分类（multi-label classification），而不是类别互斥的多分类。"
        "PTB-XL 是公开的大规模 12 导联 ECG 数据集，提供 21,799 条 10 s 记录与结构化 SCP-ECG "
        "诊断陈述，适合用于多标签建模与规范化评估。"
    )
    add_heading(doc, "1.2 任务定义", 2)
    add_body_paragraph(
        doc,
        "给定一条 12 导联、100 Hz、10 s 的 ECG 记录 x ∈ R^(12×1000)，模型输出五个诊断超类"
        "的独立概率：p_c = σ(f_θ(x)_c)，c ∈ {NORM, MI, STTC, CD, HYP}。"
        "其中 f_θ 为深度网络，σ 为 sigmoid；五个标签之间不互斥，故不使用 softmax，"
        "而使用 5 个独立的二元判定。标签顺序在全项目（数据、训练、评估、报告、PPT）固定为 "
        "NORM、MI、STTC、CD、HYP，不得更改。"
    )
    add_body_paragraph(
        doc,
        "评价指标包括每类 AUROC、AUPRC、Precision、Recall、F1-score，以及等权平均的 "
        "macro-average 与按标签实例汇总的 micro-average；同时报告阈值化后的混淆矩阵、"
        "Exact Match Ratio 与 Hamming Accuracy。模型选择只依据验证集 macro-AUROC，"
        "测试集只用于最终评估；阈值若调整只能在验证集上进行。"
    )
    add_heading(doc, "1.3 本文工作与分工", 2)
    add_body_paragraph(
        doc,
        "项目按三人分工并行完成：周硕 负责数据下载整理、SCP 标签映射、标签统计、"
        "官方 fold 划分、防泄漏检查、归一化与数据章节初稿；王恒 负责模型实现、训练脚本、"
        "对比实验、预测导出与方法章节初稿；万晶宇 负责独立评估脚本 evaluate.py、"
        "最终指标复算、混淆矩阵、错误案例分析、Word 报告与 PPT 整合、README/requirements 定稿。"
        "本报告由上述三部分材料整合而成，所有数字以 outputs/final/ 下的最终评估产物为准。"
    )

    # =====================================================================
    # 2 数据集、标签与预处理
    # =====================================================================
    add_heading(doc, "2 数据集、标签与预处理", 1)
    add_heading(doc, "2.1 数据集概况", 2)
    add_body_paragraph(
        doc,
        f"实验使用 PTB-XL v1.0.3[1]，共 {dataset_summary['n_records']:,} 条记录、"
        f"{dataset_summary['n_patients']:,} 名患者。每条记录包含 I、II、III、AVR、AVL、AVF、"
        "V1–V6 共 12 个导联，时长 10 s。按课程建议使用 100 Hz 版本（records100/），"
        "单条波形为 12×1000 个采样点，读取后统一为“导联×时间”布局，输入张量形状 [12, 1000]，"
        "数据类型 float32。500 Hz 版本仅作为王恒 的对照实验 exp11。"
    )
    add_heading(doc, "2.2 标签映射规则", 2)
    add_body_paragraph(
        doc,
        "ptbxl_database.csv 的 scp_codes 字段记录每条记录的 SCP 诊断陈述；"
        "scp_statements.csv 共收录 71 个 SCP 代码，其中 diagnostic=1 的代码 44 个，"
        "按 diagnostic_class 映射到五个超类。构建规则如下：（1）解析 scp_codes 字典；"
        "（2）仅保留 diagnostic=1 且 diagnostic_class 属于 {NORM, MI, STTC, CD, HYP} 的代码；"
        "（3）同一记录中出现某超类对应的任一代码即置该超类为 1，按固定顺序生成五维 0/1 向量；"
        "（4）默认忽略 likelihood 的数值大小（代码出现即阳性，与 PTB-XL 官方示例一致）；"
        "（5）无任何诊断代码的记录保留并赋全 0 标签。"
    )
    add_body_paragraph(
        doc,
        f"统计表明，原始数据 21,799 条记录共出现 61,007 个 SCP 代码实例，其中诊断代码实例 "
        "30,721 个（50.36%），其余 30,286 个（49.64%）为节律、形态等非诊断陈述（如 SR、"
        "ABQRS、AFIB、PVC 等），正确丢弃。另有 411 条记录（1.89%）不含任何诊断代码，"
        "保留为全 0 标签。五个超类的含义、阳性记录数与比例如表 1 所示。"
    )
    cls_rows = []
    for label in LABELS:
        cls_rows.append([
            label, LABEL_DESC[label], f"{int(data_stats.loc[label, 'positives']):,}",
            f"{float(data_stats.loc[label, 'ratio']) * 100:.2f}%",
            f"{int(data_stats.loc[label, 'positives_train']):,} / {int(data_stats.loc[label, 'positives_val']):,} / {int(data_stats.loc[label, 'positives_test']):,}",
        ])
    add_table(doc, ["超类", "含义", "阳性记录数", "占全部记录", "训练/验证/测试阳性数"], cls_rows,
              caption="表 1  五个诊断超类的定义与阳性分布", col_widths=[1.8, 3.4, 2.5, 2.4, 5.0],
              first_col_left=True)

    add_heading(doc, "2.3 标签统计、分布与共现", 2)
    labels_per_record = dataset_summary["labels_per_record"]
    dist_rows = []
    for k in ["0", "1", "2", "3", "4"]:
        n = int(labels_per_record.get(k, 0))
        dist_rows.append([k, f"{n:,}", f"{n / dataset_summary['n_records'] * 100:.2f}%"])
    dist_rows.append(["合计", f"{dataset_summary['n_records']:,}", "100.00%"])
    add_body_paragraph(
        doc,
        f"数据集共有 27,765 个阳性标签实例，平均每条记录 1.27 个标签；其中 98.11% 的记录"
        "至少有一个诊断超类标签。每条记录的标签数量分布如表 2 所示：单标签记录占 74.52%，"
        f"多标签记录（≥2 个标签）共 {dataset_summary['multi_label_records']:,} 条，"
        f"占 {dataset_summary['multi_label_ratio'] * 100:.2f}%，最多 4 个标签，验证了多标签建模的必要性。"
    )
    add_table(doc, ["每条记录的标签数", "记录数", "占比"], dist_rows,
              caption="表 2  每条记录的标签数量分布", col_widths=[4.2, 4.2, 4.2])
    add_body_paragraph(
        doc,
        "五类阳性比例从 NORM 的 43.64% 到 HYP 的 12.15%，最多类与最少类之比约 3.6:1。"
        "标签共现矩阵如表 3 和图 1 所示。MI–CD 共现最多（1,794 条），其次为 STTC–HYP"
        "（1,509 条）与 MI–STTC（1,339 条）；NORM 与 MI/HYP 几乎互斥（分别仅 1 条和 5 条），"
        "NORM–CD 共现 415 条，多来自“轻度传导异常但整体大致正常”的标注（如 NORM=80 与 "
        "IRBBB、1AVB 或 LAFB 同时出现），反映超类粒度与标注习惯，而非映射错误。"
    )
    co_rows = [[label] + [f"{int(cooccur.loc[label, c]):,}" for c in LABELS] for label in LABELS]
    add_table(doc, ["行\\列"] + LABELS, co_rows, caption="表 3  标签共现矩阵（记录数）",
              col_widths=[2.2, 2.0, 2.0, 2.0, 2.0, 2.0])
    add_figure(doc, DATA / "label_distribution.png", "图 1  五个诊断超类的阳性记录分布（周硕生成）", 4.9)
    add_figure(doc, DATA / "label_cooccurrence.png", "图 2  标签共现热力图（周硕生成）", 4.4)

    add_heading(doc, "2.4 预处理与数据划分", 2)
    add_body_paragraph(
        doc,
        "使用 wfdb 读取 records100/ 波形，并逐条校验采样率 100 Hz、导联顺序与形状；"
        "对每条记录采用逐导联 z-score 归一化：x'_{c,t} = (x_{c,t} − μ_c) / σ_c，"
        "其中 μ_c、σ_c 仅使用 17,418 条训练记录拟合，验证集与测试集直接复用同一组参数，"
        "保存为 outputs/data/normalization.json。各导联均值接近 0，胸导联 V1–V6 的标准差"
        "（0.23–0.34 mV）明显大于肢体导联（0.14–0.17 mV），说明逐导联归一化是必要的。"
        "除读取、转置与归一化外，未做重采样、滤波或去基线漂移；数据增强由训练配置可选开启。"
    )
    add_body_paragraph(
        doc,
        "采用 PTB-XL 官方 strat_fold 划分：fold 1–8 为训练集、fold 9 为验证集、fold 10 为测试集。"
        "三个集合的患者集合两两交集均为 0，没有任何患者跨集合，检查结果保存在 "
        "outputs/data/leakage_check.json。划分规模如表 4 所示。"
    )
    split = dataset_summary["split_sizes"]
    split_rows = [
        ["训练集", "1–8", f"{split['train']['records']:,}", f"{split['train']['patients']:,}", "79.90%"],
        ["验证集", "9", f"{split['val']['records']:,}", f"{split['val']['patients']:,}", "10.01%"],
        ["测试集", "10", f"{split['test']['records']:,}", f"{split['test']['patients']:,}", "10.08%"],
        ["合计", "1–10", f"{dataset_summary['n_records']:,}", f"{dataset_summary['n_patients']:,}", "100.00%"],
    ]
    add_table(doc, ["集合", "strat_fold", "记录数", "患者数", "记录占比"], split_rows,
              caption="表 4  训练/验证/测试集规模", col_widths=[2.8, 2.6, 3.4, 3.4, 3.0])
    add_body_paragraph(
        doc,
        "使用规范：测试集只用于最终评估；归一化参数、pos_weight 等统计量只来自训练集；"
        "阈值选择只能在验证集上进行；所有最终指标统一从 outputs/final/metrics_test.csv 与 "
        "outputs/final/metrics_summary.json 读取。"
    )

    # =====================================================================
    # 3 模型与训练
    # =====================================================================
    add_heading(doc, "3 模型与训练设置", 1)
    add_heading(doc, "3.1 多标签损失与训练目标", 2)
    add_body_paragraph(
        doc,
        "采用逐标签二元交叉熵（BCE）作为损失函数：L = −(1/(N·C)) Σ_i Σ_c "
        "[w_c^+ y_ic log p_ic + (1 − y_ic) log(1 − p_ic)]，其中 p_ic = σ(f_θ(x_i)_c)，"
        "w_c^+ 为可选正类权重（仅在开启类别权重时取训练集 N_c^-/N_c^+）。"
        "实现使用 BCEWithLogitsLoss 融合 sigmoid 与 BCE，数值更稳定；最终模型未使用 "
        "pos_weight，而使用 label_smoothing=0.03 将 0/1 目标软化为 0.015/0.985 以缓解标签噪声。"
    )
    add_heading(doc, "3.2 ECGResNet1D wide 模型结构", 2)
    add_body_paragraph(
        doc,
        "ECG 的诊断信息跨越多个时间尺度（QRS 约 80 ms、P/T 波约 200–300 ms、ST 段与束支阻滞"
        "更慢），且信息在时间与通道上高度非均匀。主模型采用一维残差卷积网络 ECGResNet1D[2][3]，"
        "最终选定的 exp13 在默认版本（宽度 64/128/256/512）基础上加宽为 96/192/384/768，"
        "参数量 9,653,381。结构如图 3 所示：输入 (B, 12, 1000) 先经过三路并行多尺度 stem"
        "（卷积核 k=15/7/3，每路 48 通道），拼接后经 1×1 卷积投影到 96 通道、BN、ReLU 与 "
        "MaxPool(2)，得到 (B, 96, 500)；随后经过 4 个 stage，每个 stage 含 2 个 SE-ResBlock1D，"
        "宽度依次 96→192→384→768，stride 依次为 1/2/2/2，末端为 (B, 768, 63)；"
        "最后采用全局平均池化与全局最大池化拼接（GAP||GMP，1536 维），接入 MLP 分类头"
        "（Dropout 0.40 → Linear 1536→384 → BN → ReLU → Dropout 0.40 → Linear 384→5），"
        "输出 5 个 logits。"
    )
    add_bullets(doc, [
        "多尺度 stem：第一层即同时覆盖约 150 ms、70 ms、30 ms 的感受野，适配不同形态成分；",
        "SE 通道注意力[4]（reduction=8）：按样本自适应重标定特征通道，增强 ST 段或 QRS 等形态的响应；",
        "Stochastic Depth[5]（DropPath，逐块线性递增至 0.20）：训练时随机丢弃残差支路，推理零开销，用于抑制小样本过拟合；",
        "GAP+GMP 双池化：平均池化保留整体形态，最大池化捕捉短暂、局部的高幅异常；",
        "独立 sigmoid 输出：允许同一记录同时预测多个阳性标签，契合多标签任务。",
    ])
    add_figure(doc, FIG / "model_architecture.png", "图 3  ECGResNet1D wide（exp13）结构示意图", 5.5)

    add_heading(doc, "3.3 训练设置与运行环境", 2)
    add_body_paragraph(
        doc,
        "最终模型选择依据验证集 macro-AUROC 早停（patience=15），测试集全程不参与训练、"
        "早停与阈值选择。主要超参数与软硬件环境如表 5 所示；训练采用 EMA（decay=0.999）"
        "权重用于验证与推理。"
    )
    train_rows = [
        ["优化器 / 学习率", "AdamW，lr=7×10⁻⁴，weight_decay=0.03"],
        ["学习率调度", "4 epoch 线性 warmup + 余弦退火"],
        ["损失 / 正则", "BCEWithLogitsLoss，label_smoothing=0.03，pos_weight 关闭"],
        ["Batch size / 精度", "128，AMP（fp16）"],
        ["早停与模型选择", "监控验证集 macro-AUROC，patience=15；最佳 epoch 24"],
        ["随机种子 / EMA", "seed=42；EMA decay=0.999"],
        ["数据增强（仅训练集）", "高斯噪声 σ=0.06；幅值缩放 0.85–1.15；时移 ±120 采样点（1.2 s）；"
                             "导联随机置零 p=0.12；时间遮挡 12%"],
        ["硬件环境", "NVIDIA GeForce RTX 4060 Laptop 8 GB（CUDA 12.8）；Intel Core i9-14900HX；16 GB 内存；Windows 11"],
        ["软件环境", "Python 3.14.0，PyTorch 2.11.0+cu128，NumPy 2.5.5，pandas 3.1.2，scikit-learn 1.9.1"],
    ]
    add_table(doc, ["项目", "设置"], train_rows, caption="表 5  exp13 训练设置与软硬件环境",
              col_widths=[4.0, 11.2], first_col_left=True)

    add_heading(doc, "3.4 对比实验设计", 2)
    add_body_paragraph(
        doc,
        "为明确各因素的贡献，对比实验尽量只改变一个变量，并共享同一份 split.csv、"
        "早停规则与随机种子。实验覆盖：轻量 CNN1D 基线（exp1）、ECGResNet1D 主实验（exp2）、"
        "类别权重（exp3）、数据增强（exp4）、收缩容量与强正则（exp5）、时间维 MoE 与同算力"
        " dense FFN 对照（exp6/exp6d）、样本维 MoE 对照（exp7/exp7d）、pos_weight+label smoothing"
        "（exp8）、随机种子 43/44（exp9/exp10）、500 Hz 输入（exp11）、mixup（exp12）、"
        "加宽主干+强正则（exp13，最终），以及 ECGFounder 微调/线性探测对照（exp14/exp15）。"
        "过程实验的开发对比结果如表 6 所示。"
    )
    desc_map = {
        "exp1_cnn1d_baseline": "CNN1D 基线（38 K）",
        "exp2_ecg_resnet1d": "ECGResNet1D（4.30 M）",
        "exp3_ecg_resnet1d_posweight": "+ pos_weight",
        "exp4_ecg_resnet1d_augment": "+ 数据增强",
        "exp5_ecg_resnet1d_regularized": "收缩容量+强正则+软标签",
        "exp6_ecg_resnet1d_moe": "+ 时间维 MoE（12.85 M）",
        "exp6d_ecg_resnet1d_dense_ffn": "+ 同算力 dense FFN 对照",
        "exp8_ecg_resnet1d_posweight_smooth": "+ pos_weight + label smoothing",
        "exp12_ecg_resnet1d_mixup": "+ mixup",
        "exp14_ecgfounder_finetune": "ECGFounder 微调对照",
        "exp15_ecgfounder_probe": "ECGFounder 线性探测对照",
        "exp13_ecg_resnet1d_wide": "加宽主干 + 强正则（最终）",
    }
    order = [e for e in desc_map if e in comparison.index]
    comp_rows = []
    for exp in order:
        row = comparison.loc[exp]
        comp_rows.append([
            exp.split("_")[0], desc_map[exp],
            f"{row['val_macro_auroc']:.4f}", f"{row['test_macro_auroc']:.4f}",
            f"{row['test_macro_auprc']:.4f}", f"{row['test_macro_f1']:.4f}",
        ])
    add_table(doc, ["实验", "变量", "验证 macro-AUROC", "测试 macro-AUROC", "测试 macro-AUPRC", "测试 macro-F1@0.5"],
              comp_rows, caption="表 6  主要对比实验（验证集选型；测试列为统一 0.5 阈值的开发记录）",
              col_widths=[1.5, 4.7, 2.3, 2.3, 2.3, 2.3], font_size=8.2, first_col_left=True)
    add_body_paragraph(
        doc,
        f"主要结论：（1）单纯增加容量不是解：exp2（4.30 M）测试 AUROC 0.9156 反而略低于 exp1 "
        "（38 K，0.9163），说明在 1.7 万条训练样本上过拟合明显；（2）数据增强是最大的单一增益，"
        "exp4 相对 exp2 提升 +1.08 个百分点；（3）类别权重主要改善阈值化后的 F1/Recall，"
        "对 AUROC 影响有限；（4）收缩容量+强正则的 exp5 以 2.47 M 参数取得与 exp4 相当的 AUROC；"
        "（5）MoE 相对同算力 dense 对照的差异在 ±0.0014 内、方向不一致，未带来统计显著收益；"
        "（6）加宽并加强正则的 exp13 在验证集达到最高 macro-AUROC 0.9344，被选为最终模型；"
        "ECGFounder 两种对照（exp14/exp15）验证 AUROC 分别为 0.9273/0.9235，未超过 exp13。"
    )
    add_figure(doc, FIG / "exp13_ecg_resnet1d_wide_curves.png",
               "图 4  exp13 训练/验证损失与验证指标曲线（王恒生成；最优 epoch 24）", 5.4)

    # =====================================================================
    # 4 最终评估结果
    # =====================================================================
    add_heading(doc, "4 最终评估结果", 1)
    add_heading(doc, "4.1 评估口径与阈值选择", 2)
    add_body_paragraph(
        doc,
        "最终模型在测试集 fold 10 的 2,198 条记录（1,904 名患者）上独立评估一次。"
        "AUROC 与 AUPRC 对阈值不敏感；Precision、Recall、F1 需要先确定阈值。本文采用"
        "两阶段口径：模型选择使用验证集 macro-AUROC（只看排序能力，不受阈值影响）；"
        "最终运营阈值在验证集 fold 9 上按每个标签的 F1 最大搜索（precision_recall_curve），"
        "若有多个并列最优则取最接近 0.5 的阈值，随后固定阈值并原样应用于测试集。"
        "默认阈值 0.5 的结果不参与任何选择，仅作为对照记录在 metrics_summary.json 中。"
    )
    th_rows = []
    ta = threshold_analysis["per_class"]
    for item in ta:
        label = item["label"]
        # test f1@0.5 from reference; final test f1 from metrics_test
        ref_f1 = summary["reference_threshold_0.5"]["test"]["per_class"][label]["f1"]
        th_rows.append([
            label, f"{thresholds[label]:.4f}",
            f"{item['val_f1_at_0_5']:.4f}", f"{item['val_f1_at_best']:.4f}",
            f"{ref_f1:.4f}", f"{metrics_test.loc[label, 'f1']:.4f}",
        ])
    th_rows.append(["macro", "—", f"{summary['reference_threshold_0.5']['val']['macro']['f1']:.4f}",
                    f"{val_macro['f1']:.4f}", f"{ref_test_macro['f1']:.4f}", f"{test_macro['f1']:.4f}"])
    th_rows.append(["micro", "—", f"{summary['reference_threshold_0.5']['val']['micro']['f1']:.4f}",
                    f"{summary['metrics']['val']['micro']['f1']:.4f}",
                    f"{ref_test_micro['f1']:.4f}", f"{test_micro['f1']:.4f}"])
    add_table(doc, ["标签", "验证集选定阈值", "验证 F1@0.5", "验证 F1@最优阈值", "测试 F1@0.5", "测试 F1@最终阈值"],
              th_rows, caption="表 7  验证集逐类 F1 最优阈值及与默认 0.5 阈值的对照",
              col_widths=[1.8, 2.6, 2.5, 3.0, 2.4, 2.9], font_size=8.5)
    add_body_paragraph(
        doc,
        f"阈值选择结果：NORM {thresholds['NORM']:.4f}、MI {thresholds['MI']:.4f}、"
        f"STTC {thresholds['STTC']:.4f}、CD {thresholds['CD']:.4f}、HYP {thresholds['HYP']:.4f}。"
        f"在验证集上 macro-F1 从 0.5 阈值的 {summary['reference_threshold_0.5']['val']['macro']['f1']:.4f} "
        f"提升到 {val_macro['f1']:.4f}（+{threshold_analysis['validation_macro_f1_gain'] * 100:.2f} 个百分点）。"
        "HYP 的阈值显著低于 0.5（0.1503），这是因为 HYP 阳性仅 262 条；降低阈值可把 HYP 召回从 "
        f"{summary['reference_threshold_0.5']['test']['per_class']['HYP']['recall']:.4f} 提升到 "
        f"{test_metrics['per_class']['HYP']['recall']:.4f}，F1 从 "
        f"{summary['reference_threshold_0.5']['test']['per_class']['HYP']['f1']:.4f} 提升到 "
        f"{test_metrics['per_class']['HYP']['f1']:.4f}，但精确率从 "
        f"{summary['reference_threshold_0.5']['test']['per_class']['HYP']['precision']:.4f} 降到 "
        f"{test_metrics['per_class']['HYP']['precision']:.4f}。这说明阈值选择是召回/精确率的权衡，"
        "最终口径已明确记录在 outputs/final/threshold_analysis.json 与 outputs/final/metrics_summary.json 中。"
    )
    add_figure(doc, OUT / "threshold_selection_val.png",
               "图 5  验证集上每类 F1 随阈值变化曲线（红实线为选定阈值，灰虚线为 0.5）", 5.5)

    add_heading(doc, "4.2 最终模型测试集指标", 2)
    add_body_paragraph(
        doc,
        "表 8 给出最终模型 exp13 在测试集上的每类、macro 与 micro 指标（最终阈值）。"
        "所有数字由 scripts/evaluate.py 从 outputs/final/predictions_test.csv 独立复算，与 "
        "outputs/final/metrics_test.csv 一致；每类 AUROC/AUPRC/F1 的可视化见 outputs/final/metrics_per_class_test.png。"
    )
    metric_rows = []
    for label in LABELS + ["macro", "micro"]:
        r = metrics_test.loc[label]
        metric_rows.append([
            label, f"{r['auroc']:.4f}", f"{r['auprc']:.4f}", f"{r['precision']:.4f}",
            f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{int(r['support']):,}",
        ])
    add_table(doc, ["标签", "AUROC", "AUPRC", "Precision", "Recall", "F1", "support"], metric_rows,
              caption="表 8  最终模型 exp13 的测试集指标（验证集逐类 F1 最优阈值）",
              col_widths=[2.0, 2.1, 2.1, 2.2, 2.2, 2.0, 2.3])
    add_body_paragraph(
        doc,
        f"测试集 core 指标：macro-AUROC {test_macro['auroc']:.4f}、macro-AUPRC {test_macro['auprc']:.4f}、"
        f"macro-F1 {test_macro['f1']:.4f}、macro-Precision {test_macro['precision']:.4f}、"
        f"macro-Recall {test_macro['recall']:.4f}；micro-AUROC {test_micro['auroc']:.4f}、"
        f"micro-AUPRC {test_micro['auprc']:.4f}、micro-F1 {test_micro['f1']:.4f}。"
        f"验证集 macro-AUROC 为 {val_macro['auroc']:.4f}，与测试集接近（差约 "
        f"{abs(val_macro['auroc'] - test_macro['auroc']):.4f}），未见明显过拟合到验证集。"
        "默认 0.5 阈值下测试集 macro-F1 为 0.7259、macro-Precision 0.7975、macro-Recall 0.6889；"
        "逐类阈值后 macro-F1 提升到 0.7473（+2.14 个百分点），Recall 提升到 0.7758，"
        "Precision 降至 0.7257，这是小类（尤其 HYP）阈值降低的预期代价。"
    )

    add_heading(doc, "4.3 混淆矩阵与结果分析", 2)
    add_body_paragraph(
        doc,
        "多标签任务对每个标签分别做 2×2 混淆矩阵：真实阳性中预测为阳性的为 TP、预测为阴性的为 FN；"
        "真实阴性中预测为阳性的为 FP、预测为阴性的为 TN。图 6 给出测试集五个标签的混淆矩阵"
        "（单元格标注计数与按真实类别行归一化的比例），表 9 给出对应计数与派生指标。"
    )
    conf_rows = []
    for label in LABELS:
        r = conf.loc[label]
        conf_rows.append([
            label, int(r["tp"]), int(r["fn"]), int(r["fp"]), int(r["tn"]),
            f"{r['sensitivity_tpr']:.4f}", f"{r['specificity_tnr']:.4f}",
            f"{r['precision_ppv']:.4f}",
        ])
    add_table(doc, ["标签", "TP", "FN", "FP", "TN", "Sensitivity (Recall)", "Specificity", "Precision"],
              conf_rows, caption="表 9  测试集每类 2×2 混淆矩阵计数（最终阈值）",
              col_widths=[1.8, 1.6, 1.6, 1.6, 1.6, 3.0, 2.4, 2.2], font_size=8.6)
    add_figure(doc, OUT / "confusion_matrices" / "confusion_test_all.png",
               "图 6  测试集五类 2×2 混淆矩阵（单元格：计数与行归一化比例）", 5.5)
    add_body_paragraph(
        doc,
        "从表 8 与表 9 可见：NORM 表现最好（AUROC 0.9499、AUPRC 0.9308、F1 0.8642），"
        "但其 FP 为 179 个，是五类中最高的——模型在阈值 0.5401 下仍倾向把部分病理波形判为 NORM；"
        "STTC 在病理类中 AUROC 最高（0.9405）、F1 0.7688，CD 的精确率最高（0.8103）但召回较低（0.6976）；"
        "HYP 的 AUROC 最低（0.9030）、AUPRC 仅 0.6635、F1 0.6065，是最困难的小类，与其仅 262 条阳性"
        "及标签噪声有关。micro-AUROC（0.9385）高于 macro-AUROC（0.9288），反映 NORM 等大类的贡献更大；"
        "因此报告同时给出 macro 与 micro 指标，避免只看整体指标忽视 HYP。"
    )
    add_body_paragraph(
        doc,
        f"整体集合级指标：Exact Match Ratio（5 个标签全部正确）为 {test_metrics['exact_match_ratio']:.4f}，"
        f"Hamming Accuracy（按标签实例平均）为 {test_metrics['hamming_accuracy']:.4f}；"
        f"测试集平均真实标签数 {test_metrics['avg_true_labels']:.2f}，平均预测标签数 "
        f"{test_metrics['avg_pred_labels']:.2f}。Exact Match 显著低于 Hamming Accuracy，"
        "说明多标签任务若只看单标签准确率会高估模型；这也是同时报告 Exact Match 与每类指标的原因。"
        "王恒 的过程实验对比表（表 6 测试列）为统一 0.5 阈值的开发记录，"
        "不作为最终指标；最终以表 8 与 outputs/final/metrics_test.csv 为准。"
    )

    # =====================================================================
    # 5 错误分析与局限性
    # =====================================================================
    add_heading(doc, "5 错误分析与局限性", 1)
    add_heading(doc, "5.1 错误总体分布与案例选择", 2)
    add_body_paragraph(
        doc,
        "测试集 2,198 条记录中，至少有一个标签错误的记录为 850 条（38.67%）。"
        "按标签实例计，漏报（FN）543 个、误报（FP）739 个；阳性标签实例 2,792 个，"
        "预测阳性 2,988 个。多标签记录的错误率明显高于单标签记录：真实标签数 1/2/3 的记录"
        "至少一个错误的比例分别为 31.9%/60.1%/61.7%。全体错误中 HYP 漏报率最高（84/262，32.1%）；"
        "NORM 的 FP 最多（179 个）。测试集中有 40 条无诊断代码记录（全 0 标签），其中 19 条被预测出"
        "至少一个阳性标签（共 24 个 FP 标签），这是标签定义引入的特殊误差。"
    )
    add_body_paragraph(
        doc,
        "从 850 条错误样本中按类型挑选 8 个代表性案例（表 10），覆盖假阳性、假阴性、"
        "多标签全部漏诊、无诊断代码记录、likelihood 噪声与阈值边界等情形。每个案例的完整"
        "材料（12 导联波形、类别概率与阈值、真实/预测标签、原始 SCP 与报告）见 outputs/final/error_cases/。"
    )
    err_rows = []
    for _, r in errors.iterrows():
        err_rows.append([
            int(r["rank"]), int(r["ecg_id"]), str(r["true_labels"]), str(r["pred_labels"]),
            str(r["fn_labels"]), str(r["fp_labels"]), str(r["category"]),
        ])
    add_table(doc, ["#", "ECG ID", "真实标签", "预测标签", "漏诊 (FN)", "误报 (FP)", "错误类型"],
              err_rows, caption="表 10  8 个错误预测案例汇总（测试集，最终阈值）",
              col_widths=[0.8, 1.5, 2.1, 2.1, 1.6, 1.6, 5.8], font_size=7.8, first_col_left=True)

    add_heading(doc, "5.2 典型错误案例展示", 2)
    add_body_paragraph(
        doc,
        "图 7–图 11 给出 5 个代表性案例的 12 导联波形与类别概率图；其余 3 个案例（10563、4979、3486）"
        "与完整材料见 outputs/final/error_cases/ 与 docs/错误分析.md。每个子图上方为 12 导联波形（mV，0–10 s），"
        "下方左侧为 5 类预测概率条（黑线为阈值；颜色：绿=TP、橙=FN、红=FP、灰=TN），右侧为标签、SCP 代码与报告摘要。"
    )
    case_figs = [
        (1186, "图 7  错误案例 ECG 1186：真实 NORM，预测 MI/STTC/HYP；SCP 仅 NORM=100，报告提示 IMI 50（标签噪声与过度诊断）"),
        (10766, "图 8  错误案例 ECG 10766：真实 STTC/CD/HYP，预测 NORM；三标签全部漏诊（多标签失败）"),
        (8872, "图 9  错误案例 ECG 8872：无诊断代码（全 0 标签），预测 MI/STTC/HYP；报告描述 ST-T 异常（全 0 标签噪声）"),
        (1447, "图 10  错误案例 ECG 1447：真实 MI/HYP，预测 NORM；ASMI likelihood=15、LAO/LAE=50（likelihood 噪声）"),
        (4656, "图 11  错误案例 ECG 4656：真实 MI/STTC/HYP，预测 STTC/CD/HYP；MI 概率 0.327 低于阈值 0.362（阈值边界 + 共现混淆）"),
    ]
    for ecg_id, caption in case_figs:
        add_figure(doc, OUT / "error_cases" / f"ecg_{ecg_id:05d}.png", caption, 4.5)
    add_body_paragraph(
        doc,
        "其余案例要点：ECG 10563（真实 STTC/CD/HYP，预测 MI/CD）：STTC 概率 0.390 仅比阈值 0.399 低 0.009，"
        "HYP 漏诊、MI 误报，体现阈值边界与 STTC/HYP 共现利用不足；ECG 4979（真实 NORM/STTC，预测 MI/CD）："
        "NST_ 的 likelihood=0 仍被置为 STTC 阳性，而预测 MI 与报告“IMI 不完全排除”呼应，是 likelihood 规则的噪声案例；"
        "ECG 3486（真实 NORM/CD/HYP，预测 MI/CD）：命中 CD，但漏掉 NORM/HYP 并误报 MI，体现 NORM 与轻度传导异常共现时的困难。"
    )

    add_heading(doc, "5.3 错误来源讨论", 2)
    add_heading(doc, "（1）类别不平衡", 3)
    add_body_paragraph(
        doc,
        "NORM 阳性 9,514 条（43.64%），HYP 仅 2,649 条（12.15%），比例约 3.6:1；测试集 HYP 阳性"
        "仅 262 条。HYP 的 AUROC 最低（0.9030）、AUPRC 最低（0.6635）、召回仅 0.6794（阈值 0.1503），"
        "单标签 HYP 记录的漏诊率（42.9%）高于多标签 HYP（29.1%）。训练时未使用 pos_weight（exp13），"
        "阈值选择缓解了部分召回问题，但使 HYP 精确率降至 0.5477。类别不平衡主要影响阈值化指标，"
        "而非排序指标；在不牺牲精确率的前提下同时提升小类性能仍需代价敏感学习、过采样或损失函数改进。"
    )
    add_heading(doc, "（2）标签噪声", 3)
    add_body_paragraph(
        doc,
        "标签来自报告级 SCP 陈述，存在三类噪声：第一，标签规则忽略 likelihood，出现即置 1，"
        "测试集中 213 个 likelihood=0 的诊断实例（涉及 13 条记录）以及案例 4（ASMI=15）、案例 6（NST_=0）"
        "均属此类；第二，411 条无诊断代码记录被赋全 0 标签，但案例 3 的原始报告描述了 ST-T 异常，"
        "说明“无诊断代码”不等于正常；第三，报告文本与结构化 SCP 代码可能不一致，案例 1 的报告中出现"
        "“Edit: IMI 50”，但 scp_codes 只有 NORM=100。这些噪声决定了模型在测试集上的性能上限，"
        "也提示应做 likelihood 敏感性分析或引入报告文本辅助监督。"
    )
    add_heading(doc, "（3）超类粒度较粗", 3)
    add_body_paragraph(
        doc,
        "44 个细粒度诊断代码被压缩为 5 个超类：MI 含前壁、下壁、侧壁等亚型；STTC 含缺血、"
        "非特异性 ST-T 改变、室壁瘤相关改变等；CD 含束支阻滞、房室阻滞、分支阻滞等。"
        "案例 8 中 ANEUR/ISCAL（STTC）与 ASMI（MI）形态重叠，模型将 MI 概率分给 STTC/HYP；"
        "案例 7 中 NORM=50 与 IVCD/1AVB/LAO/LAE 同时出现。模型只能在超类层面评估，"
        "不能据此做细粒度诊断，这是任务定义本身的局限。"
    )
    add_heading(doc, "（4）共现标签的影响", 3)
    add_body_paragraph(
        doc,
        "数据中 MI–CD 共现 1,794 条、STTC–HYP 共现 1,509 条、MI–STTC 共现 1,339 条；"
        "多标签记录占 23.60%。模型采用 5 个独立 sigmoid，理论上可利用相关性，但错误案例显示"
        "共现结构利用不充分：案例 2 中 STTC+CD+HYP 全部漏诊，案例 5 中 STTC/HYP 共现仅保留"
        "STTC 的边缘概率，案例 8 中 MI 与 STTC 混淆。后续可尝试标签相关性正则、classifier chain "
        "或标签注意力结构，并在验证集上验证是否带来稳定增益。"
    )
    add_heading(doc, "（5）模型与评估局限性", 3)
    add_body_paragraph(
        doc,
        "（a）只使用单次官方划分（fold 9/10），未报告多种子均值±标准差；exp9/exp10 的 seed 43/44"
        "验证 AUROC 为 0.9299/0.9310，说明单次结果存在约 ±0.005 的波动；（b）最终为单个模型，"
        "未使用集成或 TTA（王恒的 TTA 与 greedy ensemble 结果仅作为开发记录）；（c）逐类阈值在验证集"
        "选择，HYP 阈值较低导致精确率下降，若应用场景更关注精确率需采用代价敏感阈值；（d）未使用"
        "年龄、性别与 SCP 亚类等辅助信息，对 HYP 等小类与共现标签可能有所帮助；"
        "（e）本实验仅用于课程教学与研究，不构成医疗诊断工具。"
    )
    add_heading(doc, "5.4 改进建议", 2)
    add_bullets(doc, [
        "标签清洗：对 likelihood 做敏感性分析（如仅保留 likelihood≥50 的诊断代码），或在训练中对低 likelihood 标签使用软目标/样本权重；",
        "处理 411 条无诊断代码记录：可排除或降低其损失权重，避免把“未标注”当作“正常”；",
        "面向少数类：在验证集上系统比较 pos_weight、过采样、focal loss 与代价敏感阈值，报告 AUROC/AUPRC 与 F1 的权衡；",
        "标签相关性建模：利用共现矩阵做辅助任务/正则，或比较 classifier chain、标签注意力结构；",
        "评估稳健性：补充 3–5 个随机种子的均值±标准差与置信区间，避免对 <0.005 的差异过度解读。",
    ])

    # =====================================================================
    # 6 结论
    # =====================================================================
    add_heading(doc, "6 结论与分工", 1)
    add_body_paragraph(
        doc,
        "本文基于 PTB-XL v1.0.3 完成了 12 导联 ECG 五类诊断超类多标签分类的全流程实验。"
        "数据侧严格按 44 个 diagnostic=1 的 SCP 代码构建标签，使用官方 fold 划分并验证患者级无泄漏，"
        "归一化统计量仅由训练集拟合。模型侧实现了 ECGResNet1D 及其加宽强正则版本，完成 15 组"
        "对比实验；按验证集 macro-AUROC 选定 exp13（0.9344）。评估侧由万晶宇 独立编写 evaluate.py，"
        "在测试集 fold 10 上复算得到 macro-AUROC 0.9288、macro-AUPRC 0.8201；在验证集逐类 F1 最优"
        "阈值下 macro-F1 0.7473、micro-F1 0.7782，并给出每类混淆矩阵与 8 个错误案例。"
        "错误分析表明，类别不平衡（HYP 仅 12.15%）、标签噪声（忽略 likelihood、全 0 标签、报告与 SCP "
        "不一致）与超类粒度过粗是主要误差来源；模型结构、训练策略与阈值选择仍有改进空间。"
    )
    add_body_paragraph(
        doc,
        "分工与可复现性：周硕 完成数据与标签模块（src/、scripts/prepare_data.py、统计与图表、"
        "docs/报告_数据章节初稿.md）；王恒 完成模型、训练与实验（src/models/、scripts/train.py、configs/、"
        "各实验 outputs/experiments/ 与 docs/）；万晶宇 完成最终评估脚本（scripts/evaluate.py）、"
        "混淆矩阵、错误案例、Word/PPT 与 README/requirements 定稿。所有最终数字以 outputs/final/ 下的"
        "metrics_test.csv、metrics_summary.json、threshold_analysis.json、confusion_matrices/ 与 "
        "error_cases/ 为准，重跑命令见附录 B。"
    )

    # =====================================================================
    # 参考文献
    # =====================================================================
    add_heading(doc, "参考文献", 1)
    references = [
        "[1] Wagner P, Strodthoff N, Bousseljot R D, et al. PTB-XL, a large publicly available electrocardiography dataset[J]. Scientific Data, 2020, 7: 154. https://doi.org/10.1038/s41597-020-0495-6.",
        "[2] Strodthoff N, Wagner P, Schaeffter T, et al. Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL[J]. IEEE Journal of Biomedical and Health Informatics, 2021, 25(5): 1519–1528.",
        "[3] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]. CVPR, 2016.",
        "[4] Hu J, Shen L, Sun G. Squeeze-and-Excitation Networks[C]. CVPR, 2018.",
        "[5] Huang G, Sun Y, Liu Z, et al. Deep Networks with Stochastic Depth[C]. ECCV, 2016.",
        "[6] Dai D, Deng C, Zhao C, et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models[C]. ACL, 2024.",
        "[7] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[C]. ICLR, 2019.",
        "[8] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]. NeurIPS, 2019.",
        "[9] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(ref)
        set_run_font(run, size=9.2)

    # =====================================================================
    # 附录
    # =====================================================================
    add_heading(doc, "附录 A  交付物与复现命令", 1)
    add_body_paragraph(
        doc,
        "代码与产物结构：src/（数据模块、模型与评估工具）、scripts/（入口脚本）、configs/（实验配置）、"
        "outputs/data/（数据产物）、outputs/experiments/（对比实验产物）、outputs/figures/（图表）、"
        "outputs/final/（最终评估产物）、report/（Word 报告与 PPT）、docs/（文档）。"
        "原始 PTB-XL 数据与模型权重不纳入提交仓库；权重通过 GitHub Releases（tag models-exp13）发布，"
        "下载后放入 checkpoints/ 并用 "
        "python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml 校验。"
    )
    add_heading(doc, "A.1 环境安装", 2)
    for cmd in [
        "python -m venv .venv",
        ".venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        "# torch 按运行环境单独安装（CPU 或 CUDA 版本，见 requirements.txt 注释）",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Pt(14)
        run = p.add_run(cmd)
        set_run_font(run, size=9, latin="Consolas", east="宋体")
    add_heading(doc, "A.2 数据准备（周硕）", 2)
    for cmd in [
        "python scripts/prepare_data.py --fit-normalization --normalization-workers 8",
        "python scripts/selfcheck.py",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Pt(14)
        run = p.add_run(cmd)
        set_run_font(run, size=9, latin="Consolas", east="宋体")
    add_heading(doc, "A.3 训练（王恒）", 2)
    for cmd in [
        "python scripts/train.py --config configs/exp13_ecg_resnet1d_wide.yaml",
        "python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml --epochs 2 --tag smoke --no-test  # 快速试跑",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Pt(14)
        run = p.add_run(cmd)
        set_run_font(run, size=9, latin="Consolas", east="宋体")
    add_heading(doc, "A.4 最终评估（万晶宇）", 2)
    for cmd in [
        "python scripts/evaluate.py                      # 默认：验证集逐类 F1 最优阈值 + 测试集最终评估",
        "python scripts/evaluate.py --threshold-strategy fixed --threshold 0.5   # 复现默认 0.5 对照",
        "python scripts/build_report.py           # 重新生成 Word 报告",
        "python scripts/build_ppt.py              # 重新生成汇报 PPT",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Pt(14)
        run = p.add_run(cmd)
        set_run_font(run, size=9, latin="Consolas", east="宋体")
    add_body_paragraph(
        doc,
        "数据路径：PTB-XL v1.0.3 解压后目录需包含 ptbxl_database.csv、scp_statements.csv 与 records100/；"
        "默认自动搜索仓库 data/*/ 或 datasets/*/，也可通过环境变量 PTBXL_DB_DIR 指定。"
        "测试集只用于最终评估，原始数据不随代码提交。"
    )
    add_heading(doc, "附录 B  8 个错误案例文件索引", 1)
    for _, r in errors.iterrows():
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Pt(10)
        run = p.add_run(
            f"ECG {int(r['ecg_id'])}：{r['category']}；真实 [{r['true_labels']}]，"
            f"预测 [{r['pred_labels']}]；材料 outputs/final/error_cases/{r['figure']}"
        )
        set_run_font(run, size=9)

    out_path = REPORT_DIR / "01_实验报告.docx"
    doc.save(out_path)
    print(f"written: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
