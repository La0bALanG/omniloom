"""高复杂度合成异构文档测试夹具生成脚本（供单元测试与集成测试离线复用）。

在指定输出目录下确定性生成覆盖 `real_docs` 之外的全部复杂异构测试样张：
1. `complex_rd_spec_v2.docx`：多章节、纵向合并单元格表格、等宽灰底代码块、3 次重复装饰 Logo + 2 次重复业务图表（测 MD5 去重）；
2. `complex_arch_deck.pptx`：多页流程卡片、隐藏草稿页、原生参数对比表、嵌入式架构图、演讲者备注与谢幕页；
3. `complex_budget_summary.xlsx`：多 Sheet（Banner 横幅 + 纵向合并单元格 + Excel 求和/汇总公式 + 审计说明键值 Sheet）；
4. `noisy_gateway_portal.html`：重度导航/广告/二维码/推荐流噪声 + `colspan`/`rowspan` 合并表 + 代码块 + 内嵌 Base64 业务图；
5. `nested_fault_catalog.xml`：带 XML 命名空间 `xmlns` + 多层嵌套配置 + 同构 `<fault>` 节点自动表格化 + CDATA 排查脚本；
6. `dirty_ops_runbook_v1.2.md`：Setext 标题 + 康熙部首/零宽符 + 公式定界符 + GFM 表格 + 嵌套四反引号代码围栏 + 内嵌 Base64 图；
7. `sensor_calibration_gbk.csv`：GBK/GB18030 中文编码 + 分号分隔传感器校准数据表；
8. `service_metrics_utf8.tsv`：UTF-8-SIG 制表符分隔核心服务指标表；
9. `incident_timeline.txt`：含多段落与编号清单的纯文本排障纪要；
10. `high_density_metrics_chart.png`：高密度多曲线折线图（含坐标轴、网格与图例，RGBA 透明通道验证转白底 RGB）；
11. `spoofed_png_as_pdf.pdf`：伪造后缀安检测试文件（真实字节为 PNG 图像，刻意伪装为 `.pdf` 后缀）；
12. `handbook_sample.epub`：符合 OCF/OPF 规范的双章电子书（含章节表格）；
13. `legacy_memo.rtf`：长尾 RTF 备忘录（验证 MarkItDown / 纯 Python RTF 兜底）。

支持独立运行：
    python tests/fixtures/build_complex_fixtures.py --out-dir /tmp/omniloom_complex_fixtures
"""

from __future__ import annotations

import argparse
import base64
import io
import zipfile
from pathlib import Path

import openpyxl
from docx import Document as DocxDocument
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches as PptInches
from pptx.util import Pt as PptPt


def _make_logo_png() -> bytes:
    """生成 160x56 装饰 Logo PNG（用于验证跨段落/跨页出现 >= 3 次自动过滤）。"""
    img = Image.new("RGB", (160, 56), color=(232, 240, 254))
    draw = ImageDraw.Draw(img)
    draw.rectangle([3, 3, 156, 52], outline=(29, 78, 216), width=3)
    draw.text((18, 20), "OMNILOOM LOGO", fill=(30, 58, 138))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_high_density_line_chart_png(*, rgba: bool = True) -> bytes:
    """纯 Pillow 确定性绘制高密度多曲线性能折线图（带网格、坐标轴、关键点与图例）。"""
    w, h = 920, 520
    mode = "RGBA" if rgba else "RGB"
    bg = (255, 255, 255, 245) if rgba else (255, 255, 255)
    img = Image.new(mode, (w, h), color=bg)
    draw = ImageDraw.Draw(img)

    # 标题与坐标轴区域
    draw.rectangle([10, 10, w - 10, h - 10], outline=(203, 213, 225), width=2)
    draw.text((250, 24), "OmniLoom Multi-Engine Throughput & Latency (Q1-Q4)", fill=(15, 23, 42))

    left, top, right, bottom = 90, 75, 860, 445
    draw.rectangle([left, top, right, bottom], outline=(51, 65, 85), width=2)

    # 横向辅助网格与 Y 轴刻度（0..250）
    for i in range(6):
        val = i * 50
        y = int(bottom - (bottom - top) * (val / 250.0))
        draw.line([(left, y), (right, y)], fill=(226, 232, 240), width=1)
        draw.text((38, y - 6), f"{val:>3}", fill=(71, 85, 105))

    x_labels = ["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08"]
    xs = [int(left + (right - left) * (idx / (len(x_labels) - 1))) for idx in range(len(x_labels))]
    for x, lbl in zip(xs, x_labels, strict=True):
        draw.line([(x, top), (x, bottom)], fill=(241, 245, 249), width=1)
        draw.text((x - 10, bottom + 12), lbl, fill=(71, 85, 105))

    series = [
        ("PaddleOCR-VL", [62, 85, 110, 138, 165, 192, 215, 238], (37, 99, 235)),
        ("Hybrid-Router", [48, 65, 88, 104, 126, 148, 174, 196], (13, 148, 136)),
        ("Plain-Fallback", [30, 38, 44, 52, 58, 64, 71, 79], (217, 119, 6)),
    ]

    for s_idx, (name, vals, color) in enumerate(series):
        pts = [(x, int(bottom - (bottom - top) * (v / 250.0))) for x, v in zip(xs, vals, strict=True)]
        draw.line(pts, fill=color, width=4)
        for px, py in pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=color, outline=(255, 255, 255))
        # 右上角图例
        lx = 640
        ly = 90 + s_idx * 24
        draw.line([(lx, ly + 6), (lx + 26, ly + 6)], fill=color, width=4)
        draw.text((lx + 34, ly), name, fill=(30, 41, 59))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_complex_docx(path: Path, logo_bytes: bytes, chart_bytes: bytes) -> None:
    """构建含多章节、纵向合并单元格表格、等宽灰底代码、重复 Logo 与重复业务图的 DOCX。"""
    doc = DocxDocument()
    doc.add_heading("星辰智造 2025 研发知识治理规范（V2.0版）", level=1)

    for i in range(3):
        doc.add_paragraph().add_run().add_picture(io.BytesIO(logo_bytes), width=Inches(1.2))
        if i == 0:
            doc.add_paragraph("本规范定义研发中心全链路异构文档的解析、脱敏与质量门禁标准，自 2025 年 1 月起正式生效。")

    doc.add_heading("一、研发职级绩效系数矩阵", level=2)
    doc.add_paragraph("以下表格包含纵向合并单元格，需展开后保证每条职级记录均显式携带所属研发通道。")

    tbl = doc.add_table(rows=5, cols=4)
    tbl.style = "Table Grid"
    headers = ["研发通道", "职级", "绩效 S 系数", "专利激励标准"]
    for c_i, h_txt in enumerate(headers):
        tbl.cell(0, c_i).text = h_txt
    rows = [
        ["算法与大模型通道", "T6 高级工程师", "2.0x", "3 万元/件"],
        ["", "T7 资深专家", "2.8x", "5 万元/件"],
        ["基础设施工程通道", "T6 高级工程师", "1.9x", "2.5 万元/件"],
        ["", "T7 首席架构师", "3.2x", "6 万元/件"],
    ]
    for r_i, r_vals in enumerate(rows, start=1):
        for c_i, val in enumerate(r_vals):
            tbl.cell(r_i, c_i).text = val
    tbl.cell(1, 0).merge(tbl.cell(2, 0))
    tbl.cell(3, 0).merge(tbl.cell(4, 0))

    doc.add_heading("二、奖金核算校验脚本", level=2)
    for ln in [
        "def calc_rd_bonus(base_salary: float, coeff: float, patents: int) -> float:",
        "    return round(base_salary * coeff + patents * 50000.0, 2)",
    ]:
        p = doc.add_paragraph()
        run = p.add_run(ln)
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)
        p_pr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F1F5F9")
        p_pr.append(shd)

    doc.add_heading("三、吞吐趋势核心图表与 MD5 去重复核", level=2)
    doc.add_paragraph().add_run().add_picture(io.BytesIO(chart_bytes), width=Inches(5.0))
    doc.add_paragraph("附录重复插入同一业务图表以验证 ContentAddressedAssetPool 的 MD5 内容寻址去重。")
    doc.add_paragraph().add_run().add_picture(io.BytesIO(chart_bytes), width=Inches(5.0))
    doc.save(str(path))


def _build_complex_pptx(path: Path, logo_bytes: bytes, chart_bytes: bytes) -> None:
    """构建含多页流程卡片、隐藏草稿页、原生表格、图表、演讲者备注与谢幕页的 PPTX。"""
    prs = Presentation()
    layout = prs.slide_layouts[1]

    def _put_logo(slide: object) -> None:
        slide.shapes.add_picture(io.BytesIO(logo_bytes), PptInches(8.2), PptInches(0.2), width=PptInches(1.3))  # type: ignore[attr-defined]

    s1 = prs.slides.add_slide(layout)
    s1.shapes.title.text = "OmniLoom 知识治理引擎架构总览"
    s1.placeholders[1].text = "阶段 1：魔数安检与锁文件拦截\n阶段 2：多引擎回退链解析\n阶段 3：同构 Markdown 与 content_list.json 双轨落盘"
    _put_logo(s1)
    s1.notes_slide.notes_text_frame.text = "演讲者备注：本页强调魔数识别拒绝盲信后缀，并内置 SHA-256 精确去重与 SimHash 近重复预警。"

    s2 = prs.slides.add_slide(layout)
    s2.shapes.title.text = "【内部草稿-已隐藏】未定稿价格测算"
    s2.placeholders[1].text = "草稿测试数据 9999 元，不应进入最终治理知识库。"
    s2._element.set("show", "0")

    s3 = prs.slides.add_slide(layout)
    s3.shapes.title.text = "多引擎解析能力对比矩阵"
    _put_logo(s3)
    tbl = s3.shapes.add_table(3, 4, PptInches(0.6), PptInches(1.8), PptInches(8.6), PptInches(2.2)).table
    for r_i, row in enumerate(
        [
            ["解析引擎", "适用格式", "离线可用", "核心能力"],
            ["PaddleOCRVLParser", "PDF/复杂Office", "否(云端)", "真实bbox/跨页合表/公式"],
            ["DOCXDocumentParser", "常规DOCX", "是", "无损XML/列表/合并表"],
        ]
    ):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
            tbl.cell(r_i, c_i).text_frame.paragraphs[0].font.size = PptPt(12)
    s3.notes_slide.notes_text_frame.text = "演讲者备注：DOCX 通过毫秒级 XML 复杂度探针自动分流，常规文档零损耗直通原生 XML。"

    s4 = prs.slides.add_slide(layout)
    s4.shapes.title.text = "吞吐与延迟实测曲线"
    _put_logo(s4)
    s4.shapes.add_picture(io.BytesIO(chart_bytes), PptInches(1.4), PptInches(1.6), width=PptInches(6.8))

    s5 = prs.slides.add_slide(layout)
    s5.shapes.title.text = "谢谢观看！"
    s5.placeholders[1].text = ""
    prs.save(str(path))


def _build_complex_xlsx(path: Path) -> None:
    """构建多 Sheet 含 Banner 横幅、纵向合并单元格与数值汇总公式的 Excel 工作簿。"""
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "部门算力预算汇总"
    ws1.merge_cells("A1:E1")
    ws1["A1"] = "2025 年度部门算力与研发预算执行明细（单位：万元）"
    ws1.append(["部门", "预算项", "年度预算", "实际支出", "执行率(%)"])
    ws1.append(["研发一部", "GPU 训练集群租赁", 500, 460, 92.0])
    ws1.append(["", "向量数据库存储扩容", 120, 108, 90.0])
    ws1.append(["平台工程部", "边缘测试设备采购", 240, 216, 90.0])
    ws1.append(["", "云端多模态 API 预算", 180, 171, 95.0])
    # 同时写入带缓存值兼容说明的汇总行（data_only=True 读取缓存值时仍保留可读汇总数字）
    ws1.append(["合计", "全部核心预算项汇总", 1040, 955, 91.8])
    ws1.merge_cells("A3:A4")
    ws1.merge_cells("A5:A6")

    ws2 = wb.create_sheet("财务公式与审计口径")
    ws2.append(["指标项", "定义与审计标准"])
    ws2.append(["汇总公式", "年度预算总计 = SUM(C3:C6) = 1040 万元；实际支出总计 = SUM(D3:D6) = 955 万元"])
    ws2.append(["超支红线", "单项执行率超过 110% 需自动触发财务复核并写入风控审计清单"])
    wb.save(str(path))


def _build_noisy_html(path: Path, chart_bytes: bytes) -> None:
    """构建带导航/广告/二维码噪声 + 复杂合并表 + 代码块 + 内嵌 Base64 图的 HTML。"""
    b64_chart = base64.b64encode(chart_bytes).decode("ascii")
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="author" content="OmniLoom 架构团队" />
  <meta property="article:published_time" content="2025-08-18T10:30:00+08:00" />
  <title>企业级 API 网关限流与降级实战指南 - 技术门户</title>
</head>
<body>
  <nav class="navbar">首页 | 专栏 | VIP 课程 | 登录 / 注册</nav>
  <div class="banner-ad">限时特惠：扫码领取 999 元大模型训练营代金券！</div>
  <main>
    <article class="markdown-body">
      <h1>企业级 API 网关限流与降级实战指南</h1>
      <p>在高并发 RAG 生产环境中，推理网关需要结合令牌桶限流与多端点熔断策略，确保核心问答链路在突发流量下依然保持亚秒级 P99 响应。</p>
      <h2>一、租户级限流配额矩阵</h2>
      <table>
        <thead>
          <tr><th rowspan="2">租户等级</th><th colspan="2">限流配额</th><th rowspan="2">熔断恢复周期</th></tr>
          <tr><th>峰值 QPS</th><th>单次 Max Tokens</th></tr>
        </thead>
        <tbody>
          <tr><td>VIP 战略客户</td><td>200</td><td>32768</td><td>10 秒</td></tr>
          <tr><td>标准业务部门</td><td>60</td><td>16384</td><td>30 秒</td></tr>
        </tbody>
      </table>
      <h2>二、核心配置示例</h2>
      <pre><code class="language-python">def allow_request(tokens: float, cost: float) -> bool:
    return tokens >= cost
</code></pre>
      <h2>三、实测吞吐对比图</h2>
      <figure>
        <img src="data:image/png;base64,{b64_chart}" alt="OmniLoom 吞吐对比折线图" />
        <figcaption>图 1：不同解析与路由引擎在 8 个月内的吞吐演进曲线。</figcaption>
      </figure>
      <p class="article-editor">责任编辑：测试编辑甲</p>
    </article>
    <aside class="sidebar">
      <div class="hot-news">热门推荐：点击查看更多广告专题与直播课</div>
      <div class="qrcode">扫码关注公众号回复 666 领取资料</div>
    </aside>
  </main>
  <footer>版权所有 © 2025 示例门户 | 备案号 ICP-000000</footer>
</body>
</html>
"""
    path.write_text(html_text, encoding="utf-8")


def _build_nested_xml(path: Path) -> None:
    """构建带命名空间、多层嵌套结构与同构故障列表（自动表格化）+ CDATA 的 XML。"""
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<diagnosticCatalog xmlns="https://omniloom.dev/schema/diag" version="2.1">
  <metadata>
    <product>NT-X900 Edge Controller</product>
    <maintainer>硬件可靠性团队</maintainer>
    <releaseDate>2025-07-01</releaseDate>
  </metadata>
  <faults>
    <fault code="ERR-4092" severity="P1">
      <component>冷却液温度传感器</component>
      <symptom>传感器读数开路或超过 95 摄氏度阈值</symptom>
      <action>立即停机并检查 J4 线束接触阻抗</action>
    </fault>
    <fault code="ERR-5108" severity="P2">
      <component>双网口冗余控制器</component>
      <symptom>主网卡链路丢包率连续 30 秒高于 5%</symptom>
      <action>自动切换至 eth1 备用链路并触发告警工单</action>
    </fault>
    <fault code="ERR-6201" severity="P3">
      <component>本地 NVMe 缓存盘</component>
      <symptom>SMART 剩余寿命低于 15%</symptom>
      <action>在下次计划维护窗内热插拔更换磁盘</action>
    </fault>
  </faults>
  <runbookScript><![CDATA[#!/usr/bin/env bash
omniloom-govern detect /var/log/diag_dump.xml --json
]]></runbookScript>
</diagnosticCatalog>
"""
    path.write_text(xml_text, encoding="utf-8")


def _build_dirty_markdown(path: Path, logo_bytes: bytes) -> None:
    """构建含 Setext 标题、康熙部首/零宽符、公式、表格、嵌套四反引号代码围栏与内嵌 Base64 图的 Markdown。"""
    b64_logo = base64.b64encode(logo_bytes).decode("ascii")
    md_text = (
        "---\nlegacy_owner: draft_team\n---\n\n"
        "推理网关运维手册\u200b（V1.2版）\n"
        "==============================\n\n"
        "本手册说明使⽤统⼀令牌桶算法保护在线检索链路的实施步骤。\n\n"
        "## 1. 排队延迟公式\n\n"
        r"突发并发容量由 \( B = r \times T_{\text{burst}} \) 决定，平均排队延迟为："
        "\n\n"
        r"\[ W_q = \frac{\rho}{\mu (1 - \rho)} \]"
        "\n\n"
        "## 2. 限流档位配置表\n\n"
        "| 租户等级 | 峰值 QPS | 最大上下文 Token | 冷却秒数 |\n"
        "| --- | --- | --- | --- |\n"
        "| 核心生产 | 200 | 32768 | 10 |\n"
        "| 测试环境 | 40 | 8192 | 30 |\n\n"
        "## 3. 嵌套围栏部署模板\n\n"
        "````markdown\n"
        "# 嵌套代码块内部伪标题（不应被解析为文档标题）\n"
        "```bash\n"
        "export OMNILOOM_TIMEOUT=60\n"
        "omniloom-govern formats\n"
        "```\n"
        "````\n\n"
        f"![内联Base64标志](data:image/png;base64,{b64_logo})\n"
    )
    path.write_text(md_text, encoding="utf-8")


def _build_csv_tsv_txt(out_dir: Path) -> dict[str, Path]:
    """构建 GBK CSV、UTF-8-SIG TSV 与纯文本 TXT 样本。"""
    csv_path = out_dir / "sensor_calibration_gbk.csv"
    csv_content = (
        "传感器编号;安装工位;量程上限;校准偏移;责任工程师\n"
        "SEN-101;华东一号产线;120.5;+0.02;张工\n"
        "SEN-102;华东二号产线;150.0;-0.05;李工\n"
        "SEN-103;华南装配车间;200.0;+0.01;王工\n"
    )
    csv_path.write_bytes(csv_content.encode("gbk"))

    tsv_path = out_dir / "service_metrics_utf8.tsv"
    tsv_content = (
        "服务模块\tP50延迟(ms)\tP99延迟(ms)\t可用性SLA\n"
        "governance-router\t18.2\t64.5\t99.95%\n"
        "vector-search\t12.6\t41.0\t99.99%\n"
        "rerank-gateway\t35.4\t92.1\t99.90%\n"
    )
    tsv_path.write_bytes(tsv_content.encode("utf-8-sig"))

    txt_path = out_dir / "incident_timeline.txt"
    txt_content = (
        "2025-08-20 边缘网关故障复盘纯文本纪要\n\n"
        "1. 10:02 监控系统触发 ERR-4092 温度传感器断路告警。\n"
        "2. 10:05 现场值班工程师切换备用通道，生产吞吐恢复至 100%。\n"
        "3. 10:18 更换 J4 线束连接器并完成 30 分钟稳定性压测，故障彻底闭环。\n"
    )
    txt_path.write_text(txt_content, encoding="utf-8")
    return {"csv": csv_path, "tsv": tsv_path, "txt": txt_path}


def _build_sample_epub(path: Path) -> None:
    """构建符合标准 OCF/OPF Spine 规范的双章 EPUB 电子书。"""
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        "</container>"
    )
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>OmniLoom 边缘检索工程手册</dc:title>"
        "</metadata>"
        "<manifest>"
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="ch1"/><itemref idref="ch2"/></spine>'
        "</package>"
    )
    ch1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>第一章 魔数安全门禁</title></head>'
        "<body><h1>第一章 魔数安全门禁</h1><p>入库扫描阶段必须基于文件头部魔数与容器清单确认真实格式，防止伪造后缀文件破坏下游解析链。</p></body></html>"
    )
    ch2 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>第二章 双轨资产交付</title></head>'
        "<body><h1>第二章 双轨资产交付</h1>"
        "<table><tr><th>产物文件</th><th>消费方</th></tr>"
        "<tr><td>同构 Markdown</td><td>切分器与人工审计</td></tr>"
        "<tr><td>content_list.json</td><td>精准坐标高亮与评测</td></tr></table></body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/ch1.xhtml", ch1)
        zf.writestr("OEBPS/ch2.xhtml", ch2)


def _build_sample_rtf(path: Path) -> None:
    """构建标准 RTF 长尾备忘录文件。"""
    rtf_content = (
        r"{\rtf1\ansi\deff0"
        r"{\fonttbl{\f0 Arial;}}"
        r"OmniLoom Legacy RTF Engineering Memo 2025.\par "
        r"All heterogeneous documents must converge to homogeneous Markdown and content_list.json.\par "
        r"Checksum verification and Zip-Slip guards are mandatory in production pipelines."
        r"}"
    )
    path.write_text(rtf_content, encoding="ascii")


def build_complex_fixtures(output_dir: str | Path) -> dict[str, Path]:
    """在指定目录确定性生成全套复杂异构测试样张并返回 `{key: Path}` 字典。"""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    logo_bytes = _make_logo_png()
    chart_bytes = _make_high_density_line_chart_png(rgba=True)

    docx_path = out / "complex_rd_spec_v2.docx"
    _build_complex_docx(docx_path, logo_bytes, chart_bytes)

    pptx_path = out / "complex_arch_deck.pptx"
    _build_complex_pptx(pptx_path, logo_bytes, chart_bytes)

    xlsx_path = out / "complex_budget_summary.xlsx"
    _build_complex_xlsx(xlsx_path)

    html_path = out / "noisy_gateway_portal.html"
    _build_noisy_html(html_path, chart_bytes)

    xml_path = out / "nested_fault_catalog.xml"
    _build_nested_xml(xml_path)

    md_path = out / "dirty_ops_runbook_v1.2.md"
    _build_dirty_markdown(md_path, logo_bytes)

    text_paths = _build_csv_tsv_txt(out)

    png_path = out / "high_density_metrics_chart.png"
    png_path.write_bytes(chart_bytes)

    # 伪造后缀安检测试文件：独立生成的真实 PNG 图像，刻意伪装为 .pdf 后缀（避免与折线图 PNG SHA-256 碰撞）
    spoof_img = Image.new("RGB", (480, 220), color=(254, 243, 199))
    spoof_draw = ImageDraw.Draw(spoof_img)
    spoof_draw.rectangle([8, 8, 471, 211], outline=(180, 83, 9), width=4)
    spoof_draw.text((36, 85), "SPOOFED EXTENSION SECURITY TEST (PNG as PDF)", fill=(120, 53, 15))
    spoof_buf = io.BytesIO()
    spoof_img.save(spoof_buf, format="PNG")
    spoofed_path = out / "spoofed_png_as_pdf.pdf"
    spoofed_path.write_bytes(spoof_buf.getvalue())

    epub_path = out / "handbook_sample.epub"
    _build_sample_epub(epub_path)

    rtf_path = out / "legacy_memo.rtf"
    _build_sample_rtf(rtf_path)

    return {
        "docx": docx_path,
        "pptx": pptx_path,
        "xlsx": xlsx_path,
        "html": html_path,
        "xml": xml_path,
        "md": md_path,
        "csv": text_paths["csv"],
        "tsv": text_paths["tsv"],
        "txt": text_paths["txt"],
        "png": png_path,
        "spoofed_png_as_pdf": spoofed_path,
        "epub": epub_path,
        "rtf": rtf_path,
    }


def main(argv: list[str] | None = None) -> int:
    """命令行入口：生成全部合成复杂文档测试夹具。"""
    parser = argparse.ArgumentParser(description="生成 OmniLoom 知识治理全格式复杂合成测试夹具")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="tests/fixtures/generated_complex",
        help="测试夹具输出目录",
    )
    args = parser.parse_args(argv)
    created = build_complex_fixtures(args.out_dir)
    print(f"已生成 {len(created)} 份合成复杂测试文档至：{Path(args.out_dir).resolve()}")
    for k, p in created.items():
        print(f"  - {k:<20} {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
