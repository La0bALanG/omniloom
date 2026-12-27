# OmniLoom 文档资产知识治理 SDK 开发手册（`omniloom.governance`）

`omniloom.governance` 是 OmniLoom 的全格式异构文档治理子 SDK。它的目标很直接：把企业知识库里形态各异的原始文件（PDF、Word、PPT、Excel、旧版 Office、网页 HTML、XML、Markdown、CSV/TSV、EPUB、纯文本、图片、RTF）统一收敛为**同构 Markdown + 伴生 `content_list.json`（含双向行列/物理坐标 SourceMap）+ 按 MD5 去重的视觉资产池 + 可选全页 `vision_index.json`**，方便下游切片器（`omniloom.chunking`）与向量检索层直接消费。

整套引擎默认处于**纯离线、零 API 密钥模式**，开箱即可跑通全部 16+ 格式。当你需要用视觉版面大模型解析复杂科研 PDF/PPT、用 VLM 为图表生成检索摘要，或者用 LLM 做跨页表单元格续行合并与网页去噪时，只需传入统一的 `ModelClientProtocol` 客户端（如 `OmniModelClient`）并打开对应开关即可，不需要在治理层单独维护任何 HTTP 请求或密钥加载逻辑。

---

## 1. 安装与依赖说明

仅安装核心包时可运行纯文本/Markdown/XML/CSV 等轻量治理；推荐安装 `gov` 可选依赖组以启用全部 16+ 格式解析器：

```bash
# 安装全格式文档资产知识治理依赖组
pip install "omniloom[gov]"
```

若需要处理旧版二进制 Office（`.doc` / `.ppt` / `.xls`）或开启 DOCX/PPTX 视觉路线 B（无头渲染 PDF 后交由视觉大模型），宿主机还需安装 LibreOffice 与中文字体：

```bash
# Ubuntu / Debian 环境安装 LibreOffice 与 Noto 中文字体
sudo apt-get update && sudo apt-get install -y libreoffice fonts-noto-cjk

# 检查当前环境各格式与 LibreOffice 就绪状态
omniloom-govern formats
```

当调用到缺少对应三方包的解析器时，SDK 不会抛出晦涩的 `ImportError`，而是统一抛出 `omniloom.errors.OptionalDependencyError` 并给出可直接执行的安装命令。

---

## 2. 16+ 异构格式支持矩阵

`ParserChainRouter` 按**魔数嗅探确认的真实格式**（而非扩展名）自动调度有序解析引擎链：

| 真实格式 | 常见扩展名 | 类别 | 优先级解析引擎链（从主到备） | 离线可用 |
| :--- | :--- | :--- | :--- | :--- |
| `pdf` | `.pdf` | 版式文档 | `PaddleOCRVLParser`（可选云端主力） -> `PDFPlainFallbackParser`（双栏排序 + 表格提取 + pypdf 保底） | 是 |
| `docx` | `.docx` | 现代 Office | `DOCXVisualEscalationParser`（可选复杂度探针视觉升级） -> `DOCXDocumentParser`（原生 XML 无损主力） -> `MarkItDownFallbackParser` | 是 |
| `pptx` | `.pptx` | 现代 Office | `PPTXVisualVLParser`（可选路线 B 视觉大模型 + 备注融合） -> `PPTXDocumentParser`（内存安全剥离音视频 + 双栏排序 + 备注） -> `MarkItDownFallbackParser` | 是 |
| `xlsx` | `.xlsx` | 现代 Office | `XLSXDocumentParser`（合并单元格展开 + GFM 总表与主键语义卡片双视图） -> `MarkItDownFallbackParser` | 是 |
| `doc` | `.doc` | 旧版 Office | `LegacyOfficeParser`（`soffice` 转 DOCX） -> `MarkItDownFallbackParser` | 需 LibreOffice |
| `ppt` | `.ppt` | 旧版 Office | `LegacyOfficeParser`（`soffice` 转 PPTX） -> `MarkItDownFallbackParser` | 需 LibreOffice |
| `xls` | `.xls` | 旧版 Office | `LegacyOfficeParser`（`soffice` 转 XLSX） -> `MarkItDownFallbackParser` | 需 LibreOffice |
| `html` | `.html`, `.htm` | Web 文档 | `HTMLDocumentParser`（元数据强回填 + 三层正文锚定 + VLM + LLM 正文净化） -> `MarkItDownFallbackParser` | 是 |
| `xml` | `.xml` | 结构化标记 | `XMLDocumentParser`（去命名空间 + 树形层级 + 同构节点自动表格化） -> `MarkItDownFallbackParser` | 是 |
| `md` | `.md`, `.markdown` | 技术文档 | `MarkdownNormalizer`（`markdown-it-py` 真 AST 规范化 + 自适应围栏 + Base64 图解包） | 是 |
| `txt` | `.txt` | 纯文本 | `MarkdownNormalizer`（编码清洗 + 段落/列表收敛） | 是 |
| `csv` | `.csv` | 数据表格 | `CSVTSVDocumentParser`（`chardet` 智能编码 + `csv.Sniffer` 分隔符嗅探） -> `MarkItDownFallbackParser` | 是 |
| `tsv` | `.tsv` | 数据表格 | `CSVTSVDocumentParser`（制表符表格结构化） -> `MarkItDownFallbackParser` | 是 |
| `epub` | `.epub` | 电子书 | `EPUBDocumentParser`（OPF Spine 阅读序 + Zip-Slip 安全防护） -> `MarkItDownFallbackParser` | 是 |
| `image` | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif` | 视觉图像 | `ImageDocumentParser`（白底 RGB 归一化 + 超长竖图智能分页 + VLM 图解） | 是 |
| `rtf` | `.rtf` | 长尾归档 | `MarkItDownFallbackParser`（MarkItDown + 纯 Python RTF 控制词剥离兜底） | 是 |

---

## 3. 核心架构：魔数安全门禁、多引擎回退链与六阶段管线

```mermaid
flowchart LR
    A["原始异构文档目录"] --> B["阶段 1: 锁文件拦截 + 文件名安检 + 二进制魔数/ZIP 容器识真"]
    B --> C["阶段 2: SHA-256 精确内容去重"]
    C --> D["阶段 3: ParserChainRouter 多引擎回退链 + ExecutionLease 超时守卫"]
    D --> E["阶段 4: 原子双轨落盘 (.md + .content_list.json + MD5 资产池 + 可选 vision_index)"]
    E --> F["阶段 5: 64-bit SimHash 近重复检测预警"]
    F --> G["阶段 6: 质量门禁审计 + governance_manifest.json"]
```

### 3.1 魔数探测与安全防护（`file_detector.py`）

- **拒绝盲信后缀**：读取文件头部 4KB 字节匹配 `%PDF-`、PNG/JPEG/GIF/WEBP/BMP、OLE2、RTF 与 ZIP 签名；命中 ZIP 后进一步检查 `[Content_Types].xml`、`mimetype`、`META-INF/container.xml` 与 `OFD.xml`，精确区分 DOCX/PPTX/XLSX/EPUB/OFD。如果一张 PNG 图片或一个 HTML 网页被改名成 `.pdf`，`guess_file_type()` 会立刻识破并纠偏路由，同时在结果 `quality_issues` 中写入 `spoofed_extension_corrected:...`。
- **锁文件与侧车拦截**：自动拦截 `~$*.docx`、`.~lock.*`、`~WRL*.tmp` 以及 macOS `._*` / `.DS_Store`，防止损坏的临时锁文件污染知识库。
- **路径穿越与 Zip-Slip 拦截**：`safe_resolve_under(base_dir, rel_target)` 在任何相对路径写盘或解压前执行绝对路径归属核验，检测到越界或空字节立即抛出 `SecurityViolationError`。
- **原子落盘**：所有 `.md`、`.content_list.json`、`vision_index.json`、图片资产与全局清单均通过 `atomic_output_path()` 先写同目录临时文件、完成后调用 `os.replace()` 原子替换，避免进程中途被杀留下半成品损坏文件。

### 3.2 多引擎优先级回退链与降级留痕（`ParserChainRouter`）

- 每个解析器遇到可恢复条件（未配置云端凭据、文档超页数上限、云端排队超时、吞字安全护栏触发、宿主机缺 LibreOffice）时，调用 `make_fallback_error(msg, engine=..., reason=...)` 抛出 `omniloom.errors.FallbackError`。
- 路由器捕获 `FallbackError` 后自动切换到下一引擎，并将每一步尝试记录进 `parser_chain_trace`（例如 `["paddleocr_vl_cloud_v3.2:fallback(safety_guard_failed)", "pdf_plain_fallback_v3.2:ok"]`）。
- 区分**最优主动分流**（如常规线性 DOCX 由复杂度探针判定直通原生 XML，记为 `:route(native_xml_preferred)`，不记降级告警）与**真实降级回退**（记为 `:fallback(...)` 并自动追加 `degraded_fallback:...` 告警）。
- 当单文档执行超过 `ExecutionLease` 设定的预算秒数时，立即抛出 `LeaseExpiredError` 熔断当前文档，避免坏文件拖死整批任务。

### 3.3 超大 PPTX 内存安全保护

真实企业课件 PPTX 往往内嵌数百 MB 的 `.mp4` / `.mov` / `.wav` 音视频。如果直接用 `python-pptx` 打开，会把所有音视频一次性加载到内存造成 OOM。`PPTXDocumentParser` 与 `PPTXVisualVLParser` 在打开前会通过 `_open_pptx_memory_safe()` 扫描 ZIP 媒体清单：若发现超过阈值的大型音视频条目，会在临时目录流式构建一份剥离音视频载荷（保留空条目维持 `.rels` 关系不断链）的轻量副本再解析，同时支持 `max_pages` 截断上限与大图等比降采样（`pptx_max_image_pixels`），480MB+ 实战 PPTX 也能在数秒内低内存稳定完成治理。

---

## 4. 交付产物规范（同构 Markdown + IR + 视觉索引）

治理完成后，产物默认按真实格式分目录存放在 `<output_dir>/<doc_type>/` 下：

```text
governed_out/
├── governance_manifest.json              # 目录批量治理全局看板与逐文档审计账本
├── pdf/
│   ├── 2006.11239v2.md                   # 同构 Markdown（YAML Frontmatter + 定位锚点 + 规范正文）
│   ├── 2006.11239v2.content_list.json    # 块级结构化 IR（双向 md_source_map + pdf_source_map）
│   └── assets/2006.11239v2/              # 按 MD5 内容寻址去重的白底 RGB PNG 视觉资产池
├── docx/
│   ├── spec.md
│   ├── spec.content_list.json
│   └── assets/spec/
└── vision_index/                         # 开启 export_vision_index=True 时生成
    └── 2006.11239v2/
        ├── vision_index.json             # 全页视觉索引清单
        ├── page_001.png
        └── page_002.png
```

### 4.1 同构 Markdown 规范

每份产出的 `.md` 顶部均包含字段完全对齐的 YAML Frontmatter，正文中植入轻量 HTML 注释坐标锚点：

```markdown
---
doc_id: 9b2c1a4f7e8d0123
file_name: 2006.11239v2.pdf
relative_source: 2006.11239v2.pdf
doc_type: pdf
version_tag: null
doc_date: '2020'
file_size_bytes: 10248392
file_sha256: 9b2c1a4f7e8d0123...
content_simhash: 4a1f8c20b9e3d517
governance_status: ok
parsed_at: '2026-12-27T16:30:00+08:00'
parser_version: pdf_plain_fallback_v3.2
stats:
  total_pages: 25
  parsed_pages: 25
  double_column_pages: 18
parse_elapsed_seconds: 1.42
---

# 2006.11239v2

<!-- rag:page {"page_num": 1, "width": 612.0, "height": 792.0, "layout": "double_column"} -->
<!-- rag:block {"block_id": "p01_table_01", "type": "table", "page_num": 1, "bbox": [72.0, 410.5, 540.0, 620.0], "section_path": "2006.11239v2"} -->
| Model | FID | IS |
| --- | --- | --- |
| DDPM | 3.17 | 9.46 |
```

### 4.2 `content_list.json` 结构化 IR 规范

伴生 JSON 提供机器友好的扁平块列表，供下游切片与前端 PDF 溯源高亮消费：

```json
{
  "doc_id": "9b2c1a4f7e8d0123",
  "file_name": "2006.11239v2.pdf",
  "doc_type": "pdf",
  "parser_version": "paddleocr_vl_cloud_v3.2",
  "total_blocks": 142,
  "blocks": [
    {
      "block_id": "p01_table_01",
      "type": "table",
      "page_idx": 0,
      "page_num": 1,
      "bbox": [72.0, 410.5, 540.0, 620.0],
      "section_path": "2006.11239v2 > 4 Experiments",
      "heading_level": 0,
      "md_source_map": [48, 56],
      "pdf_source_map": [{"page_idx": 0, "bbox": [72.0, 410.5, 540.0, 620.0]}],
      "text": "| Model | FID | IS |\n| --- | --- | --- |\n| DDPM | 3.17 | 9.46 |",
      "metadata": {
        "table_json": {
          "headers": ["Model", "FID", "IS"],
          "rows": [{"Model": "DDPM", "FID": "3.17", "IS": "9.46"}],
          "row_count": 1,
          "col_count": 3
        }
      }
    }
  ]
}
```

### 4.3 `vision_index.json` 全页视觉索引规范

当设置 `GovernanceConfig(export_vision_index=True)` 时，PDF / PPTX 会同步导出每页 PNG 及清单：

```json
{
  "source_file": "2006.11239v2.pdf",
  "dpi": 120,
  "total_pages": 25,
  "exported_pages": 25,
  "pages": [
    {
      "page_num": 1,
      "image_rel_path": "vision_index/2006.11239v2/page_001.png",
      "width_px": 1020,
      "height_px": 1320
    }
  ]
}
```

---

## 5. 注入 `OmniModelClient` 与在线/离线模式切换

`omniloom.governance` 内部不内置任何私有 API 客户端，所有云端版面解析、多模态图解和 LLM 后处理一律通过 `omniloom.contracts.ModelClientProtocol` 协议协作：

### 5.1 纯离线模式（默认，零 `.env`、零密钥）

```python
from omniloom.governance import govern_file, govern_directory

# 单文件纯离线治理
res = govern_file("./docs/architecture.docx", output_dir="./governed_out")
print(res.doc_type, res.governance_status, res.output_md_path, res.total_blocks)

# 整个目录六阶段批量治理（自动去重、锁文件拦截、魔数识真与门禁审计）
summary = govern_directory("./raw_docs", output_dir="./governed_out")
print("成功:", summary["succeeded"], "拦截重复:", summary["skipped_duplicate"])
```

### 5.2 显式注入 `OmniModelClient`（推荐生产用法）

```python
from omniloom.governance import GovernanceConfig, GovernanceEngine
from omniloom.models import OmniModelClient

# 初始化统一模型客户端（从当前项目 .env 加载凭据，或通过 env_file 指定）
model_client = OmniModelClient(env_file="./.env")

cfg = GovernanceConfig(
    output_dir="./governed_out",
    enable_cloud_pdf_first=True,   # PDF / PPTX / 变异 DOCX 优先走 PaddleOCR-VL
    enable_vlm=True,               # 为图表与独立图片调用 VLM 生成中文检索摘要
    enable_llm_postprocess=True,   # 开启跨页表单元格续行合并 + HTML 零幻觉正文净化
    export_vision_index=True,      # 同步导出全页视觉 PNG 与 vision_index.json
    max_pages=100,                 # 单文档页数保护上限
    lease_timeout_s=300.0,         # 单文档 ExecutionLease 超时熔断阈值（秒）
)

engine = GovernanceEngine(config=cfg, model_client=model_client)
result = engine.govern_file("./docs/research_paper.pdf")

print("引擎轨迹:", " -> ".join(result.parser_chain_trace))
print("视觉索引:", result.vision_index_manifest)
print("质量门禁:", "PASS" if not result.quality_issues else result.quality_issues)
```

### 5.3 懒加载模式（省略 `model_client`）

若开启了 `enable_cloud_pdf_first` / `enable_vlm` / `enable_llm_postprocess` 中任一项但未传入 `model_client`，`GovernanceEngine` 会自动按 `config.env_file` 懒加载 `OmniModelClient(env_file=config.env_file)`；若当前目录缺少 `.env` 或对应密钥，会抛出清晰的 `omniloom.errors.ConfigurationError`（或由 `ParserChainRouter` 记为 `unconfigured` 降级至离线解析器）。

---

## 6. 公开 API 详细参考

### 6.1 配置与数据模型（`omniloom.governance.models`）

#### `GovernanceConfig`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `output_dir` | `Path \| str` | `Path("governed_out")` | 治理资产默认输出根目录 |
| `enable_cloud_pdf_first` | `bool` | `False` | 是否对 PDF / PPTX / 复杂 DOCX 优先走 PaddleOCR-VL 视觉版面大模型 |
| `enable_vlm` | `bool` | `False` | 是否调用 `model_client.chat_with_image` 为图表与图片生成摘要 |
| `enable_llm_postprocess` | `bool` | `False` | 是否启用 `ResilientLLMPostprocessor`（跨页单元格合并 + HTML 净化） |
| `enable_llm_html_prune` | `bool` | `True` | 开启 LLM 后处理时是否执行 HTML 零幻觉正文图文净化 |
| `enable_title_leveling` | `bool` | `False` | 是否为视觉解析 PDF 启用 LLM 全局标题层级重构（2..6 级） |
| `export_vision_index` | `bool` | `False` | 是否为 PDF / PPTX 同步导出全页视觉 PNG 与 `vision_index.json` |
| `vision_index_dpi` | `int` | `120` | 视觉索引页渲染 DPI（合法范围 `[50, 600]`） |
| `vision_index_max_pages` | `int` | `100` | 单文档视觉索引导出页数上限 |
| `lease_timeout_s` | `float` | `180.0` | 单文档 `ExecutionLease` 超时预算秒数 |
| `max_pages` | `int \| None` | `None` | 单文档最大解析页数/幻灯片数（`None` 表示不截断） |
| `paddle_model` | `str \| None` | `None` | 显式指定 PaddleOCR 模型（默认沿用客户端配置如 `PaddleOCR-VL-1.8`） |
| `paddle_max_pages` | `int` | `100` | 云端 PaddleOCR 单次作业页数上限，超限自动降级离线 |
| `max_vlm_calls_per_doc` | `int` | `24` | 单文档 VLM 视觉理解最大调用预算 |
| `simhash_threshold` | `int` | `3` | 64-bit SimHash 近重复判定的汉明距离上限 |
| `fetch_remote_images` | `bool` | `False` | 是否允许 HTML 抓取正文外链图片（开启时内置私网/回环 SSRF 拦截） |
| `env_file` | `Path \| str \| None` | `None` | 懒加载 `OmniModelClient` 时的 `.env` 路径 |
| `pptx_strip_av_media` | `bool` | `True` | 超大 PPTX 解析前自动流式剥离大型音视频防 OOM |
| `pptx_max_image_pixels` | `int` | `2400` | PPTX 内嵌大图落盘最大边长像素上限 |

#### 核心数据模型

- `AssetBinPart(asset_id, mime_type, ext, rel_path, size_bytes, vlm_description="", ref_count=1)`：内容寻址图片资产，提供 `.to_uri()` 生成 `asset://<md5>?mime_type=...`。
- `ParsedBlock(block_id, block_type, page_num, bbox, markdown, section_path="", heading_level=0, crop_image_path=None, asset_uri=None, md_source_map=..., pdf_source_map=..., metadata=...)`：统一块级 IR，提供 `.to_anchor_dict()` 与 `.to_content_list_item()`。
- `ParsedPage(page_num, page_width=0.0, page_height=0.0, unit_title="", page_layout="single_column", blocks=...)`：逻辑页容器。
- `ParsedDocumentResult`：单文档交付结果，核心属性含 `doc_id`、`doc_type`、`governance_status`、`output_md_path`、`content_list_path`、`vision_index_manifest`、`assets_dir`、`parser_chain_trace`、`asset_dedup_saved`、`stats`、`quality_issues`、`total_blocks`，提供 `.to_summary_dict()`。

### 6.2 编排管线与路由器（`omniloom.governance.pipeline`）

#### `KnowledgeGovernancePipeline`（别名 `GovernanceEngine`）

- `govern_file(file_path, output_dir=None, *, raw_root=None, max_pages=None, export_vision_index=None, raise_on_timeout=False) -> ParsedDocumentResult`
  单文件端到端治理，自动执行锁文件/空文件/文件名安检、魔数纠偏、回退链解析、视觉索引导出与质量门禁校验。
- `govern_directory(input_dir, output_dir=None, *, simhash_threshold=None, max_pages=None, max_vlm_calls_per_doc=None) -> dict[str, Any]`（别名 `run_directory`）
  递归扫描输入目录执行六阶段批量治理，原子落盘 `governance_manifest.json` 并返回全局汇总字典。
- `audit_governed_markdown(md_path, content_list_path=None, *, check_image_links=True) -> list[str]`（静态方法）
  审计单份同构 Markdown 的 YAML Frontmatter、正文长度、代码围栏配平、本地图片零断链、伴生 `content_list.json` 与 PDF 坐标单调性。返回告警列表（空列表代表通过）。
- `audit_directory(governed_dir) -> dict[str, Any]`（类方法）
  批量审计已治理目录，返回 `total_docs`、`passed_docs`、`failed_docs`、`pass_rate` 与逐文件明细。

#### `ParserChainRouter`

- `get_chain(detected_type: str) -> list[BaseDocumentParser]`：查询指定真实格式对应的有序引擎链。
- `register_chain(doc_type: str, parsers: list[BaseDocumentParser]) -> None`：注册或覆盖自定义解析引擎链。
- `parse_with_fallback(detected_type, file_path, raw_root, output_root, *, raise_on_timeout=False, **kwargs) -> ParsedDocumentResult`：沿链顺次执行，自动处理 `FallbackError` 降级与 `LeaseExpiredError` 超时熔断。

### 6.3 魔数安检、文本清洗、后处理与扩展工具

- **文件安检（`file_detector`）**：
  - `guess_file_type(path: Path) -> tuple[str, bool, str]`：返回 `(真实格式, 是否后缀伪造, 探测依据)`。
  - `detect_file_info(path: str | Path) -> dict[str, Any]`：一站式文件安全与魔数诊断报告。
  - `is_office_temp_lock_file(path: Path) -> bool`、`validate_safe_filename(name: str) -> tuple[bool, str]`。
  - `safe_resolve_under(base_dir: Path, rel_target: str) -> Path`（越界抛 `SecurityViolationError`）。
  - `atomic_output_path(target_path: Path)`：原子写盘上下文管理器。
- **文本与资产工具（`text_utils`）**：
  - `clean_text()`、`normalize_kangxi_radicals()`、`normalize_markdown_math()`、`detect_unicode_corruption()`、`join_cell_lines()`。
  - `compute_file_sha256(path)`、`compute_text_simhash(text)`、`simhash_hamming_distance(a, b)`。
  - `matrix_to_markdown_and_json(matrix)`、`merge_cross_page_tables(page_tables, cell_merge_fn=None)`。
  - `ContentAddressedAssetPool(assets_dir, assets_rel_prefix, max_image_side=None)`：提供 `register_image()` 与 `unregister_asset()`（引用归零自动删盘并清理空目录）。
- **后处理器与协议适配（`postprocessor`）**：
  - `ResilientLLMPostprocessor(model_client=..., max_retries=2)`（别名 `ResilientLLMClient`）：`call_json(system_prompt, user_prompt, validator, temperature=0.1, max_tokens=1024)`。
  - `make_vlm_describer(model_client)`、`llm_merge_cross_page_table_cells()`、`llm_reconstruct_title_hierarchy()`、`llm_prune_html_main_content()`、`surgical_vlm_repair()`。
- **生产扩展（`extensions`）**：
  - `ExecutionLease(timeout_seconds=180.0, doc_label="")`：提供 `elapsed_seconds()`、`remaining_seconds()`、`is_expired()`、`check_timeout(stage)`（超时抛 `LeaseExpiredError`）。
  - `slice_tall_image(image_path, output_dir, max_slice_height=1600, overlap_px=120) -> PaginationPlan`。
  - `export_vision_index_pages(pdf_path, output_root, dpi=120, max_pages=30) -> dict[str, Any]`。

### 6.4 异常层级（均继承自 `omniloom.errors.OmniLoomError`）

| 异常类 | 触发场景 |
| :--- | :--- |
| `GovernanceError` | 知识治理子模块根异常（如非法 `GovernanceConfig` 参数） |
| `FallbackError` | 单个解析引擎可恢复降级（由 `ParserChainRouter` 自动捕获并切下一引擎） |
| `UnsupportedFormatError` | 不支持或无法识别的损坏文档格式 |
| `SecurityViolationError` | `safe_resolve_under` 拦截路径穿越、Zip-Slip 或空字节非法路径 |
| `LeaseExpiredError` | `ExecutionLease.check_timeout()` 单文档耗时超出预算触发硬熔断 |
| `OptionalDependencyError` | 调用需要 `omniloom[gov]` 可选依赖的解析器但当前环境尚未安装 |
| `ConfigurationError` | 开启云端/VLM/LLM 能力且懒加载 `OmniModelClient` 时缺少 `.env` 或必填密钥 |

---

## 7. `omniloom-govern` CLI 命令行手册

安装 OmniLoom 后可直接调用独立命令 `omniloom-govern`（所有子命令均支持 `--json` 机器可读输出）：

### 7.1 查看 16+ 支持格式及当前环境就绪状态

```bash
# 查看全格式矩阵、引擎链与 LibreOffice / 可选依赖就绪状态
omniloom-govern formats

# 以 JSON 格式输出，便于 CI 巡检
omniloom-govern formats --json
```

### 7.2 魔数真实格式探测与伪造后缀识破

```bash
# 探测文件真实格式、识别伪造后缀与锁文件
omniloom-govern detect ./incoming/suspect_document.pdf

# 输出结构化 JSON 诊断
omniloom-govern detect ./incoming/suspect_document.pdf --json
```

### 7.3 单文件端到端治理（`file`）

```bash
# 纯离线治理单份文档（零 API 密钥）
omniloom-govern file ./docs/manual.docx -o ./governed_out

# 限制超大 PPTX 解析页数并输出 JSON 摘要
omniloom-govern file ./slides/huge_deck.pptx -o ./governed_out --max-pages 30 --json

# 开启云端 PaddleOCR-VL + VLM 图解 + LLM 后处理 + 全页视觉索引
omniloom-govern file ./papers/ddpm.pdf -o ./governed_out \
  --cloud-pdf --vlm --llm-postprocess --vision-index \
  --env-file ./.env --timeout 300
```

### 7.4 目录批量六阶段治理（`dir`）

```bash
# 对整个原始文档目录执行去重、魔数纠偏、解析落盘与质量门禁
omniloom-govern dir ./raw_corpus -o ./governed_out

# 自定义 SimHash 近重复阈值、页数上限与视觉索引
omniloom-govern dir ./raw_corpus -o ./governed_out \
  --vision-index --max-pages 50 --simhash-threshold 3 --json
```

### 7.5 对已治理目录执行质量门禁审计（`audit`）

```bash
# 批量校验所有产出 .md 的 YAML Frontmatter、代码围栏配平、本地图片零断链与 content_list.json
omniloom-govern audit ./governed_out

# 输出 JSON 审计报告（若存在任意门禁失败项，退出码为 1，可直接接入 CI/CD）
omniloom-govern audit ./governed_out --json
```
