# ==============================================================================
# omniloom/chunking/base.py
# 提供切片器抽象基类、带记忆化缓存的 Token 计数器、双向 SourceMap 合并工具、
# 业务标签前缀格式化器、OmniLoom 同构治理 Markdown 清洗解析及双语句子拆分工具（v0.3.0）
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import hashlib  # 为无 doc_id 输入自动生成确定性哈希标识
import importlib.util  # 离线探测本地已安装包的 tiktoken 静态缓存目录（避免无外网下载阻塞）
import json  # 解析 OmniLoom 治理文档中的 <!-- rag:section / page / block --> JSON 锚点
import os  # 读取与设置 TIKTOKEN_CACHE_DIR 离线词表目录环境变量
import re  # 文本清洗、Frontmatter 剥离、句子拆分与注释清理正则
import tempfile  # 定位 tiktoken 默认临时缓存目录 data-gym-cache
from abc import ABC, abstractmethod  # 定义切片器统一抽象接口
from collections.abc import Callable  # 回调函数类型注解
from pathlib import Path  # 跨平台检测本地 BPE 词表缓存是否存在
from typing import TYPE_CHECKING, Any  # 通用类型标注

import yaml  # 解析 OmniLoom 同构治理 Markdown 顶部 YAML Frontmatter

from omniloom.chunking.schema import Chunk, ChunkDocument, ChunkMetadata  # 导入统一数据契约

if TYPE_CHECKING:
    import numpy as np

    from omniloom.contracts import ModelClientProtocol

# 匹配文档开头的 YAML Frontmatter 块（--- ... ---）
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
# 匹配 OmniLoom 治理流水线注入的 <!-- rag:xxx {...} --> 治理锚点注释
_RAG_COMMENT_RE = re.compile(r"<!--\s*rag:(\w+)\s*(\{.*?\})\s*-->", re.DOTALL)
# 匹配任意需要从索引正文剥离的 HTML/RAG 注释行
_ANY_RAG_COMMENT_RE = re.compile(r"<!--\s*rag:.*?-->\s*", re.DOTALL)
# 匹配空白字符，用于计算 cAST 论文定义的非空白字符数
_WHITESPACE_RE = re.compile(r"\s+")

# 从 Frontmatter/元数据中自动提取为结构化业务标签（> Labels: k=v）的白名单字段集合
DEFAULT_LABEL_KEYS: tuple[str, ...] = (  # 控制注入前缀的业务维度，避免把大体积技术统计塞进向量文本
    "doc_type",  # 原始文件格式（如 pdf / docx / pptx / html）
    "department",  # 归属业务部门（如 R&D / Finance / Ops）
    "dept",  # 部门简写别名
    "version",  # 文档版本号（如 V6.4 / 2025_v2）
    "security",  # 安全密级（如 public / internal / confidential）
    "security_level",  # 安全密级全称别名
    "product",  # 关联产品线或型号（如 NT-X800 / Skyline-V3）
    "category",  # 业务知识分类（如 sla / policy / paper / runbook）
    "effective_date",  # 生效日期或发布日期
    "year",  # 归属年份（便于跨年度制度版本消歧）
)


class TokenCounter:  # 统一封装精确 BPE 计数、记忆化缓存与离线启发式降级计数能力
    """支持 tiktoken 精确计数、有界记忆化缓存（借鉴 ApeRAG）与离线启发式降级的统一 Token 计数器。"""

    def __init__(  # 初始化编码器、降级策略与内存计数缓存上限
        self,  # 当前计数器实例
        encoding_name: str = "cl100k_base",  # 默认采用 OpenAI cl100k_base BPE 词表
        allow_fallback: bool = True,  # 离线无缓存时是否允许自动降级到中英启发式估算
        max_cache_size: int = 8192,  # 有界计数缓存最大条目数，避免长驻服务内存泄漏
    ) -> None:  # 构造函数无返回值
        self.encoding_name = encoding_name  # 记录目标 BPE 编码名
        self._encoding: Any = None  # 延迟或按需持有的 tiktoken 编码器对象
        self.backend = "heuristic"  # 默认标记后端类型，加载成功时切换为 tiktoken
        self._max_cache_size = max(256, max_cache_size)  # 确保缓存上限至少为 256 条
        self._count_cache: dict[str, int] = {}  # 借鉴 ApeRAG _count_tokens：对高频重复估算的片段做记忆化缓存
        try:  # 尝试按需加载可选依赖 tiktoken 及其本地词表缓存（离线防阻塞加固）
            self._prepare_offline_tiktoken_cache(encoding_name)  # 自动探测并挂载本地 BPE 词表缓存，杜绝内网/无代理阻塞
            import tiktoken  # 动态导入可选依赖 tiktoken

            # 若仍未检测到 cl100k_base 本地缓存且开启离线降级，先做极短网络/缓存守卫，防止无超时卡死 60s
            if allow_fallback and encoding_name == "cl100k_base" and not self._has_local_cl100k_cache():  # 无本地缓存时不冒险阻塞在无超时下载
                raise FileNotFoundError("未发现本地 cl100k_base 词表缓存，安全降级至离线启发式计数")  # 立即平滑降级，零卡顿
            self._encoding = tiktoken.get_encoding(encoding_name)  # 获取 BPE 分词器（命中本地缓存 < 20ms）
            self.backend = f"tiktoken:{encoding_name}"  # 标记真实 BPE 计数已启用
        except Exception:  # 捕获未安装依赖或离线无法下载词表等异常
            if not allow_fallback:  # 严格模式不允许静默降级
                raise  # 若调用方强制禁止降级则直接抛出异常
            self._encoding = None  # 离线无缓存时自动回退至启发式计数，保障永不阻塞

    @staticmethod  # 探测当前 Python 环境是否自带 cl100k_base 本地离线缓存（如 llama_index 静态词表）
    def _prepare_offline_tiktoken_cache(encoding_name: str) -> None:  # 零外网自动挂载本地离线 tiktoken 词表目录
        """自动探测本地已存在的 tiktoken 词表缓存目录并设置 TIKTOKEN_CACHE_DIR，彻底规避内网下载超时卡顿。"""
        if encoding_name != "cl100k_base" or os.getenv("TIKTOKEN_CACHE_DIR"):  # 已有显式配置或非 cl100k 时尊重用户设置
            return  # 不覆盖外部显式配置
        cache_hash = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"  # OpenAI cl100k_base.tiktoken URL 的标准 SHA-1 文件名
        default_dir = Path(tempfile.gettempdir()) / "data-gym-cache"  # tiktoken 默认缓存位置
        if (default_dir / cache_hash).is_file():  # 系统默认缓存已存在则无需额外处理
            return  # 直接使用默认缓存
        # 优先探测当前虚拟环境中常见库附带的离线 tiktoken 词表（如 llama_index / ~/.cache/tiktoken）
        candidates: list[Path] = [Path.home() / ".cache" / "tiktoken"]  # 用户家目录缓存
        spec = importlib.util.find_spec("llama_index.core")  # 静默探测 llama_index 是否已安装（不触发重型 import）
        if spec and spec.submodule_search_locations:  # 找到包路径
            for loc in spec.submodule_search_locations:  # 加入其内置静态词表目录
                candidates.append(Path(loc) / "_static" / "tiktoken_cache")  # llama_index 离线词表路径
        for cand_dir in candidates:  # 逐个目录核验是否存在目标 BPE 词表文件
            if (cand_dir / cache_hash).is_file():  # 命中本地离线词表
                os.environ["TIKTOKEN_CACHE_DIR"] = str(cand_dir)  # 注入标准环境变量供 tiktoken 零网络瞬时加载
                return  # 挂载成功立即返回

    @staticmethod  # 核验当前环境下是否存在 cl100k_base 本地词表缓存文件
    def _has_local_cl100k_cache() -> bool:  # 判断是否可毫秒级离线加载 cl100k_base
        """检测 TIKTOKEN_CACHE_DIR、DATA_GYM_CACHE_DIR 或系统临时目录中是否已缓存 cl100k_base 词表。"""
        cache_hash = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"  # cl100k_base 对应缓存文件名
        dirs = [
            os.getenv("TIKTOKEN_CACHE_DIR", ""),  # tiktoken 优先读取的缓存目录
            os.getenv("DATA_GYM_CACHE_DIR", ""),  # 历史兼容缓存目录
            str(Path(tempfile.gettempdir()) / "data-gym-cache"),  # 系统默认临时缓存目录
        ]
        return any(d and (Path(d) / cache_hash).is_file() for d in dirs)  # 任一目录命中即保证零网络加载

    def count(self, text: str) -> int:  # 统计输入文本对应的 Token 总数（命中缓存 O(1) 返回）
        """计算文本的 Token 数量，内置有界记忆化缓存减少装箱与二分查找时的重复 BPE 编码。"""
        if not text:  # 拦截空字符串避免多余查表或编码开销
            return 0  # 空串固定返回 0
        cached = self._count_cache.get(text)  # 先尝试从记忆化缓存 O(1) 命中
        if cached is not None:  # 命中缓存直接返回，跳过重复分词计算
            return cached  # 返回已缓存的精确 Token 数

        if self._encoding is not None:  # 已加载 tiktoken 时走精确 BPE 编码路径
            # disallowed_special=() 允许文档中出现 <|endoftext|> 等字面量而不报错
            val = len(self._encoding.encode(text, disallowed_special=()))  # 执行真实 BPE 编码并统计长度
        else:  # 离线降级估算：中文按约 0.72 Token/字、英文数字按词及长无空格串按每 3.2 字符 1 Token 估算
            cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))  # 统计中文汉字总数
            words = re.findall(r"[A-Za-z0-9_]+", text)  # 匹配全部连续英文单词与数字串
            word_tokens = sum(max(1.15, len(w) / 3.2) for w in words)  # 防止无空格超长串（如 Base64/哈希）被误估为 1 Token
            word_char_len = sum(len(w) for w in words)  # 统计英文与数字占用的字符总长
            puncts = max(0, len(text) - cjk_chars - word_char_len)  # 估算剩余标点与空白字符数
            val = max(1, int(cjk_chars * 0.72 + word_tokens + puncts * 0.35))  # 按经验权重加权并保底为 1

        if len(self._count_cache) >= self._max_cache_size:  # 达到缓存上限时清空旧表防止内存无界增长
            self._count_cache.clear()  # 轻量重置缓存字典
        self._count_cache[text] = val  # 写入缓存供后续装箱或重叠查找复用
        return val  # 返回计算得到的 Token 数量

    def encode(self, text: str) -> list[int]:  # 将文本转换为整数 Token ID 列表
        """将文本编码为整数 Token ID 序列（供 FixedTokenChunker 精确按 Token 步长切窗）。"""
        if not text:  # 空文本直接返回空序列
            return []  # 返回空整数列表
        if self._encoding is not None:  # 启用 tiktoken 时返回真实 BPE Token ID 序列
            return self._encoding.encode(text, disallowed_special=())  # 允许特殊标记字面量直通编码
        return [ord(ch) for ch in text]  # 降级模式按 Unicode 码点列表保持 encode/decode 无损可逆

    def decode(self, token_ids: list[int]) -> str:  # 将 Token ID 列表逆向还原为原始字符串
        """将 Token ID 序列还原为文本字符串。"""
        if not token_ids:  # 空序列直接返回空字符串
            return ""  # 返回空串
        if self._encoding is not None:  # 启用 tiktoken 时使用对应 BPE 解码器还原
            return self._encoding.decode(token_ids)  # 将 BPE ID 序列解码回 UTF-8 文本
        return "".join(chr(code) for code in token_ids)  # 降级模式按 Unicode 码点逐字符拼接还原


def count_non_ws_chars(text: str) -> int:  # 计算剔除空白后的有效字符数
    """统计剔除所有空白字符（空格、制表符、换行）后的有效字符数（对应 cAST 论文度量）。"""
    return len(_WHITESPACE_RE.sub("", text or ""))  # 先把所有空白替换为空串再取长度


def strip_rag_comments(text: str) -> str:  # 清洗文本中的内部治理锚点注释
    """剥离 OmniLoom 治理流水线留下的 <!-- rag:* --> 注释，防止污染向量化与 BM25 索引。"""
    cleaned = _ANY_RAG_COMMENT_RE.sub("", text or "")  # 清除所有 rag 注释标签
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)  # 折叠注释移除后产生的多余空行
    return cleaned.strip()  # 去除首尾空白


def extract_business_labels(  # 从文档元数据字典中按白名单提取简洁结构化业务标签
    metadata: dict[str, Any] | None,  # 原始 Frontmatter 或业务元数据字典
    explicit_labels: dict[str, str] | None = None,  # 显式传入的业务标签（优先级更高）
    allow_keys: tuple[str, ...] = DEFAULT_LABEL_KEYS,  # 允许自动提取的键名白名单
) -> dict[str, str]:  # 返回键值均为非空字符串的规范标签字典
    """从 Frontmatter 与元数据中按白名单提取简洁业务标签（供 > Labels: 注入与向量库过滤）。"""
    result: dict[str, str] = {}  # 初始化规范化业务标签结果字典
    if metadata:  # 若存在文档级元数据则按白名单筛选标量字段
        for key in allow_keys:  # 依白名单顺序遍历候选业务字段
            val = metadata.get(key)  # 读取对应元数据值
            if val is None or isinstance(val, (dict, list)):  # 跳过空值及嵌套复合结构，防止污染检索前缀
                continue  # 不纳入简洁标量标签
            s_val = str(val).strip()  # 转为干净字符串
            if s_val and len(s_val) <= 64:  # 仅保留非空且长度可控的短标签值
                result[key] = s_val  # 登记该业务维度标签
    if explicit_labels:  # 显式传入的 labels 优先级最高，可覆盖自动提取值
        for k, v in explicit_labels.items():  # 遍历全部显式业务标签
            sk = str(k).strip()  # 清理键名首尾空白
            sv = str(v).strip()  # 清理键值首尾空白
            if sk and sv:  # 键值均非空时写入最终标签集
                result[sk] = sv  # 覆写或新增业务标签
    return result  # 返回最终结构化业务标签映射


def format_metadata_prefix(  # 借鉴 ApeRAG embedding_utils.py，构造 Hierarchy + Labels 双前缀
    source_name: str,  # 来源文档名称
    section_path: str = "",  # 标题层级面包屑路径
    labels: dict[str, str] | None = None,  # 可选业务标签键值映射
    style: str = "compact",  # 前缀风格：compact（兼容原有面包屑）或 aperag（> Hierarchy: + > Labels:）
) -> str:  # 返回待拼接在 index_text 顶部的零成本结构上下文前缀
    """组装层级路径与业务标签前缀（支持原有紧凑面包屑与 ApeRAG `> Hierarchy:` / `> Labels:` 风格）。"""
    clean_path = (section_path or source_name or "").strip()  # 路径缺失时以源文件名兜底
    label_pairs = [f"{k}={v}" for k, v in (labels or {}).items() if str(k).strip() and str(v).strip()]  # 拼接 key=value 业务标签项
    if style == "aperag":  # ApeRAG 风格：分层显式注入 > Hierarchy: 与 > Labels:
        lines: list[str] = []  # 初始化待拼接的前缀行列表
        if clean_path:  # 若存在章节层级路径则写入 Hierarchy 行
            lines.append(f"> Hierarchy: {source_name} > {clean_path}" if source_name and not clean_path.startswith(source_name) else f"> Hierarchy: {clean_path}")  # 避免重复拼出双份文档名
        if label_pairs:  # 若存在结构化业务标签则写入 Labels 行
            lines.append("> Labels: " + " ".join(label_pairs))  # 按 ApeRAG 约定以空格串联 key=value 标签
        return "\n".join(lines)  # 合并为多行结构前缀返回

    # 默认 compact 风格：在保留原有 [文档 | 路径] 语义的同时，若有业务标签则自然追加 [标签]
    head = f"[文档: {source_name} | 路径: {clean_path}]"  # 组装标准文档与章节面包屑
    if label_pairs:  # 当存在业务标签时追加结构化标签栏增强版本/部门消歧
        return f"{head}\n> Labels: " + " ".join(label_pairs)  # 在第二行附带业务标签提升多版本文档检索精度
    return head  # 无业务标签时与旧版面包屑格式完全一致


def merge_md_source_maps(maps: list[list[int] | None]) -> list[int] | None:  # 借鉴 ApeRAG _merge_md_source_map 计算行区间包络
    """合并多个内容块的 md_source_map 行区间，返回精确包络 [min(start), max(end)]。"""
    starts: list[int] = []  # 收集所有有效起始行号
    ends: list[int] = []  # 收集所有有效结束行号
    for item in maps:  # 遍历待合并的所有行区间
        if item and len(item) >= 2:  # 仅处理至少包含 [start, end] 的合法区间
            starts.append(int(item[0]))  # 记录起始行号
            ends.append(int(item[1]))  # 记录结束行号
    if not starts:  # 没有任何有效行区间时返回 None
        return None  # 无可合并的行号映射
    return [min(starts), max(ends)]  # 返回覆盖全部合并块的最小起止行号包络


def merge_pdf_source_maps(maps: list[list[dict[str, Any]] | None]) -> list[dict[str, Any]]:  # 借鉴 ApeRAG _merge_pdf_source_map 合并多页 bbox 并集
    """合并多个内容块的 pdf_source_map，对 {page_idx, bbox} 条目保序去重求并集。"""
    merged: list[dict[str, Any]] = []  # 收集去重后的 PDF 物理坐标映射列表
    seen: set[tuple[int, tuple[float, ...]]] = set()  # 利用 (page_idx, bbox_tuple) 执行 O(1) 去重
    for entry_list in maps:  # 遍历每个源块的坐标列表
        if not entry_list:  # 跳过空列表或 None
            continue  # 处理下一块
        for item in entry_list:  # 逐条读取 {page_idx, bbox} 映射项
            if not isinstance(item, dict):  # 防御非字典脏数据
                continue  # 跳过非法条目
            bbox = item.get("bbox")  # 读取四元组物理坐标
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:  # 跳过无有效四维 bbox 的占位项
                continue  # 忽略残缺坐标
            rounded_bbox = [round(float(v), 1) for v in bbox]  # 统一保留 1 位小数对齐精度
            if rounded_bbox == [0.0, 0.0, 0.0, 0.0]:  # 过滤流式非版面文档的零坐标占位框
                continue  # 避免把无意义零框塞进 PDF 高亮列表
            page_idx = int(item.get("page_idx", max(int(item.get("page_num", 1)) - 1, 0)))  # 统一归一化为 0-based page_idx
            sig = (page_idx, tuple(rounded_bbox))  # 构造唯一去重签名
            if sig not in seen:  # 尚未收录则保序追加
                seen.add(sig)  # 登记该坐标框已收录
                merged.append({"page_idx": page_idx, "bbox": rounded_bbox})  # 写入标准化坐标映射项
    return merged  # 返回可直接交给前端 PDF 渲染器框选高亮的坐标并集


def parse_governed_markdown(raw_text: str) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:  # 拆解 OmniLoom 同构治理 Markdown 结构
    """解析 OmniLoom 同构治理 Markdown：提取 YAML Frontmatter、剥离后的正文以及结构化锚点列表。"""
    frontmatter: dict[str, Any] = {}  # 保存解析出的 YAML 元数据字典
    body = raw_text or ""  # 默认全文为正文

    # 1. 检测并剥离顶部 YAML Frontmatter
    fm_match = _FRONTMATTER_RE.match(body)  # 仅在文档最开头匹配 --- 包裹的元信息头
    if fm_match:  # 若检测到合法的 Frontmatter 区块则解析并剥离
        fm_raw = fm_match.group(1)  # 取出 --- 之间的 YAML 文本
        try:  # 安全解析 YAML 文本，防止脏元数据导致管线崩溃
            parsed = yaml.safe_load(fm_raw)  # 安全反序列化 YAML
            if isinstance(parsed, dict):  # 校验反序列化结果为键值对映射
                frontmatter = parsed  # 仅接受字典类型元数据
        except Exception:  # 捕获 YAML 语法错误等异常
            frontmatter = {}  # 非法 YAML 片段降级忽略，不中断管线
        body = body[fm_match.end() :]  # 正文从 Frontmatter 结束位置开始

    # 2. 提取文档内嵌入的 <!-- rag:xxx {...} --> 治理锚点（用于保留页码/表格/坐标元数据）
    anchors: list[dict[str, Any]] = []  # 初始化结构化治理锚点结果集
    for match in _RAG_COMMENT_RE.finditer(body):  # 顺序扫描正文中所有治理锚点注释
        anchor_kind = match.group(1)  # 锚点类型：page / section / block
        try:  # 解析注释中携带的 JSON 载荷
            payload = json.loads(match.group(2))  # 解析 JSON 载荷
            if isinstance(payload, dict):  # 仅收集结构合法的字典载荷
                payload["_kind"] = anchor_kind  # 记录锚点类别
                anchors.append(payload)  # 追加到返回锚点列表
        except Exception:  # 遇到损坏的 JSON 注释时容错跳过
            continue  # 跳过格式异常的注释

    return frontmatter, body, anchors  # 返回 (元数据, 去头正文, 锚点集合)


def split_sentences(text: str) -> list[str]:  # 将中英混合文本按语义完整句子安全拆分
    """中英双语句子拆分器：保护小数（99.95%）、版本号（v1.2）、引号闭合边界及代码块不被误切。"""
    clean_text = strip_rag_comments(text)  # 先清理治理注释
    if not clean_text:  # 清洗后若为空则直接返回空列表
        return []  # 无有效句子可切分

    sentences: list[str] = []  # 最终输出的原子句子列表
    in_code_fence = False  # 标记当前是否位于 ``` 围栏代码块内
    fence_buf: list[str] = []  # 缓存完整代码块，作为单个原子片段保留

    for raw_line in clean_text.splitlines():  # 按行扫描以识别代码块与 Markdown 结构行
        stripped = raw_line.strip()  # 去除首尾空白用于特征判断
        # 遇到代码围栏开关时切换状态，代码块内部不按句号拆散
        if stripped.startswith("```") or stripped.startswith("~~~"):  # 识别常见围栏代码块起止标记
            if not in_code_fence:  # 进入围栏代码块
                in_code_fence = True  # 开启代码块保护状态
                fence_buf = [raw_line]  # 记录代码块首行（含语言标识）
            else:  # 遇到对应的闭合围栏行
                fence_buf.append(raw_line)  # 追加闭合围栏行
                sentences.append("\n".join(fence_buf).strip())  # 将整个代码块作为单个原子句输出
                fence_buf = []  # 清空代码块缓存
                in_code_fence = False  # 退出代码块保护状态
            continue  # 处理完围栏行后继续下一行
        if in_code_fence:  # 当前处于代码块内部时原样累积每一行
            fence_buf.append(raw_line)  # 保留原始缩进追加进缓存
            continue  # 跳过普通断句逻辑

        if not stripped:  # 遇到纯空白行直接忽略
            continue  # 跳过纯空行

        # Markdown 标题行、表格行、图片行或公式定界行直接保留为独立原子句，避免拆碎语法结构
        if stripped.startswith("#") or stripped.startswith("|") or stripped.startswith("$$") or stripped.startswith("!["):  # 保护结构化行不被标点拆散
            sentences.append(stripped)  # 整行作为独立句子保留
            continue  # 不再对该行做标点拆分

        # 中英双语句末切分：优先保护闭合引号（。” / ！” / ？” / ."）不把右引号孤立切到下一句开头
        parts = re.split(
            r'(?<=[。！？；][”’」』）】》])|(?<=[。！？；])(?![”’」』）】》])|(?<=[!?]["\'])\s+|(?<=[!?])(?![\'"])\s+|(?<!\d)\.(?=["\']?\s+[A-Z\u4e00-\u9fff]|$)',
            stripped,
        )  # 执行带引号闭合保护的中英双语精准分句
        for part in parts:  # 遍历当前行切分出的子句
            seg = part.strip()  # 清理子句首尾空格
            if seg:  # 过滤空片段
                sentences.append(seg)  # 收入原子句子列表

    # 若文档存在未闭合代码块尾部，仍做兜底收集
    if fence_buf:  # 防止异常未闭合代码块导致内容静默丢失
        sentences.append("\n".join(fence_buf).strip())  # 将残余缓存合并后输出

    return sentences  # 返回有序原子句子列表


def link_chunks_doubly(chunks: list[Chunk]) -> list[Chunk]:  # 为切片列表建立双向链表索引关系
    """为同一文档的顺序切片列表注入 prev_chunk_id 与 next_chunk_id 双向链表指针。"""
    total = len(chunks)  # 记录当前文档切片总数用于边界判断
    for idx, chunk in enumerate(chunks):  # 按文档原始顺序遍历每个切片
        chunk.metadata.chunk_index = idx  # 统一对齐顺序下标
        chunk.metadata.prev_chunk_id = chunks[idx - 1].chunk_id if idx > 0 else None  # 前驱指针
        chunk.metadata.next_chunk_id = chunks[idx + 1].chunk_id if idx + 1 < total else None  # 后继指针
    return chunks  # 返回已完成链表指针挂载的切片列表


class BaseChunker(ABC):  # 所有切片策略的统一抽象基类（模板方法模式）
    """所有切片策略的统一抽象基类（对外屏蔽输入格式差异、血缘/标签继承、SourceMap 透传与 ID 生成细节）。"""

    strategy_name: str = "base"  # 子类覆写：策略唯一注册名
    strategy_family: str = "generic"  # 子类覆写：所属家族（rule_based / structure_aware / semantic / hierarchical / frontier_llm）
    description: str = ""  # 子类覆写：策略一句话能力说明

    def __init__(self, token_counter: TokenCounter | None = None) -> None:  # 初始化基类并注入 Token 计数器
        # 允许跨多个切片器复用同一个 TokenCounter 实例以节省初始化开销与共享记忆化缓存
        self.token_counter = token_counter or TokenCounter()  # 未传入时自动创建默认计数器

    def normalize_document(  # 统一把 str 或 ChunkDocument 规整为带血缘、标签与 IR 的 ChunkDocument
        self,  # 当前切片器实例
        doc: ChunkDocument | str,  # 原始输入文档对象或纯文本字符串
        doc_id: str | None = None,  # 可选显式文档唯一 ID
        source_name: str | None = None,  # 可选显式来源文件名
        doc_type: str | None = None,  # 可选显式文档格式类型
        metadata: dict[str, Any] | None = None,  # 可选显式附加业务元数据
        labels: dict[str, str] | None = None,  # 可选显式业务标签
    ) -> ChunkDocument:  # 返回完成血缘吸收的标准化 ChunkDocument
        """将原始字符串或 ChunkDocument 统一标准化，自动吸收 YAML Frontmatter 血缘字段与业务标签。"""
        if isinstance(doc, ChunkDocument):  # 调用方已传入结构化文档对象时直接深拷贝
            normalized = doc.model_copy(deep=True)  # 深拷贝避免修改调用方原始对象
            if doc_id:  # 显式覆盖文档 ID
                normalized.doc_id = doc_id  # 更新文档主键
            if source_name:  # 显式覆盖源文件名
                normalized.source_name = source_name  # 更新来源名
            if doc_type:  # 显式覆盖格式类型
                normalized.doc_type = doc_type  # 更新格式标识
            if metadata:  # 合并显式传入的元数据
                normalized.metadata.update(metadata)  # 追加或覆盖元数据键值
            if labels:  # 合并显式传入的业务标签
                normalized.labels.update(labels)  # 追加或覆盖业务标签
        else:  # 传入纯字符串时自动构造标准 ChunkDocument
            raw_text = str(doc)  # 确保输入正文为字符串类型
            auto_id = doc_id or hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]  # 内容哈希保障幂等重跑 ID 一致
            normalized = ChunkDocument(  # 组装标准化输入文档对象
                doc_id=auto_id,  # 写入显式或自动生成的文档 ID
                content=raw_text,  # 写入原始正文内容
                source_name=source_name or f"{auto_id}.md",  # 未传文件名时默认以 ID 拼接 .md
                doc_type=doc_type or "md",  # 默认按 Markdown 文档处理
                metadata=dict(metadata or {}),  # 拷贝外部元数据防止引用串改
                labels=dict(labels or {}),  # 拷贝外部业务标签
            )

        # 若正文顶部带有 OmniLoom 治理流水线的 YAML Frontmatter，自动补充文档血缘字段与业务标签
        frontmatter, _, _ = parse_governed_markdown(normalized.content)  # 解析正文头部 YAML 元信息
        if frontmatter:  # 存在合法 Frontmatter 时执行血缘字段继承与合并
            if not doc_id and frontmatter.get("doc_id") and isinstance(doc, str):  # 字符串输入且未手动指定 doc_id 时自动回填
                normalized.doc_id = str(frontmatter["doc_id"])  # 优先继承治理后的 doc_id
            if not source_name and frontmatter.get("file_name") and isinstance(doc, str):  # 字符串输入且未指定文件名时自动回填
                normalized.source_name = str(frontmatter["file_name"])  # 继承原始文件名
            if not doc_type and frontmatter.get("doc_type") and isinstance(doc, str):  # 字符串输入且未指定类型时自动回填
                normalized.doc_type = str(frontmatter["doc_type"])  # 继承真实格式类型
            merged_meta = dict(frontmatter)  # 以 Frontmatter 作为基础元数据底稿
            merged_meta.update(normalized.metadata)  # 显式传入的 metadata 优先级更高
            normalized.metadata = merged_meta  # 回写合并后的完整业务元数据

        # 从合并后的 metadata 自动提取结构化业务标签并与显式 labels 融合
        normalized.labels = extract_business_labels(normalized.metadata, explicit_labels=normalized.labels)  # 生成最终规范业务标签字典
        return normalized  # 返回标准化输入文档

    def build_chunk(  # 统一切片构造工厂，集中执行注释清洗、双向 SourceMap 透传、ID 编码与长度度量
        self,  # 当前切片器实例
        doc: ChunkDocument,  # 所属源文档标准化对象
        chunk_index: int,  # 当前切片在文档内的序号
        index_text: str,  # 送入检索建索的文本内容
        display_text: str | None = None,  # 可选展示/生成正文，缺省则复用 index_text
        section_path: str = "",  # 标题层级或代码作用域面包屑路径
        page_num: int | None = None,  # 可选代表来源页码
        page_nums: list[int] | None = None,  # 可选跨页合并的完整页码列表
        md_source_map: list[int] | None = None,  # 可选同构 Markdown 精确行号区间 [start, end]
        pdf_source_map: list[dict[str, Any]] | None = None,  # 可选多页 PDF 物理坐标框并集
        asset_uris: list[str] | None = None,  # 可选关联图片/图表资产 URI 列表
        labels: dict[str, str] | None = None,  # 可选业务标签字典（缺省自动继承 doc.labels）
        block_types: list[str] | None = None,  # 切片包含的内容块类型列表
        chunk_role: str = "standard",  # 切片角色标记（如 standard / parent / child / reference / toc）
        parent_id: str | None = None,  # 可选所属父块 ID
        child_ids: list[str] | None = None,  # 可选下属子块 ID 列表
        window_context: str | None = None,  # 可选扩展生成窗口上下文
        context_prefix: str | None = None,  # 可选 LLM 生成的前置语境导语
        extra: dict[str, Any] | None = None,  # 可选策略专属扩展字典
        chunk_id_override: str | None = None,  # 可选自定义 chunk_id，覆盖默认命名规则
    ) -> Chunk:  # 返回严格校验通过的 Chunk 实例
        """工厂辅助方法：构造严格满足 Schema 契约、自带双向溯源且绝不泄露治理注释的标准 Chunk。"""
        clean_index = strip_rag_comments(index_text)  # 强制清洗索引文本，杜绝治理注释泄露
        clean_display = strip_rag_comments(display_text if display_text is not None else clean_index)  # 清洗展示文本，缺省时与索引文本一致
        clean_window = strip_rag_comments(window_context) if window_context else None  # 若提供扩展窗口上下文同样剥离治理注释
        cid = chunk_id_override or f"{doc.doc_id}__{self.strategy_name}__{chunk_index:04d}"  # 按“文档ID__策略名__四位序号”规则生成默认主键

        # 统一规整页码集合与代表页码
        norm_pages = sorted({int(p) for p in (page_nums or []) if p is not None and int(p) > 0})  # 去重排序全部有效页码
        if page_num is not None and int(page_num) > 0 and int(page_num) not in norm_pages:  # 若代表页码不在集合内则补齐
            norm_pages = sorted(norm_pages + [int(page_num)])  # 保持有序去重
        rep_page = page_num if page_num is not None else (norm_pages[0] if norm_pages else None)  # 取代表页码（优先显式参数，否则取首页）

        # 统一规整视觉资产 URI 列表（去重保序）
        dedup_assets: list[str] = []  # 初始化去重后的视觉资产列表
        for uri in asset_uris or []:  # 遍历传入的视觉资产路径或 URI
            if uri and uri not in dedup_assets:  # 跳过空串与重复项
                dedup_assets.append(uri)  # 保序追加资产标识

        final_labels = dict(doc.labels)  # 默认继承文档级结构化业务标签
        if labels:  # 若块级传入覆盖标签则合并更新
            final_labels.update(labels)  # 覆写对应业务标签

        meta = ChunkMetadata(  # 封装强类型结构化元数据对象
            doc_id=doc.doc_id,  # 透传文档唯一标识
            source_name=doc.source_name,  # 透传来源文件名
            doc_type=doc.doc_type,  # 透传源格式类型
            strategy=self.strategy_name,  # 记录产出本片的策略注册名
            chunk_index=chunk_index,  # 记录顺序下标
            section_path=section_path,  # 记录章节面包屑或代码作用域
            page_num=rep_page,  # 记录代表页码
            page_nums=norm_pages,  # 记录完整页码列表
            md_source_map=md_source_map,  # 记录 Markdown 行号包络区间
            pdf_source_map=list(pdf_source_map or []),  # 记录 PDF 多页 bbox 映射并集
            asset_uris=dedup_assets,  # 记录关联视觉资产 URI
            labels=final_labels,  # 记录业务过滤标签
            block_types=list(block_types or []),  # 记录块语义类型集合
            chunk_role=chunk_role,  # 记录切片角色
            parent_id=parent_id,  # 记录父块 ID
            child_ids=list(child_ids or []),  # 记录子块 ID 列表
            window_context=clean_window,  # 记录扩展生成窗口上下文
            context_prefix=context_prefix,  # 记录前置语境导语
            extra=dict(extra or {}),  # 记录策略专属诊断字段
        )
        return Chunk(  # 组装并校验最终标准 Chunk 实体
            chunk_id=cid,  # 写入全局唯一切片主键
            index_text=clean_index,  # 写入洁净的检索建索文本
            display_text=clean_display,  # 写入洁净的展示正文
            token_count=self.token_counter.count(clean_index),  # 统计索引文本 Token 数（走记忆化缓存）
            char_count=len(clean_index),  # 统计索引文本总字符数
            non_ws_chars=count_non_ws_chars(clean_index),  # 统计剔除空白后的有效字符数
            metadata=meta,  # 挂载强类型元数据对象
        )

    @abstractmethod  # 要求所有具体切片策略子类必须覆写单文档核心切分方法
    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 内部核心切分钩子方法
        """子类实现具体切片逻辑，输入已标准化的 ChunkDocument，返回有序 Chunk 列表。"""

    def chunk(  # 对外统一的单文档切分入口（模板方法：标准化 -> 切分 -> 自动挂载双向链表）
        self,  # 当前切片器实例
        doc: ChunkDocument | str,  # 支持直接传入 Markdown 字符串或 ChunkDocument 对象
        doc_id: str | None = None,  # 可选文档 ID
        source_name: str | None = None,  # 可选源文件名
        doc_type: str | None = None,  # 可选文档格式
        metadata: dict[str, Any] | None = None,  # 可选扩展元数据
        labels: dict[str, str] | None = None,  # 可选业务标签
    ) -> list[Chunk]:  # 返回已完成双向链表串接的标准切片列表
        """对外统一入口：标准化输入文档 -> 执行策略切分 -> 自动串接双向链表指针。"""
        normalized = self.normalize_document(  # 将异构输入规整为标准 ChunkDocument
            doc=doc,  # 透传文档输入
            doc_id=doc_id,  # 透传文档 ID
            source_name=source_name,  # 透传源文件名
            doc_type=doc_type,  # 透传格式类型
            metadata=metadata,  # 透传业务元数据
            labels=labels,  # 透传业务标签
        )
        chunks = self._chunk_document(normalized)  # 调用子类实现的策略核心算法
        return link_chunks_doubly(chunks)  # 统一补齐 prev_chunk_id 与 next_chunk_id 双向链表

    def chunk_batch(self, docs: list[ChunkDocument | str]) -> list[Chunk]:  # 批量切分多份文档的便捷入口
        """批量切分多份文档并按文档顺序汇总全部切片（每份文档独立建立双向链表）。"""
        all_chunks: list[Chunk] = []  # 初始化跨文档切片汇总列表
        for item in docs:  # 顺序遍历每一份输入文档
            all_chunks.extend(self.chunk(item))  # 独立切分并拼接至结果集
        return all_chunks  # 返回批量切分结果


def load_default_model_client(env_file: str | Path | None = None) -> ModelClientProtocol:
    """按需懒加载 OmniLoom 统一高可用模型客户端 OmniModelClient（纯离线规则路径绝不触发）。"""
    from omniloom.models import OmniModelClient

    return OmniModelClient(env_file=env_file)


def resolve_embed_fn(
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    model_client: ModelClientProtocol | None = None,
    *,
    required: bool = False,
    env_file: str | Path | None = None,
) -> Callable[[list[str]], np.ndarray] | None:
    """按优先级解析 Embedding 向量化回调：显式 embed_fn > model_client.embed_texts > 懒加载 OmniModelClient。"""
    if embed_fn is not None:
        return embed_fn
    if model_client is not None:
        return model_client.embed_texts
    if required:
        return load_default_model_client(env_file=env_file).embed_texts
    return None


def resolve_llm_fn(
    llm_fn: Callable[[str, str], str] | None = None,
    model_client: ModelClientProtocol | None = None,
    *,
    required: bool = False,
    env_file: str | Path | None = None,
) -> Callable[[str, str], str] | None:
    """按优先级解析纯文本 LLM 回调：显式 llm_fn > model_client.llm_text > 懒加载 OmniModelClient。"""
    if llm_fn is not None:
        return llm_fn
    if model_client is not None:
        return model_client.llm_text
    if required:
        return load_default_model_client(env_file=env_file).llm_text
    return None


def resolve_llm_chat_fn(
    llm_chat_fn: Callable[[str, str], dict[str, Any] | str] | None = None,
    model_client: ModelClientProtocol | None = None,
    *,
    required: bool = False,
    env_file: str | Path | None = None,
) -> Callable[[str, str], dict[str, Any] | str] | None:
    """按优先级解析支持 Prefix Caching 计量的对话回调：显式 llm_chat_fn > model_client.llm_cached_chat > 懒加载 OmniModelClient。"""
    if llm_chat_fn is not None:
        return llm_chat_fn
    if model_client is not None:
        return model_client.llm_cached_chat
    if required:
        return load_default_model_client(env_file=env_file).llm_cached_chat
    return None

