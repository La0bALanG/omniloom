# ==============================================================================
# omniloom/chunking/validator.py
# 切片结果上线前自动化质量门禁（围栏平衡、公式平衡、注释零泄露、表头完整性、
# 链表校验、孤儿标题与图文视觉绑定诊断，以及 v0.4.0 新增的 Python 围栏代码
# AST 合法率检测与 0~100 综合结构评分器）（v0.4.0）
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，兼容 PEP 604 联合类型语法

import ast  # 用于对切分后的 Python 代码块执行真实语法树解析验证
import re  # 正则检测围栏代码块、数学公式、表格分隔线、标题与视觉摘要标记
from typing import Any  # 通用指标字典标注

import numpy as np  # 计算切片 Token 分布的 P50 / P90 分位数

from omniloom.chunking.schema import Chunk, ValidationReport  # 导入标准切片与质检报告契约

# 匹配 Markdown 围栏代码块起始/结束行（``` 或 ~~~）
_FENCE_LINE_RE = re.compile(r"^\s*(```|~~~)")
# 匹配 Markdown 表格数据行（以 | 开头和结尾）
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
# 匹配 Markdown 表格表头分隔线（如 | --- | :---: | ---: |）
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
# 匹配 Markdown ATX 标题行（H1 ~ H6）
_HEADING_ONLY_RE = re.compile(r"^\s*#{1,6}\s+\S+")
# 匹配内嵌图片引用语法 ![alt](path)
_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
# 匹配 OmniLoom 视觉理解摘要或图注标识行
_VLM_SUMMARY_RE = re.compile(r"^\s*>\s*\*\*\[?(?:视觉理解摘要|图表理解摘要|ImageCaption|TableCaption)", re.IGNORECASE)


def _has_unbalanced_code_fence(text: str) -> bool:  # 检测切片内围栏代码块是否成对闭合
    """检查切片正文中的围栏代码块标记（``` / ~~~）是否未成对闭合。"""
    fence_count = 0  # 累计遇到的围栏开关行次数
    for line in text.splitlines():  # 逐行扫描文本寻找围栏起止行
        if _FENCE_LINE_RE.match(line):  # 命中 ``` 或 ~~~ 围栏标记行
            fence_count += 1  # 围栏计数器加一
    return (fence_count % 2) != 0  # 奇数次意味着代码块被拦腰截断


def _has_unbalanced_math_block(text: str) -> bool:  # 检测切片内 LaTeX 块级公式定界符是否闭合
    """检查切片正文中的块级 LaTeX 定界符 $$ 是否成对闭合（先剔除代码块与行内代码字面量）。"""
    # 先移除成对围栏代码块（``` 与 ~~~）及行内代码反引号 `...` 内容，防止 bash 脚本或文档示例里的 `$$` 引起误报
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # 剔除反引号围栏代码块字面量
    stripped = re.sub(r"~~~.*?~~~", "", stripped, flags=re.DOTALL)  # 剔除波浪线围栏代码块字面量
    stripped = re.sub(r"`[^`\n]+`", "", stripped)  # 剔除行内代码字面量（如正文示例 `$$`）
    # 统计独立的 $$ 出现次数（排除转义的 \$$）
    matches = re.findall(r"(?<!\\)\$\$", stripped)  # 查找所有未转义的块级公式定界符
    return (len(matches) % 2) != 0  # 奇数次意味着公式块被拦腰截断


def _has_broken_table_header(text: str) -> bool:  # 检测多行表格切片是否丢失表头分隔线
    """检查包含多行 Markdown 表格内容的切片是否丢失了表头与分隔线。"""
    lines = text.splitlines()  # 按行拆分文本便于识别 Markdown 表格行
    table_rows = [ln for ln in lines if _TABLE_ROW_RE.match(ln)]  # 筛选出所有形如 | ... | 的表格行
    if len(table_rows) < 2:  # 单行或无表格行不构成多行残表
        return False  # 少于 2 行不判定为损坏表格片段
    # 合法完整的 Markdown 表格切片内必然至少包含一条 | --- | 分隔线
    has_sep = any(_TABLE_SEP_RE.match(ln) for ln in table_rows)  # 检测是否包含标准分隔线
    return not has_sep  # 缺失表头分隔线则判定为无头残表


def _is_orphan_heading_chunk(display_text: str) -> bool:  # 借鉴 ApeRAG：检测仅含标题行而无正文的空壳废片
    """检测切片的展示正文是否只剩下 Markdown 标题行而没有任何实质正文内容。"""
    non_empty = [ln.strip() for ln in (display_text or "").splitlines() if ln.strip()]  # 提取全部非空行
    if not non_empty:  # 空文本归入 empty_chunks 处理，不重复计为孤儿标题
        return False  # 避免重复告警
    return all(_HEADING_ONLY_RE.match(ln) is not None for ln in non_empty)  # 所有非空行均为标题行时判定为孤儿标题废片


def _has_broken_visual_binding(display_text: str) -> bool:  # 借鉴 MinerU：检测 VLM 摘要是否与对应图片链接失联
    """检测切片中是否出现孤立的 VLM 视觉摘要块却丢失了对应的图片引用（说明图文被拦腰切散）。"""
    lines = [ln.strip() for ln in (display_text or "").splitlines() if ln.strip()]  # 提取全部非空展示行
    has_vlm_callout = any(_VLM_SUMMARY_RE.match(ln) for ln in lines)  # 检测是否存在视觉理解摘要行
    has_image = bool(_IMAGE_REF_RE.search(display_text or ""))  # 检测同切片内是否包含图片 Markdown 链接
    return has_vlm_callout and not has_image  # 出现视觉摘要却缺失图片主体时判定图文绑定断裂


def validate_chunks(  # 切片自动化结构质检门禁主入口
    chunks: list[Chunk],  # 待检查的切片列表
    parent_chunks: list[Chunk] | None = None,  # 可选父块列表，用于校验父子策略的 parent_id 引用
    min_non_ws_chars: int = 2,  # 允许的最小有效非空白字符阈值，低于此值判为废片
    strict_table_header: bool = True,  # 是否启用严格表格表头完整性校验（默认开启）
    strict_orphan_heading: bool = False,  # 是否将孤儿标题切片作为阻断项（结构化策略建议开启）
    strict_visual_binding: bool = False,  # 是否将图文摘要分离作为阻断项（多模态文档建议开启）
) -> ValidationReport:  # 返回包含分位数统计与缺陷明细的量化质检报告
    """对一组切片执行全项结构质检，返回量化 ValidationReport。"""
    issues: list[str] = []  # 记录发现的每一项具体异常
    if not chunks:  # 拦截空结果集，避免空切片静默入库
        return ValidationReport(  # 直接返回未通过的空切片报告
            passed=False,  # 空结果直接判定质检失败
            total_chunks=0,  # 受检切片数为 0
            issues=["切片列表为空：未产出任何有效切片"],  # 写明空结果失败原因
        )

    chunk_id_set = {c.chunk_id for c in chunks}  # 当前切片集合 ID 索引，用于校验双向链表
    parent_id_set = {p.chunk_id for p in (parent_chunks or [])} | chunk_id_set  # 合法父块 ID 集合

    empty_chunks = 0  # 初始化空白/极短废片计数器
    unbalanced_code_fences = 0  # 初始化未闭合围栏代码块计数器
    unbalanced_math_blocks = 0  # 初始化未闭合块级公式计数器
    leaked_rag_comments = 0  # 初始化治理注释泄露计数器
    broken_links = 0  # 初始化指针悬空断链计数器
    broken_table_headers = 0  # 初始化无头残表计数器
    orphan_headings = 0  # 初始化孤儿标题计数器
    broken_visual_bindings = 0  # 初始化图文绑定断裂计数器
    token_counts: list[int] = []  # 收集所有切片 Token 数用于分位数统计

    for c in chunks:  # 逐片执行 8 项结构质量门禁检查
        token_counts.append(c.token_count)  # 记录当前切片 Token 数量
        text = c.index_text  # 重点校验真正送入向量库与 BM25 的索引文本

        # 门禁 1：空白或极短废片检测
        if c.non_ws_chars < min_non_ws_chars:  # 有效非空白字符低于门禁下限
            empty_chunks += 1  # 累加废片计数
            issues.append(f"[{c.chunk_id}] 有效字符数过少 ({c.non_ws_chars})")  # 记录异常切片 ID 与字符数

        # 门禁 2：围栏代码块平衡校验
        if _has_unbalanced_code_fence(text):  # 检测到未成对闭合的围栏代码块
            unbalanced_code_fences += 1  # 累加代码块截断计数
            issues.append(f"[{c.chunk_id}] 检测到未闭合围栏代码块 ```")  # 记录代码块损坏明细

        # 门禁 3：块级数学公式 $$ 平衡校验
        if _has_unbalanced_math_block(text):  # 检测到未成对闭合的块级公式
            unbalanced_math_blocks += 1  # 累加公式截断计数
            issues.append(f"[{c.chunk_id}] 检测到未闭合块级公式 $$")  # 记录公式损坏明细

        # 门禁 4：OmniLoom 治理注释泄露校验
        if "<!-- rag:" in text:  # 检测索引文本中是否残留治理流水线内部注释
            leaked_rag_comments += 1  # 累加注释泄露计数
            issues.append(f"[{c.chunk_id}] 索引文本泄露了原始 <!-- rag:* --> 治理注释")  # 记录泄露明细

        # 门禁 5：表格表头完整性校验
        if strict_table_header and _has_broken_table_header(text):  # 严格模式下检测到无表头分隔线的表格切片
            broken_table_headers += 1  # 累加无头残表计数
            issues.append(f"[{c.chunk_id}] 表格切片丢失表头分隔线（无头残表）")  # 记录表格损坏明细

        # 门禁 6：双向链表与父块引用完整性校验
        if c.metadata.prev_chunk_id and c.metadata.prev_chunk_id not in chunk_id_set:  # 前驱指针存在但不在当前批次 ID 集合内
            broken_links += 1  # 累加断链计数
            issues.append(f"[{c.chunk_id}] 前驱指针悬空: {c.metadata.prev_chunk_id}")  # 记录悬空前驱明细
        if c.metadata.next_chunk_id and c.metadata.next_chunk_id not in chunk_id_set:  # 后继指针存在但不在当前批次 ID 集合内
            broken_links += 1  # 累加断链计数
            issues.append(f"[{c.chunk_id}] 后继指针悬空: {c.metadata.next_chunk_id}")  # 记录悬空后继明细
        if c.metadata.parent_id and parent_chunks is not None and c.metadata.parent_id not in parent_id_set:  # 传入父块集合时校验 parent_id 是否有效
            broken_links += 1  # 累加断链计数
            issues.append(f"[{c.chunk_id}] 父块指针悬空: {c.metadata.parent_id}")  # 记录悬空父块明细

        # 门禁 7：孤儿标题检测（借鉴 ApeRAG）
        if _is_orphan_heading_chunk(c.display_text):  # 检测是否产出仅含标题没有正文的空壳片
            orphan_headings += 1  # 累加孤儿标题计数
            if strict_orphan_heading:  # 开启严格阻断时写入失败明细
                issues.append(f"[{c.chunk_id}] 检测到孤儿标题切片（仅含标题无正文）")  # 记录孤儿标题明细

        # 门禁 8：图文与 VLM 摘要绑定完整性检测（借鉴 MinerU）
        if _has_broken_visual_binding(c.display_text):  # 检测 VLM 视觉摘要是否脱离原图链接成为孤块
            broken_visual_bindings += 1  # 累加图文拆散计数
            if strict_visual_binding:  # 开启严格阻断时写入失败明细
                issues.append(f"[{c.chunk_id}] 检测到图文与 VLM 视觉摘要分离（视觉绑定断裂）")  # 记录视觉绑定明细

    arr = np.asarray(token_counts, dtype=np.float64)  # 转为 NumPy 浮点数组以便高效计算分位数
    # 全部启用的结构门禁项均为 0 才判定 passed=True
    passed = (
        empty_chunks == 0  # 条件 1：无空白或极短废片
        and unbalanced_code_fences == 0  # 条件 2：所有围栏代码块成对闭合
        and unbalanced_math_blocks == 0  # 条件 3：所有块级公式定界符成对闭合
        and leaked_rag_comments == 0  # 条件 4：索引文本零治理注释泄露
        and broken_links == 0  # 条件 5：所有前驱/后继/父块指针零悬空
        and (not strict_table_header or broken_table_headers == 0)  # 条件 6：关闭严格表头校验或零无头残表
        and (not strict_orphan_heading or orphan_headings == 0)  # 条件 7：关闭孤儿标题阻断或零孤儿标题
        and (not strict_visual_binding or broken_visual_bindings == 0)  # 条件 8：关闭图文绑定阻断或零视觉拆散
    )

    return ValidationReport(  # 汇总全部门禁计数与 Token 分布指标并返回报告
        passed=passed,  # 写入综合放行结论
        total_chunks=len(chunks),  # 写入受检切片总数
        empty_chunks=empty_chunks,  # 写入废片计数
        unbalanced_code_fences=unbalanced_code_fences,  # 写入未闭合代码块计数
        unbalanced_math_blocks=unbalanced_math_blocks,  # 写入未闭合公式计数
        leaked_rag_comments=leaked_rag_comments,  # 写入治理注释泄露计数
        broken_links=broken_links,  # 写入断链总数
        broken_table_headers=broken_table_headers,  # 写入无头残表计数
        orphan_headings=orphan_headings,  # 写入孤儿标题计数
        broken_visual_bindings=broken_visual_bindings,  # 写入图文绑定断裂计数
        min_tokens=int(np.min(arr)),  # 计算最小切片 Token 数
        p50_tokens=round(float(np.percentile(arr, 50)), 1),  # 计算 P50 中位数 Token（保留 1 位小数）
        p90_tokens=round(float(np.percentile(arr, 90)), 1),  # 计算 P90 长尾分位 Token（保留 1 位小数）
        max_tokens=int(np.max(arr)),  # 计算最大切片 Token 数
        issues=issues,  # 附带逐条缺陷诊断清单
    )


# 匹配切片内的 Python 围栏代码块（支持 ```python / ```py 及 ~~~python）
_PY_FENCE_BLOCK_RE = re.compile(r"(?:```|~~~)\s*(?:python|py)\b[^\n]*\n(.*?)\n(?:```|~~~)", re.DOTALL | re.IGNORECASE)


def evaluate_python_code_ast_ratio(chunks: list[Chunk]) -> tuple[float, int, int]:  # 校验混排文档中 Python 围栏代码片的 AST 合法率
    """抽取切片中所有 Python 围栏代码块并用 Python 标准库 ast.parse 验证语法合法率，返回 (合法率, 合法数, 总代码片数)。"""
    total_py = 0  # 累计检测到的 Python 围栏代码块总数
    valid_py = 0  # 累计通过 ast.parse 语法校验的合法块数
    for c in chunks:  # 遍历待评测切片集合
        text = c.display_text or ""  # 校验纯净展示正文中的围栏代码块
        matches = _PY_FENCE_BLOCK_RE.findall(text)  # 提取全部成对闭合的 Python 围栏代码正文
        if not matches and "ast_code" in (c.metadata.block_types or []):  # 兼容独立源码文件 AST 切片（无围栏包裹）
            matches = [text]  # 直接对纯源码片段校验
        for snippet in matches:  # 逐段运行真实语法树解析
            code_body = snippet.strip()  # 去除首尾空白
            if not code_body:  # 跳过空代码块
                continue  # 处理下一段
            total_py += 1  # 累加代码片总数
            try:  # 尝试调用 Python 内置 AST 解析器校验语法完整性
                ast.parse(code_body)  # 无 SyntaxError 即判定语法完整合法
                valid_py += 1  # 累加合法计数
            except SyntaxError:  # 存在截断、缺缩进或非法残片时判定不合法
                pass  # 计为非法代码片段
    if total_py == 0:  # 文档中无 Python 代码块时默认返回 1.0（不扣分）
        return 1.0, 0, 0  # 返回无代码默认满分
    return round(valid_py / total_py, 4), valid_py, total_py  # 返回精确合法率及分子分母


def compute_structural_score(  # Layer 3 第一轮快筛核心函数：将结构门禁与预算贴合度量化为 0~100 综合分
    chunks: list[Chunk],  # 待评分的切片列表
    report: ValidationReport,  # 已运行的 8 项自动化结构门禁报告
    max_embed_tokens: int = 512,  # 下游 Embedding 模型安全截断上限（超出即存在尾部静默截断风险）
    tiny_token_threshold: int = 25,  # 过短碎片切片阈值
) -> dict[str, Any]:  # 返回结构总分及各细分健康指标字典
    """结合 8 项门禁缺陷、Embedding 超限截断风险、碎片率与 Python AST 合法率计算 0~100 结构健康分。"""
    n = max(len(chunks), 1)  # 防止空切片集除零
    oversized_cnt = sum(1 for c in chunks if c.token_count > max_embed_tokens)  # 统计超过 Embedding 安全窗的巨型切片数
    tiny_cnt = sum(1 for c in chunks if c.token_count < tiny_token_threshold)  # 统计过短信息贫瘠碎片切片数
    oversized_ratio = oversized_cnt / n  # 计算超限越界率
    # 按真实溢出幅度度量截断严重度（避免轻微超 10 Token 与严重爆窗 400 Token 等权重扣分）
    overflow_severity = sum(max(0.0, (c.token_count - max_embed_tokens) / max(max_embed_tokens, 1)) for c in chunks) / n  # 平均溢出倍率
    peak_overflow = max((max(0.0, (c.token_count - max_embed_tokens) / max(max_embed_tokens, 1)) for c in chunks), default=0.0)  # 峰值溢出倍率
    tiny_ratio = tiny_cnt / n  # 计算碎片占比
    ast_ratio, ast_valid, ast_total = evaluate_python_code_ast_ratio(chunks)  # 评测 Python 围栏代码块语法合法率
    formula_bound_cnt = sum(1 for c in chunks if c.metadata.extra.get("formula_context_bound"))  # 统计触发公式上下文绑定数

    # 从 100 分起按真实工程严重度阶梯扣分（所有权重公开透明、确定性可复现）
    score = 100.0  # 初始化满分基准
    score -= min(28.0, (report.unbalanced_code_fences / n) * 140.0 + (8.0 if report.unbalanced_code_fences > 0 else 0.0))  # 未闭合代码块重罚
    score -= min(24.0, (report.unbalanced_math_blocks / n) * 120.0 + (6.0 if report.unbalanced_math_blocks > 0 else 0.0))  # 未闭合公式重罚
    score -= min(22.0, (report.broken_table_headers / n) * 100.0 + (5.0 if report.broken_table_headers > 0 else 0.0))  # 无头残表重罚
    score -= min(18.0, (report.leaked_rag_comments / n) * 120.0 + (5.0 if report.leaked_rag_comments > 0 else 0.0))  # 治理注释泄露重罚
    score -= min(15.0, (report.orphan_headings / n) * 80.0 + (3.0 if report.orphan_headings > 0 else 0.0))  # 孤儿标题扣分
    score -= min(15.0, (report.broken_visual_bindings / n) * 80.0 + (4.0 if report.broken_visual_bindings > 0 else 0.0))  # 图文分离扣分
    score -= min(10.0, (report.broken_links / n) * 60.0)  # 断链扣分
    score -= min(24.0, oversized_ratio * 25.0 + overflow_severity * 80.0 + peak_overflow * 14.0)  # 越界率 + 平均/峰值截断溢出幅度联合扣分
    score -= min(10.0, tiny_ratio * 30.0)  # 过短碎片扣分
    if ast_total > 0 and ast_ratio < 1.0:  # 含 Python 代码块且出现语法截断残片时额外扣分
        score -= min(15.0, (1.0 - ast_ratio) * 25.0)  # 按非法比例扣分

    final_score = round(max(0.0, min(100.0, score)), 2)  # 截断到 [0, 100] 区间并保留两位小数
    return {  # 返回完整结构体检与打分明细
        "structural_score": final_score,  # 0~100 综合结构健康分
        "oversized_chunk_count": oversized_cnt,  # 超 Embedding 上限片数
        "oversized_chunk_ratio": round(oversized_ratio, 4),  # 超限比例
        "tiny_chunk_count": tiny_cnt,  # 碎片片数
        "tiny_chunk_ratio": round(tiny_ratio, 4),  # 碎片比例
        "ast_valid_code_ratio": ast_ratio,  # Python 围栏代码块 AST 合法率
        "ast_valid_code_blocks": ast_valid,  # 合法 Python 代码片数
        "ast_total_code_blocks": ast_total,  # 总 Python 代码片数
        "formula_bound_count": formula_bound_cnt,  # 公式变量绑定片数
    }
