# ==============================================================================
# omniloom/chunking/block_router.py
# Layer 1 核心引擎：单文档块级异构路由与级联回退中心（BlockHandlerRouter）
# 为同一篇混排知识资产中的五类模态 Block 提供差异化、可插拔、带质量门禁的子切片内核：
#   1) CodeBlockHandler    : 3 策略确定性级联（atomic_keep -> ast_code + AST 门禁 -> code_fallback）
#   2) FormulaBlockHandler : 紧邻变量说明段绑定 + 超长多步 LaTeX 推导按 \\ 拆分重包 $$
#   3) TableBlockHandler   : auto_complexity（GFM 重贴表头 / HTML 原子摘要）| row_kv | atomic_keep
#   4) TextBlockHandler    : recursive_char（11 级引号感知）| semantic（句向量谷底）| sentence_window
#   5) VisualBlockHandler  : 图文 + VLM 摘要/图注原子绑定与资产溯源透传
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import ast  # 用于对 Python AST 拆分子片执行真实语法门禁验证
import re  # 识别围栏语言、公式变量说明、LaTeX 多行环境与多语言代码结构边界
import textwrap  # 去除被拆分 Python 类方法的公共前导缩进，保障子片独立通过 ast.parse
from collections import Counter  # 记录块级路由器的每类模态策略触发与级联回退账本
from collections.abc import Callable
from typing import TYPE_CHECKING, Any  # 通用回调与类型标注

import numpy as np  # 向量回调返回类型标注

from omniloom.chunking.base import (  # 导入基础文本工具与双向 SourceMap 合并函数
    TokenCounter,  # 带记忆化缓存的统一 Token 计数器
    merge_md_source_maps,  # 合并 Markdown 行号区间包络 [min, max]
    merge_pdf_source_maps,  # 合并多页 PDF bbox 坐标并集
    resolve_embed_fn,  # 按优先级解析 Embedding 回调
    split_sentences,  # 中英双语安全断句器
)
from omniloom.chunking.schema import BlockRoutingPolicy, ChunkDocument  # 导入块级路由配置与标准文档模型

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

EmbedFn = Callable[[list[str]], np.ndarray]  # 向量编码回调类型别名

# 匹配围栏代码块起始行（捕获围栏标记 ``` 或 ~~~ 与可选语言标识）
_FENCE_OPEN_RE = re.compile(r"^\s*(```+|~~~+)\s*([A-Za-z0-9_+#.-]*)\s*$")
# 匹配 Markdown 管道表行与分隔线
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
# 匹配紧随公式之后的符号/变量定义说明段落（中英双语）
_FORMULA_EXPLAIN_RE = re.compile(
    r"^\s*(?:其中|式中|这里|此处|注[：:]|说明[：:]|变量定义|符号说明|where\b|here\b|in\s+which\b|denotes\b|represents\b)",
    re.IGNORECASE,
)
# 匹配行内 LaTeX 数学变量（如 $x_t$、$\alpha_t$）以辅助识别公式符号解释段
_INLINE_MATH_VAR_RE = re.compile(r"(?<!\$)\$[^$\n]{1,40}\$(?!\$)")
# 匹配常见多行 LaTeX 推导环境（aligned / align / align* / gather / cases / split）
_LATEX_MULTI_ENV_RE = re.compile(
    r"\\begin\{(aligned|align\*?|gather\*?|cases|split)\}(.*?)\\end\{\1\}",
    re.DOTALL,
)
# 匹配多语言顶层函数/类/配置块边界（供 code_fallback 结构边界切分使用）
_MULTI_LANG_BOUNDARY_RE = re.compile(
    r"^(?:async\s+def\s+|def\s+|class\s+|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const)\s+|"
    r"(?:public|private|protected|internal)\s+(?:static\s+)?(?:class|interface|record|enum|[\w<>]+\s+\w+\s*\()|"
    r"func\s+|function\s+|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|INDEX|FUNCTION)|SELECT\s+|WITH\s+|"
    r"FROM\s+\S+|RUN\s+|apiVersion:|kind:)",
    re.IGNORECASE,
)
# 匹配多语言顶部上下文声明行（import / from / package / using 等）
_CODE_HEADER_LINE_RE = re.compile(
    r"^\s*(?:from\s+\S+\s+import\s+|import\s+|package\s+|using\s+|#include\s+|use\s+|const\s+\w+\s*=\s*require\()",
    re.IGNORECASE,
)

# 各编程语言对应的单行注释前缀（用于在切出的代码子片顶部合法标注上下文）
_LANG_COMMENT_PREFIX: dict[str, str] = {
    "python": "#",
    "py": "#",
    "bash": "#",
    "sh": "#",
    "shell": "#",
    "zsh": "#",
    "yaml": "#",
    "yml": "#",
    "toml": "#",
    "dockerfile": "#",
    "r": "#",
    "ruby": "#",
    "javascript": "//",
    "js": "//",
    "typescript": "//",
    "ts": "//",
    "tsx": "//",
    "jsx": "//",
    "java": "//",
    "go": "//",
    "rust": "//",
    "rs": "//",
    "c": "//",
    "cpp": "//",
    "c++": "//",
    "csharp": "//",
    "cs": "//",
    "swift": "//",
    "kotlin": "//",
    "sql": "--",
}


def normalize_code_language(raw_lang: str) -> str:  # 将围栏语言别名归一化为标准小写语言名
    """规范化 Markdown 代码围栏中的语言标签（如 py -> python、ts -> typescript）。"""
    lg = (raw_lang or "").strip().lower()  # 清理空白并转小写
    alias_map = {  # 常见语言简称映射表
        "py": "python",
        "python3": "python",
        "ts": "typescript",
        "js": "javascript",
        "sh": "bash",
        "shell": "bash",
        "yml": "yaml",
        "rs": "rust",
        "c++": "cpp",
    }
    return alias_map.get(lg, lg)  # 返回标准语言名（未命中则保持原值）


def parse_fenced_code(raw_text: str) -> tuple[str, str, str, bool]:  # 拆解围栏代码块为 (围栏符, 规范语言名, 内部源码, 原文是否带围栏)
    """解析 Markdown 围栏代码块，提取围栏标记、语言名称与内部纯源码。"""
    lines = (raw_text or "").strip().splitlines()  # 按行切分并去除外层空行
    if not lines:  # 空代码块防御
        return "```", "", "", False  # 返回默认空结构
    m_open = _FENCE_OPEN_RE.match(lines[0])  # 检测首行是否为合法起始围栏
    if m_open:  # 命中标准围栏代码块
        fence = m_open.group(1)  # 提取起始围栏符（``` 或 ~~~）
        lang = normalize_code_language(m_open.group(2))  # 提取并归一化编程语言名
        body_lines = lines[1:]  # 剥离首行围栏
        if body_lines and body_lines[-1].strip().startswith(fence[:3]):  # 若末行为配对闭合围栏则同步剥离
            body_lines = body_lines[:-1]  # 移除末行闭合围栏
        return fence, lang, "\n".join(body_lines).strip("\n"), True  # 返回拆解后的纯源码
    # 无围栏标记（如来自 content_list.json 的裸 code 块）
    return "```", "", "\n".join(lines), False  # 默认补用 ``` 围栏


def _comment_line(lang: str, text: str) -> str:  # 按编程语言生成语法合法的单行上下文注释
    """根据编程语言返回语法合法的单行注释，未知语言回退 `#`。"""
    prefix = _LANG_COMMENT_PREFIX.get(lang, "#")  # 查询目标语言注释符
    return f"{prefix} {text}"  # 拼装合法单行注释


def _dedent_python_snippet(snippet: str) -> str:  # 清理从类体拆出的 Python 方法公共缩进以保证独立语法合法
    """对拆出的 Python 代码片（可能带顶部 # 注释与 4 格方法缩进）做安全去缩进，确保 ast.parse 合法。"""
    lines = snippet.splitlines()  # 按行拆分代码片段
    comment_head: list[str] = []  # 分离顶部零缩进元数据注释行
    idx = 0  # 扫描游标
    while idx < len(lines) and (not lines[idx].strip() or lines[idx].lstrip().startswith("#")):  # 收集顶部注释与空行
        comment_head.append(lines[idx])  # 暂存顶部注释
        idx += 1  # 前移游标
    code_tail = "\n".join(lines[idx:])  # 剩余实质代码主体
    dedented_tail = textwrap.dedent(code_tail).strip("\n")  # 去除类内方法统一的 4/8 格公共前导缩进
    if comment_head and dedented_tail:  # 顶部注释与去缩进代码重新拼接
        return "\n".join(comment_head).strip() + "\n" + dedented_tail  # 返回独立合法的 Python 源码
    return dedented_tail or snippet.strip()  # 兜底返回去空白正文


def _estimate_sub_md_source_map(  # 按子片段内容在原块中的位置推算精确子行号区间
    parent_md_map: list[int] | None,  # 原完整块的 Markdown 行号包络 [start, end]
    full_text: str,  # 原完整块文本
    sub_text: str,  # 拆出的子片段文本
) -> list[int] | None:  # 返回推算的子行号区间或保守父区间
    """尽量将拆分子片段的 md_source_map 精确定位到原代码块内的子行号范围，定位失败时保守继承父包络。"""
    if not parent_md_map or len(parent_md_map) < 2:  # 原块无行号映射时直接返回 None
        return None  # 无法推算
    p_start, p_end = int(parent_md_map[0]), int(parent_md_map[1])  # 读取原块 1-based 起止行号
    # 选取子片段中第一条实质非注释行与最后一条实质行作为锚点搜索
    sub_lines = [ln.strip() for ln in sub_text.splitlines() if ln.strip() and not ln.strip().startswith(("```", "~~~", "# [", "# 所属类"))]  # 过滤包装行
    if not sub_lines:  # 无实质锚点行则保守继承原包络
        return [p_start, p_end]  # 保守继承
    full_lines = full_text.splitlines()  # 原块逐行数组
    first_anchor, last_anchor = sub_lines[0], sub_lines[-1]  # 首尾实质锚点行
    hit_start: int | None = None  # 初始化首行命中偏移
    hit_end: int | None = None  # 初始化末行命中偏移
    for idx, fl in enumerate(full_lines):  # 扫描原块查找首尾锚点行号
        if hit_start is None and first_anchor in fl:  # 命中起始锚点行
            hit_start = idx  # 记录起始偏移
        if hit_start is not None and last_anchor in fl:  # 在起始行之后查找结束锚点行
            hit_end = idx  # 更新结束偏移
    if hit_start is not None and hit_end is not None and hit_end >= hit_start:  # 双锚点均定位成功
        return [min(p_start + hit_start, p_end), min(p_start + hit_end, p_end)]  # 返回精确子行区间
    return [p_start, p_end]  # 兜底保守继承完整块行包络


class CodeBlockHandler:  # 模态处理器 1：代码块 3 策略确定性级联回退（atomic_keep -> ast_code -> code_fallback）
    """代码块异构处理器：预算内整块保留；超预算优先走 tree-sitter AST + 语法门禁，失败自动无感级联回退。"""

    def __init__(self, token_counter: TokenCounter) -> None:  # 绑定共享记忆化 Token 计数器
        self.token_counter = token_counter  # 共享 BPE 分词计数缓存

    def handle(  # 对单个 code Part 执行策略路由与级联质量门禁
        self,  # 当前处理器实例
        part: Any,  # 待处理的 _IRPart（part_type == "code"）
        policy: BlockRoutingPolicy,  # 块级模态路由策略表
        max_tokens: int,  # 文档级主 Token 预算
        stats: Counter[str],  # 路由决策审计账本
    ) -> list[Any]:  # 返回一个或多个合法闭合、带溯源的代码 _IRPart
        """按配置执行代码块 3 策略路由：atomic_keep | ast_code | code_fallback | auto_cascade。"""
        code_budget = policy.code_max_tokens or max_tokens  # 确定代码块生效 Token 预算
        total_tok = self.token_counter.count(part.content)  # 精确计算当前代码块总 Token 数
        fence, lang, inner_code, _ = parse_fenced_code(part.content)  # 拆解围栏标记、编程语言与纯代码主体

        # 决策 1：显式配置 atomic_keep 或整段代码本身已在预算内 -> 直接原样原子保留（零切分损耗）
        if policy.code_strategy == "atomic_keep" or total_tok <= code_budget or not inner_code.strip():  # 预算内或原子保留模式
            stats["code_atomic_keep"] += 1  # 登记整块保留决策
            part.extra = {**part.extra, "code_handler": "atomic_keep", "code_lang": lang or "plain"}  # 写入可审计元数据
            return [part]  # 零损耗返回原块

        # 决策 2：超预算且允许走 AST 路径（auto_cascade 或 ast_code）且语言为 Python -> 尝试真实 cAST + 门禁校验
        if policy.code_strategy in {"auto_cascade", "ast_code"} and lang == "python":  # Python 源码优先尝试 tree-sitter AST
            ast_parts = self._try_python_ast_split(  # 执行 cAST 拆片并通过 ast.parse 与硬上限门禁验证
                part=part,  # 原始代码 Part
                fence=fence,  # 围栏符号
                inner_code=inner_code,  # 内部纯 Python 源码
                code_budget=code_budget,  # 代码预算
                stats=stats,  # 审计账本
            )
            if ast_parts is not None:  # AST 拆片成功且全部通过语法与预算门禁
                return ast_parts  # 直接采纳高质量 AST 子代码片
            if policy.code_strategy == "ast_code":  # 若调用方强锁 ast_code 但单函数不可拆，仍须兜底防越界截断
                stats["code_ast_forced_fallback"] += 1  # 记录强锁模式下的安全兜底

        # 决策 3：非 Python 语言、语法残缺或 AST 门禁未通过 -> 无感级联回退到多语言结构边界 + 头部上下文重贴
        return self._split_code_fallback(  # 执行零依赖多语言结构边界切分
            part=part,  # 原始代码 Part
            fence=fence,  # 围栏符号
            lang=lang,  # 编程语言名
            inner_code=inner_code,  # 内部纯源码
            code_budget=code_budget,  # 代码预算
            stats=stats,  # 审计账本
        )

    def _try_python_ast_split(  # 策略 2 实现：复用 ASTCodeChunker 并附加 ast.parse + 预算硬门禁
        self,  # 当前处理器实例
        part: Any,  # 原始代码 _IRPart
        fence: str,  # 围栏标记
        inner_code: str,  # 纯 Python 源码
        code_budget: int,  # 目标 Token 上限
        stats: Counter[str],  # 审计账本
    ) -> list[Any] | None:  # 门禁通过返回子 Part 列表，未通过返回 None 触发级联回退
        """调用 ASTCodeChunker 按类/函数边界切分 Python 代码，校验语法合法性与硬上限门禁。"""
        from omniloom.chunking.base import count_non_ws_chars  # 计算当前代码块真实非空白字符/Token 比值
        from omniloom.chunking.strategies.structure_aware import (
            ASTCodeChunker,  # 按需延迟导入 cAST 源码切片器避免包初始化循环依赖
        )

        # 按当前代码块真实中英文注释密度动态换算 cAST 非空白字符预算（避免写死比例导致含中文 docstring 时越界）
        inner_tok = max(self.token_counter.count(inner_code), 1)  # 内部源码总 Token 数
        chars_per_tok = count_non_ws_chars(inner_code) / inner_tok  # 实测非空白字符与 Token 换算比
        effective_tok_budget = max(code_budget - 42, 64)  # 为围栏、作用域注释与依赖提示预留约 42 Token
        char_budget = max(180, int(effective_tok_budget * chars_per_tok))  # 动态精确换算 cAST 预算
        ast_chunker = ASTCodeChunker(  # 实例化内置 cAST 切片器
            max_non_ws_chars=char_budget,  # 动态非空白字符上限
            language="python",  # Python 语法树
            inject_scope_header=False,  # 由外层按片段序号统一注入精简作用域注释
            token_counter=self.token_counter,  # 共享计数器
        )
        # 若环境未装 tree-sitter 或退化到正则，且源码本身有严重语法错误，直接交回退器处理
        if ast_chunker._parser is None:  # 缺少 tree-sitter-python 时回退
            stats["code_ast_fallback_triggered"] += 1  # 登记级联回退
            return None  # 触发策略 3 兜底

        # 先检查整体源码是否存在严重 AST ERROR 节点（如 OCR 残缺代码），高错误率时提前回退
        src_bytes = inner_code.encode("utf-8")  # 编码为字节串
        tree = ast_chunker._parser.parse(src_bytes)  # 生成语法树
        if tree.root_node.has_error:  # 检测 tree-sitter 是否发现语法错误
            err_nodes = sum(1 for ch in tree.root_node.children if ch.type == "ERROR" or ch.has_error)  # 统计异常顶层节点
            if err_nodes / max(len(tree.root_node.children), 1) > 0.25:  # 超过 25% 节点损坏则判定残缺代码
                stats["code_ast_fallback_triggered"] += 1  # 登记因语法残缺触发级联回退
                return None  # 触发策略 3 兜底

        # 提取顶层 import 声明摘要（短于 3 行），便于后续子片丢失依赖感知时可读
        import_lines = [ln for ln in inner_code.splitlines()[:12] if _CODE_HEADER_LINE_RE.match(ln)][:3]  # 最多抽取 3 行关键导入
        # 使用精简源码标识避免把长中文章节路径重复塞进每片代码注释（完整章节路径已在 > Hierarchy: 前缀中注入）
        tmp_doc = ChunkDocument(doc_id="inline_code", content=inner_code, source_name="module", doc_type="py")  # 构造轻量临时文档
        sub_chunks = ast_chunker.chunk(tmp_doc)  # 执行真实 cAST Split-then-Merge
        if len(sub_chunks) <= 1:  # 无法按语法子树进一步拆分（如单条巨型脚本）-> 触发回退
            stats["code_ast_fallback_triggered"] += 1  # 登记单节点不可拆触发回退
            return None  # 交由策略 3 按逻辑块切开

        # 门禁验证：对每个子片去缩进并校验 ast.parse 合法率与硬上限（为完整合法函数保留适度弹性，严防严重爆窗）
        hard_limit = max(int(code_budget * 1.6), code_budget + 120)  # 兼顾完整函数保留与 Embedding 窗口安全
        cleaned_pieces: list[tuple[str, str, str]] = []  # 收集 (合法纯代码, 作用域路径, AST节点类型)
        valid_cnt = 0  # 合法语法计数
        for sc in sub_chunks:  # 逐片去缩进并运行真实 ast.parse 门禁
            dedented = _dedent_python_snippet(sc.display_text)  # 清理拆出类方法的公共前导缩进
            if not dedented.strip():  # 跳过空片段
                continue  # 继续下一片
            try:  # 验证去缩进后的代码片 100% 合法可解析
                ast.parse(dedented)  # 运行 Python 标准 AST 语法校验
                valid_cnt += 1  # 累加合法计数
            except SyntaxError:  # 某一片语法不完整
                pass  # 交由后续总合法率门禁裁决
            cleaned_pieces.append((dedented, sc.metadata.section_path, str(sc.metadata.extra.get("ast_node_types", "ast"))))  # 暂存子片

        if not cleaned_pieces or (valid_cnt / len(cleaned_pieces)) < 0.85:  # AST 合法率未达 85% 门禁线 -> 级联回退
            stats["code_ast_fallback_triggered"] += 1  # 登记门禁拦截触发回退
            return None  # 触发策略 3 兜底

        # 组装最终重包围栏的合法子 Part 列表，并二次校验单块是否仍超过硬上限
        out_parts: list[Any] = []  # 存放重包围栏后的子代码 Part
        total_n = len(cleaned_pieces)  # 子片总数
        for idx, (code_body, scope, node_types) in enumerate(cleaned_pieces, start=1):  # 逐片重包 ```python 围栏
            header_note = f"# [代码分片 {idx}/{total_n} | 作用域: {scope}]"  # 顶部单行合法 Python 注释标明归属与次序
            # 后续子片若不含 import 且源码有顶部 import，附带一行压缩依赖提示注释
            dep_note = ""  # 默认不重复贴 import
            if idx > 1 and import_lines and not any(_CODE_HEADER_LINE_RE.match(ln) for ln in code_body.splitlines()[:3]):  # 续片补充依赖注释
                dep_note = f"\n# [上下文依赖: {'; '.join(ln.strip() for ln in import_lines)}]"  # 注释形式不干扰缩进与语法
            wrapped = f"{fence}python\n{header_note}{dep_note}\n{code_body}\n{fence}"  # 完整重包围栏保障 0 未闭合围栏
            if self.token_counter.count(wrapped) > hard_limit:  # 若某单函数依然超硬上限 -> 整体退回策略 3 彻底拆开
                stats["code_ast_fallback_triggered"] += 1  # 登记单函数超硬上限触发回退
                return None  # 交由策略 3 细拆

            sub_md_map = _estimate_sub_md_source_map(part.md_source_map, part.content, code_body)  # 推算精确子行号区间
            out_parts.append(  # 克隆生成继承完整双向 SourceMap 的代码子 Part
                part.__class__(  # 构造与原 _IRPart 同类型的子实例
                    part_type="code",  # 保持代码块类型
                    content=wrapped,  # 写入重包围栏的合法代码子片
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承语义角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码集合
                    md_source_map=sub_md_map,  # 写入精细子行号区间
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox 坐标
                    asset_uris=list(part.asset_uris),  # 继承关联资产
                    splitted=True,  # 标记已拆分，触发 ApeRAG 防污染隔离护栏
                    atomic=True,  # 子片不再二次拆散
                    extra={  # 写入完整路由审计元数据
                        **part.extra,
                        "code_handler": "ast_code",  # 标记命中 tree-sitter AST 策略
                        "code_lang": "python",  # 记录语言
                        "code_scope": scope,  # 记录函数/类作用域路径
                        "code_ast_node_types": node_types,  # 记录 AST 节点类型
                        "code_part_index": idx,  # 分片序号
                        "code_part_total": total_n,  # 分片总数
                    },
                )
            )

        stats["code_ast_split"] += 1  # 登记成功触发 AST 语法树切分
        return out_parts  # 返回全部通过门禁的 AST 代码子片

    def _split_code_fallback(  # 策略 3 实现：多语言结构边界 + 顶部上下文注释重贴 + 完整重包围栏
        self,  # 当前处理器实例
        part: Any,  # 原始代码 _IRPart
        fence: str,  # 围栏符号
        lang: str,  # 规范化语言名
        inner_code: str,  # 内部纯源码
        code_budget: int,  # 目标 Token 上限
        stats: Counter[str],  # 审计账本
    ) -> list[Any]:  # 返回重包围栏且控制预算内的代码子 Part 列表
        """多语言结构化回退切分：优先按函数/类/SQL/空行块边界切分，重贴顶部上下文并 100% 闭合围栏。"""
        lines = inner_code.splitlines()  # 按行拆分源码
        # 1. 提取顶部简短上下文头（如 import/package/interface 等前 3 行，供续片定位依赖）
        header_hints = [ln.strip() for ln in lines[:10] if _CODE_HEADER_LINE_RE.match(ln)][:3]  # 最多保留 3 条顶部声明

        # 2. 按空行与多语言顶层声明边界将源码聚合成逻辑段
        segments: list[list[str]] = []  # 存放逻辑代码段列表
        cur_seg: list[str] = []  # 当前逻辑段行缓存
        for ln in lines:  # 顺序扫描每一行代码
            if not ln.strip():  # 遇到空行作为自然逻辑分隔点
                if cur_seg:  # 刷出非空逻辑段
                    segments.append(cur_seg)  # 收录逻辑段
                    cur_seg = []  # 重置缓存
                continue  # 跳过多余空行
            # 遇到非缩进的顶层类/函数/SQL 声明且当前段已有内容时主动切开
            if cur_seg and not ln.startswith((" ", "\t")) and _MULTI_LANG_BOUNDARY_RE.match(ln):  # 命中顶层结构边界
                segments.append(cur_seg)  # 封口前一个逻辑段
                cur_seg = [ln]  # 以新声明开启下一逻辑段
            else:  # 同逻辑段内继续累积
                cur_seg.append(ln)  # 追加代码行
        if cur_seg:  # 刷出末尾残余逻辑段
            segments.append(cur_seg)  # 收录最后一段

        # 3. 贪心将逻辑段装入预算桶；若单个逻辑段超预算则退化为按行切批（绝不截断单行语句）
        inner_budget = max(60, code_budget - 30)  # 为围栏符与单行上下文注释预留 30 Token
        raw_batches: list[str] = []  # 存放定型的纯代码批次
        buf_segs: list[str] = []  # 当前正在累积的逻辑段文本

        def flush_segs() -> None:  # 刷出当前逻辑段缓冲
            nonlocal buf_segs  # 声明重置外层缓存
            if buf_segs:  # 仅刷出非空缓冲
                raw_batches.append("\n\n".join(buf_segs).strip())  # 拼接并归档
                buf_segs = []  # 清空缓冲

        for seg_lines in segments:  # 遍历全部逻辑段
            seg_text = "\n".join(seg_lines)  # 拼接当前逻辑段
            seg_tok = self.token_counter.count(seg_text)  # 计算当前段 Token 数
            if seg_tok > inner_budget:  # 单个逻辑段超预算 -> 先刷旧桶再按行保守切批
                flush_segs()  # 刷出之前累积的逻辑段
                line_buf: list[str] = []  # 行级切批缓冲
                for ln in seg_lines:  # 逐行装批，保证永不拦腰截断单行代码
                    cand = "\n".join(line_buf + [ln])  # 试算追加当前行
                    if line_buf and self.token_counter.count(cand) > inner_budget:  # 超预算则刷出当前行批
                        raw_batches.append("\n".join(line_buf).strip())  # 归档当前行批
                        line_buf = [ln]  # 以当前行开启新批
                    else:  # 未超预算则继续装入
                        line_buf.append(ln)  # 追加当前行
                if line_buf:  # 刷出末尾行批
                    raw_batches.append("\n".join(line_buf).strip())  # 归档残余行批
                continue  # 进入下一逻辑段

            candidate = "\n\n".join(buf_segs + [seg_text])  # 试算装入当前逻辑段后的长度
            if buf_segs and self.token_counter.count(candidate) > inner_budget:  # 超预算先刷旧桶
                flush_segs()  # 封口上一批
            buf_segs.append(seg_text)  # 装入当前逻辑段
        flush_segs()  # 刷出末尾残余逻辑段

        if len(raw_batches) <= 1:  # 若最终仍只有 1 片则原样返回
            stats["code_atomic_keep"] += 1  # 记入整块保留
            part.extra = {**part.extra, "code_handler": "atomic_keep", "code_lang": lang or "plain"}  # 写入元数据
            return [part]  # 无需拆分

        # 4. 为每一批补齐合法语言注释头与成对闭合围栏
        out_parts: list[Any] = []  # 收集最终合法代码子 Part
        total_n = len(raw_batches)  # 总分片数
        lang_tag = lang or ""  # 围栏语言标签
        for idx, batch_code in enumerate(raw_batches, start=1):  # 逐批封装
            head_comment = _comment_line(lang, f"[代码结构分片 {idx}/{total_n} | 语言: {lang or 'plain'}]")  # 生成对应语言合法注释头
            dep_comment = ""  # 可选续片顶部依赖提示
            if idx > 1 and header_hints:  # 续片附带顶部 import/声明线索
                dep_comment = "\n" + _comment_line(lang, f"[顶部上下文: {'; '.join(header_hints)}]")  # 注释注入防破坏语法
            wrapped = f"{fence}{lang_tag}\n{head_comment}{dep_comment}\n{batch_code}\n{fence}"  # 重包成对闭合围栏
            sub_md_map = _estimate_sub_md_source_map(part.md_source_map, part.content, batch_code)  # 推算子行号区间
            out_parts.append(  # 构建代码子 Part
                part.__class__(  # 实例化同型 _IRPart
                    part_type="code",  # 保持代码块类型
                    content=wrapped,  # 写入完整闭合围栏代码
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码
                    md_source_map=sub_md_map,  # 写入子行号包络
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox
                    asset_uris=list(part.asset_uris),  # 继承资产
                    splitted=True,  # 标记已拆片触发防污染隔离
                    atomic=True,  # 禁止再拆
                    extra={  # 记录路由审计字段
                        **part.extra,
                        "code_handler": "code_fallback",  # 标记命中结构边界回退策略
                        "code_lang": lang or "plain",  # 语言标识
                        "code_part_index": idx,  # 分片序号
                        "code_part_total": total_n,  # 分片总数
                    },
                )
            )

        stats["code_fallback_split"] += 1  # 登记结构回退切分次数
        return out_parts  # 返回全部闭合代码子 Part


class FormulaBlockHandler:  # 模态处理器 2：公式-变量定义上下文绑定 + 超长多步 LaTeX 推导安全拆分
    """数学公式模态处理器：防止公式与紧邻“其中/where”变量定义拆散，并支持多行 aligned 推导按 \\\\ 安全分片。"""

    def __init__(self, token_counter: TokenCounter) -> None:  # 绑定共享 Token 计数器
        self.token_counter = token_counter  # 共享计数器

    @staticmethod  # 判断紧随公式后的文本块是否为符号/变量解释段
    def is_formula_explanation(text: str) -> bool:  # 识别中英文公式变量说明段落
        """判定段落是否属于对紧前数学公式的符号定义、物理意义或变量范围解释。"""
        clean = (text or "").strip()  # 清理首尾空白
        if not clean:  # 空文本不匹配
            return False  # 返回否
        if _FORMULA_EXPLAIN_RE.match(clean):  # 直接命中“其中 / 式中 / where / denotes”等强触发词
            return True  # 判定为变量解释段
        # 若段落较短（<= 220 字符）且包含 >= 2 个行内 $var$ 定义符号，也视为变量说明段
        if len(clean) <= 220 and len(_INLINE_MATH_VAR_RE.findall(clean)) >= 2:  # 多变量行内公式解释特征
            return True  # 判定为变量解释段
        return False  # 其余按普通正文处理

    def bind_context_in_parts(  # Pre-pass：在装箱前将公式与紧邻变量说明段原地原子绑定
        self,  # 当前处理器实例
        parts: list[Any],  # 解析阶段产出的原始 _IRPart 流
        policy: BlockRoutingPolicy,  # 块级模态路由配置
        max_tokens: int,  # 目标单片预算
        stats: Counter[str],  # 路由决策统计账本
    ) -> list[Any]:  # 返回已完成公式-解释段绑定的 Part 流
        """将公式块与紧随其后的“其中/where”变量定义段原地合并，彻底杜绝公式与符号说明被切散。"""
        if policy.formula_strategy == "atomic_keep":  # 纯原子保留模式不做上下文绑定
            return parts  # 原样透传

        bound_parts: list[Any] = []  # 收集处理后的 Part 流
        i = 0  # 顺序扫描游标
        n = len(parts)  # 总 Part 数
        max_compound_tok = int(max_tokens * 1.35)  # 复合公式+解释块允许适度上浮 35% 预算防强行拆散

        while i < n:  # 顺序扫描每个 Part
            cur = parts[i]  # 当前块
            if (  # 检测是否命中“公式块 + 紧邻同角色变量解释正文块”组合
                cur.part_type == "formula"
                and i + 1 < n
                and parts[i + 1].part_type == "text"
                and parts[i + 1].chunk_role == cur.chunk_role
                and self.is_formula_explanation(parts[i + 1].content)
            ):
                nxt = parts[i + 1]  # 紧邻的变量解释段
                combined_text = f"{cur.content}\n\n{nxt.content}".strip()  # 合并公式正文与符号解释段
                if self.token_counter.count(combined_text) <= max_compound_tok or policy.formula_strategy == "bind_and_split":  # 预算内或后续可拆推导时绑定
                    merged_part = cur.__class__(  # 构造复合公式 Part（继承双块双向 SourceMap）
                        part_type="formula",  # 保持公式块类型，后续由 split_part 统一处理超长情况
                        content=combined_text,  # 写入公式 + 变量解释融合文本
                        title_level=cur.title_level,  # 继承标题级
                        md_nesting=cur.md_nesting,  # 继承嵌套深度
                        chunk_role=cur.chunk_role,  # 继承角色
                        section_path=cur.section_path or nxt.section_path,  # 继承章节路径
                        page_nums=sorted(set(cur.page_nums + nxt.page_nums)),  # 合并跨页集合
                        md_source_map=merge_md_source_maps([cur.md_source_map, nxt.md_source_map]),  # 扩展 Markdown 行号包络
                        pdf_source_map=merge_pdf_source_maps([cur.pdf_source_map, nxt.pdf_source_map]),  # 合并多页 PDF bbox 并集
                        asset_uris=list(dict.fromkeys(cur.asset_uris + nxt.asset_uris)),  # 合并去重资产
                        splitted=cur.splitted,  # 继承拆分标记
                        atomic=True,  # 默认原子保护，超长时由 split_part 按步安全拆分
                        extra={  # 写入公式绑定审计标记
                            **cur.extra,
                            "formula_handler": "bind_context",  # 记录触发了公式上下文绑定
                            "formula_context_bound": True,  # 显式标记已绑定符号说明
                        },
                    )
                    bound_parts.append(merged_part)  # 收录绑定后的复合公式块
                    stats["formula_context_bound"] += 1  # 累加绑定计数
                    i += 2  # 同步跳过已吸收的变量解释段
                    continue  # 进入下一块
            bound_parts.append(cur)  # 普通块原样收录
            i += 1  # 前移游标
        return bound_parts  # 返回绑定后的有序 Part 流

    def handle(  # 对单个 formula Part 执行预算判定与超长多步推导安全拆分
        self,  # 当前处理器实例
        part: Any,  # 待处理的公式 _IRPart
        policy: BlockRoutingPolicy,  # 块级模态路由配置
        max_tokens: int,  # 目标单片预算
        stats: Counter[str],  # 路由统计账本
    ) -> list[Any]:  # 返回闭合合法的一个或多个公式 Part
        """处理单个公式块：预算内整块保留；超长多行 aligned/gather/cases 推导按 \\\\ 拆分并重包 $$。"""
        tok_cnt = self.token_counter.count(part.content)  # 统计公式块总 Token
        if policy.formula_strategy != "bind_and_split" or tok_cnt <= max_tokens:  # 预算内或关闭拆分时直接原子保留
            stats["formula_atomic_keep"] += 1  # 记入整块保留
            part.extra = {**part.extra, "formula_handler": part.extra.get("formula_handler", "atomic_keep")}  # 记录策略名
            return [part]  # 零损耗返回

        # 分离块级公式本体（$$ ... $$）与可能绑定在尾部的“其中/where”变量说明段
        m_math = re.search(r"\$\$(.*?)\$\$", part.content, flags=re.DOTALL)  # 提取块级公式核心内容
        if not m_math:  # 非标准 $$ 块级公式直接保守保留
            stats["formula_atomic_keep"] += 1  # 记入保留
            return [part]  # 保守返回

        math_inner = m_math.group(1).strip()  # 提取 $$ 内部 LaTeX 源码
        prefix_text = part.content[: m_math.start()].strip()  # 提取公式前可能存在的前置引语
        suffix_text = part.content[m_math.end() :].strip()  # 提取公式后可能绑定的变量定义说明

        # 检测是否使用多行推导环境（如 \begin{aligned}...\end{aligned}），提取环境名与推导步列表
        env_match = _LATEX_MULTI_ENV_RE.search(math_inner)  # 匹配多行 LaTeX 环境
        env_name: str | None = None  # 环境名称占位
        if env_match:  # 命中 aligned / align / gather / cases 等环境
            env_name = env_match.group(1)  # 记录原环境名以便每片精准重包
            steps_body = env_match.group(2).strip()  # 提取环境内部推导体
        else:  # 无显式环境时直接对内部源码按 \\ 拆步
            steps_body = math_inner  # 直接采用内部文本

        raw_steps = [s.strip() for s in re.split(r"\\\\\s*(?:\[[^\]]*\])?", steps_body) if s.strip()]  # 按 LaTeX 换行符 \\ 拆成推导步
        if len(raw_steps) <= 1:  # 单行超长公式无法按步拆开时保守原子保留，严禁破坏数学语法
            stats["formula_atomic_keep"] += 1  # 记入原子保留
            return [part]  # 保护公式完整性

        # 贪心将多步推导装入预算桶，每片自动补齐 $$\n\begin{env}...\end{env}\n$$
        first_anchor = raw_steps[0].replace("\n", " ")[:48]  # 记录首步推导头供续片锚定语境
        step_budget = max(80, max_tokens - 45)  # 为环境标签、$$ 与尾部说明留出缓冲
        step_batches: list[list[str]] = []  # 定型的推导步批次列表
        cur_batch: list[str] = []  # 当前推导步缓存

        for step in raw_steps:  # 逐条推导步装批
            cand_body = " \\\\\n".join(cur_batch + [step])  # 试算拼接后的推导步文本
            if cur_batch and self.token_counter.count(cand_body) > step_budget:  # 超预算时先封口已有推导步
                step_batches.append(cur_batch)  # 归档当前推导批次
                cur_batch = [step]  # 以当前步开启下一推导片
            else:  # 仍在预算内则继续装入
                cur_batch.append(step)  # 追加推导步
        if cur_batch:  # 刷出末尾残余推导步
            step_batches.append(cur_batch)  # 归档最后一批

        if len(step_batches) <= 1:  # 未产生多片时保留原公式块
            stats["formula_atomic_keep"] += 1  # 记入原子保留
            return [part]  # 原样返回

        out_parts: list[Any] = []  # 收集全部重包合法的推导子公式 Part
        total_n = len(step_batches)  # 总推导分片数
        for idx, batch_steps in enumerate(step_batches, start=1):  # 逐片重包 $$ 与 LaTeX 环境
            joined_steps = " \\\\\n".join(batch_steps)  # 用合法 \\ 串联同片推导步
            if env_name:  # 原公式使用多行环境时精确重包对应环境，确保 KaTeX/LaTeX 100% 合法闭合
                wrapped_math = f"$$\n\\begin{{{env_name}}}\n{joined_steps}\n\\end{{{env_name}}}\n$$"  # 完整闭合环境公式
            else:  # 普通多行公式重包 $$ ... $$
                wrapped_math = f"$$\n{joined_steps}\n$$"  # 完整闭合块级公式

            pieces: list[str] = []  # 组装本片完整展示文本
            if idx == 1 and prefix_text:  # 首片保留公式前置引语
                pieces.append(prefix_text)  # 附带前置引语
            elif idx > 1:  # 续片在 $$ 外部附加轻量推导锚点，不破坏公式语法
                pieces.append(f"> [续多步数学推导 {idx}/{total_n} | 起始式锚点: `{first_anchor}...`]")  # 续片上下文锚点
            pieces.append(wrapped_math)  # 写入完整闭合公式体
            if suffix_text and idx == total_n:  # 末片附带绑定的“其中/where”变量定义段（若未过长也附于首片）
                pieces.append(suffix_text)  # 保留变量说明
            elif suffix_text and idx == 1 and self.token_counter.count(suffix_text) <= 80:  # 简短变量定义同步附于首片提升双片召回
                pieces.append(suffix_text)  # 同步保留短变量定义

            out_parts.append(  # 封装推导子公式 Part
                part.__class__(  # 构造同型 _IRPart
                    part_type="formula",  # 保持公式块类型
                    content="\n\n".join(pieces).strip(),  # 写入合法闭合的公式子片
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承语义角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码集合
                    md_source_map=list(part.md_source_map) if part.md_source_map else None,  # 继承行包络
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox
                    asset_uris=list(part.asset_uris),  # 继承资产
                    splitted=True,  # 标记拆片，触发 ApeRAG 防污染隔离
                    atomic=True,  # 禁止再拆
                    extra={  # 写入公式拆分审计元数据
                        **part.extra,
                        "formula_handler": "latex_align_split",  # 标记命中多步推导拆分
                        "formula_env": env_name or "display_math",  # 记录 LaTeX 环境类型
                        "formula_part_index": idx,  # 分片序号
                        "formula_part_total": total_n,  # 分片总数
                    },
                )
            )

        stats["formula_aligned_split"] += 1  # 登记多步推导拆分成功次数
        return out_parts  # 返回全部闭合推导子片


class TableBlockHandler:  # 模态处理器 3：表格多策略路由（auto_complexity / header_repeat / row_kv / atomic_keep）
    """表格模态处理器：支持复杂度分级保护、重贴表头按行拆片与面向宽表数值问答的行级键值序列化（row_kv）。"""

    def __init__(self, token_counter: TokenCounter) -> None:  # 绑定共享计数器
        self.token_counter = token_counter  # 共享计数器

    def handle(  # 对单个 table Part 执行路由策略
        self,  # 当前处理器实例
        part: Any,  # 待处理的表格 _IRPart
        policy: BlockRoutingPolicy,  # 块级路由策略配置
        max_tokens: int,  # 目标单片预算
        stats: Counter[str],  # 路由决策审计账本
    ) -> list[Any]:  # 返回一个或多个合法表格 Part
        """根据 table_strategy 处理表格块：row_kv 将管道表序列化为“列名: 值”提升宽表数值检索命中率。"""
        if policy.table_strategy == "atomic_keep" or part.extra.get("table_format") == "html":  # HTML 复杂表或原子模式原样保护
            stats["table_atomic_keep"] += 1  # 记入整表原子保留
            part.extra = {**part.extra, "table_handler": "atomic_keep"}  # 写入审计字段
            return [part]  # 原样返回

        if policy.table_strategy == "row_kv":  # 行级键值序列化模式（专治多列指标表/参数对比表）
            kv_parts = self._convert_md_table_to_row_kv(part=part, max_tokens=max_tokens)  # 执行行级键值对转换
            if kv_parts is not None:  # 成功转换标准管道表
                stats["table_row_kv"] += 1  # 记入行级键值序列化次数
                return kv_parts  # 返回键值序列化表格片

        # 默认 auto_complexity / header_repeat：IRRechunker 在解析阶段已做简单表重贴表头与复杂表保护，此处做记账透传
        stats["table_auto_complexity"] += 1  # 记入复杂度分级策略
        part.extra = {**part.extra, "table_handler": "auto_complexity"}  # 写入审计字段
        return [part]  # 返回已完成复杂度分级的表格 Part

    def _convert_md_table_to_row_kv(self, part: Any, max_tokens: int) -> list[Any] | None:  # 将标准 Markdown 管道表转为行级键值序列化文本
        """将标准 GFM 管道表解析为按行展开的 `列名: 单元格值` 结构化条目，避免列多时向量语义稀释。"""
        lines = [ln.strip() for ln in (part.content or "").splitlines() if _MD_TABLE_ROW_RE.match(ln)]  # 提取全部管道表行
        if len(lines) < 3 or not _MD_TABLE_SEP_RE.match(lines[1]):  # 非标准带表头 GFM 表格则跳过转换
            return None  # 返回 None 交由默认路径处理

        headers = [cell.strip() for cell in lines[0].strip("|").split("|")]  # 解析表头列名列表
        data_rows = lines[2:]  # 解析数据行列表
        kv_lines: list[str] = []  # 收集转换后的行级键值对文本
        for row_idx, row in enumerate(data_rows, start=1):  # 逐行将单元格与表头列一一配对
            cells = [cell.strip() for cell in row.strip("|").split("|")]  # 拆出当前行单元格
            pairs = []  # 组装单行的 “列名: 值” 列表
            for col_i, h_name in enumerate(headers):  # 对齐表头与单元格值
                val = cells[col_i] if col_i < len(cells) else ""  # 容错处理缺列情况
                if h_name or val:  # 跳过全空列
                    pairs.append(f"{h_name or f'列{col_i + 1}'}: {val}")  # 格式化为键值对
            if pairs:  # 非空数据行收录
                kv_lines.append(f"- 记录 {row_idx} | " + "；".join(pairs))  # 生成人类与向量模型双友好文本

        if not kv_lines:  # 无有效数据行则返回 None
            return None  # 交由默认路径

        header_banner = f"[结构化表格键值视图 | 表头列: {' / '.join(h for h in headers if h)}]"  # 顶部表头列概览锚点
        row_budget = max(60, max_tokens - self.token_counter.count(header_banner) - 20)  # 计算数据行预算
        batches: list[list[str]] = []  # 收集分批后的键值行列表
        cur_batch: list[str] = []  # 当前批次缓冲
        for kv_ln in kv_lines:  # 贪心装批
            cand = "\n".join(cur_batch + [kv_ln])  # 试算追加当前行
            if cur_batch and self.token_counter.count(cand) > row_budget:  # 超预算时刷出当前批
                batches.append(cur_batch)  # 归档当前批
                cur_batch = [kv_ln]  # 开启下一批
            else:  # 预算内继续累积
                cur_batch.append(kv_ln)  # 追加行
        if cur_batch:  # 刷出末尾残余行
            batches.append(cur_batch)  # 归档末批

        out_parts: list[Any] = []  # 封装为标准 table Part 列表
        for idx, b_lines in enumerate(batches, start=1):  # 逐批组装键值表片
            body = f"{header_banner}\n" + "\n".join(b_lines)  # 顶部保留表头字段概览
            out_parts.append(  # 构造键值序列化表格 Part
                part.__class__(  # 实例化同型 _IRPart
                    part_type="table",  # 保持表格块类型
                    content=body,  # 写入行级键值正文（无残缺 Markdown 管道线，不会触发无头残表误报）
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承语义角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码
                    md_source_map=list(part.md_source_map) if part.md_source_map else None,  # 继承行包络
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox
                    asset_uris=list(part.asset_uris),  # 继承资产
                    splitted=len(batches) > 1,  # 发生分片时开启防污染隔离
                    atomic=True,  # 禁止再拆
                    extra={  # 写入表格路由审计元数据
                        **part.extra,
                        "table_handler": "row_kv",  # 标记行级键值序列化模式
                        "table_kv_part": idx,  # 分片序号
                        "table_kv_total": len(batches),  # 总片数
                    },
                )
            )
        return out_parts  # 返回全部键值序列化表格子片


class TextBlockHandler:  # 模态处理器 4：普通正文块可插拔切分内核（recursive_char / semantic / sentence_window）
    """普通正文块异构处理器：支持 11 级引号感知递归切分、Embedding 句向量语义断点与句子窗口切分。"""

    def __init__(
        self,
        token_counter: TokenCounter,
        embed_fn: EmbedFn | None = None,
        model_client: ModelClientProtocol | None = None,
    ) -> None:  # 注入共享计数器与可选向量回调/模型客户端
        from omniloom.chunking.strategies.rule_based import (
            SimpleSemanticTextSplitter,  # 按需延迟导入避免与 strategies 包初始化循环依赖
        )

        self.token_counter = token_counter  # 共享记忆化计数器
        self.model_client = model_client  # 可选统一模型客户端
        self.embed_fn = resolve_embed_fn(embed_fn, model_client)  # 可选 Embedding 回调（semantic 文本内核需要）
        self._recursive_splitter = SimpleSemanticTextSplitter(token_counter=token_counter)  # 默认 11 级引号感知内核

    def handle(  # 对超预算正文块执行可插拔子策略切分
        self,  # 当前处理器实例
        part: Any,  # 待处理的正文 _IRPart
        policy: BlockRoutingPolicy,  # 块级模态路由配置
        max_tokens: int,  # 目标单片预算
        overlap_tokens: int,  # 重叠 Token 预算
        stats: Counter[str],  # 路由统计账本
    ) -> list[Any]:  # 返回切分后的正文 Part 列表
        """预算内正文直接透传；超预算时按 text_strategy 分发至 recursive_char / semantic / sentence_window。"""
        if part.atomic or self.token_counter.count(part.content) <= max_tokens:  # 预算内或原子块无需切分
            return [part]  # 原样透传

        sub_texts: list[str] = []  # 初始化拆出的子文本列表
        used_handler = "recursive_char"  # 默认标记命中的切分内核

        if policy.text_strategy == "semantic":  # 策略 B：句向量语义断点切分（适合无标题长段叙述/纪要）
            sents = split_sentences(part.content)  # 中英安全断句
            if self.embed_fn is not None and len(sents) >= 4:  # 具备向量回调且句数足够时执行真实语义断点
                from omniloom.chunking.strategies.semantic import SemanticBreakpointChunker  # 按需延迟导入避免循环依赖

                sem_chunker = SemanticBreakpointChunker(  # 实例化内置语义断点切片器
                    embed_fn=self.embed_fn,  # 注入向量编码回调
                    breakpoint_percentile=78.0,  # 在余弦距离突变前 22% 谷底处切开
                    max_tokens=max_tokens,  # 同步约束单块硬上限
                    token_counter=self.token_counter,  # 共享计数器
                )
                tmp_doc = ChunkDocument(doc_id="inline_text", content=part.content, source_name=part.section_path or "text_block.md")  # 构造临时块文档
                sem_chunks = sem_chunker.chunk(tmp_doc)  # 执行真实句向量余弦断点切分
                if sem_chunks:  # 产出非空结果时采纳
                    sub_texts = [c.display_text for c in sem_chunks if c.display_text.strip()]  # 提取语义子段
                    used_handler = "semantic"  # 标记命中语义断点内核
                    stats["text_semantic_split"] += 1  # 登记语义切分次数
            else:  # 缺少 embed_fn 或短于 4 句时无感优雅回退 11 级引号感知切分
                stats["text_semantic_fallback"] += 1  # 登记优雅回退次数

        elif policy.text_strategy == "sentence_window":  # 策略 C：按句拆分并保留上下文窗口
            sents = split_sentences(part.content)  # 安全断句
            if len(sents) > 1:  # 多句时按句分组兼顾预算
                sub_texts = [s.strip() for s in sents if s.strip()]  # 逐句输出
                used_handler = "sentence_window"  # 标记命中句子窗口内核
                stats["text_sentence_window_split"] += 1  # 登记句子切分次数

        if not sub_texts:  # 默认策略 A（recursive_char）或兜底回退：调用 ApeRAG 11 级引号感知 + 二分重叠
            sub_texts = self._recursive_splitter.split(part.content, max_tokens, overlap_tokens)  # 执行 11 级引号感知切分
            used_handler = "recursive_char"  # 标记命中递归语义内核
            stats["text_recursive_split"] += 1  # 登记递归切分次数

        if len(sub_texts) <= 1:  # 未产生实质多片时原样返回
            return [part]  # 保持未拆状态

        out_parts: list[Any] = []  # 构造继承完整血缘与坐标的子正文 Part
        for idx, txt in enumerate(sub_texts):  # 逐片封装并打标 splitted=True
            sub_md_map = _estimate_sub_md_source_map(part.md_source_map, part.content, txt)  # 推算子行号区间
            extra_fields = {**part.extra, "text_handler": used_handler, "part_split_index": idx}  # 写入文本内核审计信息
            if used_handler == "sentence_window":  # 句子窗口模式附加前后 1 句上下文预览
                lo = max(0, idx - 1)  # 前邻句下界
                hi = min(len(sub_texts), idx + 2)  # 后邻句上界
                extra_fields["sentence_window_context"] = " ".join(sub_texts[lo:hi])  # 记录扩展窗口
            out_parts.append(  # 构建文本子 Part
                part.__class__(  # 实例化同型 _IRPart
                    part_type=part.part_type,  # 保持原块类型
                    content=txt,  # 写入拆细后的子段正文
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承语义角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码集合
                    md_source_map=sub_md_map,  # 写入子行号包络
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox
                    asset_uris=list(part.asset_uris),  # 继承资产
                    splitted=True,  # 关键：触发 ApeRAG 防污染隔离护栏
                    atomic=False,  # 已在预算内
                    extra=extra_fields,  # 附加路由元数据
                )
            )
        return out_parts  # 返回全部正文子 Part


class BlockHandlerRouter:  # Layer 1 统一编排入口：按 Block 模态自动路由五类处理器并沉淀审计账本
    """单文档块级异构路由器：将解析出的类型化 Part 流按模态分发给对应子策略，并返回完整决策账本。"""

    def __init__(  # 初始化五大模态处理器与配置表
        self,  # 当前路由器实例
        policy: BlockRoutingPolicy | None = None,  # 块级模态路由策略表
        token_counter: TokenCounter | None = None,  # 共享 Token 计数器
        embed_fn: EmbedFn | None = None,  # 可选 Embedding 回调（供 semantic 文本内核使用）
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
    ) -> None:  # 构造函数无返回值
        self.policy = policy or BlockRoutingPolicy()  # 缺省启用全模态智能级联策略
        self.token_counter = token_counter or TokenCounter()  # 共享记忆化计数器
        self.code_handler = CodeBlockHandler(token_counter=self.token_counter)  # 代码模态处理器
        self.formula_handler = FormulaBlockHandler(token_counter=self.token_counter)  # 公式模态处理器
        self.table_handler = TableBlockHandler(token_counter=self.token_counter)  # 表格模态处理器
        self.text_handler = TextBlockHandler(
            token_counter=self.token_counter,
            embed_fn=embed_fn,
            model_client=model_client,
        )  # 文本模态处理器
        self.last_decisions: dict[str, int] = {}  # 保存最近一次文档路由的完整模态决策账本

    def preprocess_parts(  # 阶段 A（装箱前）：执行跨相邻块的模态语义绑定（如公式 + 紧邻变量说明）
        self,  # 当前路由器实例
        parts: list[Any],  # 原始解析出的有序 _IRPart 流
        max_tokens: int,  # 目标单片预算
        stats: Counter[str],  # 本次文档路由决策计数器
    ) -> list[Any]:  # 返回完成预处理与语义绑定的 Part 流
        """在树层级分组前执行跨相邻块绑定（如公式+符号说明）与表格策略转换。"""
        # 1. 公式 + 紧邻变量定义段原地原子绑定
        bound = self.formula_handler.bind_context_in_parts(  # 执行公式上下文绑定
            parts=parts,  # 原始 Part 流
            policy=self.policy,  # 模态路由策略
            max_tokens=max_tokens,  # 目标预算
            stats=stats,  # 决策计数器
        )
        # 2. 若表格配置为 row_kv 模式，在分组装箱前将标准管道表转为行级键值对结构
        if self.policy.table_strategy == "row_kv":  # 开启宽表行级键值序列化模式
            transformed: list[Any] = []  # 收集转换后的 Part 流
            for p in bound:  # 遍历每个 Part
                if p.part_type == "table":  # 命中表格块执行键值转换
                    transformed.extend(self.table_handler.handle(p, self.policy, max_tokens, stats))  # 展开键值表片
                else:  # 非表格块原样保留
                    transformed.append(p)  # 追加
            bound = transformed  # 更新为转换后的 Part 流
        return bound  # 返回预处理完成流

    def route_part(  # 阶段 B（装箱/超预算拆片期）：按 Block 模态精确分发到对应处理器
        self,  # 当前路由器实例
        part: Any,  # 单个待处理的 _IRPart
        max_tokens: int,  # 目标单片预算
        overlap_tokens: int,  # 重叠预算
        stats: Counter[str],  # 决策计数器
    ) -> list[Any]:  # 返回路由处理后的一个或多个合法子 Part
        """按 part_type 将单个 Block 路由至对应的模态处理器（code / formula / table / visual / text）。"""
        ptype = part.part_type  # 读取当前块语义模态类型
        if ptype == "code":  # 代码块 -> 3 策略确定性级联（atomic_keep -> ast_code -> code_fallback）
            return self.code_handler.handle(part, self.policy, max_tokens, stats)  # 返回合法代码子片
        if ptype == "formula":  # 数学公式块 -> 预算内保留或超长多步 aligned 按 \\ 安全拆分重包 $$
            return self.formula_handler.handle(part, self.policy, max_tokens, stats)  # 返回闭合公式子片
        if ptype == "table":  # 表格块 -> 复杂度分级保护或行级键值视图
            if part.extra.get("table_handler") == "row_kv":  # 已在预处理阶段完成键值转换时避免重复记账
                return [part]  # 直接透传
            return self.table_handler.handle(part, self.policy, max_tokens, stats)  # 执行表格路由
        if ptype == "visual_compound":  # 视觉复合块 -> 强原子保留图文+VLM 摘要
            stats["visual_compound_keep"] += 1  # 登记视觉原子保留
            return [part]  # 永不拆散图文
        if ptype == "title":  # 标题块保持原样供树层级装箱消费
            return [part]  # 原样返回
        # 其余 text / footnote 等正文块 -> 分发至可插拔文本切分内核（recursive_char / semantic / sentence_window）
        return self.text_handler.handle(part, self.policy, max_tokens, overlap_tokens, stats)  # 返回正文子片
