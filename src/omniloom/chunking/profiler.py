# ==============================================================================
# omniloom/chunking/profiler.py
# Layer 2 核心引擎：文档多模态静态画像分析器（DocumentProfiler）与生产配方库（BUILTIN_RECIPES）
# 设计范式：
#   1) 90%+ 场景通过双轨 IR 解析 + 确定性结构统计（代码/公式/表格/视觉占比、标题密度、代词密度）
#      在 1~5ms 内白盒判定文档原型并给出最优块级异构路由配方（ChunkingRecipe）；
#   2) 面对模糊体裁或冷启动未知资产时，支持可选 1 次低频文档级 LLM 体裁复核（每篇文档最多 1 次，
#      绝不逐块调 LLM），微调增强层与表格/文本子策略。
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import json  # 解析可选 LLM 文档级体裁复核返回的 JSON
import re  # 统计指代代词密度与提取 LLM JSON 代码块
from collections import Counter  # 统计各模态块计数与 Token 分布
from collections.abc import Callable
from pathlib import Path  # 支持直接传入本地 .md 或 .content_list.json 路径
from typing import TYPE_CHECKING, Any  # 回调函数与通用类型标注

from omniloom.chunking.base import TokenCounter, resolve_llm_fn  # 共享带记忆化缓存的 Token 计数器与 LLM 回调解析
from omniloom.chunking.block_router import parse_fenced_code  # 提取代码块编程语言标识
from omniloom.chunking.schema import (  # 导入块级策略、配方与画像数据契约
    BlockRoutingPolicy,  # 五模态块级路由配置表
    ChunkDocument,  # 标准化输入文档契约
    ChunkingRecipe,  # 可落盘切片配方（recipe.json）
    DocumentProfile,  # 文档结构画像与配方推荐结果
)
from omniloom.chunking.strategies.ir_rechunker import IRRechunker  # 复用零损耗双轨 IR 解析器（不重复造轮子）

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

LLMTextFn = Callable[[str, str], str]  # 纯文本 LLM 回调类型别名

# 匹配中英文高频指代代词（用于判断文档是否代词密集、是否适合叠加父子或语境增强）
_PRONOUN_RE = re.compile(
    r"(?:^|[\s，。；：、（）()])(?:它|它们|其|该|此|上述|前者|后者|该方案|该架构|该机制|\bit\b|\bits\b|\bthey\b|\bthem\b|\btheir\b|\bthis\b|\bthese\b|\bsuch\b)",
    re.IGNORECASE,
)


def _build_builtin_recipes() -> dict[str, ChunkingRecipe]:  # 构造 7 套经过工程调校的内置生产/对照配方
    """构建内置切片配方库：覆盖 5 类典型企业文档原型及 2 套高阶/基线对照配方。"""
    return {
        "multimodal_hybrid": ChunkingRecipe(  # 配方 1：全模态混排技术文档旗舰配方（代码 + 公式 + 表格 + 图表同篇混排）
            recipe_name="multimodal_hybrid",
            description="全模态块级异构旗舰配方：代码 AST 三级级联回退、公式绑定变量说明+多步拆、表格复杂度分级、图文原子绑定",
            base_strategy="hybrid_modal",
            max_tokens=260,
            overlap_tokens=30,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="auto_cascade",
                table_strategy="auto_complexity",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
                toc_mode="isolate",
            ),
            enhancement_mode="none",
        ),
        "tech_code_doc": ChunkingRecipe(  # 配方 2：代码密集型开发手册/教程/API 规范配方
            recipe_name="tech_code_doc",
            description="代码密集型技术文档配方：优先 tree-sitter AST 函数/类级拆片（+ast.parse 门禁与多语言结构兜底）",
            base_strategy="hybrid_modal",
            max_tokens=280,
            overlap_tokens=28,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="auto_cascade",
                code_max_tokens=260,
                table_strategy="auto_complexity",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
            ),
            enhancement_mode="none",
        ),
        "academic_paper": ChunkingRecipe(  # 配方 3：学术论文/数学推导密集文档配方
            recipe_name="academic_paper",
            description="学术论文配方：强制隔离文末 References/目录、公式与其中/where 变量说明绑定、超长多步推导按 \\\\ 安全分片",
            base_strategy="hybrid_modal",
            max_tokens=280,
            overlap_tokens=30,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="auto_cascade",
                table_strategy="auto_complexity",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
                toc_mode="isolate",
            ),
            enhancement_mode="none",
        ),
        "table_heavy_spec": ChunkingRecipe(  # 配方 4：宽表/指标/SLA 参数表密集规范配方
            recipe_name="table_heavy_spec",
            description="宽表指标规范配方：将标准管道表序列化为行级“列名: 值”键值对提升跨列数值问答召回，复杂 HTML 表原子保护",
            base_strategy="hybrid_modal",
            max_tokens=260,
            overlap_tokens=25,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="auto_cascade",
                table_strategy="row_kv",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
            ),
            enhancement_mode="none",
        ),
        "unstructured_prose": ChunkingRecipe(  # 配方 5：无标题或低标题密度长叙述文/访谈/会议纪要配方
            recipe_name="unstructured_prose",
            description="无标题长段文本配方：正文块启用句向量余弦谷底语义断点切分（无 embed_fn 时自动回退 11 级引号感知切分）",
            base_strategy="hybrid_modal",
            max_tokens=260,
            overlap_tokens=30,
            block_policy=BlockRoutingPolicy(
                text_strategy="semantic",
                code_strategy="auto_cascade",
                table_strategy="auto_complexity",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
            ),
            enhancement_mode="none",
        ),
        "hybrid_parent_child": ChunkingRecipe(  # 配方 6：全模态块级异构路由 + 正交 Small-to-Big 父子增强配方
            recipe_name="hybrid_parent_child",
            description="高精度零 LLM 增强配方：全模态块级路由切分 + Small-to-Big 父子双层索引（小块精准召回、完整大块送 LLM 生成）",
            base_strategy="hybrid_modal",
            max_tokens=200,
            overlap_tokens=24,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="auto_cascade",
                code_max_tokens=220,
                table_strategy="auto_complexity",
                formula_strategy="bind_and_split",
                visual_strategy="compound_bind",
                reference_mode="isolate",
            ),
            enhancement_mode="parent_child",
            extra_kwargs={"parent_max_tokens": 560},
        ),
        "baseline_ir_atomic": ChunkingRecipe(  # 配方 7：传统单模态硬原子基线（供 Layer 3 量化对比块级异构路由的净收益）
            recipe_name="baseline_ir_atomic",
            description="传统 IRRechunker 对照基线：保留树层级装箱与图文绑定，但代码块与公式块仅做整块 atomic 硬保留",
            base_strategy="ir_rechunk",
            max_tokens=260,
            overlap_tokens=30,
            block_policy=BlockRoutingPolicy(
                text_strategy="recursive_char",
                code_strategy="atomic_keep",
                table_strategy="auto_complexity",
                formula_strategy="atomic_keep",
                visual_strategy="compound_bind",
                reference_mode="isolate",
            ),
            enhancement_mode="none",
        ),
    }


BUILTIN_RECIPES: dict[str, ChunkingRecipe] = _build_builtin_recipes()  # 全局内置生产切片配方字典


def get_builtin_recipe(name: str) -> ChunkingRecipe:  # 按名称获取内置配方的深拷贝，避免调用方修改污染全局单例
    """按名称检索内置生产配方，返回深拷贝实例。"""
    if name not in BUILTIN_RECIPES:  # 校验配方名合法性
        avail = ", ".join(sorted(BUILTIN_RECIPES))  # 列出所有可用配方名
        raise KeyError(f"未知内置切片配方 '{name}'，可选配方：{avail}")  # 抛出清晰错误提示
    return BUILTIN_RECIPES[name].model_copy(deep=True)  # 返回独立深拷贝


def list_builtin_recipes() -> list[dict[str, str]]:  # 列出全部内置配方目录供 CLI 与外部工具展示
    """返回所有内置生产配方的概要信息清单。"""
    return [  # 组装标准化配方概览列表
        {
            "recipe_name": r.recipe_name,  # 配方标识
            "base_strategy": r.base_strategy,  # 底层策略
            "enhancement_mode": r.enhancement_mode,  # 正交增强模式
            "code_strategy": r.block_policy.code_strategy,  # 代码子策略
            "table_strategy": r.block_policy.table_strategy,  # 表格子策略
            "formula_strategy": r.block_policy.formula_strategy,  # 公式子策略
            "text_strategy": r.block_policy.text_strategy,  # 正文子策略
            "description": r.description,  # 适用说明
        }
        for r in BUILTIN_RECIPES.values()
    ]


class DocumentProfiler:  # Layer 2 核心类：双轨 IR 静态多模态画像分析 + 白盒配方推荐 + 可选单次 LLM 体裁复核
    """文档多模态结构画像器：零 LLM 毫秒级提取全文档块分布并推荐最优 ChunkingRecipe，支持可选单次 LLM 复核。"""

    def __init__(  # 初始化共享计数器与基础解析预算
        self,  # 当前画像器实例
        default_max_tokens: int = 260,  # 判断超长代码块/超长公式块的参照预算基准
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（仅 use_llm=True 时按需使用）
        env_file: str | Path | None = None,  # 仅 use_llm=True 且未传回调时懒加载 OmniModelClient 使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        self.default_max_tokens = default_max_tokens  # 超限判定参照阈值
        self.token_counter = token_counter or TokenCounter()  # 共享记忆化计数器
        self.model_client = model_client  # 可选统一模型客户端
        self._env_file = env_file  # 可选 .env 配置路径

    def _load_document(self, doc_or_path: ChunkDocument | str | Path) -> ChunkDocument:  # 统一加载本地文件或 ChunkDocument
        """支持传入本地 .md/.content_list.json 路径、ChunkDocument 或纯文本正文并自动标准化。"""
        if isinstance(doc_or_path, Path):  # 本地 Path 自动配对伴生 content_list.json
            doc = ChunkDocument.from_file(doc_or_path)  # 自动双轨加载
        elif isinstance(doc_or_path, str) and len(doc_or_path) < 512 and Path(doc_or_path).is_file():  # 本地路径字符串
            doc = ChunkDocument.from_file(doc_or_path)  # 自动双轨加载
        else:  # ChunkDocument 或纯文本字符串
            doc = IRRechunker(token_counter=self.token_counter).normalize_document(doc_or_path)  # 吸收 Frontmatter 与标签
        return IRRechunker(token_counter=self.token_counter).normalize_document(doc)  # 确保业务标签已规范融合

    def profile(  # 对单篇文档生成完整多模态画像并推荐最优配方（默认零 LLM，可选单次 LLM 复核）
        self,  # 当前画像器实例
        doc_or_path: ChunkDocument | str | Path,  # 待分析文档或本地文件路径
        use_llm: bool = False,  # 是否在静态画像基础上叠加 1 次文档级 LLM 体裁复核
        llm_fn: LLMTextFn | None = None,  # 可选 LLM 纯文本回调函数
        model_client: ModelClientProtocol | None = None,  # 可选单次调用覆盖的模型客户端
    ) -> DocumentProfile:  # 返回包含客观特征、白盒理由与推荐配方的 DocumentProfile
        """解析文档内部各模态 Block 分布，生成白盒多模态画像与推荐 ChunkingRecipe。"""
        doc = self._load_document(doc_or_path)  # 统一加载并标准化文档
        # 使用大预算关闭预拆表，完整观察每张原始表格、代码块与公式块的真实原始规模！
        parser = IRRechunker(  # 复用双轨解析器提取原始结构化 Part 流
            max_tokens=100000,  # 关闭预拆分，测量原始块真实大小
            split_large_tables=False,  # 保持原始完整表格以便准确统计表体积
            drop_noise_blocks=True,  # 同步统计版面噪声块
            reference_mode="isolate",  # 识别参考文献块
            toc_mode="isolate",  # 识别目录块
            token_counter=self.token_counter,  # 共享计数器
        )
        input_track, parts, parse_stats = parser.extract_ir_parts(doc)  # 提取双轨原始 Part 流

        block_counts: Counter[str] = Counter()  # 统计各模态块数
        block_tokens: Counter[str] = Counter()  # 统计各模态 Token 总数
        code_langs: list[str] = []  # 记录去重编程语言列表
        max_code_tok = 0  # 最大单代码块 Token
        oversized_code = 0  # 超过参照预算的代码块数量
        max_table_tok = 0  # 最大单表格 Token
        simple_tables = 0  # 简单管道表数
        complex_html_tables = 0  # 复杂 HTML 表数
        max_formula_tok = 0  # 最大单公式 Token
        oversized_formula = 0  # 超长多步公式数
        visual_blocks = 0  # 视觉复合块数
        heading_count = 0  # 顶层标题数
        para_tokens: list[int] = []  # 收集普通段落 Token 长度计算均值
        prose_chunks_text: list[str] = []  # 汇总纯正文文本计算指代代词密度

        for p in parts:  # 逐块提取全维度多模态客观特征
            tok = self.token_counter.count(p.content)  # 精确统计单块 Token
            role_key = p.chunk_role if p.chunk_role in {"reference", "toc"} else p.part_type  # 区分辅助隔离块与主模态
            block_counts[role_key] += 1  # 累加模态块数
            block_tokens[role_key] += tok  # 累加模态 Token

            if p.part_type == "title" and p.md_nesting == 0:  # 统计顶层大纲标题数
                heading_count += 1  # 累加标题数
            elif p.part_type == "code":  # 统计代码块长度与编程语言
                max_code_tok = max(max_code_tok, tok)  # 更新最大代码块长度
                if tok > self.default_max_tokens:  # 超过单片常规预算的代码块（急需 AST/结构级联切分）
                    oversized_code += 1  # 累加超长代码块数
                _, lang, _, _ = parse_fenced_code(p.content)  # 识别代码块语言
                if lang and lang not in code_langs:  # 保序去重收录语言名
                    code_langs.append(lang)  # 记录语言
            elif p.part_type == "table":  # 统计表格体积与复杂度类型
                max_table_tok = max(max_table_tok, tok)  # 更新最大表格 Token
                if p.extra.get("is_complex") or p.extra.get("table_type") == "complex_html":  # 复杂 HTML 合并单元格表
                    complex_html_tables += 1  # 累加复杂 HTML 表数
                else:  # 简单 Markdown 管道表
                    simple_tables += 1  # 累加简单管道表数
            elif p.part_type == "formula":  # 统计公式块规模
                max_formula_tok = max(max_formula_tok, tok)  # 更新最大公式长度
                if tok > self.default_max_tokens:  # 超过预算的多步推导公式
                    oversized_formula += 1  # 累加超长公式数
            elif p.part_type == "visual_compound":  # 统计图文视觉块
                visual_blocks += 1  # 累加视觉块数
            elif p.part_type == "text" and p.chunk_role == "standard":  # 统计普通正文段落长度与代词特征
                para_tokens.append(tok)  # 记录段长
                prose_chunks_text.append(p.content)  # 暂存正文供代词密度估算

        if parse_stats.get("skipped_noise_blocks", 0) > 0:  # 同步记录切前剔除的噪声块计数
            block_counts["noise"] = int(parse_stats["skipped_noise_blocks"])  # 记入画像统计

        total_tok = max(sum(block_tokens.values()), 1)  # 防止空文档除零
        ratios = {k: round(v / total_tok, 4) for k, v in sorted(block_tokens.items())}  # 计算各模态 Token 占比
        heading_density = round((heading_count / total_tok) * 1000.0, 2)  # 计算每千 Token 顶层标题数
        avg_para_tok = round(sum(para_tokens) / len(para_tokens), 1) if para_tokens else 0.0  # 计算平均段落长度

        # 计算正文指代代词密度（每百 Token 出现次数，帮助识别强指代文档是否需父子/语境增强）
        all_prose = "\n".join(prose_chunks_text)  # 合并纯正文
        prose_tok = max(sum(para_tokens), 1)  # 纯正文总 Token
        pronoun_hits = len(_PRONOUN_RE.findall(all_prose))  # 统计中英文指代词出现次数
        pronoun_density = round((pronoun_hits / prose_tok) * 100.0, 2)  # 每百 Token 指代代词频次

        # 基于多模态确定性特征执行白盒原型判定与配方装配
        archetype, recipe, rationale = self._decide_heuristic_recipe(  # 调用确定性规则决策引擎
            block_counts=block_counts,
            ratios=ratios,
            heading_density=heading_density,
            avg_para_tok=avg_para_tok,
            pronoun_density=pronoun_density,
            max_code_tok=max_code_tok,
            oversized_code=oversized_code,
            code_langs=code_langs,
            simple_tables=simple_tables,
            complex_html_tables=complex_html_tables,
            max_formula_tok=max_formula_tok,
            oversized_formula=oversized_formula,
            visual_blocks=visual_blocks,
        )

        diagnosis_source = "heuristic"  # 默认纯确定性零 LLM 诊断
        resolved_llm_fn = (
            resolve_llm_fn(llm_fn, model_client or self.model_client, required=True, env_file=self._env_file)
            if use_llm
            else None
        )
        if use_llm and resolved_llm_fn is not None:  # 可选 1 次低频文档级 LLM 体裁复核（绝不逐块调 LLM）
            archetype, recipe, llm_notes = self._refine_with_llm(  # 发起单次轻量文档级体裁复核
                doc=doc,
                archetype=archetype,
                recipe=recipe,
                summary_features={
                    "total_tokens": total_tok,
                    "heading_density_per_1k": heading_density,
                    "block_counts": dict(block_counts),
                    "block_token_ratios": ratios,
                    "code_languages": code_langs,
                    "oversized_code_blocks": oversized_code,
                    "simple_md_tables": simple_tables,
                    "complex_html_tables": complex_html_tables,
                    "oversized_formula_blocks": oversized_formula,
                    "visual_blocks": visual_blocks,
                    "avg_paragraph_tokens": avg_para_tok,
                    "pronoun_density_per_100tok": pronoun_density,
                },
                llm_fn=resolved_llm_fn,
            )
            if llm_notes:  # LLM 复核成功时记录审计依据
                diagnosis_source = "llm_refined"  # 标记已通过 LLM 文档级复核
                rationale.extend(llm_notes)  # 追加可审计 LLM 推理理由

        return DocumentProfile(  # 返回完整强类型文档画像对象
            doc_id=doc.doc_id,
            source_name=doc.source_name,
            doc_type=doc.doc_type,
            input_track=input_track,
            total_tokens=sum(block_tokens.values()),
            total_blocks=len(parts),
            heading_count=heading_count,
            heading_density_per_1k_tokens=heading_density,
            block_counts=dict(block_counts),
            block_token_ratios=ratios,
            max_code_tokens=max_code_tok,
            code_languages=code_langs,
            oversized_code_blocks=oversized_code,
            max_table_tokens=max_table_tok,
            simple_md_tables=simple_tables,
            complex_html_tables=complex_html_tables,
            max_formula_tokens=max_formula_tok,
            oversized_formula_blocks=oversized_formula,
            visual_blocks=visual_blocks,
            avg_paragraph_tokens=avg_para_tok,
            pronoun_density=pronoun_density,
            detected_archetype=archetype,
            diagnosis_source=diagnosis_source,
            recommended_recipe=recipe,
            rationale=rationale,
        )

    def _decide_heuristic_recipe(  # 确定性白盒规则引擎：90%+ 场景 1ms 内选出最优块级异构配方
        self,
        block_counts: Counter[str],
        ratios: dict[str, float],
        heading_density: float,
        avg_para_tok: float,
        pronoun_density: float,
        max_code_tok: int,
        oversized_code: int,
        code_langs: list[str],
        simple_tables: int,
        complex_html_tables: int,
        max_formula_tok: int,
        oversized_formula: int,
        visual_blocks: int,
    ) -> tuple[str, ChunkingRecipe, list[str]]:  # 返回 (体裁原型, 推荐配方, 白盒理由清单)
        """根据多模态客观特征统计执行白盒规则推理，产出体裁原型、块级异构配方与逐条推荐依据。"""
        rationale: list[str] = []  # 收集每条确定性路由依据
        code_ratio = ratios.get("code", 0.0)  # 代码块 Token 占比
        table_ratio = ratios.get("table", 0.0)  # 表格块 Token 占比
        formula_ratio = ratios.get("formula", 0.0)  # 公式块 Token 占比
        ref_count = block_counts.get("reference", 0)  # 参考文献块数

        # 统计非纯文本高结构模态种类数，用于识别“代码+公式+表+图”全混排文档
        active_rich_modalities = sum(
            [
                1 if block_counts.get("code", 0) > 0 else 0,
                1 if block_counts.get("table", 0) > 0 else 0,
                1 if block_counts.get("formula", 0) > 0 else 0,
                1 if visual_blocks > 0 else 0,
            ]
        )

        # 规则判定文档主原型并选取对应预设配方基底
        if active_rich_modalities >= 3:  # 同时包含 >= 3 类富模态（如代码+公式+表格+图片）
            archetype = "multimodal_hybrid"  # 判定为多模态全混排综合知识资产
            recipe = get_builtin_recipe("multimodal_hybrid")  # 装载全模态智能级联配方
            rationale.append(
                f"检测到 {active_rich_modalities} 类富模态共存（code={block_counts.get('code', 0)}, "
                f"table={block_counts.get('table', 0)}, formula={block_counts.get('formula', 0)}, visual={visual_blocks}），"
                "启用 multimodal_hybrid 块级异构路由。"
            )
        elif code_ratio >= 0.20 or oversized_code > 0:  # 代码占比高或存在超长代码块
            archetype = "tech_code_doc"  # 判定为技术/代码混排文档
            recipe = get_builtin_recipe("tech_code_doc")  # 装载代码 AST 级联配方
            rationale.append(
                f"代码占比 {code_ratio:.1%} 且存在 {oversized_code} 个超长代码块（max={max_code_tok} tok, 语言={code_langs or ['plain']}），"
                "代码块路由设为 auto_cascade（预算内保留 -> tree-sitter AST + 门禁 -> 多语言结构兜底）。"
            )
        elif ref_count >= 3 or formula_ratio >= 0.08 or oversized_formula > 0:  # 学术论文/强公式推导文档
            archetype = "academic_paper"  # 判定为科研论文原型
            recipe = get_builtin_recipe("academic_paper")  # 装载论文专用配方
            rationale.append(
                f"命中论文特征（参考文献块={ref_count}, 公式占比={formula_ratio:.1%}, 超长推导={oversized_formula}），"
                "开启参考文献 role=reference 隔离与公式 bind_and_split 策略。"
            )
        elif table_ratio >= 0.25 and simple_tables >= 2 and complex_html_tables == 0:  # 纯宽表指标密集文档
            archetype = "table_heavy_spec"  # 判定为表格参数规范原型
            recipe = get_builtin_recipe("table_heavy_spec")  # 装载行级键值表配方
            rationale.append(
                f"表格占比达 {table_ratio:.1%}（简单管道表={simple_tables} 张），启用 row_kv 行级键值序列化强化跨列数值召回。"
            )
        elif heading_density < 0.8 and avg_para_tok >= 130:  # 几乎无标题的长段叙述文本
            archetype = "unstructured_prose"  # 判定为无标题长文本/纪要原型
            recipe = get_builtin_recipe("unstructured_prose")  # 装载语义断点正文内核配方
            rationale.append(
                f"标题密度极低（{heading_density}/1k tok）且平均段长 {avg_para_tok} tok，正文块升级为 semantic 句向量语义断点切分。"
            )
        else:  # 常规结构化文档
            archetype = "general_structured"  # 常规结构化技术/制度文档
            recipe = get_builtin_recipe("multimodal_hybrid")  # 沿用全模态安全基线
            recipe.recipe_name = "general_structured"  # 标注配方名
            rationale.append(
                f"文档标题树规整（密度 {heading_density}/1k tok），采用 hybrid_modal 树层级装箱与默认五模态保护。"
            )

        # 精细块级策略覆写与白盒审计说明
        if oversized_code > 0:  # 明确记录超长代码块触发 AST/结构级联
            recipe.block_policy.code_strategy = "auto_cascade"  # 强制开启三级级联防爆 Embedding 窗
            rationale.append(f"存在 {oversized_code} 个超 {self.default_max_tokens} tok 代码块，防止 Embedding 512 窗静默截断，强制走 auto_cascade。")
        if complex_html_tables > 0:  # 含复杂合并单元格 HTML 表时锁死 auto_complexity 保护
            recipe.block_policy.table_strategy = "auto_complexity"  # 保护合并单元格不拆坏
            rationale.append(f"检测到 {complex_html_tables} 张复杂合并单元格 HTML 表，锁定 auto_complexity 整表保护+维度摘要。")
        if block_counts.get("formula", 0) > 0:  # 含公式时默认开启变量说明绑定与多步拆分
            recipe.block_policy.formula_strategy = "bind_and_split"  # 避免公式与其中/where 说明拆散
            if oversized_formula > 0:
                rationale.append(f"检测到 {oversized_formula} 个超长多步推导公式（max={max_formula_tok} tok），开启按 \\\\ 分片并重包 $$ 环境。")
        if pronoun_density >= 2.8 and heading_density < 2.5:  # 代词密度高且标题少时建议叠加父子上下文
            recipe.enhancement_mode = "parent_child"  # 零 LLM 成本补足跨句指代上下文
            recipe.extra_kwargs["parent_max_tokens"] = 560  # 配置父块预算
            rationale.append(f"正文指代代词密度较高（{pronoun_density}/100 tok），叠加零 LLM 的 parent_child 增强层消除跨句指代歧义。")

        return archetype, recipe, rationale  # 返回原型、配方与白盒理由

    @staticmethod  # 可选单次文档级 LLM 体裁复核（每篇文档最多 1 次，严格容错 JSON 解析）
    def _refine_with_llm(
        doc: ChunkDocument,
        archetype: str,
        recipe: ChunkingRecipe,
        summary_features: dict[str, Any],
        llm_fn: LLMTextFn,
    ) -> tuple[str, ChunkingRecipe, list[str]]:  # 返回复核后的 (原型, 配方, LLM 依据列表)
        """仅调 1 次 LLM 审阅文档前 1600 字与客观统计画像，对体裁、表格策略或增强层给出微调建议。"""
        sys_prompt = (
            "你是企业级 RAG 文档切分架构师。请根据文档客观结构画像与前段正文样本，"
            "判断文档真实体裁并仅返回严格 JSON，禁止输出多余 Markdown 说明。\n"
            "允许字段：\n"
            '- "archetype": "multimodal_hybrid" | "tech_code_doc" | "academic_paper" | "table_heavy_spec" | "unstructured_prose" | "general_structured"\n'
            '- "table_strategy": "auto_complexity" | "row_kv" | "atomic_keep"\n'
            '- "text_strategy": "recursive_char" | "semantic"\n'
            '- "enhancement_mode": "none" | "parent_child" | "doc_summary" | "contextual_retrieval"\n'
            '- "reason": "不超过60字的中文决策理由"'
        )
        user_prompt = (
            f"文件名: {doc.source_name}\n"
            f"启发式初步判定: archetype={archetype}, current_policy={recipe.block_policy.model_dump()}, enhancement={recipe.enhancement_mode}\n"
            f"客观结构画像 JSON:\n{json.dumps(summary_features, ensure_ascii=False)}\n\n"
            f"文档前段正文抽样:\n{doc.content[:1600]}"
        )
        try:  # 容错调用 LLM 并提取首段合法 JSON 对象
            raw = str(llm_fn(sys_prompt, user_prompt)).strip()  # 发起单次文档级复核调用
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)  # 容错提取最外层 JSON 对象
            if not m:  # 未提取到合法 JSON 时保持原启发式配方
                return archetype, recipe, []  # 静默回退
            data = json.loads(m.group(0))  # 反序列化决策字典
            notes: list[str] = []  # 收集 LLM 微调审计依据

            valid_arch = {"multimodal_hybrid", "tech_code_doc", "academic_paper", "table_heavy_spec", "unstructured_prose", "general_structured"}
            if data.get("archetype") in valid_arch:  # 合法体裁名时更新
                archetype = str(data["archetype"])  # 采纳 LLM 体裁判定
            if data.get("table_strategy") in {"auto_complexity", "row_kv", "atomic_keep"} and summary_features.get("complex_html_tables", 0) == 0:  # 仅无复杂 HTML 表时允许微调表格模式
                recipe.block_policy.table_strategy = str(data["table_strategy"])  # 采纳表格子策略
            if data.get("text_strategy") in {"recursive_char", "semantic"}:  # 合法文本内核时微调
                recipe.block_policy.text_strategy = str(data["text_strategy"])  # 采纳文本子策略
            if data.get("enhancement_mode") in {"none", "parent_child", "doc_summary", "contextual_retrieval"}:  # 合法增强模式时微调
                recipe.enhancement_mode = str(data["enhancement_mode"])  # 采纳正交增强层建议
            reason_txt = str(data.get("reason") or "").strip()  # 提取 LLM 简明理由
            if reason_txt:  # 写入白盒审计日志
                notes.append(f"[LLM 文档级复核] {reason_txt}")  # 附加可审计依据
            return archetype, recipe, notes  # 返回复核后配方
        except Exception:  # 任何网络或格式异常绝不破坏已完成的确定性推荐
            return archetype, recipe, []  # 优雅降级保留启发式配方

    def profile_corpus(  # 对一批样本知识资产聚合画像，并生成集合级推荐配方与 Layer 3 候选对比组
        self,  # 当前画像器实例
        docs_or_paths: list[ChunkDocument | str | Path],  # 样本知识资产列表
        use_llm: bool = False,  # 是否启用文档级 LLM 复核
        llm_fn: LLMTextFn | None = None,  # 可选 LLM 回调
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
    ) -> tuple[list[DocumentProfile], ChunkingRecipe, list[ChunkingRecipe]]:  # 返回 (逐文档画像列表, 集合默认推荐配方, Layer 3 候选配方集)
        """批量画像一组代表性文档，自动汇总生成集合级推荐配方与面向离线基准对比的候选配方列表。"""
        profiles = [
            self.profile(item, use_llm=use_llm, llm_fn=llm_fn, model_client=model_client)
            for item in docs_or_paths
        ]  # 逐篇完成结构画像
        if not profiles:  # 空集合保护
            default_r = get_builtin_recipe("multimodal_hybrid")  # 返回默认旗舰配方
            return [], default_r, [default_r]  # 返回兜底结果

        # 汇总整个样本集的跨文档多模态特征决定默认推荐配方
        any_oversized_code = any(p.oversized_code_blocks > 0 for p in profiles)  # 样本集是否存在超长代码块
        any_formula = any(p.block_counts.get("formula", 0) > 0 for p in profiles)  # 样本集是否存在公式
        any_simple_table = any(p.simple_md_tables > 0 for p in profiles)  # 样本集是否存在标准管道表
        arch_counts = Counter(p.detected_archetype for p in profiles)  # 统计最频原型
        dominant_arch = arch_counts.most_common(1)[0][0]  # 选出主导文档原型

        recommended = (  # 从主导原型或首个画像选取集合级主推荐配方
            get_builtin_recipe(dominant_arch)
            if dominant_arch in BUILTIN_RECIPES
            else profiles[0].recommended_recipe.model_copy(deep=True)
        )
        # 组装面向 Layer 3 双层基准对比的精选 4~5 套差异化候选配方（自动去重）
        cand_map: dict[str, ChunkingRecipe] = {
            "baseline_ir_atomic": get_builtin_recipe("baseline_ir_atomic"),  # 对照基线：传统 IR 硬原子保留
            "multimodal_hybrid": get_builtin_recipe("multimodal_hybrid"),  # 候选 A：全模态智能级联（GFM重贴头+AST级联+公式拆）
            "hybrid_parent_child": get_builtin_recipe("hybrid_parent_child"),  # 候选 B：全模态级联 + Small-to-Big 父子增强
        }
        if any_simple_table:  # 含管道表时纳入行级键值表配方对比
            cand_map["table_heavy_spec"] = get_builtin_recipe("table_heavy_spec")  # 候选 C：宽表 row_kv 键值序列化
        if any_oversized_code and "tech_code_doc" not in cand_map:  # 含超长代码块时纳入代码专用配方
            cand_map["tech_code_doc"] = get_builtin_recipe("tech_code_doc")  # 候选 D：代码专用 AST 配方
        if any_formula and "academic_paper" not in cand_map and len(cand_map) < 5:  # 含公式时可纳入论文配方
            cand_map["academic_paper"] = get_builtin_recipe("academic_paper")  # 候选 E：论文配方
        if recommended.recipe_name not in cand_map:  # 确保画像主推荐配方必然参评
            cand_map[recommended.recipe_name] = recommended  # 加入参评列表

        return profiles, recommended, list(cand_map.values())  # 返回画像、默认推荐与候选对比配方集
