# ==============================================================================
# omniloom/chunking/strategies/__init__.py
# 集中导出全部 16 种内置切片策略，确保包导入时自动触发 @register_chunker 注册
# ==============================================================================

from __future__ import annotations

from omniloom.chunking.strategies.frontier_llm import (  # 第五代前沿 LLM 与 Late Chunking 策略模块
    AgenticMetaChunker,  # 由 LLM 智能体按语义主题动态划定边界的元切片器
    ContextualRetrievalChunker,  # 为每片注入全局语境导语的上下文检索切片器
    LateChunkingApproximator,  # 近似模拟长上下文先编码后切分效果的切片器
    PropositionChunker,  # 将复杂文本改写为独立完整原子事实的命题切片器
)
from omniloom.chunking.strategies.hierarchical import (  # 第四代层次与多表征切片策略模块
    DocSummaryChunker,  # 借鉴 ApeRAG：短文直出 + 长文 Map-Reduce 文档级宏观摘要切片器
    MultiRepresentationChunker,  # 生成摘要与假设性问题作为检索代理的多表征切片器
    ParentChildChunker,  # 以小粒度子块召回、大粒度父块生成的双层切片器
)
from omniloom.chunking.strategies.hybrid_modal import (  # Layer 1 旗舰异构策略：单文档五模态块级路由 + 正交增强层
    HybridModalChunker,  # 代码 AST 级联 + 公式绑定拆步 + 表格分级/键值 + 文本多内核 + 视觉原子绑定
)
from omniloom.chunking.strategies.ir_rechunker import (  # 第二代旗舰生产级 IR 切片模块（融合 MinerU V2 + ApeRAG）
    IRRechunker,  # 双轨 IR 直通、零孤儿标题树装箱、图文绑定、参考文献分流与双向溯源切片器
    classify_table_complexity,  # 借鉴 MinerU V2：判定表格简单/复杂合并单元格/嵌套层级的工具函数
)
from omniloom.chunking.strategies.rule_based import (  # 第一代规则与滑窗基线策略模块
    FixedTokenChunker,  # 按固定 Token 窗口与重叠步长切分的基础切片器
    RecursiveCharChunker,  # 融合 ApeRAG 11 级引号感知 + 二分查找精确重叠的递归字符切片器
    SentenceWindowChunker,  # 单句精确召回并挂载前后文窗口的句子窗口切片器
    SimpleSemanticTextSplitter,  # 可独立复用的 11 级引号感知双语递归文本切分内核
)
from omniloom.chunking.strategies.semantic import (  # 第三代向量语义感知策略模块
    SDPMChunker,  # 先断点切分再跨段语义合并的双阶段合并切片器
    SemanticBreakpointChunker,  # 基于句向量余弦相似度低谷切分的语义断点切片器
)
from omniloom.chunking.strategies.structure_aware import (  # 第二代文档结构与代码 AST 策略模块
    ASTCodeChunker,  # 基于 tree-sitter 语法树保持函数/类完整性的代码切片器
    MarkdownHierarchyChunker,  # 按标题层级组织并保护表格、代码、公式与图文绑定的 Markdown 切片器
)

# 声明策略子包对外公开导出的全部 16 个内置切片器类名及核心内核工具
__all__ = [
    "SimpleSemanticTextSplitter",  # 11 级引号感知 + 二分重叠双语切分内核
    "classify_table_complexity",  # 表格复杂度分级判定函数
    "FixedTokenChunker",  # 固定 Token 窗口切片器
    "RecursiveCharChunker",  # 递归字符分隔切片器
    "SentenceWindowChunker",  # 句子窗口切片器
    "MarkdownHierarchyChunker",  # Markdown 层级切片器
    "IRRechunker",  # 融合 MinerU V2 与 ApeRAG 的旗舰结构化 IR 切片器
    "HybridModalChunker",  # 单文档五模态块级异构路由与正交增强旗舰切片器
    "ASTCodeChunker",  # 代码 AST 语法树切片器
    "SemanticBreakpointChunker",  # 语义断点切片器
    "SDPMChunker",  # 语义双阶段合并切片器
    "ParentChildChunker",  # 父子双层切片器
    "MultiRepresentationChunker",  # 多表征切片器
    "DocSummaryChunker",  # Map-Reduce 文档级摘要切片器
    "ContextualRetrievalChunker",  # 上下文检索增强切片器
    "PropositionChunker",  # 原子命题切片器
    "AgenticMetaChunker",  # 智能体元切片器
    "LateChunkingApproximator",  # 延迟切分近似切片器
]
