# ==============================================================================
# omniloom/chunking/multi_index.py
# P2 生产级多索引异构切分路由编排器（借鉴 ApeRAG Vector + FullText + Graph + Summary + Vision 协同架构）
# 同一份 OmniLoom 同构治理 Markdown / content_list.json 一次解析，按检索通道特性差异化产出四套切片视图：
#   1) vector_bm25_chunks : IRRechunker 精细切片（Vector 与 BM25/ES 严格 1:1 chunk_id 对齐，衔接混合 RRF 检索）
#   2) graph_chunks       : 1024-Token 大窗口切片（保证实体三元组主谓宾不被短窗截断，衔接 GraphRAG）
#   3) doc_summary_chunk  : Map-Reduce 文档级宏观摘要切片（专解跨章节总结提问）
#   4) vision_assets      : 内容寻址视觉资产旁路记录（不经纯文本拆散，直接衔接多模态检索索引）
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import re  # 从纯 Markdown 文档兜底提取图片引用
from pathlib import Path  # 支持直接传入本地 .md 或 .content_list.json 路径
from typing import TYPE_CHECKING, Any  # 通用类型标注

from omniloom.chunking.base import TokenCounter, resolve_llm_fn  # 共享带记忆化缓存的 Token 计数器与 LLM 回调解析
from omniloom.chunking.schema import ChunkDocument, MultiIndexResult  # 导入文档契约与多索引输出结果模型
from omniloom.chunking.strategies.hierarchical import DocSummaryChunker, LLMTextFn  # 导入 Map-Reduce 文档级摘要切分器
from omniloom.chunking.strategies.ir_rechunker import VISUAL_BLOCK_TYPES, IRRechunker  # 导入旗舰结构化 IR 切片器
from omniloom.chunking.strategies.rule_based import (
    RecursiveCharChunker,  # 导入 11 级引号感知大窗切分器（GraphRAG 通道）
)

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

# 匹配 Markdown 图片链接 ![alt](uri)
_IMG_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


class MultiIndexChunkRouter:  # 借鉴 ApeRAG 多索引协同理念：按索引目标差异化切分同一份治理文档
    """企业级多索引异构切分路由编排器：一份治理资产一次路由，同步输出四通道切片视图。"""

    def __init__(  # 初始化四通道差异化切片粒度参数
        self,  # 当前路由器实例
        vector_max_tokens: int = 260,  # 通道 1（Vector + BM25/ES 1:1 对齐）的精细切片上限
        graph_max_tokens: int = 1024,  # 通道 2（GraphRAG 实体关系抽取）的大窗口上限（对齐 ApeRAG LightRAG 1024）
        graph_overlap_tokens: int = 128,  # 通道 2 相邻大窗重叠 Token 数（对齐 ApeRAG LightRAG 128）
        llm_fn: LLMTextFn | None = None,  # 可选 LLM 回调供通道 3（Map-Reduce 文档级摘要）使用
        enable_doc_summary: bool = True,  # 是否同步生成文档级宏观摘要通道
        reference_mode: str = "isolate",  # 通道 1 的参考文献分流模式（默认 isolate 隔离防召回污染）
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
    ) -> None:  # 构造函数无返回值
        self.token_counter = token_counter or TokenCounter()  # 所有通道共享同一份记忆化计数缓存
        self.vector_max_tokens = vector_max_tokens  # Vector/BM25 通道粒度
        self.graph_max_tokens = graph_max_tokens  # GraphRAG 大窗粒度
        self.graph_overlap_tokens = graph_overlap_tokens  # GraphRAG 大窗重叠
        self.model_client = model_client  # 可选模型客户端
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 文档摘要通道回调
        self.enable_doc_summary = enable_doc_summary  # 文档摘要开关
        self.reference_mode = reference_mode  # 参考文献隔离策略

    @staticmethod  # 从 content_list 与 Markdown 正文中抽取去重的视觉资产旁路清单
    def extract_vision_assets(doc: ChunkDocument) -> list[dict[str, Any]]:  # 提取对接 多模态检索索引的视觉资产记录
        """旁路提取全部图片/图表资产记录（携带 asset_uri、img_path、VLM 摘要、页码与 PDF bbox）。"""
        assets: list[dict[str, Any]] = []  # 存放去重后的视觉资产字典列表
        seen_keys: set[str] = set()  # 基于 asset_uri 或 img_path 执行保序去重

        # 1. 优先从结构化 content_list.json 提取带精确 PDF bbox 与 VLM 描述的视觉资产
        for blk in doc.content_list:  # 遍历全部结构化 IR 块
            btype = (blk.block_type or "").lower()  # 规范化块类型
            if btype in VISUAL_BLOCK_TYPES or blk.asset_uri or blk.img_path:  # 识别视觉块或带图片附件的表格块
                key = blk.asset_uri or blk.img_path or blk.block_id  # 选择去重主键
                if not key or key in seen_keys:  # 跳过空键与重复项
                    continue  # 处理下一块
                seen_keys.add(key)  # 登记已收录
                assets.append(  # 构造标准化视觉资产旁路记录（对齐 ApeRAG AssetBinPart）
                    {
                        "doc_id": doc.doc_id,  # 归属源文档 ID
                        "source_name": doc.source_name,  # 源文件名
                        "block_id": blk.block_id,  # 上游 IR 块编号
                        "block_type": btype,  # 视觉类型（image / chart / table）
                        "asset_uri": blk.asset_uri,  # 内容寻址 URI（asset://<md5>）
                        "img_path": blk.img_path,  # 本地相对裁剪图路径
                        "page_num": blk.page_num,  # 1-based 来源页码
                        "pdf_source_map": blk.pdf_source_map,  # 原 PDF 物理坐标框
                        "section_path": blk.section_path,  # 所属章节路径
                        "vlm_description": str(blk.metadata.get("vlm_description") or blk.metadata.get("caption") or "").strip(),  # 伴生 VLM 摘要
                    }
                )

        # 2. 兜底扫描 Markdown 正文中内嵌但未出现在 content_list 中的图片链接
        for alt, uri in _IMG_REF_RE.findall(doc.content or ""):  # 正则扫描 ![alt](uri)
            clean_uri = uri.strip()  # 清理首尾空白
            if not clean_uri or clean_uri in seen_keys:  # 已收录或为空则跳过
                continue  # 继续下一条
            seen_keys.add(clean_uri)  # 登记已收录
            assets.append(  # 追加 Markdown 兜底视觉资产记录
                {
                    "doc_id": doc.doc_id,  # 源文档 ID
                    "source_name": doc.source_name,  # 源文件名
                    "block_id": f"md_img_{len(assets):03d}",  # 自动生成顺序块编号
                    "block_type": "image",  # 归类为图片资产
                    "asset_uri": clean_uri if clean_uri.startswith("asset://") else None,  # 识别内容寻址协议
                    "img_path": clean_uri,  # 记录图片路径
                    "page_num": None,  # 纯 Markdown 无页码
                    "pdf_source_map": [],  # 纯 Markdown 无 PDF 坐标
                    "section_path": "",  # 占位章节路径
                    "vlm_description": alt.strip(),  # 以 alt 文本作为轻量描述
                }
            )
        return assets  # 返回完整去重视觉资产旁路清单

    def route(self, doc_or_path: ChunkDocument | str | Path) -> MultiIndexResult:  # 一次编排产出全部四通道索引切片视图
        """输入同构 Markdown 路径、content_list 路径或 ChunkDocument，同步产出四通道多索引视图。"""
        if isinstance(doc_or_path, Path):  # 传入 Path 对象时自动配对加载伴生 content_list.json
            doc = ChunkDocument.from_file(doc_or_path)  # 自动加载双轨资产
        elif isinstance(doc_or_path, str) and len(doc_or_path) < 512 and Path(doc_or_path).is_file():  # 字符串指向真实本地文件时按文件加载
            doc = ChunkDocument.from_file(doc_or_path)  # 自动配对加载
        else:  # 其余按 ChunkDocument 或纯 Markdown 正文处理
            doc = IRRechunker(token_counter=self.token_counter).normalize_document(doc_or_path)  # 标准化文档并吸收 Frontmatter 标签

        # 通道 1：Vector + FullText(BM25/ES) 1:1 严格对齐的旗舰 IR 精细切片
        vec_chunker = IRRechunker(  # 实例化旗舰 IR 切片器
            max_tokens=self.vector_max_tokens,  # 精细检索粒度
            inject_hierarchy=True,  # 注入 > Hierarchy + > Labels 双前缀
            reference_mode=self.reference_mode,  # 按配置隔离或过滤参考文献
            token_counter=self.token_counter,  # 共享缓存计数器
        )
        vector_bm25_chunks = vec_chunker.chunk(doc)  # 生成 Vector 与 BM25 共享主键的精细切片

        # 通道 2：GraphRAG 大窗口切片（1024 tokens / overlap 128，尽量完整涵盖实体关系上下文）
        # 优先仅基于非噪声主体文本切分，避免参考文献刷屏实体图谱
        body_for_graph = "\n\n".join(  # 拼装剔除参考文献与目录后的主体正文用于图谱实体抽取
            c.display_text for c in vector_bm25_chunks if c.metadata.chunk_role == "standard"  # 仅取标准正文切片
        ) or doc.content  # 若全为非标准角色则回退原文
        graph_chunker = RecursiveCharChunker(  # 使用 11 级引号感知 + 二分查找重叠切分大窗口
            max_tokens=self.graph_max_tokens,  # 1024 Token 大窗口保留完整跨句三元组关系
            overlap_tokens=self.graph_overlap_tokens,  # 128 Token 重叠衔接跨窗实体指代
            token_counter=self.token_counter,  # 共享计数器
        )
        graph_doc = doc.model_copy(update={"content": body_for_graph})  # 构造降噪后的图谱切分输入文档
        graph_chunks = graph_chunker.chunk(graph_doc)  # 生成 GraphRAG 大窗口切片
        for gc in graph_chunks:  # 显式标记所属通道角色为 graph_window
            gc.metadata.chunk_role = "graph_window"  # 区分于精细向量切片

        # 通道 3：文档级宏观摘要切片（Map-Reduce）
        doc_summary_chunk = None  # 初始化宏观摘要切片占位
        if self.enable_doc_summary:  # 开启文档级摘要通道时生成
            sum_chunker = DocSummaryChunker(  # 实例化 Map-Reduce 文档摘要切分器
                llm_fn=self.llm_fn,  # 传入 LLM 回调（None 时自动启用离线确定性抽提）
                allow_extractive_fallback=True,  # 保障离线无网环境也可稳定生成
                token_counter=self.token_counter,  # 共享计数器
            )
            doc_summary_chunk = sum_chunker.chunk_with_summary(doc).doc_summary  # 仅提取全局宏观摘要块

        # 通道 4：视觉资产旁路提取（无缝对接 多模态检索多模态 RAG）
        vision_assets = self.extract_vision_assets(doc)  # 提取带 asset_uri 与 PDF bbox 的视觉清单

        return MultiIndexResult(  # 汇总返回四通道多索引视图
            doc_id=doc.doc_id,  # 源文档主键
            source_name=doc.source_name,  # 源文件名
            vector_bm25_chunks=vector_bm25_chunks,  # 通道 1：Vector/BM25 对齐切片
            graph_chunks=graph_chunks,  # 通道 2：GraphRAG 大窗切片
            doc_summary_chunk=doc_summary_chunk,  # 通道 3：文档级宏观摘要切片
            vision_assets=vision_assets,  # 通道 4：视觉资产旁路清单
        )
