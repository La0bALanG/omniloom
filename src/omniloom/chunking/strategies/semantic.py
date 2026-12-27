# ==============================================================================
# omniloom/chunking/strategies/semantic.py
# 第三代语义感知切片家族：
#   1) SemanticBreakpointChunker（相邻句余弦距离突变断点切分 + 长度护栏）
#   2) SDPMChunker（Chonkie 双通道语义合并：跨过短暂跑题重连同主题段落）
# ==============================================================================

from __future__ import annotations  # 启用延迟类型注解求值，支持联合类型简写

from collections.abc import Callable  # 声明可注入的向量化回调函数签名
from pathlib import Path  # 支持可选 .env 配置文件路径
from typing import TYPE_CHECKING  # 类型检查期引入协议避免循环依赖

import numpy as np  # 向量归一化、余弦相似度与分位数阈值计算

from omniloom.chunking.base import (  # 导入基类、断句器与模型回调解析工具
    BaseChunker,  # 切片器抽象基类
    TokenCounter,  # 统一 Token 计数器
    parse_governed_markdown,  # 同构治理 Markdown 拆解函数
    resolve_embed_fn,  # 统一按优先级解析 embed_fn / model_client / OmniModelClient
    split_sentences,  # 中英文混合精准断句器
)
from omniloom.chunking.registry import register_chunker  # 导入全局策略注册装饰器
from omniloom.chunking.schema import Chunk, ChunkDocument  # 导入标准数据契约

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

# 定义标准化向量化回调函数类型：输入文本列表，返回 shape=(N, D) 的 float 矩阵
EmbedFn = Callable[[list[str]], np.ndarray]  # 兼容云端 Embedding API 与本地推理引擎的统一接口


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:  # 按行执行安全 L2 归一化辅助函数
    """使用 float64 按行执行 L2 归一化，规避 macOS Accelerate BLAS 虚假浮点警告。"""
    arr = np.asarray(mat, dtype=np.float64)  # 强制升精度至 float64，避免低精度溢出或警告
    if arr.ndim == 1:  # 若输入是一维单条向量
        arr = arr.reshape(1, -1)  # 统一升维为 (1, D) 二维矩阵便于按行处理
    norms = np.linalg.norm(arr, axis=1, keepdims=True)  # 沿特征维度计算每条向量的 L2 范数
    norms = np.where(norms == 0.0, 1.0, norms)  # 防止零向量除零
    return arr / norms  # 返回单位长度归一化后的向量矩阵


def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:  # 计算两条向量余弦相似度的辅助函数
    """计算两条单位向量的余弦相似度（纯逐元素乘加，数值稳定且零警告）。"""
    a = np.asarray(v1, dtype=np.float64)  # 将第一条向量转为 float64 数组
    b = np.asarray(v2, dtype=np.float64)  # 将第二条向量转为 float64 数组
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))  # 计算两条向量模长乘积作为分母
    if denom == 0.0:  # 若任意一方为零向量
        return 0.0  # 直接返回 0.0 避免 NaN
    return float(np.sum(a * b) / denom)  # 用逐元素乘加除以模长乘积得到余弦相似度


def _merge_small_groups(  # 语义切片生产长度护栏函数
    groups: list[list[str]],  # 待平衡的初始语义句组列表
    token_counter: TokenCounter,  # 用于估算各组 Token 长度的计数器
    min_tokens: int,  # 单块允许的最小 Token 下限（防碎片）
    max_tokens: int,  # 单块允许的最大 Token 上限（防超窗）
) -> list[list[str]]:  # 返回经过碎片合并与超长拆分的平衡句组列表
    """生产长度护栏：防止纯语义切分产出 15 Token 碎渣块，也防止单块超预算撑爆上下文。"""
    if not groups:  # 输入为空时直接返回空列表
        return []  # 提前结束避免后续索引越界

    # 阶段 1：将过短的碎片组向前或向后安全合并
    guarded: list[list[str]] = []  # 存放完成碎片吸收后的中间语义组
    for grp in groups:  # 顺序遍历每一个初始语义句组
        grp_text = "\n".join(grp)  # 将当前组内句子拼接为待计费文本
        if guarded:  # 若已有前序语义组可尝试合并
            prev_text = "\n".join(guarded[-1])  # 拼接前一个语义组的全文
            prev_tok = token_counter.count(prev_text)  # 统计前一组 Token 数
            cur_tok = token_counter.count(grp_text)  # 统计当前组 Token 数
            # 若上一块或当前块过短，且合并后不超 max_tokens，则执行合并消除碎片
            if (prev_tok < min_tokens or cur_tok < min_tokens) and (prev_tok + cur_tok <= max_tokens):  # 满足碎片合并条件且不越预算上限
                guarded[-1].extend(grp)  # 将当前组句子并入前一个语义组尾部
                continue  # 本组已合并，直接处理下一组
        guarded.append(list(grp))  # 拷贝保留为独立语义组

    # 阶段 2：若某个语义组过长，则按句子边界安全截断至 max_tokens 以内
    final_groups: list[list[str]] = []  # 存放满足上下限护栏的最终语义组
    for grp in guarded:  # 遍历阶段 1 输出的语义组
        buf: list[str] = []  # 当前正在累积的句子缓冲区
        for sent in grp:  # 逐句装填以保证绝不在句中硬截断
            cand = "\n".join(buf + [sent])  # 预拼接加入当前句后的候选文本
            if buf and token_counter.count(cand) > max_tokens:  # 若加入后超上限且缓冲区非空
                final_groups.append(buf)  # 将已满缓冲区定型输出为一个切片组
                buf = [sent]  # 用当前句开启新的缓冲区
            else:  # 仍在长度预算内或缓冲区为空
                buf.append(sent)  # 将当前句追加进缓冲区
        if buf:  # 处理组尾剩余的未刷新句子
            final_groups.append(buf)  # 收尾落入最终列表

    return final_groups  # 返回既无碎片也不超窗的最终句组


@register_chunker("semantic_breakpoint")  # 将语义断点切分器热注册至 SDK 注册中心
class SemanticBreakpointChunker(BaseChunker):  # 基于相邻句余弦距离突变的语义切片器
    """语义断点切片器：计算相邻句上下文窗口的余弦距离，在高于分位数阈值的语义陡变处落刀。"""

    strategy_name = "semantic_breakpoint"  # 策略注册唯一名称
    strategy_family = "semantic"  # 归属第三代语义感知家族
    description = "基于 Embedding 相邻句余弦距离突变检测切分，内置最小/最大 Token 护栏防碎片化"  # 策略简介元数据

    def __init__(  # 初始化语义断点切分器参数
        self,
        embed_fn: EmbedFn | None = None,  # 外部注入的向量化回调函数
        breakpoint_percentile: float = 78.0,  # 触发主题切分的余弦距离分位数阈值
        buffer_size: int = 1,  # 左右上下文平滑缓冲句数
        min_tokens: int = 45,  # 防止过碎微块的最小 Token 护栏
        max_tokens: int = 260,  # 防止语义粘连的最大 Token 上限
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（OmniModelClient 或自定义实现）
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及 Token 计数器
        self.model_client = model_client  # 保存可选统一模型客户端
        self._env_file = env_file  # 延迟加载默认模型客户端时使用的配置路径
        self.embed_fn = resolve_embed_fn(embed_fn, model_client)  # 优先外部回调，其次绑定 model_client.embed_texts
        self.breakpoint_percentile = breakpoint_percentile  # 距离突变分位数阈值（如 P78）
        self.buffer_size = max(0, buffer_size)  # 句向量平滑缓冲窗大小（左右各借用几句降噪）
        self.min_tokens = min_tokens  # 防止语义碎渣的最小 Token 护栏
        self.max_tokens = max_tokens  # 防止语义粘连的最大 Token 上限

    def _get_embed_fn(self) -> EmbedFn:  # 运行时获取生效的向量化回调（支持懒加载 OmniModelClient）
        if self.embed_fn is None:
            self.embed_fn = resolve_embed_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.embed_fn is not None
        return self.embed_fn

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 执行单文档语义断点切分的核心实现
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 YAML Frontmatter 提取纯净正文
        sentences = split_sentences(body)  # 将正文切分为有序句子列表
        if not sentences:  # 空文档直接返回空切片列表
            return []  # 无有效句子可切分
        if len(sentences) == 1:  # 仅含单句时无需调用 Embedding API 计算相邻距离
            return [  # 直接封装为单个语义切片返回
                self.build_chunk(  # 构造标准化 Chunk 对象
                    doc=doc,  # 绑定源文档元信息
                    chunk_index=0,  # 唯一切片序号为 0
                    index_text=sentences[0],  # 索引文本即为该单句
                    display_text=sentences[0],  # 展示文本即为该单句
                    block_types=["semantic"],  # 标记块类型为语义切片
                )
            ]

        embed_fn = self._get_embed_fn()  # 解析或按需懒加载 Embedding 回调

        # 1. 为每一句构造左右 buffer_size 平滑窗口文本，降低单句指代词带来的向量抖动
        combined_windows: list[str] = []  # 存放带上下文平滑窗的待编码文本列表
        n = len(sentences)  # 记录总句数便于边界裁剪
        for i in range(n):  # 遍历每一句构造局部上下文滑窗
            left = max(0, i - self.buffer_size)  # 计算窗口左边界并截断于 0
            right = min(n, i + self.buffer_size + 1)  # 计算窗口右边界（开区间）并截断于 n
            combined_windows.append(" ".join(sentences[left:right]))  # 拼接前后邻句形成抗噪窗口文本

        # 2. 批量编码全部平滑句窗口并做 L2 归一化
        embeddings = _l2_normalize_rows(embed_fn(combined_windows))  # 一次批量向量化并统一归一化为单位向量

        # 3. 计算相邻两句的余弦距离 d_i = 1 - cos(e_i, e_{i+1})
        distances = [1.0 - _cosine_sim(embeddings[i], embeddings[i + 1]) for i in range(n - 1)]  # 构造长度为 n-1 的相邻句距离序列
        threshold = float(np.percentile(distances, self.breakpoint_percentile))  # 动态分位阈值

        # 4. 在距离 >= 阈值处切分语义组
        raw_groups: list[list[str]] = [[sentences[0]]]  # 以首句初始化第一个语义组
        breakpoint_scores: list[float] = []  # 记录所有触发断点的余弦距离值供观测审计
        for i, dist in enumerate(distances):  # 遍历每一处相邻句间隔
            if dist >= threshold and dist > 0.0:  # 距离达到突变分位且严格大于 0 时判定语义切换
                raw_groups.append([sentences[i + 1]])  # 发现主题切换，开启新语义块
                breakpoint_scores.append(round(dist, 4))  # 记录该处突变分值（保留 4 位小数）
            else:  # 相邻两句主题连贯
                raw_groups[-1].append(sentences[i + 1])  # 语义连贯，并入当前块

        # 5. 应用长度护栏消除过碎微块与超长粘连块
        balanced_groups = _merge_small_groups(  # 执行碎片合并与超长截断双阶段护栏
            groups=raw_groups,  # 传入原始语义断点分组
            token_counter=self.token_counter,  # 传入实例 Token 计数器
            min_tokens=self.min_tokens,  # 传入最小 Token 护栏
            max_tokens=self.max_tokens,  # 传入最大 Token 护栏
        )

        return [  # 将全部平衡语义组组装为标准 Chunk 列表返回
            self.build_chunk(  # 逐块封装标准数据结构
                doc=doc,  # 绑定源文档对象
                chunk_index=idx,  # 写入顺序切片下标
                index_text="\n".join(grp),  # 用换行拼回索引文本
                display_text="\n".join(grp),  # 展示文本保持与正文一致
                block_types=["semantic_breakpoint"],  # 标记为语义断点切片类型
                extra={  # 附带语义切分诊断元数据便于调参分析
                    "sentence_count": len(grp),  # 本切片包含的句子数
                    "distance_threshold": round(threshold, 4),  # 本次动态计算的距离阈值
                    "detected_breakpoints": len(breakpoint_scores),  # 文档内检测到的突变断点总数
                },
            )
            for idx, grp in enumerate(balanced_groups)  # 遍历所有最终平衡句组
        ]


@register_chunker("sdpm")  # 将双通道语义合并策略热注册至注册中心
class SDPMChunker(BaseChunker):  # Semantic Double-Pass Merge 双通道语义合并切片器
    """双通道语义合并切片器（灵感源自 Chonkie SDPMChunker）：先邻近聚类，再跨窗合并同主题段落。"""

    strategy_name = "sdpm"  # 策略注册唯一名称
    strategy_family = "semantic"  # 归属第三代语义感知家族
    description = "Semantic Double-Pass Merge：首轮按相似度聚句，次轮按跳跃窗口重连跨插叙的同主题语义块"  # 策略简介元数据

    def __init__(  # 初始化双通道语义合并切片器参数
        self,
        embed_fn: EmbedFn | None = None,  # 外部注入的向量化回调函数
        similarity_threshold: float = 0.62,  # Pass 1 相邻句初始聚类余弦相似度阈值
        merge_threshold: float = 0.68,  # Pass 2 跨跳跃窗口同主题合并质心相似度阈值
        skip_window: int = 2,  # Pass 2 向前跨越插叙块的最大探查步数
        min_tokens: int = 45,  # 最小 Token 碎片护栏
        max_tokens: int = 280,  # 最大 Token 长度上限护栏
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化基类与 Token 计数器
        self.model_client = model_client  # 保存可选统一模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.embed_fn = resolve_embed_fn(embed_fn, model_client)  # 解析向量化函数
        self.similarity_threshold = similarity_threshold  # 第一通道相邻句合并相似度阈值
        self.merge_threshold = merge_threshold  # 第二通道跨窗块质心合并阈值
        self.skip_window = max(1, skip_window)  # 第二通道向前探查的最大跨块步数
        self.min_tokens = min_tokens  # 记录单块最小 Token 下限
        self.max_tokens = max_tokens  # 记录单块最大 Token 上限

    def _get_embed_fn(self) -> EmbedFn:  # 运行时获取生效的向量化回调（支持懒加载 OmniModelClient）
        if self.embed_fn is None:
            self.embed_fn = resolve_embed_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.embed_fn is not None
        return self.embed_fn

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 执行双通道语义合并切片的核心流程
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 Frontmatter 获取干净正文
        sentences = split_sentences(body)  # 切分为有序句子列表
        if not sentences:  # 空正文直接返回空列表
            return []  # 无内容可切分
        if len(sentences) == 1:  # 单句文档直接封装返回，省去 Embedding 调用
            return [  # 组装唯一切片对象
                self.build_chunk(  # 构造标准化 Chunk
                    doc=doc,  # 绑定源文档
                    chunk_index=0,  # 切片索引 0
                    index_text=sentences[0],  # 索引文本为单句原文
                    display_text=sentences[0],  # 展示文本为单句原文
                    block_types=["sdpm"],  # 标记块类型为 sdpm
                )
            ]

        embed_fn = self._get_embed_fn()  # 解析或按需懒加载 Embedding 回调

        # 一次性批量计算所有句向量，双通道全程复用，避免重复调用 Embedding API
        sent_vecs = _l2_normalize_rows(embed_fn(sentences))  # 批量编码全部句子并按行 L2 归一化

        # ---------------- Pass 1：相邻句相似度初始分组 ----------------
        pass1_groups: list[list[int]] = [[0]]  # 保存每组包含的句子下标列表
        for idx in range(1, len(sentences)):  # 从第 2 句起依次与前一句比对相似度
            sim = _cosine_sim(sent_vecs[idx - 1], sent_vecs[idx])  # 计算当前句与紧邻前一句的余弦相似度
            cur_text = "\n".join(sentences[j] for j in pass1_groups[-1] + [idx])  # 预拼合并后文本用于长度检查
            if sim >= self.similarity_threshold and self.token_counter.count(cur_text) <= self.max_tokens:  # 语义相近且不超预算
                pass1_groups[-1].append(idx)  # 语义相近且在预算内，继续扩展当前组
            else:  # 语义发生偏离或将超出长度上限
                pass1_groups.append([idx])  # 开启新组

        # ---------------- Pass 2：Skip-Window 跨插叙同主题二次合并 ----------------
        def group_centroid(indices: list[int]) -> np.ndarray:  # 计算给定句下标组的归一化语义质心
            """计算一个句子组的 L2 归一化语义质心向量。"""
            mean_v = np.mean(sent_vecs[indices], axis=0)  # 对组内所有句向量逐维求均值
            norm = float(np.linalg.norm(mean_v))  # 计算均值向量的 L2 模长
            return mean_v / norm if norm > 0 else mean_v  # 归一化为单位质心向量（防零除）

        merged_indices: list[list[int]] = []  # 存放 Pass 2 重连后的句子下标组
        skip_merges_count = 0  # 统计第二通道成功触发跨窗合并的次数
        i = 0  # Pass 2 游标指针，指向当前待探查的 Pass 1 分组
        while i < len(pass1_groups):  # 遍历所有初始语义组
            cur_idxs = list(pass1_groups[i])  # 拷贝当前组的句子下标列表
            cur_vec = group_centroid(cur_idxs)  # 计算当前组的单位语义质心向量
            best_jump = 0  # 记录在 skip_window 内命中的最远同主题跳跃步长

            # 在 [1, skip_window] 范围内探查后方是否存在同主题块（典型场景：A->简短插叙B->回到主题A）
            for jump in range(1, self.skip_window + 1):  # 依次向前探查 1..skip_window 步后的分组
                target_pos = i + jump  # 计算候选目标组的位置下标
                if target_pos >= len(pass1_groups):  # 越过末尾时终止探查
                    break  # 已无更多后续分组可合并
                span_idxs: list[int] = []  # 汇总从当前组到目标组之间全部连续句子下标
                for k in range(i, target_pos + 1):  # 连续跨过中间插叙组以保持原文顺序不打乱
                    span_idxs.extend(pass1_groups[k])  # 收集跨度内所有句子下标
                span_text = "\n".join(sentences[j] for j in span_idxs)  # 拼接整段连续跨度文本
                if self.token_counter.count(span_text) > self.max_tokens:  # 若吞并后超出单块预算上限
                    break  # 超出单块预算则不再继续向右吞并
                target_vec = group_centroid(pass1_groups[target_pos])  # 计算候选目标组的单位质心向量
                if _cosine_sim(cur_vec, target_vec) >= self.merge_threshold:  # 若与当前组主题高度一致
                    best_jump = jump  # 记录最远可重连的同主题块位置

            if best_jump > 0:  # 若在跳跃窗口内发现了可重连的同主题块
                combined: list[int] = []  # 构造连续合并后的下标序列
                for k in range(i, i + best_jump + 1):  # 将当前组、插叙组与目标组一并合并
                    combined.extend(pass1_groups[k])  # 顺序追加下标保持原文语义流完整
                merged_indices.append(combined)  # 写入第二通道合并结果
                skip_merges_count += 1  # 累加跨窗合并触发次数指标
                i += best_jump + 1  # 游标直接越过已吞并的全部后续组
            else:  # 未发现可重连的同主题后续块
                merged_indices.append(cur_idxs)  # 保留当前组独立输出
                i += 1  # 游标前进一步处理下一组

        # 将下标组还原为文本组并套用统一长度护栏
        text_groups = [[sentences[j] for j in idxs] for idxs in merged_indices]  # 根据下标索引还原句子文本列表
        balanced_groups = _merge_small_groups(  # 统一执行最小/最大 Token 生产护栏
            groups=text_groups,  # 传入 Pass 2 输出的文本句组
            token_counter=self.token_counter,  # 传入实例 Token 计数器
            min_tokens=self.min_tokens,  # 传入最小长度下限
            max_tokens=self.max_tokens,  # 传入最大长度上限
        )

        return [  # 组装全部标准 Chunk 返回
            self.build_chunk(  # 逐块构建数据契约对象
                doc=doc,  # 绑定源文档对象
                chunk_index=idx,  # 写入顺序编号
                index_text="\n".join(grp),  # 拼接索引文本
                display_text="\n".join(grp),  # 拼接展示文本
                block_types=["sdpm"],  # 标记为 sdpm 切片类型
                extra={  # 附带双通道聚类与跨窗合并观测统计
                    "pass1_groups": len(pass1_groups),  # 第一通道产出的初始组数
                    "pass2_skip_merges": skip_merges_count,  # 第二通道触发的跨窗重连次数
                    "sentence_count": len(grp),  # 当前切片包含的句子数
                },
            )
            for idx, grp in enumerate(balanced_groups)  # 遍历所有最终平衡句组
        ]
