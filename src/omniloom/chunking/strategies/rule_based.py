# ==============================================================================
# omniloom/chunking/strategies/rule_based.py
# 第一代规则基线切片家族（v0.3.0 融合 ApeRAG SimpleSemanticSplitter）：
#   - SimpleSemanticTextSplitter：11 级中英引号边界感知切分 + 右半区二分查找收敛重叠
#   - FixedTokenChunker / RecursiveCharChunker / SentenceWindowChunker
# ==============================================================================

from __future__ import annotations  # 启用延迟类型注解求值，支持联合类型简写

from omniloom.chunking.base import (  # 导入基类、Token 计数器与辅助清洗/断句工具
    BaseChunker,  # 所有切片策略的统一抽象基类
    TokenCounter,  # 精确统计与编解码 Token 的工具类
    parse_governed_markdown,  # 拆解 OmniLoom 治理 Markdown 的 Frontmatter 与正文
    split_sentences,  # 中英双语安全断句函数
    strip_rag_comments,  # 清除 <!-- rag:* --> 治理注释标记
)
from omniloom.chunking.registry import register_chunker  # 导入全局策略注册装饰器
from omniloom.chunking.schema import Chunk, ChunkDocument  # 导入标准切片与文档契约模型


class SimpleSemanticTextSplitter:  # 借鉴 ApeRAG chunking.py：11 级引号边界感知 + 二分查找收敛重叠切分内核
    """生产级中英双语递归文本切分内核：11 级引号/括号边界感知 + 右半区 O(log L) 二分查找精确重叠。"""

    # 借鉴 ApeRAG LEVELED_SEPARATORS：把带闭合引号的句末标点排在裸句号前，避免把右引号切到下一片开头
    LEVELED_SEPARATORS: tuple[tuple[str, ...], ...] = (  # 从对语义破坏最小到破坏最大的 11 级分层分隔符组
        ("\n\n",),  # Level 0：自然段双换行边界（最优先保留完整段落）
        ("\n",),  # Level 1：单行换行边界
        ("。”", "！”", "？”", "。」", "！」", "？」"),  # Level 2：中文句末 + 闭引号（杜绝孤立右引号残留在下片开头）
        ('."', '!"', '?"'),  # Level 3：英文句末 + 闭引号
        ("。", "！", "？"),  # Level 4：中文句末终结标点
        (". ", "! ", "? ", ".", "!", "?"),  # Level 5：英文句末标点（优先匹配后跟空格的句末）
        ("；", "，", "、"),  # Level 6：中文分句与并列标点
        ("; ", ", ", ";", ","),  # Level 7：英文分号与逗号
        ("》", "）", "】", "」", "’", "”"),  # Level 8：中文闭括号与书名号边界
        (">", ")", "]", "}", "'", '"'),  # Level 9：英文闭括号与引号边界
        (" ", "\t"),  # Level 10：词间空白字符（最后语义边界，再往下进入字符二分兜底）
    )

    def __init__(  # 初始化切分内核与 Token 计数器
        self,  # 当前内核实例
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器（复用记忆化缓存）
        leveled_separators: tuple[tuple[str, ...], ...] | None = None,  # 可选自定义分层分隔符组
    ) -> None:  # 构造函数无返回值
        self.token_counter = token_counter or TokenCounter()  # 未传入时创建默认计数器
        self.leveled_separators = leveled_separators if leveled_separators is not None else self.LEVELED_SEPARATORS  # 确定最终生效的分层分隔符

    def _fit(self, text: str, chunk_size: int) -> bool:  # 判断给定字符串是否在单片 Token 预算内
        """检测片段 Token 数是否不超过上限（复用 TokenCounter 记忆化缓存）。"""
        return self.token_counter.count(text) <= chunk_size  # 返回是否满足预算约束

    def cut_right_side(self, text: str, overlap_tokens: int) -> str:  # 借鉴 ApeRAG _cut_right_side：O(log L) 二分查找右侧精确重叠尾
        """使用二分查找在 O(log L) 次分词调用内，从 text 尾部精确截取不超过 overlap_tokens 的后缀。"""
        if overlap_tokens <= 0 or not text:  # 关闭重叠或空串直接返回空串
            return ""  # 无需重叠上下文
        if self._fit(text, overlap_tokens):  # 整段已不超重叠预算时直接整段返回
            return text  # 避免无意义二分
        if len(text) <= 1:  # 单字符仍超预算时安全返回空串防死循环
            return ""  # 兜底终止
        left = 0  # 二分左边界（包含）
        right = len(text)  # 二分右边界（对应空后缀）
        while left < right:  # 寻找满足 token(text[mid:]) <= overlap_tokens 的最小起点下标
            mid = (left + right) // 2  # 取当前搜索区间中点
            if self._fit(text[mid:], overlap_tokens):  # 右半后缀符合重叠预算，尝试向左扩展保留更多重叠上下文
                right = mid  # 收紧右边界保留更长后缀
            else:  # 右半后缀仍超重叠预算，向右收缩缩短后缀
                left = mid + 1  # 收紧左边界
        return text[left:]  # 返回精确贴近 overlap_tokens 上限的右侧重叠文本

    def split(self, text: str, chunk_size: int, chunk_overlap: int = 0) -> list[str]:  # 对外主入口：按 11 级分隔符与二分重叠切分长文本
        """将超长文本按 11 级引号感知分隔符切分、贪心合并，并在相邻片间注入精确 Token 重叠。"""
        cleaned = (text or "").strip()  # 去除首尾多余空白
        if not cleaned:  # 空文本直接返回空列表
            return []  # 避免产出空白片段
        if self._fit(cleaned, chunk_size):  # 全文已在预算内时无需切分
            return [cleaned]  # 原样作为单元素列表返回

        raw_pieces = self._recursive_split(cleaned, chunk_size, chunk_overlap, 0)  # 执行多级语义分隔符递归拆分与局部合并
        # 若未触发字符级硬切，统一在相邻分片之间通过二分查找精确回填 chunk_overlap 上下文
        if chunk_overlap <= 0 or len(raw_pieces) <= 1:  # 无重叠需求或仅 1 片时直接清理空白返回
            return [p.strip() for p in raw_pieces if p.strip()]  # 过滤空片返回

        overlapped: list[str] = [raw_pieces[0].strip()]  # 首片无需前导重叠，直接入列
        for piece in raw_pieces[1:]:  # 从第 2 片起尝试从前片右半区精确借取重叠后缀
            p_clean = piece.strip()  # 清理当前片首尾空白
            if not p_clean:  # 跳过空白片
                continue  # 处理下一片
            prev_text = overlapped[-1]  # 读取前一片正文
            # 若本片本身已经带有来自字符二分兜底的重叠前缀，则避免重复叠加
            avail_budget = max(0, chunk_size - self.token_counter.count(p_clean))  # 计算当前片尚可容纳的重叠预算上限
            eff_overlap = min(chunk_overlap, avail_budget)  # 重叠量受配置上限与当前片剩余容量双重约束
            if eff_overlap > 0 and len(prev_text) > 1:  # 存在合法重叠空间时执行右半区二分截取
                mid = max(1, len(prev_text) // 2)  # 仅取前片右半区，杜绝与整片重复
                tail = self.cut_right_side(prev_text[mid:], eff_overlap).strip()  # O(log L) 精确截取尾部重叠串
                if tail and not p_clean.startswith(tail):  # 避免与当前片开头内容重复拼接
                    cand = f"{tail} {p_clean}" if (tail[-1].isascii() and p_clean[0].isascii()) else f"{tail}{p_clean}"  # 英文边界补空格，中文无缝衔接
                    if self._fit(cand, chunk_size):  # 复核拼入重叠后不越单片上限
                        p_clean = cand  # 采用带重叠的新切片正文
            overlapped.append(p_clean)  # 收录本片
        return overlapped  # 返回最终切片列表

    def _recursive_split(self, text: str, chunk_size: int, chunk_overlap: int, level: int) -> list[str]:  # 内部逐级下探递归拆分引擎
        """递归按第 level 级分隔符拆分，耗尽后使用保证收敛的字符二分 + 右半区重叠兜底。"""
        if not text:  # 空串终止递归
            return []  # 返回空列表
        if len(text) <= 1 or self._fit(text, chunk_size):  # 单字符或已在预算内时直接作为叶子返回
            return [text]  # 命中递归基条件

        # 全部 11 级分隔符耗尽后（如超长 Base64/无空格日志/超长哈希），进入收敛字符二分兜底
        if level >= len(self.leveled_separators):  # 已越过最细一级分隔符
            p = len(text) // 2  # 从字符串正中一分为二
            left = self._recursive_split(text[:p], chunk_size, chunk_overlap, level + 1)  # 递归切分左半段
            overlap = ""  # 初始化右半段借用的重叠前缀
            if chunk_overlap > 0:  # 启用重叠时仅从左半段的右半区截取，保证 overlap != text[:p] 必然收敛
                mid = p // 2  # 严格限定右半区起点（ApeRAG 收敛性核心证明条件）
                if mid > 0:  # 防止极短文本退化
                    overlap = self.cut_right_side(text[:p][mid:], chunk_overlap)  # 二分查找精确重叠后缀
            right = self._recursive_split(overlap + text[p:], chunk_size, chunk_overlap, level + 1)  # 递归切分带重叠前缀的右半段
            return left + right  # 合并左右两侧拆分结果

        # 按当前 level 组内的所有等价分隔符依次拆分，并把标点保留在左片段尾部
        chunks = [text]  # 初始化当前层级待拆队列
        for sep in self.leveled_separators[level]:  # 遍历同级全部候选分隔符（如 。” / ！” / ？”）
            new_chunks: list[str] = []  # 存放本轮按 sep 拆分后的结果
            for chunk in chunks:  # 逐个片段按当前分隔符切开
                if sep not in chunk:  # 未命中该分隔符时原样透传
                    new_chunks.append(chunk)  # 保留原片段
                    continue  # 检查下一片段
                parts = chunk.split(sep)  # 按分隔符拆分
                new_chunks.extend([part + sep for part in parts[:-1]])  # 将分隔符回贴至左片段末尾，保护标点与引号闭合
                if parts[-1]:  # 末尾残余子串非空时追加
                    new_chunks.append(parts[-1])  # 追加末尾片段
            chunks = new_chunks  # 更新为本轮细分后的队列

        # 对仍然超出 chunk_size 的单段继续下探下一级分隔符
        refined: list[str] = []  # 收集所有满足单段预算的叶子片段
        for chunk in chunks:  # 检查每一段长度
            if self._fit(chunk, chunk_size):  # 已在预算内无需继续下探
                refined.append(chunk)  # 直接收入结果
            else:  # 依然超预算，向 level+1 更细分隔符下探
                refined.extend(self._recursive_split(chunk, chunk_size, chunk_overlap, level + 1))  # 递归细分

        # 将相邻细碎片段贪心合并回尽可能接近 chunk_size 的紧凑语义块
        return self._merge_small_chunks(refined, chunk_size)  # 返回局部合并后的片段列表

    def _merge_small_chunks(self, chunks: list[str], chunk_size: int) -> list[str]:  # 贪心合并相邻细碎片段
        """在不超出 chunk_size 前提下，将连续细碎片段重新合并为饱满文本块。"""
        merged: list[str] = []  # 存放合并完成的文本块
        current = ""  # 当前正在累积的缓冲区字符串
        for chunk in chunks:  # 顺序遍历所有细粒度片段
            if not current:  # 缓冲为空时直接承接当前片段
                current = chunk  # 初始化当前缓冲
                continue  # 处理下一片段
            if self._fit(current + chunk, chunk_size):  # 合并后仍在预算内则继续拼接
                current += chunk  # 紧邻无缝拼接（因分隔符已保留在左侧末尾）
            else:  # 合并将超预算，封口当前块并开启新块
                merged.append(current)  # 归档当前饱和块
                current = chunk  # 以当前片段开启新缓冲
        if current:  # 收尾落盘最后一个非空缓冲块
            merged.append(current)  # 追加至结果列表
        return merged  # 返回贪心合并后的片段序列


@register_chunker("fixed_token")  # 注册固定 Token 滑动窗口策略到全局工厂
class FixedTokenChunker(BaseChunker):  # 定义第一代固定 Token 切片器类
    """固定 Token 滑动窗口切片器：严格按 Token 步长切分，可作为最低成本基线。"""

    strategy_name = "fixed_token"  # 策略唯一注册标识名
    strategy_family = "rule_based"  # 所属策略家族：第一代规则基线
    description = "固定 Token 长度滑动窗口 + 重叠步长切分（零模型开销基线）"  # 策略功能简介

    def __init__(  # 初始化固定 Token 窗口与重叠超参数
        self,  # 当前切片器实例
        chunk_size: int = 200,  # 单个切片允许的最大 Token 数量
        chunk_overlap: int = 30,  # 相邻切片之间共享的重叠 Token 数量
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器实例
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及默认分词计数器
        if chunk_size <= 0:  # 校验窗口长度必须为正整数
            raise ValueError("chunk_size 必须为正整数")  # 长度非法时立即抛出参数异常
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:  # 校验重叠量不得为负或大于等于窗长
            raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")  # 防止滑动步长 <= 0 导致死循环
        self.chunk_size = chunk_size  # 单个切片的目标最大 Token 数
        self.chunk_overlap = chunk_overlap  # 相邻切片之间的重叠 Token 数

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 对单篇文档执行固定窗口切分
        # 先剥离 YAML Frontmatter 与治理注释，避免将元数据或注释切入正文窗口
        _, body, _ = parse_governed_markdown(doc.content)  # 提取去除 Frontmatter 后的纯正文
        clean_body = strip_rag_comments(body)  # 剥离 <!-- rag:* --> 治理注释
        if not clean_body:  # 清洗后正文为空时直接返回空列表
            return []  # 避免产出无效空白切片

        token_ids = self.token_counter.encode(clean_body)  # 将全文编码为 Token ID 序列
        step = self.chunk_size - self.chunk_overlap  # 每次窗口向前滑动的净步长
        chunks: list[Chunk] = []  # 初始化待返回的切片集合

        # 按固定步长滑动切片窗口，保证覆盖全部 Token
        for start in range(0, len(token_ids), step):  # 按净步长依次推进窗口起始位置
            window_ids = token_ids[start : start + self.chunk_size]  # 截取当前窗口内的 Token ID 片段
            if not window_ids:  # 边界保护：窗口为空时提前终止循环
                break  # 跳出滑动窗口循环
            seg_text = self.token_counter.decode(window_ids).strip()  # 解码回文本并去除首尾空白
            if not seg_text:  # 解码后仅剩空白字符时跳过当前窗口
                continue  # 进入下一个窗口起点
            chunks.append(  # 构建标准 Chunk 并追加到结果列表
                self.build_chunk(  # 调用基类工厂统一填充元数据与统计值
                    doc=doc,  # 关联来源文档对象
                    chunk_index=len(chunks),  # 顺序递增的切片局部编号
                    index_text=seg_text,  # 送入向量库建索的文本内容
                    display_text=seg_text,  # 展示与精确溯源用的原始文本
                    block_types=["fixed_window"],  # 标记块类型为固定滑动窗口
                    extra={  # 附带窗口偏移量等调试追溯元数据
                        "token_start": start,  # 当前窗口起始 Token 下标
                        "token_end": start + len(window_ids),  # 当前窗口结束 Token 下标（开区间）
                        "chunk_overlap": self.chunk_overlap,  # 记录本次切分使用的重叠 Token 数
                    },
                )
            )
            if start + self.chunk_size >= len(token_ids):  # 检查当前窗口是否已覆盖至文档末尾
                break  # 已抵达文档末尾，提前退出避免末尾重复短尾窗

        return chunks  # 返回所有固定窗口切片


@register_chunker("recursive_char")  # 注册递归字符层次切片策略到全局工厂
class RecursiveCharChunker(BaseChunker):  # 定义多级分隔符递归切分策略类（已升级 11 级引号感知 + 二分重叠内核）
    """递归字符层次切片器（v0.3.0）：融合 ApeRAG 11 级中英引号边界感知与右半区二分查找精确重叠。"""

    strategy_name = "recursive_char"  # 策略唯一注册标识名
    strategy_family = "rule_based"  # 所属策略家族：第一代规则基线
    description = "11 级引号边界感知递归切分 + O(log L) 二分查找精确重叠（工业界高强 CPU 基线）"  # 策略功能简介

    # 兼容保留扁平默认分隔符常量供外部读取，默认执行走 11 级分组内核
    DEFAULT_SEPARATORS: tuple[str, ...] = (  # 兼容旧版调用方的默认分隔符声明
        "\n\n",  # 段落边界
        "\n",  # 单行边界
        "。”",  # 中文句末闭引号
        "。",  # 中文句号
        "！",  # 中文感叹号
        "？",  # 中文问号
        "；",  # 中文分号
        ". ",  # 英文句末
        " ",  # 英文单词空格
    )

    def __init__(  # 初始化递归切片预算与分隔符层级
        self,  # 当前切片器实例
        max_tokens: int = 220,  # 单个切片允许的最大 Token 预算
        overlap_tokens: int = 30,  # 相邻切片尾部回填的重叠 Token 上限
        separators: list[str] | tuple[str, ...] | None = None,  # 可选自定义扁平分隔符列表
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及分词计数器
        if max_tokens <= 0:  # 校验单片 Token 预算必须为正整数
            raise ValueError("max_tokens 必须大于 0")  # 预算非法时抛出参数异常
        self.max_tokens = max_tokens  # 单片最大 Token 预算
        self.overlap_tokens = max(0, min(overlap_tokens, max_tokens // 2))  # 重叠上限不超过半片
        self.separators = tuple(separators) if separators is not None else self.DEFAULT_SEPARATORS  # 保存外部可读分隔符元组
        # 若调用方传入自定义分隔符列表，则按单元素层级包装；否则直接使用 11 级引号感知分层内核
        custom_levels = tuple((s,) for s in separators if s) if separators is not None else None  # 过滤空串避免无效拆分
        self._splitter = SimpleSemanticTextSplitter(  # 实例化底层 11 级引号感知 + 二分查找重叠切分内核
            token_counter=self.token_counter,  # 共享同一带缓存的 Token 计数器
            leveled_separators=custom_levels,  # 未传自定义分隔符时默认启用 11 级双语引号保护表
        )

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 对单篇文档执行递归分隔符切分
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 YAML Frontmatter 提取正文
        clean_body = strip_rag_comments(body)  # 清除 OmniLoom 治理注释防止污染索引
        if not clean_body:  # 正文为空直接返回空切片列表
            return []  # 跳过空文档处理

        merged_texts = self._splitter.split(clean_body, self.max_tokens, self.overlap_tokens)  # 调用 11 级引号感知 + 二分重叠内核切分
        return [  # 将每个合并后的文本块封装为标准 Chunk 实体
            self.build_chunk(  # 通过基类工厂构建强类型切片并计算统计指标
                doc=doc,  # 关联源文档对象
                chunk_index=idx,  # 顺序写入切片索引号
                index_text=txt,  # 设置建索文本
                display_text=txt,  # 设置展示文本
                block_types=["recursive_char"],  # 标记块类型为递归字符切分
                extra={"overlap_tokens": self.overlap_tokens, "quote_aware_levels": len(self._splitter.leveled_separators)},  # 记录重叠预算与分层级数
            )
            for idx, txt in enumerate(merged_texts)  # 遍历全部切分片段及其序号
        ]


@register_chunker("sentence_window")  # 注册句子窗口切片策略到全局工厂
class SentenceWindowChunker(BaseChunker):  # 定义单句检索+窗口扩展生成策略类
    """句子窗口切片器（Small-to-Big 雏形）：单句向量化建索，生成时自动扩展前后 window_size 句上下文。"""

    strategy_name = "sentence_window"  # 策略唯一注册标识名
    strategy_family = "rule_based"  # 所属策略家族：第一代规则基线
    description = "单句精准向量检索 + 前后 N 句扩展生成窗口（完美解耦检索粒度与生成语境）"  # 策略功能简介

    def __init__(  # 初始化句子窗口半径与前缀注入开关
        self,  # 当前切片器实例
        window_size: int = 2,  # 中心句左右各扩展的相邻句数量
        include_source_prefix: bool = False,  # 是否在单句索引文本前附加文档名标识
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及默认分词计数器
        if window_size < 0:  # 校验窗口半径不能为负数
            raise ValueError("window_size 必须为非负整数")  # 参数非法时抛出异常
        self.window_size = window_size  # 前后各扩展的邻居句子数
        self.include_source_prefix = include_source_prefix  # 是否在单句索引前附带文档名

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 按单句切分并挂载前后扩展上下文窗口
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 YAML Frontmatter 获取正文
        sentences = split_sentences(body)  # 调用中英双语安全断句器拆分原子句子序列
        if not sentences:  # 无有效句子时直接返回空列表
            return []  # 跳过空文档处理

        chunks: list[Chunk] = []  # 初始化待返回的句子窗口切片列表
        total = len(sentences)  # 缓存文档总句数用于窗口边界裁剪
        for idx, sent in enumerate(sentences):  # 逐句构造高信噪比检索单元与宽上下文窗口
            left = max(0, idx - self.window_size)  # 计算扩展窗口左边界并防下溢
            right = min(total, idx + self.window_size + 1)  # 计算扩展窗口右边界（开区间）并防上溢
            # 扩展生成上下文：包含中心句及其左右 window_size 句邻居
            window_text = "\n".join(sentences[left:right])  # 拼接连续邻居句形成完整语义语境
            idx_text = f"[{doc.source_name}] {sent}" if self.include_source_prefix else sent  # 按需为检索句注入来源前缀

            chunks.append(  # 封装当前句子切片并追加到结果集
                self.build_chunk(  # 调用基类工厂统一写入契约与双向扩展字段
                    doc=doc,  # 关联源文档对象
                    chunk_index=idx,  # 写入句子顺序编号
                    index_text=idx_text,  # 送入向量库的高信噪比单句
                    display_text=sent,  # 精准定位高亮的单句原文
                    block_types=["sentence"],  # 标记块类型为单句节点
                    chunk_role="sentence",  # 标识切片角色为句子窗口检索单元
                    window_context=window_text,  # 送入 LLM 生成阶段的完整邻居窗口
                    extra={  # 记录中心句及窗口跨度元数据便于调试回溯
                        "sentence_index": idx,  # 中心句在文档中的全局序号
                        "window_start": left,  # 扩展窗口起始句序号（含）
                        "window_end": right - 1,  # 扩展窗口结束句序号（含）
                        "window_size": self.window_size,  # 配置的窗口扩展半径
                    },
                )
            )
        return chunks  # 返回全部挂载扩展窗口的句子切片
