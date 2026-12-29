"""词法检索、RAGFlow 风格词性加权、零延迟同义词扩展与对数饱和稀疏检索（SPLADE/BM42 范式）。

核心能力（企业级词法与稀疏检索底座）：
1. `RAGFlowTermWeighter`：
   - 正则前置捕获精确企业编码（型号/故障码/服务号/API 路径）并赋予锚定高权；
   - 基于 `jieba.posseg` 实现连续词性权重（专名/英文编号加权、代词/助词柔和降权而不一刀切删除）；
   - 初始化时自动将全部 `synonym_map` 的 key 与 target 注册进 `jieba.add_word`，根治“建索分词与同义词粒度漂移”；
   - 未安装 `jieba` 时平滑降级为词典保护 + 正则中英文分词（零崩溃）。
2. `BM25Retriever(BaseRetriever)`：支持 `mode="standard"` 与 `mode="ragflow"` 双模式及完整 ACL/元数据过滤；
   未安装 `rank-bm25` 时自动降级至内置标准 Okapi BM25 实现。
3. `SparseLexicalRetriever(BaseRetriever)`：SPLADE/BM42 风格 `log(1 + w) * IDF` 对数饱和稀疏权重 + 双向概念扩展，
   提供确定性哈希槽位编码 `encode_sparse_vector(text) -> tuple[list[int], list[float]]` 直连 Qdrant SparseVector。
4. `ExactIDRetriever(BaseRetriever)`：零延迟精确编码正则直查通道，专攻故障码/型号/API 路径零容错定位。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from omniloom.retrieval.fusion import matches_filters
from omniloom.retrieval.schema import BaseRetriever, RetrievalDocument, RetrievalHit

# 可选依赖探测：jieba 与 rank_bm25 未安装时均优雅降级，确保最小安装环境稳定可用
try:
    import jieba  # type: ignore[import-untyped]
    import jieba.posseg as pseg  # type: ignore[import-untyped]

    _HAS_JIEBA = True
except ImportError:
    jieba = None
    pseg = None
    _HAS_JIEBA = False

try:
    from rank_bm25 import BM25Okapi as _ExternalBM25Okapi  # type: ignore[import-untyped]

    _HAS_RANK_BM25 = True
except ImportError:
    _ExternalBM25Okapi = None
    _HAS_RANK_BM25 = False


# ==============================================================================
# 默认企业词典、零延迟同义词/黑话映射表、词性权重表与精确编码正则
# ==============================================================================
DEFAULT_CUSTOM_WORDS: list[str] = [
    "NT-X800-Pro",
    "NT-X800",
    "ERR-4091",
    "ERR-4092",
    "ERR-4093",
    "ERR-4094",
    "ERR-5107",
    "ERR-5108",
    "ERR-5109",
    "PT100-A",
    "PT100-B",
    "PT100-C",
    "SV-800",
    "SV-900",
    "SV-950",
    "SVC-01",
    "SVC-02",
    "SVC-03",
    "SVC-04",
    "SVC-05",
    "SVC-06",
    "Qwen3-Reranker-8B",
    "Qwen3-Embedding-8B",
    "数电发票",
    "二等座",
    "一等座",
    "研发二部",
    "供应链部",
    "推理网关",
    "令牌桶",
    "熔断冷却",
    "双活热备",
    "加急费",
    "密封阀",
    "背压",
    "视觉质检",
    "/v1/rag/rerank",
    "/v1/chat/completions",
    "100%",
    "99.99%",
]

DEFAULT_SYNONYM_MAP: dict[str, list[str]] = {
    "黑匣子": ["NT-X800-Pro", "边缘算力模块", "边缘盒子"],
    "产线盒子": ["NT-X800-Pro", "边缘算力模块"],
    "边缘盒子": ["NT-X800-Pro", "边缘算力模块"],
    "爆温": ["NPU", "显存温度", "88℃", "降频保护", "ERR-5108"],
    "限频": ["降频保护", "ERR-5108", "88℃", "进风滤棉"],
    "过热": ["NPU", "显存温度", "88℃", "降频保护", "ERR-5108"],
    "显存发烧": ["NPU", "显存温度", "88℃", "ERR-5108", "降频保护"],
    "掉压": ["冷却液压力", "0.18", "MPa", "ERR-4093", "SV-900"],
    "背压骤降": ["冷却液压力", "0.18", "MPa", "ERR-4093", "SV-900"],
    "赔钱": ["赔付比例", "月费", "SLA"],
    "出事赔多少": ["赔付比例", "月费", "SLA"],
    "出差住酒店": ["差旅住宿标准", "住宿上限", "一线城市"],
    "吃饭补贴": ["差旅伙食补助", "餐补"],
    "贴发票": ["纸质发票", "数电发票", "电子发票", "核销流程"],
    "算力租赁": ["GPU", "研发二部", "年度预算"],
    "专利奖金": ["发明专利", "专项现金奖励", "研发激励"],
}

# RAGFlow term_weight 风格词性权重系数：保留虚词微弱信号而非粗暴删除
RAGFLOW_POS_WEIGHTS: dict[str, float] = {
    "eng": 1.25,  # 英文缩写、型号、API 路径与参数名
    "m": 1.15,    # 数字、阈值与年份
    "n": 1.00,    # 普通名词与专业术语
    "nz": 1.15,   # 其他专名（产品名、组件名、自定义词典）
    "nt": 1.10,   # 机构与部门名
    "ns": 1.05,   # 地域名
    "vn": 0.95,   # 名动词（报销、限流、熔断、排查）
    "v": 0.85,    # 一般动词
    "a": 0.70,    # 形容词
    "d": 0.45,    # 副词
    "r": 0.25,    # 代词（什么、怎么、哪个）——柔和降权
    "c": 0.25,    # 连词（和、与、以及、或者）
    "p": 0.25,    # 介词（在、对、关于、按照）
    "u": 0.20,    # 助词（的、了、着、过）
    "y": 0.15,    # 语气词（吗、呢、啊）
    "x": 0.00,    # 标点与空白符号
}

# 匹配精确企业编码（故障码、硬件型号、传感器/阀门号、服务号、API 路径、通用字母-数字复合编号）
EXACT_ID_PATTERN = re.compile(
    r"(?:ERR-\d{4}|SVC-\d{2}|NT-[A-Za-z0-9-]+|PT100-[A-Z]|SV-\d{3}|/v\d+/[a-zA-Z0-9_/-]+"
    r"|\b[A-Z]{2,6}-\d{2,6}(?:-[A-Za-z0-9]+)*\b)",
    re.IGNORECASE,
)

# 降级分词器使用的中文虚词分类表（在未安装 jieba 时仍保持近似的 POS 柔和降权特性）
_FALLBACK_FUNCTION_WORDS: dict[str, str] = {
    "的": "u",
    "了": "u",
    "着": "u",
    "过": "u",
    "地": "u",
    "得": "u",
    "吗": "y",
    "呢": "y",
    "啊": "y",
    "吧": "y",
    "呀": "y",
    "和": "c",
    "与": "c",
    "及": "c",
    "以及": "c",
    "或者": "c",
    "或": "c",
    "在": "p",
    "对": "p",
    "把": "p",
    "被": "p",
    "从": "p",
    "按": "p",
    "关于": "p",
    "按照": "p",
    "什么": "r",
    "怎么": "r",
    "如何": "r",
    "哪个": "r",
    "哪些": "r",
    "多少": "r",
    "我们": "r",
    "你们": "r",
    "他们": "r",
}

_FALLBACK_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./%-]+|[\u4e00-\u9fff]+")


def term_to_sparse_idx(term: str, vocab_space: int = 200_000) -> int:
    """确定性词项哈希映射：将任意中英文词项稳定映射到 `[0, vocab_space)` 无符号整数槽位。"""
    digest = hashlib.md5(term.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % vocab_space


# ==============================================================================
# 1. RAGFlow 风格词性加权器（含自动 jieba 词典同步与无 jieba 优雅降级）
# ==============================================================================
class RAGFlowTermWeighter:
    """RAGFlow 风格中英混合词权分析器。

    核心特性：
    1. 初始化时自动将全部 `synonym_map` 的 key 与 target（及 `custom_words`）注册进 `jieba.add_word`，
       彻底消除“建索分词与同义词粒度不一致”的经典生产漂移；
    2. 前置正则捕获精确编号（`ERR-4092` / `NT-X800-Pro` / `/v1/rag/rerank`）并赋予 2.20× 高锚定权重；
    3. 基于 `jieba.posseg` 实施连续词性赋权（专名/数字/英文加权、虚词柔和降权）；
    4. 未安装 `jieba` 时自动回退为专词保护 + 正则中英文分词，保证零崩溃运行。
    """

    def __init__(
        self,
        synonym_map: dict[str, list[str]] | None = None,
        custom_words: Sequence[str] | None = None,
        *,
        include_defaults: bool = True,
        pos_weights: dict[str, float] | None = None,
        force_regex_fallback: bool = False,
    ) -> None:
        self.synonym_map: dict[str, list[str]] = {}
        if include_defaults:
            for k, targets in DEFAULT_SYNONYM_MAP.items():
                self.synonym_map[k] = list(targets)
        if synonym_map:
            for k, targets in synonym_map.items():
                existing = self.synonym_map.setdefault(k, [])
                for t in targets:
                    if t not in existing:
                        existing.append(t)

        self.custom_words: set[str] = set(DEFAULT_CUSTOM_WORDS) if include_defaults else set()
        if custom_words:
            self.custom_words.update(w.strip() for w in custom_words if w and w.strip())

        self.pos_weights: dict[str, float] = dict(RAGFLOW_POS_WEIGHTS)
        if pos_weights:
            self.pos_weights.update(pos_weights)

        self._use_jieba: bool = _HAS_JIEBA and not force_regex_fallback
        self._protected_terms: set[str] = set()
        self._fallback_dict_re: re.Pattern[str] | None = None
        self._register_all_terms()

    @property
    def uses_jieba(self) -> bool:
        """当前实例是否启用了 `jieba.posseg` 分词内核。"""
        return self._use_jieba

    def _register_all_terms(self) -> None:
        """把自定义词典及 `synonym_map` 全部 key 和 target 统一注册至分词词典，防止粒度漂移。"""
        all_terms: set[str] = set(self.custom_words)
        for slang, targets in self.synonym_map.items():
            if slang and slang.strip():
                all_terms.add(slang.strip())
            for tgt in targets:
                if tgt and tgt.strip():
                    all_terms.add(tgt.strip())

        self._protected_terms = {t.lower() for t in all_terms}

        if self._use_jieba and jieba is not None:
            for term in sorted(all_terms):
                jieba.add_word(term, freq=100000, tag="nz")
        else:
            # 降级分词器构造按长度降序的最长优先专词匹配正则
            if all_terms:
                ordered = sorted(all_terms, key=len, reverse=True)
                self._fallback_dict_re = re.compile(
                    "|".join(re.escape(w) for w in ordered),
                    re.IGNORECASE,
                )
            else:
                self._fallback_dict_re = None

    def add_synonyms(self, extra_synonyms: dict[str, list[str]]) -> None:
        """运行时热扩充同义词/一线黑话映射，并同步注册到分词词典。"""
        for slang, targets in extra_synonyms.items():
            existing = self.synonym_map.setdefault(slang, [])
            for tgt in targets:
                if tgt not in existing:
                    existing.append(tgt)
        self._register_all_terms()

    def tokenize_default(self, text: str) -> list[str]:
        """标准粗粒度分词（用于 `mode="standard"` BM25 基线对照）。"""
        if not text:
            return []
        if self._use_jieba and jieba is not None:
            return [t.strip().lower() for t in jieba.lcut(text) if t.strip()]
        # 无 jieba 时的基础正则中英文切分（英文/数字整词，中文按 2-gram 与单字保底）
        tokens: list[str] = []
        for seg in _FALLBACK_TOKEN_RE.findall(text.lower()):
            if re.fullmatch(r"[\u4e00-\u9fff]+", seg):
                if len(seg) <= 2:
                    tokens.append(seg)
                else:
                    tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
            else:
                tokens.append(seg)
        return tokens

    def _fallback_pos_cut(self, text: str) -> list[tuple[str, str]]:
        """无 `jieba` 环境下带专词保护与伪词性标注的优雅降级分词器。"""
        pairs: list[tuple[str, str]] = []
        if not text:
            return pairs

        def _emit_plain(segment: str) -> None:
            for m in _FALLBACK_TOKEN_RE.finditer(segment):
                tok = m.group(0).strip().lower()
                if not tok:
                    continue
                if re.fullmatch(r"[\u4e00-\u9fff]+", tok):
                    if tok in _FALLBACK_FUNCTION_WORDS:
                        pairs.append((tok, _FALLBACK_FUNCTION_WORDS[tok]))
                    elif len(tok) <= 2:
                        pairs.append((tok, "n"))
                    else:
                        # 过滤单个虚字并生成连续 2-gram 保证中文检索召回稳定
                        cleaned_chars: list[str] = []
                        for ch in tok:
                            if ch in _FALLBACK_FUNCTION_WORDS:
                                if cleaned_chars:
                                    sub = "".join(cleaned_chars)
                                    pairs.extend(self._split_cn_sub(sub))
                                    cleaned_chars.clear()
                                pairs.append((ch, _FALLBACK_FUNCTION_WORDS[ch]))
                            else:
                                cleaned_chars.append(ch)
                        if cleaned_chars:
                            pairs.extend(self._split_cn_sub("".join(cleaned_chars)))
                elif re.fullmatch(r"\d+(?:\.\d+)?%?", tok):
                    pairs.append((tok, "m"))
                else:
                    pairs.append((tok, "eng"))

        if self._fallback_dict_re is None:
            _emit_plain(text)
            return pairs

        pos = 0
        for match in self._fallback_dict_re.finditer(text):
            if match.start() > pos:
                _emit_plain(text[pos : match.start()])
            pairs.append((match.group(0).strip().lower(), "nz"))
            pos = match.end()
        if pos < len(text):
            _emit_plain(text[pos:])
        return pairs

    @staticmethod
    def _split_cn_sub(sub: str) -> list[tuple[str, str]]:
        """将纯中文实词片段切分为 2-gram 词对（极短词保留原词）。"""
        if len(sub) <= 2:
            return [(sub, "n")]
        out = [(sub[i : i + 2], "n") for i in range(len(sub) - 1)]
        if len(sub) <= 4:
            out.append((sub, "n"))
        return out

    def extract_weighted_terms(
        self,
        text: str,
        *,
        expand_synonyms: bool = True,
        synonym_decay: float = 0.25,
    ) -> dict[str, float]:
        """提取 `{归一化词项: 综合连续权重}` 稀疏词权表。"""
        if not text:
            return {}
        weights: dict[str, float] = {}

        # 步骤 1：前置正则捕获精确编码，赋予 2.20 高锚定权重防止被长句稀释
        for match in EXACT_ID_PATTERN.finditer(text):
            eid = match.group(0).strip().lower()
            if eid:
                weights[eid] = weights.get(eid, 0.0) + 2.20

        # 步骤 2：词性标注分词并按 RAGFlow 词性系数赋权
        if self._use_jieba and pseg is not None:
            word_pos_iter = ((pair.word, pair.flag) for pair in pseg.cut(text))
        else:
            word_pos_iter = iter(self._fallback_pos_cut(text))

        for raw_word, pos in word_pos_iter:
            tok = raw_word.strip().lower()
            if not tok or re.fullmatch(r"[\W_]+", tok):
                continue
            w = self.pos_weights.get(pos, self.pos_weights.get(pos[:1], 0.75))
            if w <= 0.0:
                continue
            weights[tok] = weights.get(tok, 0.0) + w

        # 步骤 3：零延迟同义词与一线黑话分级衰减扩展（扩召回而不抢占原主词权重）
        if expand_synonyms and self.synonym_map:
            low = text.lower()
            for slang, targets in self.synonym_map.items():
                if slang.lower() in low:
                    for syn in targets:
                        st = syn.strip().lower()
                        if st:
                            weights[st] = weights.get(st, 0.0) + float(synonym_decay)

        return weights

    def tokenize(
        self,
        text: str,
        *,
        expand_synonyms: bool = True,
        synonym_decay: float = 0.25,
    ) -> list[str]:
        """将连续词权映射展开为离散词元序列（保留精确编码重复强化，兼容 BM25）。"""
        weighted = self.extract_weighted_terms(
            text,
            expand_synonyms=expand_synonyms,
            synonym_decay=synonym_decay,
        )
        tokens: list[str] = []
        for term, w in weighted.items():
            if w < 0.22:
                continue
            rep = 2 if w >= 1.8 else 1
            tokens.extend([term] * rep)
        return tokens

    # 兼容别名
    tokenize_custom_list = tokenize


# ==============================================================================
# 2. 内置轻量 Okapi BM25 回退（当 rank-bm25 未安装时无缝接管）
# ==============================================================================
class _FallbackBM25Okapi:
    """零第三方依赖的 Robertson-Sparck Jones Okapi BM25 实现，接口对齐 `rank_bm25.BM25Okapi`。"""

    def __init__(
        self,
        corpus: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.corpus_size = len(corpus)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_len: list[int] = []
        nd: dict[str, int] = {}
        total_len = 0

        for tokens in corpus:
            self.doc_len.append(len(tokens))
            total_len += len(tokens)
            freqs = Counter(tokens)
            self.doc_freqs.append(freqs)
            for word in freqs:
                nd[word] = nd.get(word, 0) + 1

        self.avgdl = (total_len / self.corpus_size) if self.corpus_size > 0 else 0.0
        # 采用 Lucene / Robertson 平滑正值 IDF 公式，避免极小语料（如 N=2）下出现零或负 IDF 退化
        self.idf: dict[str, float] = {
            word: math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            for word, freq in nd.items()
        }

    def get_scores(self, query: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if self.corpus_size == 0 or not query or self.avgdl <= 0.0:
            return scores

        doc_len = np.asarray(self.doc_len, dtype=np.float64)
        for q in query:
            idf_val = self.idf.get(q)
            if idf_val is None:
                continue
            q_freq = np.asarray([freqs.get(q, 0) for freqs in self.doc_freqs], dtype=np.float64)
            denom = q_freq + self.k1 * (1.0 - self.b + self.b * doc_len / self.avgdl)
            scores += idf_val * (q_freq * (self.k1 + 1.0) / np.where(denom > 0.0, denom, 1.0))
        return scores


def _build_bm25_index(tokenized_corpus: list[list[str]]) -> Any:
    """优先实例化 `rank_bm25.BM25Okapi`，未安装时自动回退至内置 `_FallbackBM25Okapi`。"""
    if _HAS_RANK_BM25 and _ExternalBM25Okapi is not None:
        return _ExternalBM25Okapi(tokenized_corpus)
    return _FallbackBM25Okapi(tokenized_corpus)


# ==============================================================================
# 3. 精确编码正则直查检索器（ExactIDRetriever）
# ==============================================================================
class ExactIDRetriever(BaseRetriever):
    """零延迟精确编码正则直查通道，专攻故障码、硬件型号、服务号与 API 路径零容错定位。"""

    channel_name: str = "exact_id"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        *,
        pattern: re.Pattern[str] = EXACT_ID_PATTERN,
        active_tiebreak_bonus: float = 0.05,
        channel_name: str | None = None,
    ) -> None:
        self.documents: list[RetrievalDocument] = list(documents)
        self.pattern = pattern
        self.active_tiebreak_bonus = float(active_tiebreak_bonus)
        if channel_name:
            self.channel_name = channel_name
        self._lower_texts: list[str] = [d.text.lower() for d in self.documents]

    def score_all(self, query: str) -> dict[str, float]:
        """计算查询中全部精确编码在语料各切片中的命中得分映射。"""
        codes = [m.group(0).strip().lower() for m in self.pattern.finditer(query or "")]
        scores: dict[str, float] = {}
        for doc, low in zip(self.documents, self._lower_texts, strict=False):
            hit_cnt = sum(1 for code in codes if code and code in low)
            bonus = self.active_tiebreak_bonus if (hit_cnt > 0 and doc.status == "active") else 0.0
            scores[doc.chunk_id] = float(hit_cnt) + bonus
        return scores

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []
        score_map = self.score_all(query)
        matched = [
            (doc, score_map[doc.chunk_id])
            for doc in self.documents
            if matches_filters(doc, filters)
        ]
        matched.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievalHit(document=doc, score=float(sc), source=self.channel_name, rank=idx)
            for idx, (doc, sc) in enumerate(matched[:top_k], start=1)
        ]


# ==============================================================================
# 4. BM25Retriever（支持 standard 基线与 ragflow 词性增强双模式 + 全属性 ACL 过滤）
# ==============================================================================
class BM25Retriever(BaseRetriever):
    """工业级 BM25 词法检索通道（支持 `mode="standard"` 与 `mode="ragflow"` 双模式）。

    - `standard`：常规粗粒度分词 BM25，适合作为基线或通用无词典场景；
    - `ragflow`：融合精确编码保护、POS 词性降权与衰减同义词扩展，并叠加文档稀疏词权 `pos_boost` 加成。
    """

    channel_name: str = "bm25"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        *,
        mode: Literal["standard", "ragflow"] = "ragflow",
        term_weighter: RAGFlowTermWeighter | None = None,
        expand_synonyms: bool = True,
        synonym_decay: float = 0.45,
        pos_boost_weight: float = 0.35,
        channel_name: str | None = None,
    ) -> None:
        if mode not in ("standard", "ragflow"):
            raise ValueError(f"BM25Retriever mode 仅支持 'standard' 或 'ragflow'，当前为 {mode!r}")

        self.documents: list[RetrievalDocument] = list(documents)
        self.mode: Literal["standard", "ragflow"] = mode
        self.term_weighter = term_weighter or RAGFlowTermWeighter()
        self.expand_synonyms = expand_synonyms
        self.synonym_decay = float(synonym_decay)
        self.pos_boost_weight = float(pos_boost_weight)
        self.channel_name = channel_name or (f"bm25_{mode}")

        self._bm25: Any = None
        self._doc_sparse_weights: list[dict[str, float]] = []
        self._build_index()

    def _build_index(self) -> None:
        if not self.documents:
            self._bm25 = None
            self._doc_sparse_weights = []
            return

        if self.mode == "standard":
            tokenized = [self.term_weighter.tokenize_default(d.text) for d in self.documents]
            self._bm25 = _build_bm25_index(tokenized)
            self._doc_sparse_weights = []
            return

        # ragflow 增强模式：同步构建离散增强词元 BM25 索引 + 对数饱和词权表（供 POS 加成）
        tokenized = [
            self.term_weighter.tokenize(
                d.text,
                expand_synonyms=self.expand_synonyms,
                synonym_decay=0.25,
            )
            for d in self.documents
        ]
        self._bm25 = _build_bm25_index(tokenized)

        doc_tfs: list[dict[str, float]] = []
        df: dict[str, int] = {}
        n_docs = len(self.documents)
        for doc in self.documents:
            tf = self.term_weighter.extract_weighted_terms(
                doc.text,
                expand_synonyms=self.expand_synonyms,
                synonym_decay=0.35,
            )
            doc_tfs.append(tf)
            for term in tf:
                df[term] = df.get(term, 0) + 1

        idf = {
            t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for t, freq in df.items()
        }
        self._doc_sparse_weights = [
            {t: math.log1p(w) * idf.get(t, 1.0) for t, w in tf.items() if w > 0.0}
            for tf in doc_tfs
        ]

    def score_all(
        self,
        query: str,
        *,
        expand_synonyms: bool | None = None,
    ) -> dict[str, float]:
        """计算语料全量 BM25（或 RAGFlow 增强 BM25）原始得分映射。"""
        if not self.documents or self._bm25 is None:
            return {}

        if self.mode == "standard":
            toks = self.term_weighter.tokenize_default(query)
            raw = self._bm25.get_scores(toks)
            return {doc.chunk_id: float(sc) for doc, sc in zip(self.documents, raw, strict=False)}

        use_syn = self.expand_synonyms if expand_synonyms is None else expand_synonyms
        q_weights = self.term_weighter.extract_weighted_terms(
            query,
            expand_synonyms=use_syn,
            synonym_decay=self.synonym_decay,
        )
        toks = self.term_weighter.tokenize(
            query,
            expand_synonyms=use_syn,
            synonym_decay=0.25,
        )
        base_raw = self._bm25.get_scores(toks)
        scores: dict[str, float] = {}
        for idx, doc in enumerate(self.documents):
            d_map = self._doc_sparse_weights[idx]
            pos_boost = sum(
                qw * min(1.5, d_map[t])
                for t, qw in q_weights.items()
                if t in d_map
            )
            scores[doc.chunk_id] = float(base_raw[idx]) + self.pos_boost_weight * float(pos_boost)
        return scores

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        expand_synonyms: bool | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []
        score_map = self.score_all(query, expand_synonyms=expand_synonyms)
        matched = [
            (doc, score_map[doc.chunk_id])
            for doc in self.documents
            if matches_filters(doc, filters)
        ]
        matched.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievalHit(document=doc, score=float(sc), source=self.channel_name, rank=idx)
            for idx, (doc, sc) in enumerate(matched[:top_k], start=1)
        ]


# ==============================================================================
# 5. SparseLexicalRetriever（SPLADE/BM42 风格对数饱和稀疏检索 + 概念反向扩展）
# ==============================================================================
class SparseLexicalRetriever(BaseRetriever):
    """SPLADE / BM42 风格对数饱和稀疏检索通道。

    核心机制：
    1. 正向词性加权 + 同义词衰减扩展 + 反向概念扩展（文档命中标准术语时反向注入对应一线黑话）；
    2. 对数饱和压缩 `log(1 + w) * IDF` 抑制高频词堆砌刷分；
    3. 基于倒排表执行高效稀疏内积检索，并提供 `encode_sparse_vector(text)` 直接输出 Qdrant `SparseVector` 槽位。
    """

    channel_name: str = "sparse_lexical"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        *,
        term_weighter: RAGFlowTermWeighter | None = None,
        synonym_decay: float = 0.35,
        vocab_space: int = 200_000,
        reverse_expand: bool = True,
        channel_name: str | None = None,
    ) -> None:
        self.documents: list[RetrievalDocument] = list(documents)
        self.term_weighter = term_weighter or RAGFlowTermWeighter()
        self.synonym_decay = float(synonym_decay)
        self.vocab_space = int(vocab_space)
        self.reverse_expand = reverse_expand
        if channel_name:
            self.channel_name = channel_name

        self.idf: dict[str, float] = {}
        self.doc_sparse_weights: list[dict[str, float]] = []
        self._inverted: dict[str, list[tuple[int, float]]] = {}
        self._build_index()

    def _extract_doc_tf(self, text: str) -> dict[str, float]:
        """提取文档侧带正向扩展与反向概念扩展的原始加权词频字典。"""
        tf = self.term_weighter.extract_weighted_terms(
            text,
            expand_synonyms=True,
            synonym_decay=self.synonym_decay,
        )
        if self.reverse_expand and self.term_weighter.synonym_map:
            low = text.lower()
            for slang, syns in self.term_weighter.synonym_map.items():
                slang_low = slang.lower()
                # 若文档包含黑话或命中其前 2 个核心标准术语，则建立双向稀疏倒排桥接
                if slang_low in low or any(s.lower() in low for s in syns[:2]):
                    tf[slang_low] = tf.get(slang_low, 0.0) + 0.60
                    for syn in syns:
                        st = syn.strip().lower()
                        if st:
                            tf[st] = tf.get(st, 0.0) + 0.35
        return tf

    def _build_index(self) -> None:
        n_docs = len(self.documents)
        if n_docs == 0:
            self.idf = {}
            self.doc_sparse_weights = []
            self._inverted = {}
            return

        doc_tfs: list[dict[str, float]] = []
        df: dict[str, int] = {}
        for doc in self.documents:
            tf = self._extract_doc_tf(doc.text)
            doc_tfs.append(tf)
            for term in tf:
                df[term] = df.get(term, 0) + 1

        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self.doc_sparse_weights = []
        self._inverted = {}
        for doc_idx, tf in enumerate(doc_tfs):
            weights = {
                term: math.log1p(w) * self.idf.get(term, 1.0)
                for term, w in tf.items()
                if w > 0.0
            }
            self.doc_sparse_weights.append(weights)
            for term, sw in weights.items():
                self._inverted.setdefault(term, []).append((doc_idx, sw))

    def encode_sparse_terms(self, text: str, *, is_query: bool = True) -> dict[str, float]:
        """将任意查询或文档文本编码为对数饱和稀疏词权字典 `{term: log1p(w) * idf}`。"""
        if not text:
            return {}
        if is_query:
            tf = self.term_weighter.extract_weighted_terms(
                text,
                expand_synonyms=True,
                synonym_decay=self.synonym_decay,
            )
        else:
            tf = self._extract_doc_tf(text)
        return {
            term: float(math.log1p(w) * self.idf.get(term, 1.0))
            for term, w in tf.items()
            if w > 0.0
        }

    def encode_sparse_vector(
        self,
        text: str,
        *,
        is_query: bool = True,
    ) -> tuple[list[int], list[float]]:
        """编码为 `(sorted_indices, values)` 稀疏槽位向量，直接兼容 Qdrant `SparseVector`。"""
        sparse_terms = self.encode_sparse_terms(text, is_query=is_query)
        idx_val: dict[int, float] = {}
        for term, sw in sparse_terms.items():
            slot = term_to_sparse_idx(term, self.vocab_space)
            idx_val[slot] = idx_val.get(slot, 0.0) + float(sw)
        indices = sorted(idx_val.keys())
        values = [float(idx_val[i]) for i in indices]
        return indices, values

    def encode_document_sparse_vector(self, doc_index: int) -> tuple[list[int], list[float]]:
        """复用已建索引的第 `doc_index` 篇文档稀疏词权表直接打包 Qdrant 槽位（零重复计算）。"""
        weights = self.doc_sparse_weights[doc_index]
        idx_val: dict[int, float] = {}
        for term, sw in weights.items():
            slot = term_to_sparse_idx(term, self.vocab_space)
            idx_val[slot] = idx_val.get(slot, 0.0) + float(sw)
        indices = sorted(idx_val.keys())
        values = [float(idx_val[i]) for i in indices]
        return indices, values

    def score_all(self, query: str) -> dict[str, float]:
        """利用倒排索引高效计算查询稀疏向量与全库文档的内积得分映射。"""
        if not self.documents:
            return {}
        q_sparse = self.encode_sparse_terms(query, is_query=True)
        raw_scores = [0.0] * len(self.documents)
        for term, qw in q_sparse.items():
            postings = self._inverted.get(term)
            if not postings:
                continue
            for doc_idx, dw in postings:
                raw_scores[doc_idx] += qw * dw
        return {
            doc.chunk_id: float(sc)
            for doc, sc in zip(self.documents, raw_scores, strict=False)
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []
        score_map = self.score_all(query)
        matched = [
            (doc, score_map[doc.chunk_id])
            for doc in self.documents
            if matches_filters(doc, filters)
        ]
        matched.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievalHit(document=doc, score=float(sc), source=self.channel_name, rank=idx)
            for idx, (doc, sc) in enumerate(matched[:top_k], start=1)
        ]


__all__ = [
    "DEFAULT_CUSTOM_WORDS",
    "DEFAULT_SYNONYM_MAP",
    "RAGFLOW_POS_WEIGHTS",
    "EXACT_ID_PATTERN",
    "term_to_sparse_idx",
    "RAGFlowTermWeighter",
    "ExactIDRetriever",
    "BM25Retriever",
    "SparseLexicalRetriever",
]
