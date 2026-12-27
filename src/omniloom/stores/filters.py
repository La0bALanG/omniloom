"""跨异构向量库统一的声明式标量过滤 AST（MetadataFilter）与各引擎原生编译器。

核心能力：
1. 统一声明式 AST：支持流式构造（`MetadataFilter.eq / ne / in_ / nin / gt / gte / lt / lte / and_ / or_ / not_`、
   `&` / `|` / `~` 位运算符）以及开发高频的字典简写（如 `{"dept": "rd", "effective_year": {"$gte": 2025}}`）。
2. 纯 Python 精确求值器：`flt.matches(metadata)`，供 NumPy / FAISS 白名单计算及各引擎结果一致性校验复用。
3. 五大原生向量库预过滤编译器：
   - Qdrant (`models.Filter`)
   - Milvus (`str` 布尔表达式)
   - ChromaDB (`where` 字典，含德摩根定律自动下推 `$not`)
   - LanceDB (DataFusion SQL `WHERE` 谓词)
   - Redis RediSearch (`FT.SEARCH` TAG/NUMERIC 预过滤前缀)
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from omniloom.errors import FilterSyntaxError, OptionalDependencyError

ComparisonOp = Literal["eq", "ne", "in", "nin", "gt", "gte", "lt", "lte"]
LogicalOp = Literal["and", "or", "not"]

_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COMPARISON_OPS: frozenset[str] = frozenset({"eq", "ne", "in", "nin", "gt", "gte", "lt", "lte"})
_RANGE_OPS: frozenset[str] = frozenset({"gt", "gte", "lt", "lte"})
_DICT_OP_MAP: dict[str, ComparisonOp] = {
    "$eq": "eq",
    "$ne": "ne",
    "$in": "in",
    "$nin": "nin",
    "$gt": "gt",
    "$gte": "gte",
    "$lt": "lt",
    "$lte": "lte",
}

# RediSearch TAG 值中需要反斜杠转义的保留符号
_REDIS_TAG_ESCAPE_RE = re.compile(r'([,.<>{}\[\]"\':;!@#$%^&*()\-+=~ /\\|])')


def _is_number(value: Any) -> bool:
    """判断是否为有效数值（严格排除 bool，防止 Python 中 True==1 语义污染）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_scalar(value: Any) -> bool:
    """判断是否为跨引擎兼容的标量字面值（str / int / float / bool）。"""
    return isinstance(value, (str, int, float, bool))


def _validate_field_name(field: str) -> str:
    """校验标量过滤字段名，杜绝 SQL/表达式注入。"""
    if not isinstance(field, str) or not _FIELD_NAME_RE.match(field):
        raise FilterSyntaxError(
            f"非法过滤字段名 '{field}'：仅允许字母或下划线开头，且只包含字母、数字与下划线"
        )
    return field


def _validate_leaf(field: str, op: ComparisonOp, value: Any) -> tuple[str, ComparisonOp, Any]:
    """校验单条叶节点过滤条件的字段名、操作符与取值类型。"""
    clean_field = _validate_field_name(field)
    if op not in _COMPARISON_OPS:
        raise FilterSyntaxError(f"不支持的过滤操作符 '{op}'")
    if op in ("in", "nin"):
        if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, set, frozenset)):
            raise FilterSyntaxError(f"操作符 '{op}' 的值必须为非字符串列表或集合，当前类型={type(value).__name__}")
        items = list(value)
        for item in items:
            if not _is_scalar(item):
                raise FilterSyntaxError(f"操作符 '{op}' 集合元素必须为标量，收到 {type(item).__name__}")
        return clean_field, op, items
    if op in _RANGE_OPS:
        if not _is_number(value):
            raise FilterSyntaxError(f"范围操作符 '{op}' 仅支持 int/float 数值，收到 {value!r}")
        return clean_field, op, value
    # eq / ne
    if not _is_scalar(value):
        raise FilterSyntaxError(f"操作符 '{op}' 的值必须为标量 (str/int/float/bool)，收到 {type(value).__name__}")
    return clean_field, op, value


@dataclass(frozen=True, slots=True)
class FieldCondition:
    """叶节点标量比较条件（如 `dept == 'rd'` 或 `effective_year >= 2025`）。"""

    field: str
    op: ComparisonOp
    value: Any


class MetadataFilter:
    """跨异构向量库统一的声明式标量过滤 AST 节点。"""

    __slots__ = ("kind", "condition", "children")

    def __init__(
        self,
        *,
        kind: Literal["leaf", "and", "or", "not"],
        condition: FieldCondition | None = None,
        children: tuple[MetadataFilter, ...] = (),
    ) -> None:
        self.kind = kind
        self.condition = condition
        self.children = children

    # ==================== 流式构造工厂方法 ====================

    @classmethod
    def eq(cls, field: str, value: str | int | float | bool) -> MetadataFilter:
        """构造等值匹配条件：`field == value`。"""
        f, op, v = _validate_leaf(field, "eq", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def ne(cls, field: str, value: str | int | float | bool) -> MetadataFilter:
        """构造不等匹配条件：`field != value`。"""
        f, op, v = _validate_leaf(field, "ne", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def in_(cls, field: str, values: Sequence[Any] | set[Any]) -> MetadataFilter:
        """构造集合包含条件：`field in values`。"""
        f, op, v = _validate_leaf(field, "in", values)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def nin(cls, field: str, values: Sequence[Any] | set[Any]) -> MetadataFilter:
        """构造集合排除条件：`field not in values`。"""
        f, op, v = _validate_leaf(field, "nin", values)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def gt(cls, field: str, value: int | float) -> MetadataFilter:
        """构造严格大于条件：`field > value`。"""
        f, op, v = _validate_leaf(field, "gt", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def gte(cls, field: str, value: int | float) -> MetadataFilter:
        """构造大于等于条件：`field >= value`。"""
        f, op, v = _validate_leaf(field, "gte", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def lt(cls, field: str, value: int | float) -> MetadataFilter:
        """构造严格小于条件：`field < value`。"""
        f, op, v = _validate_leaf(field, "lt", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def lte(cls, field: str, value: int | float) -> MetadataFilter:
        """构造小于等于条件：`field <= value`。"""
        f, op, v = _validate_leaf(field, "lte", value)
        return cls(kind="leaf", condition=FieldCondition(f, op, v))

    @classmethod
    def and_(cls, *conditions: MetadataFilter | Mapping[str, Any]) -> MetadataFilter:
        """构造逻辑与组合条件（自动扁平化嵌套 `and_`）。"""
        flat: list[MetadataFilter] = []
        for raw in conditions:
            node = parse_filter(raw)
            if node is None:
                continue
            if node.kind == "and":
                flat.extend(node.children)
            else:
                flat.append(node)
        if not flat:
            raise FilterSyntaxError("and_() 至少需要一个非空子条件")
        if len(flat) == 1:
            return flat[0]
        return cls(kind="and", children=tuple(flat))

    @classmethod
    def or_(cls, *conditions: MetadataFilter | Mapping[str, Any]) -> MetadataFilter:
        """构造逻辑或组合条件（自动扁平化嵌套 `or_`）。"""
        flat: list[MetadataFilter] = []
        for raw in conditions:
            node = parse_filter(raw)
            if node is None:
                continue
            if node.kind == "or":
                flat.extend(node.children)
            else:
                flat.append(node)
        if not flat:
            raise FilterSyntaxError("or_() 至少需要一个非空子条件")
        if len(flat) == 1:
            return flat[0]
        return cls(kind="or", children=tuple(flat))

    @classmethod
    def not_(cls, condition: MetadataFilter | Mapping[str, Any]) -> MetadataFilter:
        """构造逻辑非取反条件。"""
        node = parse_filter(condition)
        if node is None:
            raise FilterSyntaxError("not_() 的子条件不能为空")
        return cls(kind="not", children=(node,))

    # ==================== Python 位运算符语法糖 ====================

    def __and__(self, other: MetadataFilter | Mapping[str, Any]) -> MetadataFilter:
        return MetadataFilter.and_(self, other)

    def __or__(self, other: MetadataFilter | Mapping[str, Any]) -> MetadataFilter:
        return MetadataFilter.or_(self, other)

    def __invert__(self) -> MetadataFilter:
        return MetadataFilter.not_(self)

    # ==================== 字典简写解析与序列化 ====================

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> MetadataFilter | None:
        """将开发者常用的字典简写语法解析为强类型 `MetadataFilter` AST。

        支持示例：
            {"dept": "rd", "effective_year": {"$gte": 2025}, "status": {"$ne": "deprecated"}}
            {"$or": [{"acl_role": "public"}, {"dept": {"$in": ["rd", "ops"]}}]}
            {"$not": {"status": "deprecated"}}
        """
        if not isinstance(spec, Mapping):
            raise FilterSyntaxError(f"过滤字典必须为 Mapping 类型，当前收到 {type(spec).__name__}")
        if not spec:
            return None

        nodes: list[MetadataFilter] = []
        for key, val in spec.items():
            if key == "$and":
                if not isinstance(val, Sequence) or isinstance(val, (str, bytes)) or not val:
                    raise FilterSyntaxError("$and 必须对应非空子条件列表")
                nodes.append(cls.and_(*val))
            elif key == "$or":
                if not isinstance(val, Sequence) or isinstance(val, (str, bytes)) or not val:
                    raise FilterSyntaxError("$or 必须对应非空子条件列表")
                nodes.append(cls.or_(*val))
            elif key == "$not":
                if not isinstance(val, (Mapping, MetadataFilter)):
                    raise FilterSyntaxError("$not 必须对应子条件字典或 MetadataFilter")
                nodes.append(cls.not_(val))
            elif key.startswith("$"):
                raise FilterSyntaxError(f"不支持的顶层逻辑操作符 '{key}'")
            else:
                _validate_field_name(key)
                if isinstance(val, Mapping):
                    if not val:
                        raise FilterSyntaxError(f"字段 '{key}' 的操作符字典不能为空")
                    for op_key, op_val in val.items():
                        if op_key == "$not":
                            if isinstance(op_val, Mapping):
                                sub = cls.from_dict({key: op_val})
                                if sub is None:
                                    raise FilterSyntaxError(f"字段 '{key}' 的 $not 子句不能为空")
                                nodes.append(cls.not_(sub))
                            else:
                                nodes.append(cls.not_(cls.eq(key, op_val)))
                        elif op_key in _DICT_OP_MAP:
                            f, op, clean_v = _validate_leaf(key, _DICT_OP_MAP[op_key], op_val)
                            nodes.append(cls(kind="leaf", condition=FieldCondition(f, op, clean_v)))
                        else:
                            raise FilterSyntaxError(f"字段 '{key}' 包含不支持的操作符 '{op_key}'")
                else:
                    nodes.append(cls.eq(key, val))

        if not nodes:
            return None
        return nodes[0] if len(nodes) == 1 else cls.and_(*nodes)

    def to_dict(self) -> dict[str, Any]:
        """将 AST 序列化为标准字典表示（便于日志审计与跨进程传输）。"""
        if self.kind == "leaf" and self.condition is not None:
            c = self.condition
            return {c.field: {f"${c.op}": c.value}}
        if self.kind == "and":
            return {"$and": [child.to_dict() for child in self.children]}
        if self.kind == "or":
            return {"$or": [child.to_dict() for child in self.children]}
        if self.kind == "not":
            return {"$not": self.children[0].to_dict()}
        raise FilterSyntaxError(f"未知的过滤节点类型 '{self.kind}'")

    def referenced_fields(self) -> set[str]:
        """收集过滤表达式中引用的全部标量字段名。"""
        if self.kind == "leaf" and self.condition is not None:
            return {self.condition.field}
        out: set[str] = set()
        for child in self.children:
            out.update(child.referenced_fields())
        return out

    def infer_numeric_fields(self) -> set[str]:
        """根据比较操作符与字面量类型推断需要按数值索引处理的字段集合。"""
        if self.kind == "leaf" and self.condition is not None:
            c = self.condition
            if c.op in _RANGE_OPS:
                return {c.field}
            if c.op in ("eq", "ne") and _is_number(c.value):
                return {c.field}
            if c.op in ("in", "nin") and c.value and all(_is_number(x) for x in c.value):
                return {c.field}
            return set()
        out: set[str] = set()
        for child in self.children:
            out.update(child.infer_numeric_fields())
        return out

    # ==================== 纯 Python 精确求值器 ====================

    def matches(self, metadata: Mapping[str, Any] | None) -> bool:
        """在纯 Python 层精确求值当前过滤条件是否命中给定 `metadata`。"""
        meta = metadata or {}
        if self.kind == "leaf" and self.condition is not None:
            return _eval_leaf(self.condition, meta)
        if self.kind == "and":
            return all(child.matches(meta) for child in self.children)
        if self.kind == "or":
            return any(child.matches(meta) for child in self.children)
        if self.kind == "not":
            return not self.children[0].matches(meta)
        return False

    def __repr__(self) -> str:
        return f"MetadataFilter({self.to_dict()!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetadataFilter):
            return False
        return self.kind == other.kind and self.condition == other.condition and self.children == other.children


def _scalar_equals(a: Any, b: Any) -> bool:
    """类型安全的标量等值判定（严格区分 bool 与 int，兼容 int 与 float 数值相等）。"""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if _is_number(a) and _is_number(b):
        return float(a) == float(b)
    return a == b


def _eval_leaf(cond: FieldCondition, meta: Mapping[str, Any]) -> bool:
    """对单条叶节点条件执行纯 Python 精确匹配。"""
    exists = cond.field in meta and meta[cond.field] is not None
    actual = meta.get(cond.field)

    if cond.op == "eq":
        return exists and _scalar_equals(actual, cond.value)
    if cond.op == "ne":
        return (not exists) or (not _scalar_equals(actual, cond.value))
    if cond.op == "in":
        return exists and any(_scalar_equals(actual, item) for item in cond.value)
    if cond.op == "nin":
        return (not exists) or all(not _scalar_equals(actual, item) for item in cond.value)

    # 范围比较要求字段存在且为有效数值
    if not exists or not _is_number(actual):
        return False
    a_num = float(actual)
    v_num = float(cond.value)
    if cond.op == "gt":
        return a_num > v_num
    if cond.op == "gte":
        return a_num >= v_num
    if cond.op == "lt":
        return a_num < v_num
    if cond.op == "lte":
        return a_num <= v_num
    return False


def parse_filter(raw: MetadataFilter | Mapping[str, Any] | None) -> MetadataFilter | None:
    """将 `None` / 字典简写 / `MetadataFilter` 统一规范化为 `MetadataFilter | None`。"""
    if raw is None:
        return None
    if isinstance(raw, MetadataFilter):
        return raw
    if isinstance(raw, Mapping):
        return MetadataFilter.from_dict(raw)
    raise FilterSyntaxError(
        f"不支持的过滤条件类型 '{type(raw).__name__}'，请传入 MetadataFilter 或字典简写"
    )


def combine_filters(
    filters: MetadataFilter | Mapping[str, Any] | None,
    *,
    doc_id: str | None = None,
) -> MetadataFilter | None:
    """将业务过滤条件与可选的 `doc_id` 精确匹配条件合并为单一过滤器。"""
    parsed = parse_filter(filters)
    if doc_id is None:
        return parsed
    doc_flt = MetadataFilter.eq("doc_id", str(doc_id))
    return doc_flt if parsed is None else MetadataFilter.and_(parsed, doc_flt)


# ==================== 各异构向量库原生预过滤编译器 ====================


def _negate_leaf(cond: FieldCondition) -> FieldCondition:
    """对叶节点操作符求逻辑补集（用于德摩根定律下推 `$not`）。"""
    flip: dict[ComparisonOp, ComparisonOp] = {
        "eq": "ne",
        "ne": "eq",
        "in": "nin",
        "nin": "in",
        "gt": "lte",
        "gte": "lt",
        "lt": "gte",
        "lte": "gt",
    }
    return FieldCondition(cond.field, flip[cond.op], cond.value)


def _push_down_not(node: MetadataFilter) -> MetadataFilter:
    """应用德摩根定律将 `not` 下推至叶节点，消除内部逻辑非节点（ChromaDB 必需）。"""
    if node.kind == "leaf":
        return node
    if node.kind == "and":
        return MetadataFilter.and_(*(_push_down_not(c) for c in node.children))
    if node.kind == "or":
        return MetadataFilter.or_(*(_push_down_not(c) for c in node.children))
    # node.kind == "not"
    inner = node.children[0]
    if inner.kind == "leaf" and inner.condition is not None:
        return MetadataFilter(kind="leaf", condition=_negate_leaf(inner.condition))
    if inner.kind == "not":
        return _push_down_not(inner.children[0])
    if inner.kind == "and":
        return MetadataFilter.or_(*(_push_down_not(MetadataFilter.not_(c)) for c in inner.children))
    if inner.kind == "or":
        return MetadataFilter.and_(*(_push_down_not(MetadataFilter.not_(c)) for c in inner.children))
    raise FilterSyntaxError(f"无法化简取反节点：{node}")


def compile_qdrant_filter(flt: MetadataFilter | Mapping[str, Any] | None) -> Any:
    """将统一 `MetadataFilter` 编译为 `qdrant_client.models.Filter` 原生对象。"""
    parsed = parse_filter(flt)
    if parsed is None:
        return None
    try:
        from qdrant_client import models
    except ImportError as exc:
        raise OptionalDependencyError("qdrant-client", "qdrant", "Qdrant 过滤器编译") from exc

    def _compile_node(node: MetadataFilter) -> Any:
        if node.kind == "leaf" and node.condition is not None:
            c = node.condition
            if c.op == "eq":
                # Qdrant MatchValue 仅支持 bool/int/str，float 等值用闭区间 Range 精确表达
                if isinstance(c.value, float):
                    return models.FieldCondition(key=c.field, range=models.Range(gte=c.value, lte=c.value))
                return models.FieldCondition(key=c.field, match=models.MatchValue(value=c.value))
            if c.op == "ne":
                if isinstance(c.value, float):
                    cond = models.FieldCondition(key=c.field, range=models.Range(gte=c.value, lte=c.value))
                else:
                    cond = models.FieldCondition(key=c.field, match=models.MatchValue(value=c.value))
                return models.Filter(must_not=[cond])
            if c.op == "in":
                if not c.value:
                    # 空集合 IN 恒假：构造不可能成立的空区间
                    return models.FieldCondition(key=c.field, range=models.Range(gt=1, lt=0))
                if any(isinstance(v, float) for v in c.value):
                    return models.Filter(
                        should=[
                            models.FieldCondition(key=c.field, range=models.Range(gte=v, lte=v))
                            if isinstance(v, float)
                            else models.FieldCondition(key=c.field, match=models.MatchValue(value=v))
                            for v in c.value
                        ]
                    )
                return models.FieldCondition(key=c.field, match=models.MatchAny(any=list(c.value)))
            if c.op == "nin":
                if not c.value:
                    return models.Filter()
                if any(isinstance(v, float) for v in c.value):
                    inner = models.Filter(
                        should=[
                            models.FieldCondition(key=c.field, range=models.Range(gte=v, lte=v))
                            if isinstance(v, float)
                            else models.FieldCondition(key=c.field, match=models.MatchValue(value=v))
                            for v in c.value
                        ]
                    )
                    return models.Filter(must_not=[inner])
                return models.Filter(
                    must_not=[models.FieldCondition(key=c.field, match=models.MatchAny(any=list(c.value)))]
                )
            if c.op == "gt":
                return models.FieldCondition(key=c.field, range=models.Range(gt=c.value))
            if c.op == "gte":
                return models.FieldCondition(key=c.field, range=models.Range(gte=c.value))
            if c.op == "lt":
                return models.FieldCondition(key=c.field, range=models.Range(lt=c.value))
            if c.op == "lte":
                return models.FieldCondition(key=c.field, range=models.Range(lte=c.value))
            raise FilterSyntaxError(f"Qdrant 不支持操作符 '{c.op}'")

        if node.kind == "and":
            return models.Filter(must=[_compile_node(child) for child in node.children])
        if node.kind == "or":
            return models.Filter(should=[_compile_node(child) for child in node.children])
        if node.kind == "not":
            return models.Filter(must_not=[_compile_node(node.children[0])])
        raise FilterSyntaxError(f"无法编译 Qdrant 节点 '{node.kind}'")

    compiled = _compile_node(parsed)
    if isinstance(compiled, models.Filter):
        return compiled
    return models.Filter(must=[compiled])


def _milvus_literal(value: Any) -> str:
    """将 Python 标量安全转义为 Milvus 过滤表达式字面量。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def compile_milvus_filter(flt: MetadataFilter | Mapping[str, Any] | None) -> str:
    """将统一 `MetadataFilter` 编译为 Milvus 原生布尔表达式字符串。"""
    parsed = parse_filter(flt)
    if parsed is None:
        return ""

    def _compile(node: MetadataFilter) -> str:
        if node.kind == "leaf" and node.condition is not None:
            c = node.condition
            if c.op == "eq":
                return f"{c.field} == {_milvus_literal(c.value)}"
            if c.op == "ne":
                return f"{c.field} != {_milvus_literal(c.value)}"
            if c.op == "in":
                if not c.value:
                    return "(1 == 0)"
                items = ", ".join(_milvus_literal(v) for v in c.value)
                return f"{c.field} in [{items}]"
            if c.op == "nin":
                if not c.value:
                    return "(1 == 1)"
                items = ", ".join(_milvus_literal(v) for v in c.value)
                return f"{c.field} not in [{items}]"
            op_map = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
            return f"{c.field} {op_map[c.op]} {_milvus_literal(c.value)}"
        if node.kind == "and":
            return "(" + " and ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "or":
            return "(" + " or ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "not":
            return f"(not ({_compile(node.children[0])}))"
        raise FilterSyntaxError(f"无法编译 Milvus 节点 '{node.kind}'")

    return _compile(parsed)


def compile_chroma_filter(flt: MetadataFilter | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """将统一 `MetadataFilter` 编译为 ChromaDB 原生 `where` 过滤字典。

    自动通过德摩根定律消除 `$not`，并避免生成长度小于 2 的 `$and`/`$or` 数组。
    """
    parsed = parse_filter(flt)
    if parsed is None:
        return None
    normalized = _push_down_not(parsed)

    def _compile(node: MetadataFilter) -> dict[str, Any]:
        if node.kind == "leaf" and node.condition is not None:
            c = node.condition
            return {c.field: {f"${c.op}": c.value}}
        if node.kind == "and":
            compiled = [_compile(ch) for ch in node.children]
            return compiled[0] if len(compiled) == 1 else {"$and": compiled}
        if node.kind == "or":
            compiled = [_compile(ch) for ch in node.children]
            return compiled[0] if len(compiled) == 1 else {"$or": compiled}
        raise FilterSyntaxError(f"无法编译 Chroma 节点 '{node.kind}'")

    return _compile(normalized)


def _sql_literal(value: Any) -> str:
    """将 Python 标量安全转义为 DataFusion / LanceDB SQL 字面量。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def compile_lancedb_filter(flt: MetadataFilter | Mapping[str, Any] | None) -> str | None:
    """将统一 `MetadataFilter` 编译为 LanceDB DataFusion SQL `WHERE` 谓词。"""
    parsed = parse_filter(flt)
    if parsed is None:
        return None

    def _compile(node: MetadataFilter) -> str:
        if node.kind == "leaf" and node.condition is not None:
            c = node.condition
            col = f'"{c.field}"'
            if c.op == "eq":
                return f"{col} = {_sql_literal(c.value)}"
            if c.op == "ne":
                return f"{col} != {_sql_literal(c.value)}"
            if c.op == "in":
                if not c.value:
                    return "(1 = 0)"
                items = ", ".join(_sql_literal(v) for v in c.value)
                return f"{col} IN ({items})"
            if c.op == "nin":
                if not c.value:
                    return "(1 = 1)"
                items = ", ".join(_sql_literal(v) for v in c.value)
                return f"{col} NOT IN ({items})"
            op_map = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
            return f"{col} {op_map[c.op]} {_sql_literal(c.value)}"
        if node.kind == "and":
            return "(" + " AND ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "or":
            return "(" + " OR ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "not":
            return f"(NOT ({_compile(node.children[0])}))"
        raise FilterSyntaxError(f"无法编译 LanceDB SQL 节点 '{node.kind}'")

    return _compile(parsed)


def _escape_redis_tag(value: Any) -> str:
    """对 RediSearch TAG 值中的特殊语法字符执行反斜杠转义。"""
    if isinstance(value, bool):
        raw = "true" if value else "false"
    else:
        raw = str(value)
    return _REDIS_TAG_ESCAPE_RE.sub(r"\\\1", raw)


def compile_redis_filter(
    flt: MetadataFilter | Mapping[str, Any] | None,
    *,
    numeric_fields: set[str] | frozenset[str] | None = None,
) -> str:
    """将统一 `MetadataFilter` 编译为 RediSearch `FT.SEARCH` 预过滤前缀。

    无过滤条件时返回 `"*"`；非空时返回形如 `(@dept:{rd} @effective_year:[2025 +inf])` 的查询前缀。
    """
    parsed = parse_filter(flt)
    if parsed is None:
        return "*"

    num_fields = set(numeric_fields or set()) | parsed.infer_numeric_fields()

    def _compile(node: MetadataFilter) -> str:
        if node.kind == "leaf" and node.condition is not None:
            c = node.condition
            is_num = c.field in num_fields
            if c.op == "eq":
                if is_num and _is_number(c.value):
                    return f"@{c.field}:[{c.value} {c.value}]"
                return f"@{c.field}:{{{_escape_redis_tag(c.value)}}}"
            if c.op == "ne":
                if is_num and _is_number(c.value):
                    return f"(-@{c.field}:[{c.value} {c.value}])"
                return f"(-@{c.field}:{{{_escape_redis_tag(c.value)}}})"
            if c.op == "in":
                if not c.value:
                    return "(-*)"
                if is_num and all(_is_number(v) for v in c.value):
                    parts = [f"@{c.field}:[{v} {v}]" for v in c.value]
                    return "(" + " | ".join(parts) + ")"
                joined = "|".join(_escape_redis_tag(v) for v in c.value)
                return f"@{c.field}:{{{joined}}}"
            if c.op == "nin":
                if not c.value:
                    return "*"
                if is_num and all(_is_number(v) for v in c.value):
                    parts = [f"@{c.field}:[{v} {v}]" for v in c.value]
                    return "(-(" + " | ".join(parts) + "))"
                joined = "|".join(_escape_redis_tag(v) for v in c.value)
                return f"(-@{c.field}:{{{joined}}})"
            if c.op == "gt":
                return f"@{c.field}:[({c.value} +inf]"
            if c.op == "gte":
                return f"@{c.field}:[{c.value} +inf]"
            if c.op == "lt":
                return f"@{c.field}:[-inf ({c.value}]"
            if c.op == "lte":
                return f"@{c.field}:[-inf {c.value}]"
            raise FilterSyntaxError(f"RediSearch 不支持操作符 '{c.op}'")

        if node.kind == "and":
            return "(" + " ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "or":
            return "(" + " | ".join(_compile(ch) for ch in node.children) + ")"
        if node.kind == "not":
            return f"(-({_compile(node.children[0])}))"
        raise FilterSyntaxError(f"无法编译 RediSearch 节点 '{node.kind}'")

    expr = _compile(parsed)
    return expr if expr.startswith("(") and expr.endswith(")") else f"({expr})"


__all__ = [
    "ComparisonOp",
    "LogicalOp",
    "FieldCondition",
    "MetadataFilter",
    "parse_filter",
    "combine_filters",
    "compile_qdrant_filter",
    "compile_milvus_filter",
    "compile_chroma_filter",
    "compile_lancedb_filter",
    "compile_redis_filter",
]
