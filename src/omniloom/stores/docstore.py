"""零外部依赖的持久化 SQLiteDocStore（父块原文回查 + 文档级幂等台账 + 视觉资产关联）。

设计要点（继承并加固自 57 号持久化存储架构）：
1. 仅依赖 Python 标准库 `sqlite3`，开启 WAL 模式与 `busy_timeout`，支持高并发读与事务级原子写。
2. 零耦合适配：既接受普通字典 `dict[str, Any]`，也直接兼容具备 `model_dump()` / `to_dict()` /
   `chunk_id` 属性的切片对象（供 `omniloom.chunking` 与 `omniloom.pipeline` 无缝复用）。
3. 事务级文档幂等清理：`delete_document(doc_id)` 同步清除父块表、文档台账表与视觉资产表中的旧数据，
   杜绝重复入库产生脏旧父块或幽灵资产。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self


def _serialize_parent_item(item: Any) -> tuple[str, str, str, str, str, str]:
    """将字典或结构化 Chunk 对象规范提取为 `(chunk_id, doc_id, source_name, strategy, chunk_role, payload_json)`。"""
    if isinstance(item, Mapping):
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        chunk_id = str(item.get("chunk_id") or item.get("id") or "")
        doc_id = str(item.get("doc_id") or meta.get("doc_id") or "")
        source_name = str(item.get("source_name") or meta.get("source_name") or "")
        strategy = str(item.get("strategy") or meta.get("strategy") or "")
        chunk_role = str(item.get("chunk_role") or meta.get("chunk_role") or "parent")
        payload_json = json.dumps(dict(item), ensure_ascii=False)
        return chunk_id, doc_id, source_name, strategy, chunk_role, payload_json

    # 兼容 Pydantic BaseModel 或 dataclass 切片对象
    if hasattr(item, "model_dump"):
        raw_dict = item.model_dump(mode="json")
        payload_json = json.dumps(raw_dict, ensure_ascii=False)
    elif hasattr(item, "to_dict"):
        raw_dict = item.to_dict()
        payload_json = json.dumps(raw_dict, ensure_ascii=False)
    else:
        raise TypeError(f"无法序列化父块对象类型：{type(item).__name__}")

    meta_obj = getattr(item, "metadata", None)
    chunk_id = str(getattr(item, "chunk_id", None) or raw_dict.get("chunk_id") or raw_dict.get("id") or "")
    doc_id = str(
        (getattr(meta_obj, "doc_id", None) if meta_obj is not None else None)
        or raw_dict.get("doc_id")
        or (raw_dict.get("metadata") or {}).get("doc_id")
        or ""
    )
    source_name = str(
        (getattr(meta_obj, "source_name", None) if meta_obj is not None else None)
        or raw_dict.get("source_name")
        or (raw_dict.get("metadata") or {}).get("source_name")
        or ""
    )
    strategy = str(
        (getattr(meta_obj, "strategy", None) if meta_obj is not None else None)
        or raw_dict.get("strategy")
        or (raw_dict.get("metadata") or {}).get("strategy")
        or ""
    )
    chunk_role = str(
        (getattr(meta_obj, "chunk_role", None) if meta_obj is not None else None)
        or raw_dict.get("chunk_role")
        or (raw_dict.get("metadata") or {}).get("chunk_role")
        or "parent"
    )
    return chunk_id, doc_id, source_name, strategy, chunk_role, payload_json


class SQLiteDocStore:
    """基于内置 SQLite (WAL) 的持久化 DocStore：支撑父块回查、文档入库台账与视觉资产关联。"""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._closed = False
        self._init_schema()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=self._busy_timeout_ms / 1000.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms};")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        """幂等创建父块表、文档入库台账表与视觉资产关联表。"""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    chunk_role TEXT NOT NULL,
                    chunk_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_parent_doc_id ON parent_chunks(doc_id);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingested_documents (
                    doc_id TEXT PRIMARY KEY,
                    source_name TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    vector_count INTEGER NOT NULL,
                    parent_count INTEGER NOT NULL,
                    vision_asset_count INTEGER NOT NULL,
                    labels_json TEXT NOT NULL,
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vision_assets (
                    asset_key TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_vision_doc_id ON vision_assets(doc_id);")

    # ==================== 文档级幂等管理 ====================

    def delete_document(self, doc_id: str) -> dict[str, int]:
        """在单一事务内原子删除某 `doc_id` 对应的全部旧父块、视觉资产与文档台账。"""
        with self._connect() as conn:
            cur_p = conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            cur_v = conn.execute("DELETE FROM vision_assets WHERE doc_id = ?", (doc_id,))
            cur_d = conn.execute("DELETE FROM ingested_documents WHERE doc_id = ?", (doc_id,))
            return {
                "parents_deleted": int(cur_p.rowcount or 0),
                "vision_assets_deleted": int(cur_v.rowcount or 0),
                "documents_deleted": int(cur_d.rowcount or 0),
            }

    def record_document(
        self,
        *,
        doc_id: str,
        source_name: str,
        doc_type: str = "",
        strategy: str = "",
        backend: str = "",
        vector_count: int = 0,
        parent_count: int = 0,
        vision_asset_count: int = 0,
        labels: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """幂等登记或刷新文档入库台账记录。"""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ingested_documents
                (doc_id, source_name, doc_type, strategy, backend, vector_count, parent_count,
                 vision_asset_count, labels_json, extra_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    source_name,
                    doc_type,
                    strategy,
                    backend,
                    int(vector_count),
                    int(parent_count),
                    int(vision_asset_count),
                    json.dumps(dict(labels or {}), ensure_ascii=False),
                    json.dumps(dict(extra or {}), ensure_ascii=False),
                    now,
                ),
            )

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """按 `doc_id` 精确查询单份已入库文档台账。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT doc_id, source_name, doc_type, strategy, backend, vector_count,
                       parent_count, vision_asset_count, labels_json, extra_json, updated_at
                FROM ingested_documents WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "doc_id": row[0],
            "source_name": row[1],
            "doc_type": row[2],
            "strategy": row[3],
            "backend": row[4],
            "vector_count": int(row[5]),
            "parent_count": int(row[6]),
            "vision_asset_count": int(row[7]),
            "labels": json.loads(row[8] or "{}"),
            "extra": json.loads(row[9] or "{}"),
            "updated_at": row[10],
        }

    def has_document(self, doc_id: str) -> bool:
        """判断指定 `doc_id` 是否已在入库台账中登记。"""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM ingested_documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return row is not None

    def list_documents(self) -> list[dict[str, Any]]:
        """按更新时间倒序列出全部已入库文档台账。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, source_name, doc_type, strategy, backend, vector_count,
                       parent_count, vision_asset_count, labels_json, extra_json, updated_at
                FROM ingested_documents ORDER BY updated_at DESC
                """
            ).fetchall()
        return [
            {
                "doc_id": r[0],
                "source_name": r[1],
                "doc_type": r[2],
                "strategy": r[3],
                "backend": r[4],
                "vector_count": int(r[5]),
                "parent_count": int(r[6]),
                "vision_asset_count": int(r[7]),
                "labels": json.loads(r[8] or "{}"),
                "extra": json.loads(r[9] or "{}"),
                "updated_at": r[10],
            }
            for r in rows
        ]

    # ==================== 父块持久化与 O(1) 回查 ====================

    def upsert_parents(self, parents: Sequence[Any]) -> int:
        """批量持久化父块或文档级摘要块（支持 dict 或 Chunk 模型对象，按 `chunk_id` 幂等覆盖）。"""
        if not parents:
            return 0
        now = datetime.now(UTC).isoformat()
        rows = []
        for item in parents:
            chunk_id, doc_id, source_name, strategy, chunk_role, payload_json = _serialize_parent_item(item)
            if not chunk_id:
                raise ValueError("父块记录缺少 chunk_id / id 字段")
            rows.append((chunk_id, doc_id, source_name, strategy, chunk_role, payload_json, now))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO parent_chunks
                (chunk_id, doc_id, source_name, strategy, chunk_role, chunk_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_parent(self, parent_id: str) -> dict[str, Any] | None:
        """按 `parent_id` 执行 O(1) 主键回查完整父块字典。"""
        if not parent_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT chunk_json FROM parent_chunks WHERE chunk_id = ?", (parent_id,)).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def get_parents(self, parent_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """批量回查多个父块，返回 `{parent_id: chunk_dict}` 映射。"""
        clean_ids = [pid for pid in parent_ids if pid]
        if not clean_ids:
            return {}
        placeholders = ",".join("?" for _ in clean_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT chunk_id, chunk_json FROM parent_chunks WHERE chunk_id IN ({placeholders})",
                clean_ids,
            ).fetchall()
        return {r[0]: json.loads(r[1]) for r in rows}

    def get_parents_by_doc_id(self, doc_id: str) -> list[dict[str, Any]]:
        """查询某文档归属的全部父块记录。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_json FROM parent_chunks WHERE doc_id = ? ORDER BY chunk_id ASC",
                (doc_id,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def count_parents(self, doc_id: str | None = None) -> int:
        """统计全部或指定文档的父块数量。"""
        with self._connect() as conn:
            if doc_id is not None:
                row = conn.execute("SELECT COUNT(*) FROM parent_chunks WHERE doc_id = ?", (doc_id,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()
        return int(row[0] if row else 0)

    # ==================== 旁路视觉资产台账 ====================

    def upsert_vision_assets(self, doc_id: str, assets: Sequence[Mapping[str, Any]]) -> int:
        """批量持久化文档关联的视觉资产（图片/图表/表格截图 URI 与 PDF bbox）。"""
        if not assets:
            return 0
        now = datetime.now(UTC).isoformat()
        rows = []
        for idx, asset in enumerate(assets):
            key_hint = asset.get("asset_key") or asset.get("asset_uri") or asset.get("img_path") or asset.get("block_id") or idx
            asset_key = f"{doc_id}::{idx:04d}::{key_hint}"
            rows.append((asset_key, doc_id, json.dumps(dict(asset), ensure_ascii=False), now))

        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO vision_assets (asset_key, doc_id, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def get_vision_assets(self, doc_id: str) -> list[dict[str, Any]]:
        """查询指定文档关联的全部视觉资产记录。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM vision_assets WHERE doc_id = ? ORDER BY asset_key ASC",
                (doc_id,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def stats(self) -> dict[str, Any]:
        """返回 DocStore 三张核心表的汇总计数与磁盘体积。"""
        with self._connect() as conn:
            docs_cnt = int(conn.execute("SELECT COUNT(*) FROM ingested_documents").fetchone()[0])
            parents_cnt = int(conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0])
            assets_cnt = int(conn.execute("SELECT COUNT(*) FROM vision_assets").fetchone()[0])
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "documents": docs_cnt,
            "parents": parents_cnt,
            "vision_assets": assets_cnt,
            "size_bytes": size_bytes,
        }

    def close(self) -> None:
        """标记关闭状态（SQLite 短事务连接在每次操作结束时自动关闭）。"""
        self._closed = True


__all__ = ["SQLiteDocStore"]
