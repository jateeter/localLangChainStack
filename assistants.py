"""Persistent assistant registry for clone agents (#3, A14 resource model).

In RealityEngine's Agent Server resource model implemented on open-source
primitives:
- a `graph` is the template machine's agent workflow;
- an `assistant` is a persisted graph + configuration created for a clone and
  step (carrying frame id, capability scope -- never a capability token itself --
  bound tool names, model, behavior id, and system instructions);
- versions record template/config revisions while an in-flight or parked thread
  remains pinned to the version it started on;
- deletion removes the assistant's discovery card, A2A reachability, store
  namespace, thread bindings, and LangGraph checkpoint rows.
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_FORBIDDEN_TOKEN_KEYS = frozenset({"bearer", "secret"})
DEFAULT_MODEL = "nemotron-3-nano:4b-mlx"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        for k, v in value.items():
            kl = str(k).lower()
            if "token" in kl or "authorization" in kl or kl in _FORBIDDEN_TOKEN_KEYS:
                return True
            if _contains_forbidden_key(v):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _validate_scope_and_metadata(capability_scope: Any, metadata: dict[str, Any]) -> None:
    if _contains_forbidden_key(capability_scope) or _contains_forbidden_key(metadata):
        raise ValueError("Assistant config may carry capability scope names, never capability tokens or secrets")


@dataclass(frozen=True)
class AssistantRecord:
    assistant_id: str
    version: int
    current_version: int
    status: str
    graph_id: str
    frame_id: str | None
    capability_scope: tuple[str, ...]
    tools: tuple[str, ...]
    model: str
    behavior_id: str | None
    system_prompt: str | None
    metadata: dict[str, Any]
    created_at: str
    updated_at: str
    # The behavior derived from the clone's own machine (derive.py), when the
    # assistant was created from one (RealityEngine_CI#841).
    behavior_doc: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "assistantId": self.assistant_id,
            "version": self.version,
            "currentVersion": self.current_version,
            "status": self.status,
            "graphId": self.graph_id,
            "capabilityScope": list(self.capability_scope),
            "tools": list(self.tools),
            "model": self.model,
            "metadata": self.metadata,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }
        if self.frame_id is not None:
            doc["frameId"] = self.frame_id
        if self.behavior_id is not None:
            doc["behaviorId"] = self.behavior_id
        if self.system_prompt is not None:
            doc["systemPrompt"] = self.system_prompt
        if self.behavior_doc is not None:
            doc["behavior"] = self.behavior_doc
        return doc


class AssistantRegistry:
    """SQLite-backed registry of assistants, versions, thread bindings, and scoped store."""

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        self.state_dir = Path(state_dir)
        self.db_path = self.state_dir / "assistants.sqlite"
        self._conn: sqlite3.Connection | None = None

    def start(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistants (
                    assistant_id TEXT PRIMARY KEY,
                    current_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistant_versions (
                    assistant_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    graph_id TEXT NOT NULL,
                    frame_id TEXT,
                    capability_scope TEXT NOT NULL,
                    tools TEXT NOT NULL,
                    model TEXT NOT NULL,
                    behavior_id TEXT,
                    system_prompt TEXT,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    behavior_doc TEXT,
                    PRIMARY KEY (assistant_id, version)
                )
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(assistant_versions)").fetchall()}
            if "behavior_doc" not in cols:
                self._conn.execute("ALTER TABLE assistant_versions ADD COLUMN behavior_doc TEXT")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistant_threads (
                    assistant_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    PRIMARY KEY (assistant_id, thread_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistant_store (
                    assistant_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (assistant_id, namespace, key)
                )
                """
            )

    def stop(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("AssistantRegistry is not started")
        return self._conn

    @staticmethod
    def _row_to_record(head: sqlite3.Row, ver: sqlite3.Row) -> AssistantRecord:
        return AssistantRecord(
            assistant_id=head["assistant_id"],
            version=int(ver["version"]),
            current_version=int(head["current_version"]),
            status=head["status"],
            graph_id=ver["graph_id"],
            frame_id=ver["frame_id"],
            capability_scope=tuple(json.loads(ver["capability_scope"])),
            tools=tuple(json.loads(ver["tools"])),
            model=ver["model"],
            behavior_id=ver["behavior_id"],
            system_prompt=ver["system_prompt"],
            metadata=json.loads(ver["metadata"]),
            created_at=ver["created_at"],
            updated_at=head["updated_at"],
            behavior_doc=json.loads(ver["behavior_doc"]) if ver["behavior_doc"] else None,
        )

    def create(
        self,
        assistant_id: str,
        *,
        graph_id: str = "default",
        frame_id: str | None = None,
        capability_scope: list[str] | tuple[str, ...] = (),
        tools: list[str] | tuple[str, ...] = (),
        model: str | None = None,
        behavior_id: str | None = None,
        system_prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
        behavior_doc: dict[str, Any] | None = None,
    ) -> AssistantRecord:
        aid = (assistant_id or "").strip()
        if not aid:
            raise ValueError("assistantId is required")
        scope_list = [str(s) for s in capability_scope]
        tool_list = [str(t) for t in tools]
        meta = dict(metadata or {})
        _validate_scope_and_metadata(scope_list, meta)
        resolved_model = (model or "").strip() or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        now = _now_iso()
        conn = self._db()
        existing = conn.execute(
            "SELECT status FROM assistants WHERE assistant_id = ?",
            (aid,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"Assistant {aid!r} already exists (status={existing['status']})")
        with conn:
            conn.execute(
                "INSERT INTO assistants (assistant_id, current_version, status, created_at, updated_at) "
                "VALUES (?, 1, 'active', ?, ?)",
                (aid, now, now),
            )
            conn.execute(
                "INSERT INTO assistant_versions "
                "(assistant_id, version, graph_id, frame_id, capability_scope, tools, model, behavior_id, system_prompt, metadata, created_at, behavior_doc) "
                "VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    aid,
                    graph_id,
                    frame_id,
                    json.dumps(scope_list),
                    json.dumps(tool_list),
                    resolved_model,
                    behavior_id,
                    system_prompt,
                    json.dumps(meta, sort_keys=True),
                    now,
                    json.dumps(behavior_doc, sort_keys=True) if behavior_doc is not None else None,
                ),
            )
        rec = self.get(aid)
        assert rec is not None
        return rec

    def update(self, assistant_id: str, **changes: Any) -> AssistantRecord | None:
        conn = self._db()
        head = conn.execute(
            "SELECT assistant_id, current_version, status, created_at, updated_at "
            "FROM assistants WHERE assistant_id = ? AND status = 'active'",
            (assistant_id,),
        ).fetchone()
        if head is None:
            return None
        current = self.get(assistant_id)
        assert current is not None
        next_version = int(head["current_version"]) + 1
        graph_id = str(changes.get("graph_id", current.graph_id))
        frame_id = changes["frame_id"] if "frame_id" in changes else current.frame_id
        scope_list = [str(s) for s in changes.get("capability_scope", current.capability_scope)]
        tool_list = [str(t) for t in changes.get("tools", current.tools)]
        model = str(changes.get("model") or current.model)
        behavior_id = changes["behavior_id"] if "behavior_id" in changes else current.behavior_id
        system_prompt = changes["system_prompt"] if "system_prompt" in changes else current.system_prompt
        meta = dict(changes.get("metadata", current.metadata))
        behavior_doc = changes["behavior_doc"] if "behavior_doc" in changes else current.behavior_doc
        _validate_scope_and_metadata(scope_list, meta)
        now = _now_iso()
        with conn:
            conn.execute(
                "UPDATE assistants SET current_version = ?, updated_at = ? WHERE assistant_id = ?",
                (next_version, now, assistant_id),
            )
            conn.execute(
                "INSERT INTO assistant_versions "
                "(assistant_id, version, graph_id, frame_id, capability_scope, tools, model, behavior_id, system_prompt, metadata, created_at, behavior_doc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    assistant_id,
                    next_version,
                    graph_id,
                    frame_id,
                    json.dumps(scope_list),
                    json.dumps(tool_list),
                    model,
                    behavior_id,
                    system_prompt,
                    json.dumps(meta, sort_keys=True),
                    now,
                    json.dumps(behavior_doc, sort_keys=True) if behavior_doc is not None else None,
                ),
            )
        return self.get(assistant_id)

    def get(self, assistant_id: str, version: int | None = None, *, include_deleted: bool = False) -> AssistantRecord | None:
        conn = self._db()
        if include_deleted:
            head = conn.execute(
                "SELECT assistant_id, current_version, status, created_at, updated_at FROM assistants WHERE assistant_id = ?",
                (assistant_id,),
            ).fetchone()
        else:
            head = conn.execute(
                "SELECT assistant_id, current_version, status, created_at, updated_at FROM assistants WHERE assistant_id = ? AND status = 'active'",
                (assistant_id,),
            ).fetchone()
        if head is None:
            return None
        target_version = int(head["current_version"]) if version is None else int(version)
        ver = conn.execute(
            "SELECT * FROM assistant_versions WHERE assistant_id = ? AND version = ?",
            (assistant_id, target_version),
        ).fetchone()
        if ver is None:
            return None
        return self._row_to_record(head, ver)

    def is_deleted(self, assistant_id: str) -> bool:
        conn = self._db()
        row = conn.execute(
            "SELECT status FROM assistants WHERE assistant_id = ?",
            (assistant_id,),
        ).fetchone()
        return row is not None and row["status"] != "active"

    def list_active(self, frame_id: str | None = None) -> list[AssistantRecord]:
        conn = self._db()
        heads = conn.execute(
            "SELECT assistant_id, current_version, status, created_at, updated_at "
            "FROM assistants WHERE status = 'active' ORDER BY created_at, assistant_id"
        ).fetchall()
        out: list[AssistantRecord] = []
        for head in heads:
            ver = conn.execute(
                "SELECT * FROM assistant_versions WHERE assistant_id = ? AND version = ?",
                (head["assistant_id"], head["current_version"]),
            ).fetchone()
            if ver is None:
                continue
            rec = self._row_to_record(head, ver)
            if frame_id is None or rec.frame_id == frame_id:
                out.append(rec)
        return out

    def bind_thread(self, assistant_id: str, thread_id: str, version: int) -> None:
        conn = self._db()
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO assistant_threads (assistant_id, thread_id, version) VALUES (?, ?, ?)",
                (assistant_id, thread_id, int(version)),
            )

    def thread_version(self, assistant_id: str, thread_id: str) -> int | None:
        conn = self._db()
        row = conn.execute(
            "SELECT version FROM assistant_threads WHERE assistant_id = ? AND thread_id = ?",
            (assistant_id, thread_id),
        ).fetchone()
        return int(row["version"]) if row is not None else None

    def thread_owner(self, thread_id: str) -> str | None:
        conn = self._db()
        row = conn.execute(
            "SELECT assistant_id FROM assistant_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return str(row["assistant_id"]) if row is not None else None

    def put_store(self, assistant_id: str, namespace: str, key: str, value: Any) -> None:
        conn = self._db()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO assistant_store (assistant_id, namespace, key, value) VALUES (?, ?, ?, ?)",
                (assistant_id, namespace, key, json.dumps(value, sort_keys=True)),
            )

    def get_store(self, assistant_id: str, namespace: str, key: str) -> Any | None:
        conn = self._db()
        row = conn.execute(
            "SELECT value FROM assistant_store WHERE assistant_id = ? AND namespace = ? AND key = ?",
            (assistant_id, namespace, key),
        ).fetchone()
        return json.loads(row["value"]) if row is not None else None

    def list_store(self, assistant_id: str, namespace: str | None = None) -> dict[str, Any]:
        conn = self._db()
        if namespace is not None:
            rows = conn.execute(
                "SELECT namespace, key, value FROM assistant_store WHERE assistant_id = ? AND namespace = ? ORDER BY key",
                (assistant_id, namespace),
            ).fetchall()
            return {r["key"]: json.loads(r["value"]) for r in rows}
        rows = conn.execute(
            "SELECT namespace, key, value FROM assistant_store WHERE assistant_id = ? ORDER BY namespace, key",
            (assistant_id,),
        ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            out.setdefault(r["namespace"], {})[r["key"]] = json.loads(r["value"])
        return out

    def delete(self, assistant_id: str, checkpoints_db: Path | None = None) -> list[str] | None:
        """Delete an active assistant and purge its store namespace, thread bindings,
        and LangGraph checkpoints."""
        conn = self._db()
        head = conn.execute(
            "SELECT status FROM assistants WHERE assistant_id = ? AND status = 'active'",
            (assistant_id,),
        ).fetchone()
        if head is None:
            return None
        thread_rows = conn.execute(
            "SELECT thread_id FROM assistant_threads WHERE assistant_id = ?",
            (assistant_id,),
        ).fetchall()
        thread_ids = [str(r["thread_id"]) for r in thread_rows]
        now = _now_iso()
        with conn:
            conn.execute(
                "UPDATE assistants SET status = 'deleted', updated_at = ? WHERE assistant_id = ?",
                (now, assistant_id),
            )
            conn.execute("DELETE FROM assistant_store WHERE assistant_id = ?", (assistant_id,))
            conn.execute("DELETE FROM assistant_threads WHERE assistant_id = ?", (assistant_id,))
        if checkpoints_db is not None and checkpoints_db.is_file() and thread_ids:
            ckpt = sqlite3.connect(checkpoints_db)
            try:
                existing_tables = {
                    r[0] for r in ckpt.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                }
                placeholders = ",".join("?" for _ in thread_ids)
                with ckpt:
                    for table in ("checkpoints", "writes", "checkpoint_blobs", "checkpoint_writes"):
                        if table in existing_tables:
                            ckpt.execute(
                                f"DELETE FROM {table} WHERE thread_id IN ({placeholders})",
                                thread_ids,
                            )
            finally:
                ckpt.close()
        return thread_ids
