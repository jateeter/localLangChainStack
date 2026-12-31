"""IFRS document stewardship, versioned artifact outbox, and scoped RAG (#19).

Migrated from localOpenClawStack#82-#85 onto the re-a2a-v0.1 LangGraph path:
- #82: IFRS document stewardship duties via `documentWorkflowBinding` behaviors.
- #83: Versioned artifact store & CAS outbox dispatch with immutable revisions and
       generation/staleness guards.
- #84: Scoped RAG evidence retrieval producing reproducible SHA-256 receipts.
- #85: Per-assistant bindable IFRS tools composed with `#3` assistants, `#5` EdDSA
       capabilities + pinned pod reads, `#4` park/resume, and `#16` ACS MCP.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

import behaviors
import lane_tls
from aauth_signing import AAuthSigningError, AgentSigner
from app import jcs_dumps
from capability import CapabilityClaims
from tools import ToolSpec, read_pinned_document


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StaleRevisionError(ValueError):
    """Raised when a CAS outbox commit encounters a stale revision, hash, or generation."""


class RagScopeError(PermissionError):
    """Raised when a RAG retrieval attempts to cross its frame or bound scope."""


@dataclass(frozen=True)
class RagEvidenceReceipt:
    uri: str
    revision: str
    passage_sha256: str
    score: float
    scope: str
    query_sha256: str
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "revision": self.revision,
            "passageSha256": self.passage_sha256,
            "score": self.score,
            "scope": self.scope,
            "querySha256": self.query_sha256,
            "excerpt": self.excerpt,
        }


class VersionedArtifactOutbox:
    """Immutable revision store with compare-and-swap head updates scoped by frame."""

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        self.state_dir = Path(state_dir)
        self.db_path = self.state_dir / "artifacts.sqlite"
        self._conn: sqlite3.Connection | None = None

    def start(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS artifact_revisions (
                    frame_id TEXT NOT NULL,
                    artifact_key TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    content TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    pinned_docs_sha256 TEXT NOT NULL,
                    author_assistant_id TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (frame_id, artifact_key, revision)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS artifact_heads (
                    frame_id TEXT NOT NULL,
                    artifact_key TEXT NOT NULL,
                    head_revision INTEGER NOT NULL,
                    head_sha256 TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (frame_id, artifact_key)
                )
                """
            )

    def stop(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("VersionedArtifactOutbox is not started")
        return self._conn

    def commit_revision(
        self,
        *,
        frame_id: str,
        artifact_key: str,
        content: str,
        expected_revision: int,
        expected_sha256: str | None = None,
        generation: int,
        frame_documents: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        assistant_id: str | None = None,
    ) -> dict[str, Any]:
        fid = (frame_id or "").strip()
        key = (artifact_key or "").strip()
        if not fid or not key:
            raise ValueError("frame_id and artifact_key are required")
        if int(generation) < 0:
            raise StaleRevisionError("generation must be non-negative")
        content_sha = _sha256_text(content)
        docs_sha = _sha256_text(jcs_dumps(list(frame_documents)))
        now = _now_iso()
        conn = self._db()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            head = conn.execute(
                "SELECT head_revision, head_sha256, generation FROM artifact_heads "
                "WHERE frame_id = ? AND artifact_key = ?",
                (fid, key),
            ).fetchone()
            curr_rev = int(head["head_revision"]) if head is not None else 0
            curr_sha = str(head["head_sha256"]) if head is not None else ""
            curr_gen = int(head["generation"]) if head is not None else 0
            if curr_rev != int(expected_revision):
                raise StaleRevisionError(
                    f"CAS revision mismatch for {fid}/{key}: expected {expected_revision}, current head is {curr_rev}"
                )
            if expected_sha256 is not None and curr_sha != expected_sha256:
                raise StaleRevisionError(
                    f"CAS sha256 mismatch for {fid}/{key}: expected {expected_sha256}, current head is {curr_sha}"
                )
            if int(generation) < curr_gen:
                raise StaleRevisionError(
                    f"Stale generation {generation} < current head generation {curr_gen} for {fid}/{key}"
                )
            new_rev = curr_rev + 1
            conn.execute(
                """
                INSERT INTO artifact_revisions (
                    frame_id, artifact_key, revision, sha256, content,
                    generation, pinned_docs_sha256, author_assistant_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, key, new_rev, content_sha, content, int(generation), docs_sha, assistant_id, now),
            )
            conn.execute(
                """
                INSERT INTO artifact_heads (frame_id, artifact_key, head_revision, head_sha256, generation, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(frame_id, artifact_key) DO UPDATE SET
                    head_revision = excluded.head_revision,
                    head_sha256 = excluded.head_sha256,
                    generation = excluded.generation,
                    updated_at = excluded.updated_at
                """,
                (fid, key, new_rev, content_sha, int(generation), now),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        return {
            "frameId": fid,
            "artifactKey": key,
            "revision": new_rev,
            "previousRevision": curr_rev,
            "sha256": content_sha,
            "generation": int(generation),
            "pinnedDocsSha256": docs_sha,
            **({"assistantId": assistant_id} if assistant_id is not None else {}),
            "createdAt": now,
        }

    def get_revision(self, frame_id: str, artifact_key: str, revision: int | None = None) -> dict[str, Any] | None:
        conn = self._db()
        if revision is None:
            row = conn.execute(
                """
                SELECT r.* FROM artifact_revisions r
                JOIN artifact_heads h
                  ON h.frame_id = r.frame_id AND h.artifact_key = r.artifact_key AND h.head_revision = r.revision
                WHERE r.frame_id = ? AND r.artifact_key = ?
                """,
                (frame_id, artifact_key),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM artifact_revisions WHERE frame_id = ? AND artifact_key = ? AND revision = ?",
                (frame_id, artifact_key, int(revision)),
            ).fetchone()
        if row is None:
            return None
        return {
            "frameId": row["frame_id"],
            "artifactKey": row["artifact_key"],
            "revision": int(row["revision"]),
            "sha256": row["sha256"],
            "content": row["content"],
            "generation": int(row["generation"]),
            "pinnedDocsSha256": row["pinned_docs_sha256"],
            "assistantId": row["author_assistant_id"],
            "createdAt": row["created_at"],
        }

    def list_revisions(self, frame_id: str, artifact_key: str) -> list[dict[str, Any]]:
        rows = self._db().execute(
            "SELECT * FROM artifact_revisions WHERE frame_id = ? AND artifact_key = ? ORDER BY revision",
            (frame_id, artifact_key),
        ).fetchall()
        return [
            {
                "frameId": r["frame_id"],
                "artifactKey": r["artifact_key"],
                "revision": int(r["revision"]),
                "sha256": r["sha256"],
                "generation": int(r["generation"]),
                "pinnedDocsSha256": r["pinned_docs_sha256"],
                "assistantId": r["author_assistant_id"],
                "createdAt": r["created_at"],
            }
            for r in rows
        ]


class ScopedRagClient:
    """Scoped RAG retrieval client returning verifiable SHA-256 evidence receipts.

    When an `AgentSigner` is provided (or configured via `RE_AAUTH_*`), every
    outbound `/rag/query` call is signed under RFC 9421 + `Signature-Key` (`jwt`)
    (AAUTH-10). Setting `RE_AAUTH_REQUIRE_SIGNING=1` fails closed if no signer
    is configured.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client_kwargs: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        agent_signer: AgentSigner | None = None,
        require_signing: bool | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("LOCAL_AI_URL", "https://localhost:4000")).rstrip("/")
        self.client_kwargs = dict(client_kwargs) if client_kwargs is not None else lane_tls.ollama_client_kwargs()
        self.transport = transport
        self.agent_signer = agent_signer if agent_signer is not None else AgentSigner.from_env()
        req_env = os.getenv("RE_AAUTH_REQUIRE_SIGNING", "").strip().lower() in ("1", "true", "on", "yes")
        self.require_signing = req_env if require_signing is None else bool(require_signing)

    async def retrieve(
        self,
        query: str,
        *,
        frame_id: str,
        allowed_rag_scope: str,
        requested_scope: str | None = None,
        top_k: int = 5,
    ) -> list[RagEvidenceReceipt]:
        fid = (frame_id or "").strip()
        bound_scope = (allowed_rag_scope or "").strip()
        if not fid or not bound_scope:
            raise RagScopeError("Scoped RAG retrieval requires both frame_id and allowed_rag_scope")
        req_scope = (requested_scope or bound_scope).strip()
        if req_scope != bound_scope:
            raise RagScopeError(f"Requested RAG scope {req_scope!r} violates bound scope {bound_scope!r}")
        if self.require_signing and self.agent_signer is None:
            raise AAuthSigningError(
                "signer_required",
                "RE_AAUTH_REQUIRE_SIGNING is enabled but ScopedRagClient has no AgentSigner",
            )

        query_sha = _sha256_text(query)
        client_opts: dict[str, Any] = dict(self.client_kwargs)
        if self.transport is not None:
            client_opts["transport"] = self.transport
        if self.agent_signer is not None:
            client_opts["auth"] = self.agent_signer
        async with httpx.AsyncClient(**client_opts) as client:
            resp = await client.post(
                f"{self.base_url}/rag/query",
                json={
                    "query": query,
                    "topK": int(top_k),
                    "filter": {"frameId": fid, "scope": bound_scope},
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            body = resp.json()

        raw_passages = body.get("passages") if isinstance(body, dict) else []
        if raw_passages is None:
            raw_passages = []
        receipts: list[RagEvidenceReceipt] = []
        for item in raw_passages:
            if not isinstance(item, dict):
                continue
            item_scope = str(item.get("scope") or bound_scope)
            item_frame = item.get("frameId")
            if item_scope != bound_scope or (item_frame is not None and item_frame != fid):
                raise RagScopeError(
                    f"RAG backend returned out-of-scope evidence (frame={item_frame!r}, scope={item_scope!r})"
                )
            text = str(item.get("text") or "")
            receipts.append(
                RagEvidenceReceipt(
                    uri=str(item["uri"]),
                    revision=str(item.get("revision") or "unknown"),
                    passage_sha256=str(item.get("sha256") or _sha256_text(text)),
                    score=float(item.get("score") or 0.0),
                    scope=item_scope,
                    query_sha256=query_sha,
                    excerpt=text,
                )
            )
        return receipts


def ifrs_stewardship_behaviors() -> dict[str, behaviors.Behavior]:
    """Canonical IFRS document stewardship & review behaviors (localOpenClawStack#82)."""
    docs = [
        {
            "schemaVersion": "1.0.0",
            "behaviorId": "ifrs-steward",
            "displayName": "IFRS Document Steward",
            "role": "step-agent",
            "domain": "IFRS_Accounting",
            "dispatch": {"workflow": "ifrs-review"},
            "capabilities": ["frame.read", "pod.read", "outbox.write"],
            "documentWorkflowBinding": {
                "role": "steward",
                "stewardshipDuties": [
                    "Read source documents strictly from pinned frame URIs and revisions.",
                    "Cite reproducible scoped RAG evidence receipts for every IFRS conclusion.",
                    "Commit staged work products only through CAS revisioned outbox writes.",
                ],
                "allowedTools": ["ifrs.read_pinned_doc", "ifrs.rag_retrieve", "ifrs.stage_artifact"],
                "requiredScopes": ["frame.read", "pod.read"],
                "outboxTarget": "ifrs/reconciliation",
                "ragScope": "ifrs-accounting",
            },
            "reasoning": {
                "objective": "Verify IFRS accounting evidence against pinned entity documents and scoped RAG passages.",
                "instructions": "You are the IFRS document steward for the active frame. Ground every claim in pinned documents and scoped RAG evidence.",
                "outputContract": "Return `evidence_verified: 0|1`, `staging_ready: 0|1`, then `rationale: <one sentence>`.",
            },
            "responseMapping": {
                "fields": [
                    {"semantic": "evidence_verified", "valueType": "binary", "extract": {"responseKey": "evidence_verified"}},
                    {"semantic": "staging_ready", "valueType": "binary", "extract": {"responseKey": "staging_ready"}},
                ]
            },
        },
        {
            "schemaVersion": "1.0.0",
            "behaviorId": "ifrs-reviewer",
            "displayName": "IFRS Assurance Reviewer",
            "role": "step-agent",
            "domain": "IFRS_Accounting",
            "dispatch": {"workflow": "ifrs-review"},
            "capabilities": ["frame.read", "pod.read"],
            "documentWorkflowBinding": {
                "role": "reviewer",
                "stewardshipDuties": [
                    "Independently verify staged revision SHA-256 digests and frame generation currency.",
                    "Do not advance continuations directly; return findings to the PE commit gate.",
                ],
                "allowedTools": ["ifrs.read_pinned_doc", "ifrs.rag_retrieve"],
                "requiredScopes": ["frame.read", "pod.read"],
                "outboxTarget": "ifrs/reconciliation",
                "ragScope": "ifrs-accounting",
            },
            "reasoning": {
                "objective": "Independently review staged IFRS artifacts before human approval.",
                "instructions": "You are the independent IFRS reviewer. Verify hashes and citations without mutating lifecycle state.",
                "outputContract": "Return `review_passed: 0|1`, then `rationale: <one sentence>`.",
            },
            "responseMapping": {
                "fields": [
                    {"semantic": "review_passed", "valueType": "binary", "extract": {"responseKey": "review_passed"}},
                ]
            },
        },
    ]
    return {d["behaviorId"]: behaviors.from_document(d) for d in docs}


def build_ifrs_tool_registry(
    *,
    outbox: VersionedArtifactOutbox,
    rag_client: ScopedRagClient,
    frame: dict[str, Any],
    assistant_id: str,
    capability: CapabilityClaims,
    pod_fetcher: Callable[..., Any],
    allowed_rag_scope: str = "ifrs-accounting",
) -> dict[str, ToolSpec]:
    """Build per-assistant bindable IFRS tools for ScopedToolExecutor (#5/#19)."""
    frame_id = str(frame["assetId"])
    generation = int((frame.get("continuation") or {}).get("generation") or 0)
    documents = list(frame.get("documents") or [])

    async def _read_doc(args: dict[str, Any]) -> dict[str, Any]:
        uri = str(args["uri"])
        data = await read_pinned_document(uri, frame=frame, capability=capability, pod_fetcher=pod_fetcher)
        return {"uri": uri, "text": data.decode("utf-8"), "sha256": hashlib.sha256(data).hexdigest()}

    async def _rag_query(args: dict[str, Any]) -> dict[str, Any]:
        receipts = await rag_client.retrieve(
            str(args["query"]),
            frame_id=frame_id,
            allowed_rag_scope=allowed_rag_scope,
            requested_scope=args.get("scope"),
            top_k=int(args.get("topK") or 5),
        )
        return {"receipts": [r.to_dict() for r in receipts]}

    def _stage_artifact(args: dict[str, Any]) -> dict[str, Any]:
        receipt = outbox.commit_revision(
            frame_id=frame_id,
            artifact_key=str(args["artifactKey"]),
            content=str(args["content"]),
            expected_revision=int(args.get("expectedRevision") or 0),
            expected_sha256=args.get("expectedSha256"),
            generation=generation,
            frame_documents=documents,
            assistant_id=assistant_id,
        )
        return {"receipt": receipt}

    return {
        "ifrs.read_pinned_doc": ToolSpec("ifrs.read_pinned_doc", ("pod.read",), _read_doc),
        "ifrs.rag_retrieve": ToolSpec("ifrs.rag_retrieve", ("frame.read",), _rag_query),
        "ifrs.stage_artifact": ToolSpec(
            "ifrs.stage_artifact",
            ("frame.read", "pod.read"),
            _stage_artifact,
            mutating=True,
        ),
    }
