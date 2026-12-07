"""ACS-wrapped MCP session for LangGraph agents (K10, localLangChainStack#16).

Wraps MCP protocol methods (`initialize`, `resources/list`, `resources/read`,
`prompts/list`, `prompts/get`, `notifications/*`, and `tools/call`) through an
in-session governance port that fails closed and maintains an RFC 8785 JCS +
SHA-256 hash chain (`SessionAuditChain`) without logging capability secrets.
"""
from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Any

from app import jcs_dumps
from assistants import AssistantRecord
from capability import CapabilityClaims
from tools import ScopeDeniedError, ToolNotBoundError


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class GovernanceDecision:
    disposition: str
    reason: str
    policy_digest: str = ""

    @classmethod
    def from_raw(cls, raw: Any) -> "GovernanceDecision":
        if isinstance(raw, GovernanceDecision):
            disp = raw.disposition
            reason = raw.reason
            digest = raw.policy_digest
        elif isinstance(raw, dict):
            disp = str(raw.get("disposition") or "deny")
            reason = str(raw.get("reason") or "unspecified")
            digest = str(raw.get("policyDigest") or "")
        else:
            disp = str(getattr(raw, "disposition", "deny"))
            reason = str(getattr(raw, "reason", "unspecified"))
            digest = str(getattr(raw, "policy_digest", ""))
        # Per ACS A3/K7, 'modify' is normalized to 'deny' at the boundary.
        normalized = "allow" if disp == "allow" else ("ask" if disp == "ask" else "deny")
        return cls(disposition=normalized, reason=reason, policy_digest=digest)

    @property
    def allowed(self) -> bool:
        return self.disposition == "allow"


class McpGovernanceDenied(PermissionError):
    def __init__(self, hook: str, decision: GovernanceDecision) -> None:
        super().__init__(f"MCP governance denied {hook}: {decision.disposition} ({decision.reason})")
        self.hook = hook
        self.decision = decision


class SessionAuditChain:
    """Hash-chained per-session audit log using JCS + SHA-256."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.entries: list[dict[str, Any]] = []

    def append(self, *, hook: str, method: str, target: str, decision: GovernanceDecision, outcome: str) -> dict[str, Any]:
        seq = len(self.entries)
        prev_hash = self.entries[-1]["entryHash"] if self.entries else "0" * 64
        body = {
            "sessionId": self.session_id,
            "seq": seq,
            "hook": hook,
            "method": method,
            "target": target,
            "disposition": decision.disposition,
            "reason": decision.reason,
            "policyDigest": decision.policy_digest,
            "outcome": outcome,
            "prevHash": prev_hash,
        }
        entry_hash = _sha256_hex(jcs_dumps(body).encode("utf-8"))
        entry = {**body, "entryHash": entry_hash}
        self.entries.append(entry)
        return entry

    def verify(self) -> bool:
        prev_hash = "0" * 64
        for idx, entry in enumerate(self.entries):
            if entry.get("seq") != idx or entry.get("prevHash") != prev_hash:
                return False
            body = {k: v for k, v in entry.items() if k != "entryHash"}
            expected = _sha256_hex(jcs_dumps(body).encode("utf-8"))
            if entry.get("entryHash") != expected:
                return False
            prev_hash = expected
        return True

    @property
    def head_hash(self) -> str:
        return self.entries[-1]["entryHash"] if self.entries else "0" * 64


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


class AcsMcpSession:
    """Per-assistant, per-session ACS wrapper around an MCP client transport."""

    def __init__(
        self,
        *,
        session_id: str,
        assistant: AssistantRecord,
        capability: CapabilityClaims,
        frame: dict[str, Any],
        mcp_client: Any,
        governance_port: Any,
    ) -> None:
        self.session_id = session_id
        self.assistant = assistant
        self.capability = capability
        self.frame = frame
        self.mcp_client = mcp_client
        self.governance_port = governance_port
        self.audit = SessionAuditChain(session_id)

    async def _evaluate(self, hook: str, method: str, target: str, payload: dict[str, Any]) -> GovernanceDecision:
        if self.governance_port is None:
            decision = GovernanceDecision("deny", "missing_governance_port")
            self.audit.append(hook=hook, method=method, target=target, decision=decision, outcome="denied")
            raise McpGovernanceDenied(hook, decision)
        envelope = {
            "sessionId": self.session_id,
            "assistantId": self.assistant.assistant_id,
            "frameId": self.capability.frame_id,
            "continuationId": self.capability.continuation_id,
            "method": method,
            **payload,
        }
        try:
            raw = await _maybe_await(self.governance_port.evaluate(hook, envelope))
            decision = GovernanceDecision.from_raw(raw)
        except Exception as exc:
            decision = GovernanceDecision("deny", f"governance_error:{exc}")
            self.audit.append(hook=hook, method=method, target=target, decision=decision, outcome="denied")
            raise McpGovernanceDenied(hook, decision) from exc
        if not decision.allowed:
            self.audit.append(hook=hook, method=method, target=target, decision=decision, outcome="denied")
            raise McpGovernanceDenied(hook, decision)
        return decision

    def _check_resource_in_frame(self, uri: str) -> None:
        if not (self.capability.has_scope("pod.read") or self.capability.has_scope("frame.read")):
            raise ScopeDeniedError("Capability lacks 'pod.read' or 'frame.read' for MCP resource read")
        refs = list(self.frame.get("documents") or []) + list(self.frame.get("upstreamRefs") or [])
        pinned_uris = {r.get("uri") for r in refs if isinstance(r, dict)}
        if uri not in pinned_uris:
            raise ScopeDeniedError(f"MCP resource {uri!r} is outside frame {self.capability.frame_id!r}")

    async def initialize(self, params: dict[str, Any] | None = None) -> Any:
        hook = "protocols/MCP/initialize"
        decision = await self._evaluate(hook, "initialize", "mcp", {"params": dict(params or {})})
        res = await _maybe_await(self.mcp_client.initialize(dict(params or {})))
        self.audit.append(hook=hook, method="initialize", target="mcp", decision=decision, outcome="ok")
        return res

    async def list_resources(self, params: dict[str, Any] | None = None) -> Any:
        hook = "protocols/MCP/resources/list"
        decision = await self._evaluate(hook, "resources/list", "*", {"params": dict(params or {})})
        res = await _maybe_await(self.mcp_client.list_resources(dict(params or {})))
        self.audit.append(hook=hook, method="resources/list", target="*", decision=decision, outcome="ok")
        return res

    async def read_resource(self, uri: str) -> Any:
        hook = "protocols/MCP/resources/read"
        self._check_resource_in_frame(uri)
        decision = await self._evaluate(hook, "resources/read", uri, {"uri": uri})
        res = await _maybe_await(self.mcp_client.read_resource(uri))
        self.audit.append(hook=hook, method="resources/read", target=uri, decision=decision, outcome="ok")
        return res

    async def list_prompts(self, params: dict[str, Any] | None = None) -> Any:
        hook = "protocols/MCP/prompts/list"
        decision = await self._evaluate(hook, "prompts/list", "*", {"params": dict(params or {})})
        res = await _maybe_await(self.mcp_client.list_prompts(dict(params or {})))
        self.audit.append(hook=hook, method="prompts/list", target="*", decision=decision, outcome="ok")
        return res

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        hook = "protocols/MCP/prompts/get"
        args = dict(arguments or {})
        decision = await self._evaluate(hook, "prompts/get", name, {"name": name, "arguments": args})
        res = await _maybe_await(self.mcp_client.get_prompt(name, args))
        self.audit.append(hook=hook, method="prompts/get", target=name, decision=decision, outcome="ok")
        return res

    async def handle_notification(self, method: str, params: dict[str, Any] | None = None) -> Any:
        suffix = method.split("/", 1)[1] if method.startswith("notifications/") else method
        hook = f"protocols/MCP/notifications/{suffix}"
        payload = dict(params or {})
        decision = await self._evaluate(hook, method, suffix, {"params": payload})
        if hasattr(self.mcp_client, "notify"):
            res = await _maybe_await(self.mcp_client.notify(method, payload))
        else:
            res = {"acknowledged": True, "method": method}
        self.audit.append(hook=hook, method=method, target=suffix, decision=decision, outcome="ok")
        return res

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        if name not in self.assistant.tools:
            raise ToolNotBoundError(
                f"MCP tool {name!r} is not bound to assistant {self.assistant.assistant_id!r}"
            )
        hook_req = "steps/toolCallRequest"
        args = dict(arguments or {})
        req_dec = await self._evaluate(hook_req, "tools/call", name, {"tool": name, "arguments": args})
        self.audit.append(hook=hook_req, method="tools/call", target=name, decision=req_dec, outcome="allowed")
        res = await _maybe_await(self.mcp_client.call_tool(name, args))
        hook_res = "steps/toolCallResult"
        res_dec = await self._evaluate(hook_res, "tools/call", name, {"tool": name, "status": "ok"})
        self.audit.append(hook=hook_res, method="tools/call", target=name, decision=res_dec, outcome="ok")
        return res
