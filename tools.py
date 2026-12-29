"""Per-assistant tool binding, pinned pod reading, and K7 governance callbacks (#5).

Tools are bound strictly per assistant (never server-wide, closing the shared
tool deficiency in RealityEngine_CI#714), require matching scopes in the
verified EdDSA step capability, fetch pod documents only through a capability-
authenticated reader at the frame's pinned revision/SHA-256, and report tool/LLM
hooks to the dispatching engine's governance port (K7).
"""
from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx
from langchain_core.callbacks import AsyncCallbackHandler

import lane_tls
from aauth_signing import AgentSigner
from assistants import AssistantRecord
from capability import CapabilityClaims


class ToolNotBoundError(PermissionError):
    """Raised when an invocation attempts to call a tool not bound to the assistant."""


class ScopeDeniedError(PermissionError):
    """Raised when a verified step capability lacks required scopes."""


class PinnedDocumentError(ValueError):
    """Raised when a pod document is unpinned or fails SHA-256 integrity verification."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required_scopes: tuple[str, ...]
    handler: Callable[[dict[str, Any]], Any]


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


def make_signed_pod_fetcher(
    agent_signer: AgentSigner,
    *,
    client_kwargs: dict[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Callable[..., Awaitable[bytes]]:
    """Build an async pod-document fetcher signed with RFC 9421 + Signature-Key (AAUTH-10).

    Every outbound GET is authenticated by `agent_signer` (no Bearer token sent).
    """
    base_opts = dict(client_kwargs) if client_kwargs is not None else lane_tls.ollama_client_kwargs()

    async def _fetch(uri: str, *, revision: str, **_unused: Any) -> bytes:
        opts: dict[str, Any] = dict(base_opts)
        if transport is not None:
            opts["transport"] = transport
        opts["auth"] = agent_signer
        async with httpx.AsyncClient(**opts) as client:
            resp = await client.get(
                uri,
                headers={"X-RE-Pinned-Revision": str(revision)},
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.content

    return _fetch


async def read_pinned_document(
    uri: str,
    *,
    frame: dict[str, Any],
    capability: CapabilityClaims,
    pod_fetcher: Callable[..., Any] | None = None,
    agent_signer: AgentSigner | None = None,
) -> bytes:
    """Read a pod document strictly at its frame-pinned revision and SHA-256."""
    if not (capability.has_scope("pod.read") or capability.has_scope("frame.read")):
        raise ScopeDeniedError("Capability lacks 'pod.read' or 'frame.read' scope")
    candidates = list(frame.get("documents") or []) + list(frame.get("upstreamRefs") or [])
    pinned = next((ref for ref in candidates if isinstance(ref, dict) and ref.get("uri") == uri), None)
    if pinned is None:
        raise PinnedDocumentError(f"Document {uri!r} is not pinned in the active frame")
    if pod_fetcher is None:
        if agent_signer is None:
            raise ValueError("read_pinned_document requires pod_fetcher or agent_signer")
        fetcher = make_signed_pod_fetcher(agent_signer)
        raw = await fetcher(uri, revision=pinned["revision"])
    else:
        raw = await _maybe_await(
            pod_fetcher(uri, revision=pinned["revision"], bearer_token=capability.raw_token)
        )
    data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    digest = hashlib.sha256(data).hexdigest()
    if digest != str(pinned["sha256"]).lower():
        raise PinnedDocumentError(
            f"Pinned SHA-256 mismatch for {uri!r}: expected {pinned['sha256']}, got {digest}"
        )
    return data


class ScopedToolExecutor:
    """Per-assistant tool executor; refuses unbound tools, unscoped calls, and governance denials."""

    def __init__(
        self,
        *,
        assistant: AssistantRecord,
        capability: CapabilityClaims,
        frame: dict[str, Any],
        registry: dict[str, ToolSpec] | None = None,
        governance_port: Any = None,
    ) -> None:
        self.assistant = assistant
        self.capability = capability
        self.frame = frame
        self.governance_port = governance_port
        allowed_names = set(assistant.tools)
        self._bound: dict[str, ToolSpec] = {
            name: spec for name, spec in (registry or {}).items() if name in allowed_names
        }

    def bound_tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._bound))

    async def _govern(self, hook: str, payload: dict[str, Any]) -> None:
        if self.governance_port is None:
            return
        try:
            decision = await _maybe_await(self.governance_port.evaluate(hook, payload))
        except Exception as exc:
            raise PermissionError(f"Governance port failed closed on {hook}: {exc}") from exc
        disp = getattr(decision, "disposition", None)
        if disp is None and isinstance(decision, dict):
            disp = decision.get("disposition")
        if disp != "allow":
            raise PermissionError(f"Governance denied {hook} ({disp})")

    async def invoke(self, tool_name: str, args: dict[str, Any] | None = None) -> Any:
        if tool_name not in self._bound:
            raise ToolNotBoundError(
                f"Tool {tool_name!r} is not bound to assistant {self.assistant.assistant_id!r}"
            )
        spec = self._bound[tool_name]
        missing = [s for s in spec.required_scopes if not self.capability.has_scope(s)]
        if missing:
            raise ScopeDeniedError(f"Capability lacks required scope(s) {missing} for tool {tool_name!r}")

        call_args = dict(args or {})
        await self._govern(
            "steps/toolCallRequest",
            {
                "tool": tool_name,
                "assistantId": self.assistant.assistant_id,
                "frameId": self.capability.frame_id,
                "continuationId": self.capability.continuation_id,
                "arguments": call_args,
            },
        )
        result = await _maybe_await(spec.handler(call_args))
        await self._govern(
            "steps/toolCallResult",
            {
                "tool": tool_name,
                "assistantId": self.assistant.assistant_id,
                "frameId": self.capability.frame_id,
                "continuationId": self.capability.continuation_id,
                "status": "ok",
            },
        )
        return result


class GovernanceCallbackHandler(AsyncCallbackHandler):
    """LangChain callback handler forwarding runtime hooks to K7 governance without leaking tokens."""

    def __init__(self, *, session_id: str, assistant_id: str, frame_id: str | None, sink: Callable[[str, dict[str, Any]], Any]) -> None:
        self.session_id = session_id
        self.assistant_id = assistant_id
        self.frame_id = frame_id
        self._sink = sink

    async def _emit(self, hook: str, payload: dict[str, Any]) -> None:
        clean = {
            "sessionId": self.session_id,
            "assistantId": self.assistant_id,
            **({"frameId": self.frame_id} if self.frame_id is not None else {}),
            **payload,
        }
        await _maybe_await(self._sink(hook, clean))

    async def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        await self._emit(
            "steps/toolCallRequest",
            {"tool": (serialized or {}).get("name") or "unknown", "inputLength": len(input_str or "")},
        )

    async def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        await self._emit("steps/toolCallResult", {"outputLength": len(str(output or ""))})

    async def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        await self._emit(
            "steps/modelRequest",
            {"model": ((serialized or {}).get("kwargs") or {}).get("model") or "unknown", "promptCount": len(prompts)},
        )
