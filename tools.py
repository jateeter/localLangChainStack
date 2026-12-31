"""Per-assistant tool binding, pinned pod reading, and K7 governance callbacks (#5).

Tools are bound strictly per assistant (never server-wide, closing the shared
tool deficiency in RealityEngine_CI#714), require matching scopes in the
verified EdDSA step capability, fetch pod documents only through a capability-
authenticated reader at the frame's pinned revision/SHA-256, and report tool/LLM
hooks to the dispatching engine's governance port (K7).
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from langchain_core.callbacks import AsyncCallbackHandler

import lane_tls
from aauth_signing import AgentSigner
from assistants import AssistantRecord
from capability import CapabilityClaims
from jcs import jcs_bytes

logger = logging.getLogger(__name__)


class ToolNotBoundError(PermissionError):
    """Raised when an invocation attempts to call a tool not bound to the assistant."""


class ScopeDeniedError(PermissionError):
    """Raised when a verified step capability lacks required scopes."""


class GovernanceUnavailableError(PermissionError):
    """Raised when a mutating tool is invoked with no configured governance port."""


class PinnedDocumentError(ValueError):
    """Raised when a pod document is unpinned or fails SHA-256 integrity verification."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required_scopes: tuple[str, ...]
    handler: Callable[[dict[str, Any]], Any]
    mutating: bool = False


def _jcs_bytes(obj: Any) -> bytes:
    return jcs_bytes(obj)


def _hkdf_sha256_session_key(master_key: bytes, session_id: str) -> bytes:
    prk = hmac.new(b"\x00" * 32, master_key, hashlib.sha256).digest()
    info = f"re-acs-session:{session_id}".encode("utf-8")
    return hmac.new(prk, info + b"\x01", hashlib.sha256).digest()


def _verify_acs_envelope(session_key: bytes, body: dict[str, Any]) -> bool:
    if not isinstance(body, dict):
        return False
    sig = body.get("signature")
    if not isinstance(sig, str) or not sig:
        return False
    unsigned = {k: v for k, v in body.items() if k != "signature"}
    expected = hmac.new(session_key, _jcs_bytes(unsigned), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig.lower(), expected)


def _load_master_key(raw: str | None = None, file_path: str | None = None) -> bytes | None:
    text = (raw or "").strip()
    if not text and file_path:
        p = Path(file_path.strip())
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        return bytes.fromhex(text)
    except ValueError:
        return text.encode("utf-8")


class AcsGovernancePort:
    """Default ACS v0.1.5 HTTP/mTLS governance port for deployed `/tools/execute` (#37).

    Configured from `LANGSTACK_ACS_URL` (or `RE_ACS_URL`) and optional
    `LANGSTACK_ACS_MASTER_KEY` / `LANGSTACK_ACS_MASTER_KEY_FILE` (or
    `RE_ACS_MASTER_KEY*`). Fails closed on plaintext under TLS, transport
    errors, signature verification failures, or any disposition != 'allow'.
    """

    def __init__(
        self,
        acs_url: str,
        *,
        master_key: bytes | None = None,
        timeout_s: float = 5.0,
        client_kwargs: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.acs_url = acs_url.strip()
        self.master_key = master_key
        self.timeout_s = float(timeout_s)
        self.client_kwargs = dict(client_kwargs) if client_kwargs is not None else lane_tls.ollama_client_kwargs()
        self.transport = transport
        self._handshaken_sessions: set[tuple[str, str]] = set()

    @classmethod
    def from_env(
        cls,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> "AcsGovernancePort | None":
        url = (os.getenv("LANGSTACK_ACS_URL") or os.getenv("RE_ACS_URL") or "").strip()
        if not url:
            return None
        key = _load_master_key(
            os.getenv("LANGSTACK_ACS_MASTER_KEY") or os.getenv("RE_ACS_MASTER_KEY"),
            os.getenv("LANGSTACK_ACS_MASTER_KEY_FILE") or os.getenv("RE_ACS_MASTER_KEY_FILE"),
        )
        raw_timeout = (os.getenv("LANGSTACK_ACS_TIMEOUT_SECONDS") or "").strip()
        if raw_timeout:
            try:
                timeout_s = float(raw_timeout)
            except ValueError as exc:
                raise ValueError("LANGSTACK_ACS_TIMEOUT_SECONDS must be a positive finite number") from exc
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("LANGSTACK_ACS_TIMEOUT_SECONDS must be a positive finite number")
        else:
            timeout_s = 5.0
        return cls(url, master_key=key, timeout_s=timeout_s, transport=transport)

    async def evaluate(self, hook: str, payload: dict[str, Any]) -> dict[str, Any]:
        tls_required = lane_tls.enabled() or os.getenv("RE_TLS", "").strip().lower() in ("1", "true", "on", "yes")
        if tls_required and not self.acs_url.lower().startswith("https://"):
            return {"disposition": "deny", "reason": "acs_plaintext_refused"}

        session_id = str(payload.get("continuationId") or payload.get("frameId") or "default")
        agent_id = str(payload.get("assistantId") or "langgraph-agent")
        session_key = _hkdf_sha256_session_key(self.master_key, session_id) if self.master_key else None

        opts: dict[str, Any] = dict(self.client_kwargs)
        opts["timeout"] = self.timeout_s
        if self.transport is not None:
            opts["transport"] = self.transport

        try:
            async with httpx.AsyncClient(**opts) as client:
                pair = (session_id, agent_id)
                if pair not in self._handshaken_sessions:
                    hello_req = {
                        "jsonrpc": "2.0",
                        "id": f"llcs-hello-{uuid.uuid4()}",
                        "method": "handshake/hello",
                        "params": {
                            "acs_version": "0.1.5",
                            "session_id": session_id,
                            "agent_id": agent_id,
                        },
                    }
                    hello_resp = await client.post(self.acs_url, json=hello_req)
                    hello_resp.raise_for_status()
                    hello_body = hello_resp.json()
                    if session_key is not None and not _verify_acs_envelope(session_key, hello_body):
                        return {"disposition": "deny", "reason": "guardian_signature_invalid"}
                    if not isinstance(hello_body, dict) or not isinstance(hello_body.get("result"), dict):
                        return {"disposition": "deny", "reason": "guardian_handshake_failed"}
                    self._handshaken_sessions.add(pair)

                req_id = f"llcs-gov-{uuid.uuid4()}"
                req_body = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": hook,
                    "params": {
                        "acs_version": "0.1.5",
                        "request_id": req_id,
                        "timestamp": int(time.time() * 1000),
                        "metadata": {"session_id": session_id, "agent_id": agent_id},
                        "payload": payload,
                    },
                }
                resp = await client.post(self.acs_url, json=req_body)
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            logger.warning("ACS governance port call failed for %s: %s", hook, exc)
            return {"disposition": "deny", "reason": "guardian_unavailable"}

        if not isinstance(body, dict):
            return {"disposition": "deny", "reason": "guardian_malformed"}
        if session_key is not None and not _verify_acs_envelope(session_key, body):
            return {"disposition": "deny", "reason": "guardian_signature_invalid"}
        result = body.get("result")
        if not isinstance(result, dict):
            return {"disposition": "deny", "reason": "guardian_error"}
        disp = str(result.get("disposition") or "deny").lower()
        return {
            "disposition": "allow" if disp == "allow" else "deny",
            "reason": str(result.get("reason") or disp),
        }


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
        fail_closed_mutating: bool | None = None,
    ) -> None:
        self.assistant = assistant
        self.capability = capability
        self.frame = frame
        self.governance_port = governance_port
        if fail_closed_mutating is None:
            allow_ungoverned = os.getenv("RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS", "").strip().lower() in (
                "1",
                "true",
                "on",
                "yes",
            )
            self.fail_closed_mutating = not allow_ungoverned
        else:
            self.fail_closed_mutating = bool(fail_closed_mutating)
        allowed_names = set(assistant.tools)
        self._bound: dict[str, ToolSpec] = {
            name: spec for name, spec in (registry or {}).items() if name in allowed_names
        }

    def bound_tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._bound))

    async def _govern(self, hook: str, payload: dict[str, Any], *, mutating: bool = False) -> None:
        if self.governance_port is None:
            if mutating and self.fail_closed_mutating:
                raise GovernanceUnavailableError(
                    f"Governance port is not configured; mutating tool {payload.get('tool')!r} "
                    "refused (configure LANGSTACK_ACS_URL or set RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS=true)"
                )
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
            mutating=spec.mutating,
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
            mutating=spec.mutating,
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
