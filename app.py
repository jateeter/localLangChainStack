import asyncio
import contextlib
import contextvars
import hmac
import inspect
import json
import logging
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import JsonRpcDispatcher, create_jsonrpc_routes
from a2a.server.tasks import DatabaseTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
    MutualTlsSecurityScheme,
    SecurityScheme,
    SecurityRequirement,
    StringList,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from google.protobuf import json_format, struct_pb2
from google.protobuf.json_format import MessageToDict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

import lane_tls
from aauth_resource import AAuthResourceError, AAuthResourceVerifier
from assistants import AssistantRecord, AssistantRegistry
from behaviors import Behavior, from_document, load_behaviors
from derive import DerivationError, corpus_root_from_env, derive_behavior
from capability import CapabilityClaims, CapabilityError, CapabilityVerifier, verify_frame_alignment

logger = logging.getLogger(__name__)
_CURRENT_ASSISTANT_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("_current_assistant_id", default=None)
_CURRENT_CAPABILITY: contextvars.ContextVar[CapabilityClaims | None] = contextvars.ContextVar("_current_capability", default=None)


class GraphState(TypedDict, total=False):
    prompt: str
    response: str
    # A behavior's system turn: its instructions and output contract (behaviors.py).
    system: str
    model: str
    park_requested: bool
    park_reason: str
    resume_decision: Any
    assistant_id: str
    assistant_version: int


# The RealityEngine universe model: the MLX build of Nemotron 3 Nano 4B
# (RealityEngine_CI CLAUDE.md). The plain ":4b" tag is the GGUF build on
# llama.cpp and is not a substitute.
UNIVERSE_MODEL = "nemotron-3-nano:4b-mlx"


def chat_model(model_name: str | None = None) -> ChatOllama:
    # Never pass `format` (JSON mode or a schema): Ollama's MLX runner refuses
    # structured output for the nemotron-3-nano family (RealityEngine_CI
    # docs/OLLAMA_INTEGRATION.md). Expected keys belong in the prompt.
    kwargs: dict[str, Any] = {
        "model": (model_name or "").strip() or os.getenv("OLLAMA_MODEL", UNIVERSE_MODEL),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434"),
    }
    client_kwargs = lane_tls.ollama_client_kwargs()
    if client_kwargs:
        kwargs["client_kwargs"] = client_kwargs
    return ChatOllama(**kwargs)


def _response_requests_park(text: str) -> bool:
    return bool(re.search(r"(?im)^\s*(?:outcome\s*:\s*park|park\s*:\s*true)\b", text or ""))


async def respond(state: GraphState) -> dict:
    model = chat_model(state.get("model"))
    system = state.get("system")
    if system:
        result = await model.ainvoke([SystemMessage(content=system), HumanMessage(content=state["prompt"])])
    else:
        result = await model.ainvoke(state["prompt"])
    park = bool(state.get("park_requested")) or _response_requests_park(result.text)
    out: dict[str, Any] = {"response": result.text}
    if park:
        out["park_requested"] = True
        out["park_reason"] = state.get("park_reason") or "human_review_required"
    return out


def review_gate(state: GraphState) -> dict:
    if not state.get("park_requested"):
        return {}
    decision = interrupt(
        {
            "reason": state.get("park_reason") or "human_review_required",
            "response": state.get("response", ""),
        }
    )
    return {"resume_decision": decision, "park_requested": False}


builder = StateGraph(GraphState)
builder.add_node("respond", respond)
builder.add_node("review_gate", review_gate)
builder.add_edge(START, "respond")
builder.add_edge("respond", "review_gate")
builder.add_edge("review_gate", END)
# Compiled without a checkpointer for direct use; Runtime.start() compiles the
# served graph with the persistent one.
graph = builder.compile()

# The RealityEngine A2A extension (RealityEngine_CI docs/A2A_FRAMEWORK_SPEC.md
# section 6, frozen in re-a2a-v0.1, #6).
# The extension's identifier is the URL of its published specification, pinned
# to the version tag (spec section 6.1, owner 2026-11-23). It is a constant,
# compared as a string, never fetched.
RE_A2A_VERSION = "re-a2a-v0.1"
RE_EXTENSION_URI = "https://github.com/jateeter/RealityEngine_CI/blob/re-a2a-v0.1/docs/A2A_FRAMEWORK_SPEC.md"
RE_EXTENSION_PREFIX = "https://github.com/jateeter/RealityEngine_CI/blob/"
_FORBIDDEN_TOKEN_KEYS = frozenset({"bearer", "secret"})
_DEFAULT_SKILLS = frozenset({"respond", "re.reply"})
_VALID_PROFILES = frozenset({"dispatch", "frame"})


def _jcs_number(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"JCS does not permit non-finite numbers: {value!r}")
    if value == 0.0:
        return "0"
    if value.is_integer() and abs(value) < (1 << 53):
        return str(int(value))
    text = repr(value)
    if "e" in text or "E" in text:
        mantissa, exp = text.lower().split("e", 1)
        exp_num = int(exp)
        sign = "+" if exp_num >= 0 else "-"
        return f"{mantissa}e{sign}{abs(exp_num)}"
    return text


def jcs_dumps(value: Any) -> str:
    """Serialize any JSON-compatible value according to RFC 8785 (JCS)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _jcs_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, list):
        return "[" + ",".join(jcs_dumps(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        parts = [f"{json.dumps(str(k), ensure_ascii=False, allow_nan=False)}:{jcs_dumps(v)}" for k, v in items]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for JCS serialization: {type(value).__name__}")


def data_part(payload: dict[str, Any]) -> Part:
    """Encode a dict payload as an A2A protobuf data Part."""
    val = struct_pb2.Value()
    json_format.ParseDict(payload, val)
    return Part(data=val)


def _contains_forbidden_token_key(value: Any) -> bool:
    if isinstance(value, dict):
        for k, v in value.items():
            kl = str(k).lower()
            if "token" in kl or "authorization" in kl or kl in _FORBIDDEN_TOKEN_KEYS:
                return True
            if _contains_forbidden_token_key(v):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_token_key(item) for item in value)
    return False


def _is_nonneg_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0 and value.is_integer()
    return False


def validate_re_extension(message) -> tuple[dict[str, Any] | None, str | None]:
    """Validate message.metadata against re-a2a-v0.1 section 6 rules.

    Returns (extension_dict_or_None, error_message_or_None). The dict itself is
    never mutated so returned artifacts carry the extension verbatim (#6).
    """
    if message is None or not message.HasField("metadata"):
        return None, None
    meta = MessageToDict(message.metadata)
    for k in meta:
        if isinstance(k, str) and k.startswith(RE_EXTENSION_PREFIX) and k != RE_EXTENSION_URI:
            return None, f"Unsupported RealityEngine extension URI: {k}"
    if RE_EXTENSION_URI not in meta:
        return None, None
    ext = meta[RE_EXTENSION_URI]
    if not isinstance(ext, dict):
        return None, "re-a2a-v0.1 extension must be a JSON object"
    if _contains_forbidden_token_key(ext):
        return None, "token_in_extension_forbidden"

    profile = ext.get("profile")
    if profile is not None:
        if not isinstance(profile, list) or not all(isinstance(p, str) and p in _VALID_PROFILES for p in profile):
            return None, "Invalid extension profile list"
        if "frame" in profile and not isinstance(ext.get("frame"), dict):
            return None, "Extension profile declares 'frame' without frame object"

    frame = ext.get("frame")
    if frame is not None:
        if not isinstance(frame, dict):
            return None, "Extension frame must be an object"
        asset_id = frame.get("assetId")
        if not isinstance(asset_id, str) or not asset_id.strip():
            return None, "frame.assetId is required"
        cont = frame.get("continuation")
        if not isinstance(cont, dict):
            return None, "frame.continuation object is required"
        cont_id = cont.get("continuationId")
        if not isinstance(cont_id, str) or not cont_id.strip():
            return None, "frame.continuation.continuationId is required"
        has_gen = "generation" in cont
        if (isinstance(profile, list) and "frame" in profile and not has_gen) or (
            has_gen and not _is_nonneg_int(cont.get("generation"))
        ):
            return None, "frame.continuation.generation must be a non-negative integer"
        for field_name in ("documents", "upstreamRefs"):
            refs = frame.get(field_name)
            if refs is None:
                continue
            if not isinstance(refs, list):
                return None, f"frame.{field_name} must be a list"
            for ref in refs:
                if not isinstance(ref, dict):
                    return None, f"frame.{field_name} entry must be an object"
                for req_key in ("uri", "revision", "sha256"):
                    v = ref.get(req_key)
                    if not isinstance(v, str) or not v.strip():
                        return None, f"frame.{field_name} entry missing required {req_key}"
        resumable_by = cont.get("resumableBy") if isinstance(cont.get("resumableBy"), list) else frame.get("resumableBy")
        principal = (ext.get("dispatch") or {}).get("principal") if isinstance(ext.get("dispatch"), dict) else None
        if isinstance(principal, str) and principal.strip():
            if isinstance(resumable_by, list) and principal not in resumable_by:
                return None, "principal_not_resumable"
            if frame.get("action") in ("approve", "record", "publish") and principal.startswith("agent:"):
                return None, "principal_not_resumable"

    return ext, None


def build_return_echo(frame: dict[str, Any]) -> dict[str, Any]:
    """Construct exact § 6.4 echo from the received frame object."""
    cont = frame["continuation"]
    echo: dict[str, Any] = {
        "assetId": frame["assetId"],
        "continuationId": cont["continuationId"],
    }
    if "generation" in cont:
        gen = cont["generation"]
        echo["generation"] = int(gen) if isinstance(gen, float) and gen.is_integer() else gen
    if isinstance(frame.get("documents"), list):
        echo["documents"] = [
            {"uri": d["uri"], "revision": d["revision"], "sha256": d["sha256"]}
            for d in frame["documents"]
        ]
    return echo


def re_extension(context: RequestContext) -> dict:
    """The RealityEngine extension object from the message metadata, or {}."""
    message = context.message
    if message is None or not message.HasField("metadata"):
        return {}
    value = MessageToDict(message.metadata).get(RE_EXTENSION_URI)
    return value if isinstance(value, dict) else {}


def thread_id_for(context: RequestContext) -> str:
    """The LangGraph thread for a request (the resource model, #2).

    The thread is the dispatch's context (spec section 4.5, owner 2026-11-23):
    the workflow's context scope (frame, continuation, span or dispatch) sets
    its lifetime, so one thread serves one step, travels with a continuation,
    or spans frames, as configured. The id comes from the extension's
    `context.contextId`, never from a context id this server minted. Without
    the extension (a manual request), the A2A context id is used.
    """
    context_id = (re_extension(context).get("context") or {}).get("contextId")
    return context_id or context.context_id


def dispatch_id_for(context: RequestContext) -> str | None:
    return (re_extension(context).get("dispatch") or {}).get("dispatchId")


def skill_for(context: RequestContext) -> str | None:
    """The dispatch's skill id (spec section 6.3 `dispatch.skill`), which names a behavior."""
    return (re_extension(context).get("dispatch") or {}).get("skill")


def assistant_id_for(context: RequestContext) -> str | None:
    ext_aid = (re_extension(context).get("dispatch") or {}).get("assistantId")
    if isinstance(ext_aid, str) and ext_aid.strip():
        return ext_aid.strip()
    return _CURRENT_ASSISTANT_ID.get()


class Runtime:
    """Persistent state: the A2A task store, the LangGraph checkpointer, the
    assistant registry and the dispatch/park index. Everything lives under
    RE_LANGSTACK_STATE_DIR and survives a restart (#3, #4)."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        capability_verifier: CapabilityVerifier | None = None,
    ):
        # Nothing touches the filesystem until start(): importing this module
        # must not need the state directory.
        self.state_dir = Path(state_dir)
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.state_dir / 'tasks.sqlite'}")
        self.task_store = DatabaseTaskStore(self.engine)
        self.assistants = AssistantRegistry(self.state_dir)
        self.outbox: Any = None
        self.capability_verifier = capability_verifier or CapabilityVerifier.from_env()
        self.graph = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._index: sqlite3.Connection | None = None

    async def start(self) -> None:
        from ifrs_workflow import VersionedArtifactOutbox

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.assistants.start()
        self.outbox = VersionedArtifactOutbox(self.state_dir)
        self.outbox.start()
        self._index = sqlite3.connect(self.state_dir / "dispatches.sqlite", check_same_thread=False)
        self._index.execute(
            "CREATE TABLE IF NOT EXISTS dispatches (dispatch_id TEXT PRIMARY KEY, task_id TEXT NOT NULL)"
        )
        self._index.execute(
            """
            CREATE TABLE IF NOT EXISTS parked_threads (
                thread_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                assistant_id TEXT,
                assistant_version INTEGER,
                frame_id TEXT,
                continuation_id TEXT
            )
            """
        )
        self._index.execute(
            "CREATE TABLE IF NOT EXISTS thread_frames (thread_id TEXT PRIMARY KEY, frame_id TEXT NOT NULL)"
        )
        self._index.commit()
        self.capability_verifier.attach_db(self._index)
        self._stack = contextlib.AsyncExitStack()
        saver = await self._stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(self.state_dir / "checkpoints.sqlite"))
        )
        self.graph = builder.compile(checkpointer=saver)
        await self.task_store.initialize()

    async def stop(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
        self.graph = None
        if self._index is not None:
            self._index.close()
            self._index = None
        if self.outbox is not None:
            self.outbox.stop()
            self.outbox = None
        self.assistants.stop()
        await self.engine.dispose()

    def claim_dispatch(self, dispatch_id: str, task_id: str) -> str | None:
        """Record dispatch_id -> task_id once. Returns the task that already holds
        the dispatch, or None when this task now holds it."""
        try:
            with self._index:
                self._index.execute(
                    "INSERT INTO dispatches (dispatch_id, task_id) VALUES (?, ?)", (dispatch_id, task_id)
                )
            return None
        except sqlite3.IntegrityError:
            row = self._index.execute(
                "SELECT task_id FROM dispatches WHERE dispatch_id = ?", (dispatch_id,)
            ).fetchone()
            return row[0] if row else None

    def record_parked(
        self,
        thread_id: str,
        task_id: str,
        *,
        assistant_id: str | None = None,
        assistant_version: int | None = None,
        frame_id: str | None = None,
        continuation_id: str | None = None,
    ) -> None:
        with self._index:
            self._index.execute(
                """
                INSERT OR REPLACE INTO parked_threads
                    (thread_id, task_id, assistant_id, assistant_version, frame_id, continuation_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (thread_id, task_id, assistant_id, assistant_version, frame_id, continuation_id),
            )

    def get_parked(self, thread_id: str) -> dict[str, Any] | None:
        row = self._index.execute(
            "SELECT thread_id, task_id, assistant_id, assistant_version, frame_id, continuation_id "
            "FROM parked_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "thread_id": row[0],
            "task_id": row[1],
            "assistant_id": row[2],
            "assistant_version": row[3],
            "frame_id": row[4],
            "continuation_id": row[5],
        }

    def clear_parked(self, thread_id: str) -> None:
        with self._index:
            self._index.execute("DELETE FROM parked_threads WHERE thread_id = ?", (thread_id,))

    def claim_thread_frame(self, thread_id: str, frame_id: str) -> bool:
        """Bind `thread_id` to `frame_id`; returns False if already bound to a different frame."""
        row = self._index.execute(
            "SELECT frame_id FROM thread_frames WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is not None:
            return str(row[0]) == frame_id
        with self._index:
            self._index.execute(
                "INSERT INTO thread_frames (thread_id, frame_id) VALUES (?, ?)",
                (thread_id, frame_id),
            )
        return True

    def delete_assistant(self, assistant_id: str) -> list[str] | None:
        purged = self.assistants.delete(assistant_id, checkpoints_db=self.state_dir / "checkpoints.sqlite")
        if purged is None:
            return None
        if purged and self._index is not None:
            placeholders = ",".join("?" for _ in purged)
            with self._index:
                self._index.execute(f"DELETE FROM parked_threads WHERE thread_id IN ({placeholders})", purged)
                self._index.execute(f"DELETE FROM thread_frames WHERE thread_id IN ({placeholders})", purged)
        return purged


class GraphExecutor(AgentExecutor):
    def __init__(self, runtime: Runtime, behaviors: dict[str, Behavior] | None = None):
        self.runtime = runtime
        self.behaviors = behaviors or {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id, context_id = context.task_id, context.context_id
        updater = TaskUpdater(event_queue, task_id, context_id)
        existing_task = context.current_task
        if not existing_task and getattr(context, "call_context", None) is not None:
            try:
                existing_task = await self.runtime.task_store.get(task_id, context.call_context)
            except Exception:
                existing_task = None
        if not existing_task:
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
        message = context.message
        if not message or not message.parts or any(
            part.WhichOneof("content") != "text" for part in message.parts
        ) or not context.get_user_input().strip():
            await updater.reject(updater.new_agent_message([Part(text="Only non-empty text messages are supported.")]))
            return
        ext, ext_error = validate_re_extension(message)
        if ext_error is not None:
            await updater.reject(updater.new_agent_message([Part(text=ext_error)]))
            return
        artifact_metadata = {RE_EXTENSION_URI: ext} if ext is not None else None

        route_aid = _CURRENT_ASSISTANT_ID.get()
        ext_aid_raw = (ext or {}).get("dispatch", {}).get("assistantId") if isinstance((ext or {}).get("dispatch"), dict) else None
        ext_aid = ext_aid_raw.strip() if isinstance(ext_aid_raw, str) and ext_aid_raw.strip() else None
        if route_aid and ext_aid and route_aid != ext_aid:
            await updater.reject(
                updater.new_agent_message([Part(text=f"Assistant mismatch: route {route_aid!r} vs dispatch {ext_aid!r}.")])
            )
            return
        target_aid = route_aid or ext_aid
        thread_id = thread_id_for(context)
        claims = _CURRENT_CAPABILITY.get()
        frame = (ext or {}).get("frame") if isinstance((ext or {}).get("frame"), dict) else None
        if claims is not None:
            try:
                verify_frame_alignment(claims, frame=frame)
            except CapabilityError as exc:
                await updater.reject(updater.new_agent_message([Part(text=exc.code)]))
                return
            if not self.runtime.claim_thread_frame(thread_id, claims.frame_id):
                await updater.reject(updater.new_agent_message([Part(text="frame_isolation_cross_thread")]))
                return
        elif isinstance(frame, dict) and isinstance(frame.get("assetId"), str) and frame["assetId"].strip():
            if not self.runtime.claim_thread_frame(thread_id, frame["assetId"].strip()):
                await updater.reject(updater.new_agent_message([Part(text="frame_isolation_cross_thread")]))
                return

        assistant: AssistantRecord | None = None
        if target_aid is not None:
            pinned_version = self.runtime.assistants.thread_version(target_aid, thread_id)
            assistant = self.runtime.assistants.get(target_aid, version=pinned_version)
            if assistant is None:
                await updater.reject(
                    updater.new_agent_message([Part(text=f"Assistant {target_aid!r} not found or deleted.")])
                )
                return
            if claims is not None:
                try:
                    verify_frame_alignment(claims, assistant_frame_id=assistant.frame_id)
                except CapabilityError as exc:
                    await updater.reject(updater.new_agent_message([Part(text=exc.code)]))
                    return
            frame_id = frame.get("assetId") if isinstance(frame, dict) else None
            if assistant.frame_id and frame_id and assistant.frame_id != frame_id:
                await updater.reject(
                    updater.new_agent_message([Part(text=f"Assistant {target_aid!r} is scoped to frame {assistant.frame_id!r}, not {frame_id!r}.")])
                )
                return

        skill = skill_for(context) or (assistant.behavior_id if assistant is not None else None)
        behavior = None
        if skill:
            # A clone's assistant runs the behavior derived from the clone's
            # own machine (derive.py); every other skill is a loaded behavior.
            if assistant is not None and assistant.behavior_doc is not None and skill == assistant.behavior_id:
                behavior = from_document(assistant.behavior_doc)
            else:
                behavior = self.behaviors.get(skill)
            if behavior is not None:
                if behavior.refusal:
                    await updater.reject(updater.new_agent_message([Part(text=behavior.refusal)]))
                    return
            elif skill not in _DEFAULT_SKILLS:
                await updater.reject(updater.new_agent_message([Part(text=f"Unknown skill {skill}.")]))
                return

        dispatch_id = dispatch_id_for(context)
        if dispatch_id:
            holder = self.runtime.claim_dispatch(dispatch_id, task_id)
            if holder is not None and holder != task_id:
                # Once-only by dispatchId: a second request is never re-run.
                await updater.reject(
                    updater.new_agent_message([Part(text=f"Duplicate dispatch {dispatch_id}: task {holder}.")])
                )
                return

        frame = ext.get("frame") if isinstance((ext or {}).get("frame"), dict) else None
        cont = frame.get("continuation") if isinstance(frame, dict) and isinstance(frame.get("continuation"), dict) else {}
        resume_payload = cont.get("resume") if "resume" in cont else None

        config = {"configurable": {"thread_id": thread_id}}
        snapshot = None
        if hasattr(self.runtime.graph, "aget_state"):
            try:
                snapshot = await self.runtime.graph.aget_state(config)
            except Exception:
                snapshot = None
        snapshot_interrupts = getattr(snapshot, "interrupts", None)
        is_parked = (isinstance(snapshot_interrupts, (tuple, list)) and len(snapshot_interrupts) > 0) or (
            self.runtime.get_parked(thread_id) is not None
        )

        if resume_payload is not None:
            if not is_parked:
                await updater.reject(
                    updater.new_agent_message([Part(text="Thread is not parked for lifecycle resume.")])
                )
                return
            parked_meta = self.runtime.get_parked(thread_id)
            if parked_meta is not None:
                if parked_meta.get("frame_id") and isinstance(frame, dict) and frame.get("assetId") != parked_meta["frame_id"]:
                    await updater.reject(
                        updater.new_agent_message([Part(text="Lifecycle resume frame mismatch.")])
                    )
                    return
                if parked_meta.get("continuation_id") and cont.get("continuationId") != parked_meta["continuation_id"]:
                    await updater.reject(
                        updater.new_agent_message([Part(text="Lifecycle resume continuation mismatch.")])
                    )
                    return
            invoke_input: Any = Command(resume=resume_payload)
        else:
            if is_parked:
                await updater.reject(
                    updater.new_agent_message([Part(text="Thread is parked; lifecycle continuation resume is required.")])
                )
                return
            state: dict[str, Any] = {"prompt": context.get_user_input()}
            if assistant is not None:
                self.runtime.assistants.bind_thread(assistant.assistant_id, thread_id, assistant.version)
                state["assistant_id"] = assistant.assistant_id
                state["assistant_version"] = assistant.version
                if assistant.model and assistant.model != UNIVERSE_MODEL:
                    state["model"] = assistant.model
                if assistant.system_prompt and behavior is None:
                    state["system"] = assistant.system_prompt
            if behavior is not None:
                if assistant is not None and assistant.system_prompt:
                    state["system"] = f"{behavior.system_prompt()}\n\n{assistant.system_prompt}"
                else:
                    state["system"] = behavior.system_prompt()
            park_flag = bool(cont.get("park")) or bool(
                isinstance((ext or {}).get("dispatch"), dict) and ext["dispatch"].get("park")
            )
            if park_flag:
                state["park_requested"] = True
                park_reason = cont.get("parkReason") or (ext.get("dispatch") or {}).get("parkReason")
                if isinstance(park_reason, str) and park_reason.strip():
                    state["park_reason"] = park_reason.strip()
            invoke_input = state

        await updater.start_work()
        try:
            result = await asyncio.wait_for(
                self.runtime.graph.ainvoke(invoke_input, config),
                timeout=float(os.getenv("MODEL_TIMEOUT_SECONDS", "120")),
            )
            after_snapshot = None
            if hasattr(self.runtime.graph, "aget_state"):
                try:
                    after_snapshot = await self.runtime.graph.aget_state(config)
                except Exception:
                    after_snapshot = None
            after_interrupts = getattr(after_snapshot, "interrupts", None)
            interrupted = (isinstance(result, dict) and "__interrupt__" in result) or (
                isinstance(after_interrupts, (tuple, list)) and len(after_interrupts) > 0
            )
            if interrupted:
                self.runtime.record_parked(
                    thread_id,
                    task_id,
                    assistant_id=assistant.assistant_id if assistant else None,
                    assistant_version=assistant.version if assistant else None,
                    frame_id=frame.get("assetId") if isinstance(frame, dict) else None,
                    continuation_id=cont.get("continuationId") if isinstance(cont, dict) else None,
                )
                draft_text = result.get("response", "") if isinstance(result, dict) else ""
                if draft_text:
                    await updater.add_artifact([Part(text=draft_text)], name="response", metadata=artifact_metadata)
                raw_intr = (result.get("__interrupt__") if isinstance(result, dict) else None) or after_interrupts or []
                intr_value = getattr(raw_intr[0], "value", raw_intr[0]) if raw_intr else {"reason": "human_review_required"}
                if frame is not None:
                    park_payload = {
                        "outcome": "park",
                        "return": {
                            "response": draft_text,
                            "interrupt": intr_value,
                        },
                        "values": {},
                        "echo": build_return_echo(frame),
                    }
                    await updater.add_artifact(
                        [data_part(park_payload)],
                        name="return",
                        metadata=artifact_metadata,
                    )
                await updater.requires_input(
                    updater.new_agent_message([Part(text="Step parked awaiting lifecycle resume.")])
                )
                return

            self.runtime.clear_parked(thread_id)
            reply_text = result["response"]
            await updater.add_artifact([Part(text=reply_text)], name="response", metadata=artifact_metadata)
            completion = None
            if behavior is not None:
                completion = {"behaviorId": behavior.behavior_id, **behavior.parse_completion(reply_text)}
                await updater.add_artifact(
                    [Part(text=json.dumps(completion, sort_keys=True))],
                    name="completion",
                    metadata=artifact_metadata,
                )
            if frame is not None:
                return_body: dict[str, Any] = {"response": reply_text}
                if completion is not None:
                    return_body["completion"] = completion
                if isinstance(result, dict) and result.get("resume_decision") is not None:
                    return_body["resume"] = result["resume_decision"]
                if assistant is not None:
                    return_body["assistant"] = {
                        "assistantId": assistant.assistant_id,
                        "version": assistant.version,
                    }
                return_payload = {
                    "outcome": "return",
                    "return": return_body,
                    "values": completion["fields"] if completion is not None else {},
                    "echo": build_return_echo(frame),
                }
                await updater.add_artifact(
                    [data_part(return_payload)],
                    name="return",
                    metadata=artifact_metadata,
                )
            await updater.complete()
        except Exception:
            logger.exception("Agent execution failed")
            await updater.failed(updater.new_agent_message([Part(text="Agent execution failed.")]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def _public_url() -> str:
    scheme = "https" if lane_tls.enabled() else "http"
    return os.getenv("A2A_PUBLIC_URL", f"{scheme}://127.0.0.1:8090").rstrip("/")


def behavior_skill(b: Behavior) -> AgentSkill:
    tags = [t for t in (b.domain, b.role, b.workflow) if t]
    description = b.objective if b.refusal is None else f"{b.objective} (not run here: {b.refusal})"
    return AgentSkill(id=b.behavior_id, name=b.display_name, description=description, tags=tags)


def card_security() -> dict:
    """Declare the mTLS actually enforced by the lane listener, including per-assistant cards."""
    if not lane_tls.enabled():
        return {}
    return {
        "security_schemes": {"re-mtls": SecurityScheme(
            mtls_security_scheme=MutualTlsSecurityScheme(description="TLS 1.3 client certificate from the configured install CA required.")
        )},
        "security_requirements": [SecurityRequirement(schemes={"re-mtls": StringList(list=[])})],
    }


def build_card(behaviors: dict[str, Behavior]) -> AgentCard:
    """The Agent Card: the generic `respond` skill, and one skill per loaded behavior."""
    return AgentCard(
        **card_security(),
        name="Local LangGraph Agent",
        description="A local LangGraph agent backed by an Ollama chat model.",
        version="0.1.0",
        supported_interfaces=[
            AgentInterface(url=f"{_public_url()}/a2a", protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(
            streaming=True,
            extensions=[
                AgentExtension(
                    uri=RE_EXTENSION_URI,
                    description="RealityEngine A2A Framework v0.1 (dispatch and frame continuation profiles)",
                    required=True,
                )
            ],
        ),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id="respond", name="Respond", description="Respond to a text message.", tags=["chat"]),
                *(behavior_skill(b) for b in behaviors.values())],
    )


def build_assistant_card(assistant: AssistantRecord, behaviors: dict[str, Behavior]) -> AgentCard:
    skills: list[AgentSkill]
    if getattr(assistant, "behavior_doc", None) is not None:
        skills = [behavior_skill(from_document(assistant.behavior_doc))]
    elif assistant.behavior_id and assistant.behavior_id in behaviors:
        skills = [behavior_skill(behaviors[assistant.behavior_id])]
    else:
        skills = [
            AgentSkill(
                id="respond",
                name=f"Assistant {assistant.assistant_id}",
                description=f"Scoped assistant {assistant.assistant_id} (v{assistant.version}).",
                tags=[t for t in (assistant.graph_id, assistant.frame_id) if t],
            )
        ]
    return AgentCard(
        **card_security(),
        name=f"Assistant {assistant.assistant_id}",
        description=f"RealityEngine clone assistant {assistant.assistant_id} (version {assistant.version}).",
        version=str(assistant.version),
        supported_interfaces=[
            AgentInterface(
                url=f"{_public_url()}/assistants/{assistant.assistant_id}/a2a",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(
            streaming=True,
            extensions=[
                AgentExtension(
                    uri=RE_EXTENSION_URI,
                    description="RealityEngine A2A Framework v0.1 (dispatch and frame continuation profiles)",
                    required=True,
                )
            ],
        ),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=skills,
    )


card = build_card({})
async def health(request):
    return JSONResponse({"status": "ok"})


# No data leaves the install (#2): only Ollama is reached. langsmith is a hard
# dependency of langchain-core, so its switches are refused here rather than
# trusted to stay unset. langsmith reads each name under both prefixes.
OUTBOUND_SWITCHES = [
    f"{prefix}_{name}"
    for prefix in ("LANGSMITH", "LANGCHAIN")
    for name in ("TRACING", "TRACING_V2", "GATEWAY", "GATEWAY_API_KEY", "API_KEY", "ENDPOINT")
]


def refuse_outbound_switches(environ=os.environ) -> None:
    """Refuse to start when LangSmith tracing or its gateway is switched on."""
    on = [
        name
        for name in OUTBOUND_SWITCHES
        if environ.get(name, "").strip().lower() not in ("", "false", "0")
    ]
    if on:
        raise RuntimeError(f"LangSmith tracing or gateway is switched on ({', '.join(on)}); no data leaves the install.")


def _resolve_aauth_policy_token(explicit: str | None) -> str | None:
    if explicit is not None:
        return explicit
    token_file = os.getenv("RE_AAUTH_POLICY_TOKEN_FILE", "").strip()
    if token_file and Path(token_file).is_file():
        val = Path(token_file).read_text(encoding="utf-8").strip()
        if val:
            return val
    for env_var in ("RE_AAUTH_POLICY_TOKEN", "RE_OPERATOR_TOKEN", "ADMIN_TOKEN"):
        val = os.getenv(env_var, "").strip()
        if val:
            return val
    return None


def create_app(
    state_dir: str | os.PathLike,
    behaviors_dir: str | os.PathLike | None = None,
    *,
    capability_keys: list[dict[str, Any]] | None = None,
    require_capability: bool | None = None,
    aauth_resource: AAuthResourceVerifier | None = None,
    tool_handlers: dict[str, Any] | None = None,
    operator_token: str | None = None,
    rag_client: Any = None,
    pod_fetcher: Any = None,
    governance_port: Any = None,
) -> Starlette:
    """The service. `behaviors_dir` holds runtime-neutral behaviors (`*.agent.json`,
    RE_BEHAVIORS_DIR); each is a skill on the card and runs when a dispatch names it."""
    refuse_outbound_switches()
    verifier = CapabilityVerifier.from_env(
        public_jwks=capability_keys,
        require_capability=require_capability,
    )
    resource_verifier = aauth_resource if aauth_resource is not None else AAuthResourceVerifier.from_env()
    from tools import AcsGovernancePort
    resolved_governance_port = governance_port if governance_port is not None else AcsGovernancePort.from_env()
    registered_tools: dict[str, Any] = dict(tool_handlers or {})
    resolved_operator_token = _resolve_aauth_policy_token(operator_token)
    runtime = Runtime(state_dir, capability_verifier=verifier)
    behaviors = load_behaviors(behaviors_dir)
    app_card = build_card(behaviors)
    handler = DefaultRequestHandlerV2(
        agent_executor=GraphExecutor(runtime, behaviors), task_store=runtime.task_store, agent_card=app_card
    )
    dispatcher = JsonRpcDispatcher(request_handler=handler)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    def _assistant_payload(rec: AssistantRecord) -> dict[str, Any]:
        doc = rec.to_dict()
        doc["cardUrl"] = f"{_public_url()}/assistants/{rec.assistant_id}/.well-known/agent-card.json"
        doc["a2aUrl"] = f"{_public_url()}/assistants/{rec.assistant_id}/a2a"
        return doc

    async def create_assistant_route(request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "JSON object required"}, status_code=400)
        aid = body.get("assistantId")
        if not isinstance(aid, str) or not aid.strip():
            return JSONResponse({"error": "assistantId is required"}, status_code=400)
        # A clone's agent (RealityEngine_CI#841): its behavior is derived from
        # the clone's own machine, as the engine served it, never named.
        behavior_doc = None
        behavior_id = body.get("behaviorId")
        if body.get("machine") is not None:
            if not isinstance(body["machine"], dict):
                return JSONResponse({"error": "machine must be an object"}, status_code=400)
            if behavior_id:
                return JSONResponse({"error": "give machine or behaviorId, not both"}, status_code=400)
            try:
                behavior_doc = derive_behavior(body["machine"], corpus_root=corpus_root_from_env())
                refusal = from_document(behavior_doc).refusal
            except (DerivationError, KeyError, ValueError) as exc:
                return JSONResponse({"error": f"no behavior can be derived from the machine: {exc}"}, status_code=422)
            if refusal:
                return JSONResponse({"error": refusal}, status_code=422)
            behavior_id = behavior_doc["behaviorId"]
        try:
            rec = runtime.assistants.create(
                aid,
                graph_id=str(body.get("graphId") or "default"),
                frame_id=body.get("frameId"),
                capability_scope=body.get("capabilityScope") or (),
                tools=body.get("tools") or (),
                model=body.get("model"),
                behavior_id=behavior_id,
                system_prompt=body.get("systemPrompt"),
                metadata=body.get("metadata") or {},
                behavior_doc=behavior_doc,
            )
        except ValueError as exc:
            status = 409 if "already exists" in str(exc) else 400
            return JSONResponse({"error": str(exc)}, status_code=status)
        return JSONResponse(_assistant_payload(rec), status_code=201)

    async def list_assistants_route(request):
        frame_id = request.query_params.get("frameId")
        items = [_assistant_payload(r) for r in runtime.assistants.list_active(frame_id=frame_id)]
        return JSONResponse({"assistants": items})

    async def get_assistant_route(request):
        aid = request.path_params["assistant_id"]
        ver_param = request.query_params.get("version")
        version = None
        if ver_param is not None:
            try:
                version = int(ver_param)
            except ValueError:
                return JSONResponse({"error": "Invalid version"}, status_code=400)
        rec = runtime.assistants.get(aid, version=version)
        if rec is None:
            return JSONResponse({"error": f"Assistant {aid!r} not found"}, status_code=404)
        return JSONResponse(_assistant_payload(rec))

    async def update_assistant_route(request):
        aid = request.path_params["assistant_id"]
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "JSON object required"}, status_code=400)
        key_map = {
            "graphId": "graph_id",
            "frameId": "frame_id",
            "capabilityScope": "capability_scope",
            "tools": "tools",
            "model": "model",
            "behaviorId": "behavior_id",
            "systemPrompt": "system_prompt",
            "metadata": "metadata",
        }
        changes = {py_key: body[json_key] for json_key, py_key in key_map.items() if json_key in body}
        try:
            rec = runtime.assistants.update(aid, **changes)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if rec is None:
            return JSONResponse({"error": f"Assistant {aid!r} not found"}, status_code=404)
        return JSONResponse(_assistant_payload(rec))

    async def delete_assistant_route(request):
        aid = request.path_params["assistant_id"]
        purged = runtime.delete_assistant(aid)
        if purged is None:
            return JSONResponse({"error": f"Assistant {aid!r} not found"}, status_code=404)
        return JSONResponse({"deleted": True, "assistantId": aid, "purgedThreads": purged})

    async def assistant_card_route(request):
        aid = request.path_params["assistant_id"]
        rec = runtime.assistants.get(aid)
        if rec is None:
            return JSONResponse({"error": f"Assistant {aid!r} not found"}, status_code=404)
        return JSONResponse(MessageToDict(build_assistant_card(rec, behaviors)))

    async def assistant_a2a_route(request):
        aid = request.path_params["assistant_id"]
        rec = runtime.assistants.get(aid)
        if rec is None:
            rpc_id = None
            try:
                payload = json.loads(await request.body())
                if isinstance(payload, dict):
                    rpc_id = payload.get("id")
            except Exception:
                pass
            return JSONResponse(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32001, "message": f"Assistant {aid!r} not found or deleted"}},
                status_code=404,
            )
        token = _CURRENT_ASSISTANT_ID.set(aid)
        try:
            return await dispatcher.handle_requests(request)
        finally:
            _CURRENT_ASSISTANT_ID.reset(token)

    class ReA2AExtensionMiddleware:
        def __init__(self, asgi_app):
            self.asgi_app = asgi_app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                await self.asgi_app(scope, receive, send)
                return
            path = (scope.get("path") or "").rstrip("/")
            method = scope.get("method", "").upper()
            if method != "POST" or (path != "/a2a" and not path.endswith("/a2a")):
                await self.asgi_app(scope, receive, send)
                return

            headers_map = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or ()}
            raw_header = headers_map.get("a2a-extensions", "")
            requested = [item.strip() for item in raw_header.split(",") if item.strip()]
            unsupported = [u for u in requested if u.startswith(RE_EXTENSION_PREFIX) and u != RE_EXTENSION_URI]

            body_bytes = None
            rpc_id = None
            payload = None
            if unsupported or runtime.capability_verifier.enforced:
                chunks: list[bytes] = []
                while True:
                    msg = await receive()
                    if msg["type"] == "http.request":
                        chunks.append(msg.get("body", b""))
                        if not msg.get("more_body", False):
                            break
                    elif msg["type"] == "http.disconnect":
                        break
                body_bytes = b"".join(chunks)
                try:
                    payload = json.loads(body_bytes.decode("utf-8"))
                    if isinstance(payload, dict):
                        rpc_id = payload.get("id")
                except Exception:
                    payload = None

            if unsupported:
                resp = JSONResponse(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Unsupported RealityEngine A2A extension URI"}},
                    status_code=400,
                )
                await resp(scope, receive, send)
                return

            cap_token = None
            if runtime.capability_verifier.enforced:
                try:
                    claims = runtime.capability_verifier.verify(headers_map.get("authorization"))
                except CapabilityError as exc:
                    resp = JSONResponse(
                        {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32001, "message": exc.code}},
                        status_code=exc.status_code,
                    )
                    await resp(scope, receive, send)
                    return
                if isinstance(payload, dict) and payload.get("method") == "SendMessage":
                    msg = ((payload.get("params") or {}).get("message")) or {}
                    meta = msg.get("metadata") if isinstance(msg, dict) else None
                    ext_obj = meta.get(RE_EXTENSION_URI) if isinstance(meta, dict) else None
                    frame_obj = ext_obj.get("frame") if isinstance(ext_obj, dict) and isinstance(ext_obj.get("frame"), dict) else None
                    try:
                        verify_frame_alignment(claims, frame=frame_obj)
                    except CapabilityError as exc:
                        resp = JSONResponse(
                            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32003, "message": exc.code}},
                            status_code=exc.status_code,
                        )
                        await resp(scope, receive, send)
                        return
                    parts = path.strip("/").split("/")
                    if len(parts) == 3 and parts[0] == "assistants" and parts[2] == "a2a":
                        aid_rec = runtime.assistants.get(parts[1])
                        if aid_rec is not None:
                            try:
                                verify_frame_alignment(claims, assistant_frame_id=aid_rec.frame_id)
                            except CapabilityError as exc:
                                resp = JSONResponse(
                                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32003, "message": exc.code}},
                                    status_code=exc.status_code,
                                )
                                await resp(scope, receive, send)
                                return
                cap_token = _CURRENT_CAPABILITY.set(claims)

            if body_bytes is not None:
                sent_body = False

                async def replay_receive():
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": body_bytes, "more_body": False}
                    return {"type": "http.disconnect"}

                inner_receive = replay_receive
            else:
                inner_receive = receive

            async def send_with_ext(message):
                if message["type"] == "http.response.start" and RE_EXTENSION_URI in requested:
                    hdrs = list(message.get("headers") or ())
                    hdrs.append((b"a2a-extensions", RE_EXTENSION_URI.encode("ascii")))
                    message = {**message, "headers": hdrs}
                await send(message)

            try:
                await self.asgi_app(scope, inner_receive, send_with_ext)
            finally:
                if cap_token is not None:
                    _CURRENT_CAPABILITY.reset(cap_token)

    async def aauth_resource_metadata_route(_request):
        meta = resource_verifier.metadata()
        if meta is None:
            return JSONResponse(
                {"error": "AAuth resource issuer not configured (set RE_AAUTH_RESOURCE_ISSUER)"},
                status_code=503,
            )
        return JSONResponse(meta)

    def _check_operator(request) -> JSONResponse | None:
        if not resolved_operator_token:
            return JSONResponse({"error": "operator token not configured"}, status_code=503)
        auth = request.headers.get("authorization") or ""
        expected = f"Bearer {resolved_operator_token}"
        if not hmac.compare_digest(auth, expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return None

    async def get_aauth_policy_route(request):
        denied = _check_operator(request)
        if denied is not None:
            return denied
        return JSONResponse(resource_verifier.get_config())

    async def put_aauth_policy_route(request):
        denied = _check_operator(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        try:
            updated = resource_verifier.set_config(body)
        except AAuthResourceError as exc:
            return JSONResponse({"error": exc.message, "code": exc.code}, status_code=exc.status_code)
        logging.getLogger(__name__).info(
            "aauth.verification_policy.updated %s",
            json.dumps(updated, sort_keys=True),
        )
        return JSONResponse(updated)

    IFRS_TOOL_OPERATIONS = frozenset(
        {"ifrs.read_pinned_doc", "ifrs.rag_retrieve", "ifrs.stage_artifact"}
    )

    async def tools_execute_route(request):
        """AAUTH-14 (#27, #32): IFRS document-workflow `/tools/execute` resource route.

        Accepts ONLY AAuth RFC 9421 + Signature-Key (`jwt`) signed agents.
        Unsigned and Bearer-only requests are refused with 401 + Signature-Error
        + AAuth-Requirement.

        Explicit `tool_handlers` (tests/extensions) run first; otherwise known
        IFRS operations (`ifrs.read_pinned_doc`, `ifrs.rag_retrieve`,
        `ifrs.stage_artifact`) resolve the verified AAuth agent's active
        assistant and frame binding and dispatch strictly per assistant via
        `ScopedToolExecutor` over `build_ifrs_tool_registry` (#32).
        """
        raw_body = await request.body()
        try:
            agent = await resource_verifier.verify_request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers.items()),
                body=raw_body,
            )
        except AAuthResourceError as exc:
            return JSONResponse(
                {"error": exc.message, "code": exc.code},
                status_code=exc.status_code,
                headers=exc.headers(),
            )

        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "JSON object required"}, status_code=400)
        dispatch_id = payload.get("dispatchId")
        operation = payload.get("operation")
        if not isinstance(dispatch_id, str) or not dispatch_id.strip():
            return JSONResponse({"error": "dispatchId is required"}, status_code=400)
        if not isinstance(operation, str) or not operation.strip():
            return JSONResponse({"error": "operation is required"}, status_code=400)

        op = operation.strip()
        context = payload.get("context") if isinstance(payload.get("context"), dict) else {}
        arguments = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
        handler_fn = registered_tools.get(op)
        if handler_fn is not None:
            result = handler_fn(
                dispatch_id=dispatch_id.strip(),
                operation=op,
                context=context,
                arguments=arguments,
                agent=agent,
            )
            if inspect.isawaitable(result):
                result = await result
            return JSONResponse(
                {
                    "ok": True,
                    "dispatchId": dispatch_id.strip(),
                    "operation": op,
                    "agent": agent.to_dict(),
                    "result": result,
                }
            )

        if op not in IFRS_TOOL_OPERATIONS:
            return JSONResponse({"error": f"unknown tool operation: {op}"}, status_code=404)

        if runtime.outbox is None or runtime.assistants._conn is None:
            return JSONResponse(
                {"error": "assistant runtime not started", "code": "runtime_not_ready"},
                status_code=503,
            )

        requested_aid = context.get("assistantId")
        requested_aid = requested_aid.strip() if isinstance(requested_aid, str) and requested_aid.strip() else None
        requested_fid = context.get("frameId")
        requested_fid = requested_fid.strip() if isinstance(requested_fid, str) and requested_fid.strip() else None
        ctx_frame = context.get("frame")
        if isinstance(ctx_frame, dict):
            frame_asset = ctx_frame.get("assetId")
            frame_asset = frame_asset.strip() if isinstance(frame_asset, str) and frame_asset.strip() else None
            if requested_fid and frame_asset and requested_fid != frame_asset:
                return JSONResponse(
                    {"error": "frameId mismatch in context", "code": "frame_mismatch"},
                    status_code=403,
                )
            if not requested_fid and frame_asset:
                requested_fid = frame_asset

        if requested_aid is not None:
            rec = runtime.assistants.get(requested_aid)
            if rec is None:
                return JSONResponse(
                    {"error": f"assistant {requested_aid!r} not found or inactive", "code": "assistant_not_found"},
                    status_code=404,
                )
            bound_agent = (rec.metadata or {}).get("aauthAgent")
            if not isinstance(bound_agent, str) or bound_agent.strip() != agent.sub:
                return JSONResponse(
                    {"error": "verified AAuth agent is not bound to assistant", "code": "agent_assistant_mismatch"},
                    status_code=403,
                )
        else:
            matches = [
                a
                for a in runtime.assistants.list_active(frame_id=requested_fid)
                if isinstance((a.metadata or {}).get("aauthAgent"), str)
                and a.metadata["aauthAgent"].strip() == agent.sub
            ]
            if not matches:
                return JSONResponse(
                    {"error": "no active assistant bound to verified AAuth agent", "code": "agent_not_bound"},
                    status_code=403,
                )
            if len(matches) > 1:
                return JSONResponse(
                    {
                        "error": "multiple active assistants bound to agent; specify context.assistantId",
                        "code": "assistant_ambiguous",
                    },
                    status_code=409,
                )
            rec = matches[0]

        if not rec.frame_id:
            return JSONResponse(
                {"error": f"assistant {rec.assistant_id!r} has no bound frameId", "code": "frame_not_bound"},
                status_code=403,
            )
        if requested_fid is not None and requested_fid != rec.frame_id:
            return JSONResponse(
                {
                    "error": f"frameId {requested_fid!r} does not match assistant frame {rec.frame_id!r}",
                    "code": "frame_mismatch",
                },
                status_code=403,
            )

        # Build trusted server-side frame solely from the assistant's persisted
        # metadata (never trusting caller-supplied document pins in context).
        meta = rec.metadata if isinstance(rec.metadata, dict) else {}
        meta_frame = meta.get("frame") if isinstance(meta.get("frame"), dict) else {}
        trusted_cont = dict(meta_frame.get("continuation") or {})
        trusted_frame: dict[str, Any] = {
            "assetId": rec.frame_id,
            "documents": list(meta_frame.get("documents") or []),
            "upstreamRefs": list(meta_frame.get("upstreamRefs") or []),
            "continuation": trusted_cont,
        }
        continuation_id = str(trusted_cont.get("continuationId") or dispatch_id.strip())
        scoped_cap = CapabilityClaims(
            frame_id=rec.frame_id,
            continuation_id=continuation_id,
            scopes=frozenset(rec.capability_scope),
            jti=agent.jti,
            subject=agent.sub,
            issuer=agent.iss,
            exp=agent.exp,
            raw_token="",
        )

        import ifrs_workflow
        from aauth_signing import AAuthSigningError, AgentSigner
        from tools import (
            AcsGovernancePort,
            GovernanceUnavailableError,
            PinnedDocumentError,
            ScopeDeniedError,
            ScopedToolExecutor,
            ToolNotBoundError,
            make_signed_pod_fetcher,
        )

        effective_rag = rag_client if rag_client is not None else ifrs_workflow.ScopedRagClient()
        if pod_fetcher is not None:
            effective_pod_fetcher = pod_fetcher
        else:
            env_signer = AgentSigner.from_env()
            if env_signer is not None:
                effective_pod_fetcher = make_signed_pod_fetcher(env_signer)
            else:
                async def _unconfigured_pod_fetcher(*_args: Any, **_kwargs: Any) -> bytes:
                    raise AAuthSigningError(
                        "signer_required",
                        "ifrs.read_pinned_doc requires a configured AgentSigner or pod_fetcher",
                    )
                effective_pod_fetcher = _unconfigured_pod_fetcher

        allowed_rag_scope = str(meta.get("allowedRagScope") or "ifrs-accounting")
        ifrs_reg = ifrs_workflow.build_ifrs_tool_registry(
            outbox=runtime.outbox,
            rag_client=effective_rag,
            frame=trusted_frame,
            assistant_id=rec.assistant_id,
            capability=scoped_cap,
            pod_fetcher=effective_pod_fetcher,
            allowed_rag_scope=allowed_rag_scope,
        )
        executor = ScopedToolExecutor(
            assistant=rec,
            capability=scoped_cap,
            frame=trusted_frame,
            registry=ifrs_reg,
            governance_port=resolved_governance_port,
        )
        try:
            result = await executor.invoke(op, arguments)
        except ToolNotBoundError as exc:
            return JSONResponse({"error": str(exc), "code": "tool_not_bound"}, status_code=403)
        except ScopeDeniedError as exc:
            return JSONResponse({"error": str(exc), "code": "scope_denied"}, status_code=403)
        except ifrs_workflow.RagScopeError as exc:
            return JSONResponse({"error": str(exc), "code": "rag_scope_denied"}, status_code=403)
        except PinnedDocumentError as exc:
            return JSONResponse({"error": str(exc), "code": "pinned_document_error"}, status_code=403)
        except GovernanceUnavailableError as exc:
            return JSONResponse({"error": str(exc), "code": "governance_unconfigured"}, status_code=403)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc), "code": "forbidden"}, status_code=403)
        except ifrs_workflow.StaleRevisionError as exc:
            return JSONResponse({"error": str(exc), "code": "stale_revision"}, status_code=409)
        except AAuthSigningError as exc:
            return JSONResponse({"error": exc.message, "code": exc.code}, status_code=503)
        except (KeyError, ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc), "code": "invalid_arguments"}, status_code=400)

        return JSONResponse(
            {
                "ok": True,
                "dispatchId": dispatch_id.strip(),
                "operation": op,
                "assistantId": rec.assistant_id,
                "frameId": rec.frame_id,
                "agent": agent.to_dict(),
                "result": result,
            }
        )

    application = Starlette(
        routes=[
            Route("/healthz", health),
            Route("/.well-known/aauth-resource.json", aauth_resource_metadata_route, methods=["GET"]),
            Route("/aauth/verification-policy", get_aauth_policy_route, methods=["GET"]),
            Route("/aauth/verification-policy", put_aauth_policy_route, methods=["PUT"]),
            Route("/tools/execute", tools_execute_route, methods=["POST"]),
            Route("/assistants", create_assistant_route, methods=["POST"]),
            Route("/assistants", list_assistants_route, methods=["GET"]),
            Route("/assistants/{assistant_id}", get_assistant_route, methods=["GET"]),
            Route("/assistants/{assistant_id}", update_assistant_route, methods=["PATCH", "PUT"]),
            Route("/assistants/{assistant_id}", delete_assistant_route, methods=["DELETE"]),
            Route("/assistants/{assistant_id}/.well-known/agent-card.json", assistant_card_route, methods=["GET"]),
            Route("/assistants/{assistant_id}/a2a", assistant_a2a_route, methods=["POST"]),
            *create_agent_card_routes(app_card),
            *create_jsonrpc_routes(handler, "/a2a"),
        ],
        lifespan=lifespan,
    )
    application.add_middleware(ReA2AExtensionMiddleware)
    application.state.runtime = runtime
    application.state.behaviors = behaviors
    application.state.aauth_resource = resource_verifier
    return application


app = create_app(os.getenv("RE_LANGSTACK_STATE_DIR", "/data"), os.getenv("RE_BEHAVIORS_DIR") or None)
