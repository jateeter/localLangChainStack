import asyncio
import contextlib
import json
import logging
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import DatabaseTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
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
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

import lane_tls
from behaviors import Behavior, load_behaviors

logger = logging.getLogger(__name__)


class GraphState(TypedDict, total=False):
    prompt: str
    response: str
    # A behavior's system turn: its instructions and output contract (behaviors.py).
    system: str


# The RealityEngine universe model: the MLX build of Nemotron 3 Nano 4B
# (RealityEngine_CI CLAUDE.md). The plain ":4b" tag is the GGUF build on
# llama.cpp and is not a substitute.
UNIVERSE_MODEL = "nemotron-3-nano:4b-mlx"


def chat_model() -> ChatOllama:
    # Never pass `format` (JSON mode or a schema): Ollama's MLX runner refuses
    # structured output for the nemotron-3-nano family (RealityEngine_CI
    # docs/OLLAMA_INTEGRATION.md). Expected keys belong in the prompt.
    kwargs: dict[str, Any] = {
        "model": os.getenv("OLLAMA_MODEL", UNIVERSE_MODEL),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434"),
    }
    client_kwargs = lane_tls.ollama_client_kwargs()
    if client_kwargs:
        kwargs["client_kwargs"] = client_kwargs
    return ChatOllama(**kwargs)


async def respond(state: GraphState) -> dict:
    model = chat_model()
    system = state.get("system")
    if system:
        result = await model.ainvoke([SystemMessage(content=system), HumanMessage(content=state["prompt"])])
    else:
        result = await model.ainvoke(state["prompt"])
    return {"response": result.text}


builder = StateGraph(GraphState)
builder.add_node("respond", respond)
builder.add_edge(START, "respond")
builder.add_edge("respond", END)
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


class Runtime:
    """Persistent state: the A2A task store, the LangGraph checkpointer and the
    dispatch index. Everything lives under RE_LANGSTACK_STATE_DIR and survives a
    restart (#4)."""

    def __init__(self, state_dir: str | os.PathLike):
        # Nothing touches the filesystem until start(): importing this module
        # must not need the state directory.
        self.state_dir = Path(state_dir)
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.state_dir / 'tasks.sqlite'}")
        self.task_store = DatabaseTaskStore(self.engine)
        self.graph = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._index: sqlite3.Connection | None = None

    async def start(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._index = sqlite3.connect(self.state_dir / "dispatches.sqlite", check_same_thread=False)
        self._index.execute(
            "CREATE TABLE IF NOT EXISTS dispatches (dispatch_id TEXT PRIMARY KEY, task_id TEXT NOT NULL)"
        )
        self._index.commit()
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


class GraphExecutor(AgentExecutor):
    def __init__(self, runtime: Runtime, behaviors: dict[str, Behavior] | None = None):
        self.runtime = runtime
        self.behaviors = behaviors or {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id, context_id = context.task_id, context.context_id
        updater = TaskUpdater(event_queue, task_id, context_id)
        if not context.current_task:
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
        skill = skill_for(context)
        behavior = None
        if skill:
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
        await updater.start_work()
        state = {"prompt": context.get_user_input()}
        if behavior is not None:
            state["system"] = behavior.system_prompt()
        try:
            result = await asyncio.wait_for(
                self.runtime.graph.ainvoke(
                    state,
                    {"configurable": {"thread_id": thread_id_for(context)}},
                ),
                timeout=float(os.getenv("MODEL_TIMEOUT_SECONDS", "120")),
            )
            await updater.add_artifact([Part(text=result["response"])], name="response", metadata=artifact_metadata)
            completion = None
            if behavior is not None:
                completion = {"behaviorId": behavior.behavior_id, **behavior.parse_completion(result["response"])}
                await updater.add_artifact(
                    [Part(text=json.dumps(completion, sort_keys=True))],
                    name="completion",
                    metadata=artifact_metadata,
                )
            if ext is not None and isinstance(ext.get("frame"), dict):
                return_body = {"response": result["response"]}
                if completion is not None:
                    return_body["completion"] = completion
                return_payload = {
                    "outcome": "return",
                    "return": return_body,
                    "values": completion["fields"] if completion is not None else {},
                    "echo": build_return_echo(ext["frame"]),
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


def build_card(behaviors: dict[str, Behavior]) -> AgentCard:
    """The Agent Card: the generic `respond` skill, and one skill per loaded behavior."""
    return AgentCard(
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


card = build_card({})
async def health(request):
    return JSONResponse({"status": "ok"})


# No data leaves the install (#2): only Ollama is reached. langsmith is a hard
# dependency of langchain-core, so its switches are refused here rather than
# trusted to stay unset. langsmith reads each name under both prefixes.
OUTBOUND_SWITCHES = [
    f"{prefix}_{name}"
    for prefix in ("LANGSMITH", "LANGCHAIN")
    for name in ("TRACING", "TRACING_V2", "GATEWAY", "GATEWAY_API_KEY")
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


def create_app(state_dir: str | os.PathLike, behaviors_dir: str | os.PathLike | None = None) -> Starlette:
    """The service. `behaviors_dir` holds runtime-neutral behaviors (`*.agent.json`,
    RE_BEHAVIORS_DIR); each is a skill on the card and runs when a dispatch names it."""
    refuse_outbound_switches()
    runtime = Runtime(state_dir)
    behaviors = load_behaviors(behaviors_dir)
    app_card = build_card(behaviors)
    handler = DefaultRequestHandlerV2(
        agent_executor=GraphExecutor(runtime, behaviors), task_store=runtime.task_store, agent_card=app_card
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    class ReA2AExtensionMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if request.method != "POST" or request.url.path.rstrip("/") != "/a2a":
                return await call_next(request)
            raw_header = request.headers.get("a2a-extensions", "")
            requested = [item.strip() for item in raw_header.split(",") if item.strip()]
            unsupported = [u for u in requested if u.startswith(RE_EXTENSION_PREFIX) and u != RE_EXTENSION_URI]
            if unsupported:
                rpc_id = None
                try:
                    payload = json.loads(await request.body())
                    if isinstance(payload, dict):
                        rpc_id = payload.get("id")
                except Exception:
                    pass
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Unsupported RealityEngine A2A extension URI"}},
                    status_code=400,
                )
            response = await call_next(request)
            if RE_EXTENSION_URI in requested:
                response.headers["A2A-Extensions"] = RE_EXTENSION_URI
            return response

    application = Starlette(
        routes=[
            Route("/healthz", health),
            *create_agent_card_routes(app_card),
            *create_jsonrpc_routes(handler, "/a2a"),
        ],
        lifespan=lifespan,
    )
    application.add_middleware(ReA2AExtensionMiddleware)
    application.state.runtime = runtime
    application.state.behaviors = behaviors
    return application


app = create_app(os.getenv("RE_LANGSTACK_STATE_DIR", "/data"), os.getenv("RE_BEHAVIORS_DIR") or None)
