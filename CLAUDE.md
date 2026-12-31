# localLangChainStack Guidance

Last reviewed: 2026-11-29

See `/Users/johnt/workspace/GitHub/CLAUDE.md` for the integrated application map. Update both this file and the root map when this stack's role, its A2A surface, its model or transport wiring, or its suite integration changes.

## Role

This repo is **the A2A replacement path for `localOpenClawStack`** in `release-v0.0.3` (owner, 2026-11-23, decision A13). It hosts the agents RealityEngine engines dispatch to:

- the per-clone workflow agents;
- the corpus's `agent:*` bindings.

They are LangGraph agents, with LangChain in the flow, served over **A2A v1.0**.

**The serving path is decided (A14, #2):** open-source `langgraph` (MIT), served with the official A2A Python SDK (`a2a-sdk`, Apache-2.0). There is **no LangGraph Agent Server** (`langgraph-api`, Elastic-2.0, licence key, online check). The Agent Server's **resource model** is the design, built on open-source primitives:

| RealityEngine | Resource | Built from | Issue |
|---|---|---|---|
| a template machine's agent | graph | `langgraph` `StateGraph` | — |
| a clone's agent: created per clone and step, versioned, deleted on recycle | assistant (graph + config) | a registry in this service | #3 |
| frame and continuation (ingest context) | thread, created from our continuation id, checkpointed per step | `langgraph` checkpointer | #4 |
| step (dispatch context) | run | the A2A executor | #4 |
| park, then approve or rework | interrupt, then resume with `Command` | `langgraph` | #4 |
| frame isolation, tools per agent | auth scoping by the lifecycle's step capability | in front of the A2A handler | #5 |

## Authority

The masters are in RealityEngine_CI. Follow them, not this file, when they differ:

- **The plan and decisions:** `RealityEngine_CI/docs/OWASP_ACS_ROADMAP.md` § A2A, decisions A9–A14 and tasks K1–K14.
- **The A2A framework specification** (K1, `re-a2a-v0.1`) and **the RealityEngine A2A extension** (K3): frozen in `RealityEngine_CI/docs/A2A_FRAMEWORK_SPEC.md`. `app.py` declares `RE_EXTENSION_URI` (`required: true`) in the Agent Card, validates/echoes `A2A-Extensions`, and carries the extension object verbatim under RFC 8785 JCS across returned task artifacts (#6).
- **Continuations:** `RealityEngine_CI/docs/CONTINUATIONS_APPROVAL_CHAIN.md`, and localAssetStorageStack's lifecycle API.
- **Transport:** `RealityEngine_CI/docs/TRANSPORT_SECURITY.md` and `config/transport-profile.json`.
- **Model:** `RealityEngine_CI/docs/OLLAMA_INTEGRATION.md`.
- **Suite integration:** RealityEngine_CI#847, covering the focus set, build control, regression and release.

## Codebase Map

- `app.py`: the 2-node LangGraph graph (`respond` → `review_gate` using `langgraph.types.interrupt` / `Command(resume=...)`), `AsyncSqliteSaver` checkpointer + `parked_threads` persistence (`#4`), A2A executor, Agent Card, and Starlette app (`/healthz`, `/.well-known/agent-card.json`, `/a2a` JSON-RPC, plus per-assistant CRUD/Card/A2A routes).
- `assistants.py`: SQLite-backed `AssistantRegistry` (`#3`) managing clone agents (`create`, monotonic `update` versions with parked-step version pinning, `delete` purging checkpoints/threads/store namespace).
- `capability.py`: D8-compatible `Ed25519` step-capability verifier (`#5`, `AAUTH-05`) with persistent `jti` replay protection and frame/continuation/thread isolation.
- `aauth_signing.py`: AAuth agent request signer and lane-mTLS enrollment client (`AAUTH-10`, `#26`): RFC 9421 HTTP Message Signatures, RFC 9530 `Content-Digest`, OpenID Signature Keys 1.0 `Signature-Key` (`jwt`), per-instance Ed25519 key custody (D3), and depth-1 clone sub-agent enrollment (D4, `AAUTH-08`).
- `aauth_resource.py`: AAuth Resource role (`AAUTH-14`, `#27`, `#32`; `AAUTH_PROFILE` §5.2/§5.5) protecting `POST /tools/execute` (RFC 9421 + `Signature-Key` `jwt` verification, `@authority` binding, `(sub, nonce)` replay dedup, canonical `401` `Signature-Error` + `AAuth-Requirement` challenges, zero Bearer acceptance, resolving the verified AAuth agent's active assistant/frame scope and dispatching per-assistant IFRS tools via `ScopedToolExecutor` over `build_ifrs_tool_registry`), serving `GET /.well-known/aauth-resource.json`, and exposing `GET`/`PUT /aauth/verification-policy` (`RE_AAUTH_POLICY_TOKEN_FILE` / `RE_AAUTH_POLICY_TOKEN` or operator token).
- `jcs.py`: RFC 8785 JSON Canonicalization Scheme (`jcs_dumps`, `jcs_bytes`) shared by `app.py`, `tools.py`, and `mcp_acs.py`.
- `tools.py`: per-assistant `ScopedToolExecutor` (`#5`, `#37`, `RealityEngine_CI#714`), `AcsGovernancePort` (default ACS v0.1.5 HTTP/mTLS governance client configured via `LANGSTACK_ACS_URL` / `RE_ACS_URL` and optional `LANGSTACK_ACS_MASTER_KEY*` RFC 8785 JCS HMAC-SHA256 verification; mutating tools fail closed `403 governance_unconfigured` when unconfigured unless `RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS=true`, while read-only tools remain runnable without a governance port), `read_pinned_document` / `make_signed_pod_fetcher` (pinned revision + SHA-256 verification over AAuth-signed HTTP), and `GovernanceCallbackHandler` for K7 hooks.
- `mcp_acs.py`: `AcsMcpSession` and RFC 8785 JCS/SHA-256 `SessionAuditChain` (`#16`, K10) wrapping MCP `initialize`, `resources/*`, `prompts/*`, `notifications/*`, and `tools/call` through fail-closed ACS governance hooks.
- `ifrs_workflow.py`: migrated IFRS document stewardship (`#19`, `localOpenClawStack#82–#85`), providing `ifrs_stewardship_behaviors()`, `VersionedArtifactOutbox` (atomic SQLite CAS revisions + generation guard), and `ScopedRagClient` (frame- & scope-locked RAG retrieval with SHA-256 receipts).
- `derive.py`: derives a clone's runtime-neutral behavior from the clone machine Manager hands to `POST /assistants` (`machine`), RealityEngine_CI#841. It is a port of localOpenClawStack's `oc_agent_template.derive_behavior` and `document_binding.derive` (`PORTED_FROM`); `test_derive.py` checks parity with the original where localOpenClawStack is checked out. Document-workflow duties bind against the corpus at `RE_MACHINES_ROOT`.
- `behaviors.py`: runtime-neutral agent behaviors (RealityEngine_Machines `schemas/agent-behavior.schema.json`, plus optional `documentWorkflowBinding` per `#19`) rendered for A2A. `deterministic-tool` behaviors are refused.
- `test_behaviors.py`, `test_app.py`, `test_assistants.py`, `test_capability.py`, `test_mcp_acs.py`, `test_ifrs_workflow.py`: unit & ASGI workflow tests with stubbed inference/transports.
- `check_deps.py`: the dependency and licence check (`#2`). The Dockerfile runs it on the resolved tree, so an image with a refused package (`langgraph-api`, a sunset LangChain package) or a licence off the allowed list is never built. It writes the licence inventory to `/app/bom/python-licences.json` for the release bill of materials. `test_check_deps.py` tests it.
- `Dockerfile`, `docker-compose.yml`, `docker-compose.tls.yml`, `.env.example`: the local container.

## Key Commands

```bash
python -m unittest -v test_app test_behaviors test_check_deps   # with requirements.txt (and httpx) installed
docker compose config
docker compose up --build -d
curl -s http://127.0.0.1:8090/.well-known/agent-card.json
docker compose down
```

A local green says this checkout's tests pass. Integrated verification (the `acs-a2a` regression stage, 3-of-3 with followers agreeing, and the conformance kit) runs from RealityEngine_CI.

## Rules That Bite

- **The lifecycle service is the authority for continuations** (localAssetStorageStack D10). Threads, checkpoints and interrupts are the agent's working state. A graph never chooses the next workflow step: only the PE's ISRE folding does.
- **Continuations and asset references pass exactly as given.** They are never minted, rewritten or dropped. Documents are read from the pod at their pinned revision, never from the store.
- **Replies return only over A2A,** through the dispatching engine's A2A handler and governance port. Never use a webhook or a direct call to a PE.
- **The universe model:** `nemotron-3-nano:4b-mlx`, never the plain `:4b` (GGUF). Never send `format` (JSON mode or a schema), because the MLX runner refuses it for this family.
- **Maintained LangChain packages only:** `langchain-core`, `langchain-ollama`, `langgraph`, `langgraph-prebuilt` and the like. Never `langchain-community` or another sunset or unmaintained package, never `langgraph-api`. A deprecation warning from a LangChain package is a defect.
- **No data leaves the install.** LangSmith tracing and LangChain cloud telemetry stay off. The only outbound connection is to the configured Ollama. `langsmith` is a hard dependency of `langchain-core`, so the service refuses to start if a `LANGSMITH_`/`LANGCHAIN_` tracing or gateway switch is on (`refuse_outbound_switches`).
- **Transport:** TLS 1.3 only (`re-transport-2026.11`, `lane_tls.py`, `serve.py`, `healthcheck.py`, `docker-compose.tls.yml`, #8). Setting `RE_TLS_CERT`/`RE_TLS_KEY`/`RE_TLS_CA` (plus optional `RE_TLS_CRL`) enables TLS 1.3 with mTLS on `/a2a` + `/.well-known/agent-card.json` (`CERT_REQUIRED`), advertises `https://.../a2a` on the Agent Card, and verifies Ollama's TLS front with the same lane CA and client cert. Plain HTTP on loopback remains only when `RE_TLS_CERT` is unset.
- **Tools are bound per assistant, never server-wide.** That is the deficiency OpenClaw couldn't close (RealityEngine_CI#714).

## Standing rules

The standing rules are in `../RealityEngine_CI/docs/ENGINEERING_CONTRACT.md`, which is authoritative. They are not listed or summarised here, so this file never falls behind the contract. Read it before changing anything here.

Agent Cards on the TLS lane declare the SDK v1.0 mutual-TLS security scheme and requirement at both service and per-assistant endpoints, matching actual handshake enforcement. `test_lane_tls.py` checks discovery metadata; live probes remain necessary to qualify transport.
