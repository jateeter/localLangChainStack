"""ASGI & unit tests for AAUTH-14 resource role on /tools/execute (#27)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import aauth_resource
import aauth_signing
import app as app_module
import ifrs_workflow
from capability import ALLOWED_ALG, _b64u_encode, public_jwk_from_private


def _mint_agent_jwt(
    ap_priv: Ed25519PrivateKey,
    agent_priv: Ed25519PrivateKey,
    *,
    iss: str = "https://lifecycle.local:8443",
    sub: str = "aauth:ifrs-steward@agents.realityengine.local",
    now: int = 1798483200,
    ttl: int = 1800,
    parent_agent: str | None = None,
    alg: str = ALLOWED_ALG,
    typ: str = aauth_signing.AGENT_TOKEN_TYP,
    kid: str | None = None,
) -> str:
    ap_pub = public_jwk_from_private(ap_priv)
    agent_pub = public_jwk_from_private(agent_priv)
    header = {"alg": alg, "typ": typ, "kid": kid or ap_pub["kid"]}
    payload: dict[str, Any] = {
        "iss": iss,
        "sub": sub,
        "cnf": {"jwk": agent_pub},
        "jti": f"jti-{now}-{sub}",
        "iat": now,
        "exp": now + ttl,
    }
    if parent_agent is not None:
        payload["parent_agent"] = parent_agent
    h_b64 = _b64u_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig_b64 = _b64u_encode(ap_priv.sign(f"{h_b64}.{p_b64}".encode("ascii")))
    return f"{h_b64}.{p_b64}.{sig_b64}"


class AAuthToolsResourceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.clock = [1798483200]
        self.ap_priv = Ed25519PrivateKey.generate()
        self.ap_pub = public_jwk_from_private(self.ap_priv)
        self.agent_priv = Ed25519PrivateKey.generate()
        self.clone_priv = Ed25519PrivateKey.generate()
        self.rogue_ap_priv = Ed25519PrivateKey.generate()
        self.ap_issuer = "https://lifecycle.local:8443"
        self.resource_issuer = "https://langchain.local:8510"
        self.operator_token = "o" * 40
        self.seen_calls: list[dict[str, Any]] = []

        def _inspect_tool(*, dispatch_id: str, operation: str, context: dict[str, Any], arguments: dict[str, Any], agent: aauth_resource.VerifiedAgentIdentity) -> dict[str, Any]:
            self.seen_calls.append({"dispatchId": dispatch_id, "operation": operation, "agent": agent.sub, "arguments": arguments})
            return {"status": "inspected", "assetTypeId": arguments.get("assetTypeId")}

        self.verifier = aauth_resource.AAuthResourceVerifier(
            resource_issuer=self.resource_issuer,
            trusted_issuers={self.ap_issuer: [self.ap_pub]},
            now_fn=lambda: self.clock[0],
        )
        self.asgi_app = app_module.create_app(
            self._tmp.name,
            aauth_resource=self.verifier,
            tool_handlers={"inspect": _inspect_tool},
            operator_token=self.operator_token,
        )
        self.transport = httpx.ASGITransport(app=self.asgi_app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url=self.resource_issuer)

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self._tmp.cleanup()

    async def test_resource_metadata_and_runtime_policy_endpoint(self) -> None:
        meta = await self.client.get("/.well-known/aauth-resource.json")
        self.assertEqual(meta.status_code, 200)
        self.assertEqual(
            meta.json(),
            {
                "issuer": self.resource_issuer,
                "access_mode": "agent-token",
                "signature_window": 60,
                "additional_signature_components": ["content-type", "content-digest"],
                "resource": self.resource_issuer,
                "signing_algorithms_supported": ["Ed25519"],
                "signature_schemes_supported": ["jwt"],
            },
        )

        # Operator auth required for GET/PUT /aauth/verification-policy
        unauth = await self.client.put("/aauth/verification-policy", json={"signatureWindowSeconds": 90})
        self.assertEqual(unauth.status_code, 401)

        # Out-of-bounds [1, 3600] refused 400 and preserves existing policy
        bad = await self.client.put(
            "/aauth/verification-policy",
            headers={"Authorization": f"Bearer {self.operator_token}"},
            json={"signatureWindowSeconds": 3601},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.verifier.get_config()["signatureWindowSeconds"], 60)

        # Valid update applies immediately and updates resource metadata signature_window
        ok = await self.client.put(
            "/aauth/verification-policy",
            headers={"Authorization": f"Bearer {self.operator_token}"},
            json={"signatureWindowSeconds": 120, "requireNonce": True, "requireAlg": True},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json(), {"signatureWindowSeconds": 120, "requireNonce": True, "requireAlg": True})
        got = await self.client.get(
            "/aauth/verification-policy",
            headers={"Authorization": f"Bearer {self.operator_token}"},
        )
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json(), ok.json())
        meta2 = await self.client.get("/.well-known/aauth-resource.json")
        self.assertEqual(meta2.json()["signature_window"], 120)

    async def test_tools_execute_refuses_unsigned_and_bearer_only_requests(self) -> None:
        payload = {"dispatchId": "d-1", "operation": "inspect", "context": {}, "arguments": {"assetTypeId": "a1"}}

        # 1. Unsigned -> 401 + Signature-Error + AAuth-Requirement
        r1 = await self.client.post("/tools/execute", json=payload)
        self.assertEqual(r1.status_code, 401)
        self.assertEqual(r1.headers.get("aauth-requirement"), "requirement=agent-token")
        self.assertTrue((r1.headers.get("signature-error") or "").startswith("error=invalid_input, required_input="))
        self.assertEqual(r1.headers.get("accept-signature-scheme"), "jwt")
        self.assertEqual(r1.headers.get("accept-signature-alg"), "Ed25519")

        # 2. Bearer-only (even with a valid operator or agent token) -> REFUSED 401 (no Bearer on /tools/execute)
        r2 = await self.client.post(
            "/tools/execute",
            json=payload,
            headers={"Authorization": f"Bearer {self.operator_token}"},
        )
        self.assertEqual(r2.status_code, 401)
        self.assertEqual(r2.headers.get("aauth-requirement"), "requirement=agent-token")
        self.assertEqual(len(self.seen_calls), 0)

    async def test_tools_execute_accepts_signed_agent_and_clone_and_refuses_tamper_replay_and_bad_tokens(self) -> None:
        tok = _mint_agent_jwt(self.ap_priv, self.agent_priv, now=self.clock[0])
        signer = aauth_signing.AgentSigner(
            private_key=self.agent_priv,
            agent_token=tok,
            now_fn=lambda: self.clock[0],
        )
        payload = {"dispatchId": "d-2", "operation": "inspect", "context": {"entityId": "e1"}, "arguments": {"assetTypeId": "rev-1"}}

        # 1. Signed request via AAUTH-10 AgentSigner -> 200
        async with httpx.AsyncClient(transport=self.transport, base_url=self.resource_issuer, auth=signer) as signed_client:
            ok = await signed_client.post("/tools/execute", json=payload)
        self.assertEqual(ok.status_code, 200, ok.text)
        body = ok.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["agent"]["sub"], "aauth:ifrs-steward@agents.realityengine.local")
        self.assertEqual(body["agent"]["iss"], self.ap_issuer)
        self.assertEqual(body["result"], {"status": "inspected", "assetTypeId": "rev-1"})

        # 2. Depth-1 clone sub-agent -> 200 carrying parentAgent
        clone_tok = _mint_agent_jwt(
            self.ap_priv,
            self.clone_priv,
            sub="aauth:ifrs-steward+clone-01@agents.realityengine.local",
            parent_agent="aauth:ifrs-steward@agents.realityengine.local",
            now=self.clock[0],
        )
        clone_signer = aauth_signing.AgentSigner(
            private_key=self.clone_priv,
            agent_token=clone_tok,
            now_fn=lambda: self.clock[0],
        )
        async with httpx.AsyncClient(transport=self.transport, base_url=self.resource_issuer, auth=clone_signer) as clone_client:
            clone_res = await clone_client.post("/tools/execute", json=payload)
        self.assertEqual(clone_res.status_code, 200, clone_res.text)
        self.assertEqual(clone_res.json()["agent"]["parentAgent"], "aauth:ifrs-steward@agents.realityengine.local")

        # 3. Replay of exact same nonce -> 401 invalid_signature
        raw = json.dumps(payload).encode("utf-8")
        fixed_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url=f"{self.resource_issuer}/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=tok,
            created=self.clock[0],
            nonce="fixed-nonce-1",
        )
        first = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **fixed_hdrs})
        self.assertEqual(first.status_code, 200)
        replay = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **fixed_hdrs})
        self.assertEqual(replay.status_code, 401)
        self.assertEqual(replay.headers.get("signature-error"), "error=invalid_signature")

        # 4. Tampered body -> 401 invalid_signature
        tampered = await self.client.post(
            "/tools/execute",
            content=json.dumps({**payload, "dispatchId": "tampered"}).encode("utf-8"),
            headers={"content-type": "application/json", **fixed_hdrs},
        )
        self.assertEqual(tampered.status_code, 401)
        self.assertEqual(tampered.headers.get("signature-error"), "error=invalid_signature")

        # 5. Untrusted issuer -> 401 issuer_mismatch
        rogue_tok = _mint_agent_jwt(self.rogue_ap_priv, self.agent_priv, iss="https://rogue.example", now=self.clock[0])
        rogue_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url=f"{self.resource_issuer}/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=rogue_tok,
            created=self.clock[0],
            nonce="nonce-rogue",
        )
        rogue_res = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **rogue_hdrs})
        self.assertEqual(rogue_res.status_code, 401)
        self.assertEqual(rogue_res.headers.get("signature-error"), "error=issuer_mismatch")

        # 6. Unknown kid -> 401 unknown_key
        unknown_kid_tok = _mint_agent_jwt(self.ap_priv, self.agent_priv, kid="unknown-kid", now=self.clock[0])
        uk_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url=f"{self.resource_issuer}/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=unknown_kid_tok,
            created=self.clock[0],
            nonce="nonce-uk",
        )
        uk_res = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **uk_hdrs})
        self.assertEqual(uk_res.status_code, 401)
        self.assertEqual(uk_res.headers.get("signature-error"), "error=unknown_key")

        # 7. Future created (> 60s) -> 401 clock_skew
        fut_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url=f"{self.resource_issuer}/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=tok,
            created=self.clock[0] + 65,
            nonce="nonce-fut",
        )
        fut_res = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **fut_hdrs})
        self.assertEqual(fut_res.status_code, 401)
        self.assertEqual(fut_res.headers.get("signature-error"), "error=clock_skew")

        # 7b. Cross-resource replay (signed for another Host/@authority) -> 401 invalid_signature
        other_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url="https://other.example/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=tok,
            created=self.clock[0],
            nonce="nonce-other-host",
        )
        other_res = await self.client.post(
            "/tools/execute",
            content=raw,
            headers={"host": "other.example", "content-type": "application/json", **other_hdrs},
        )
        self.assertEqual(other_res.status_code, 401)
        self.assertEqual(other_res.headers.get("signature-error"), "error=invalid_signature")

        # 8. Expired aa-agent+jwt -> 401 expired_jwt
        self.clock[0] += 2000
        exp_hdrs = aauth_signing.sign_http_request(
            method="POST",
            url=f"{self.resource_issuer}/tools/execute",
            headers={"content-type": "application/json"},
            body=raw,
            private_key=self.agent_priv,
            agent_token=tok,
            created=self.clock[0],
            nonce="nonce-exp",
        )
        exp_res = await self.client.post("/tools/execute", content=raw, headers={"content-type": "application/json", **exp_hdrs})
        self.assertEqual(exp_res.status_code, 401)
        self.assertEqual(exp_res.headers.get("signature-error"), "error=expired_jwt")


class AAuthIfrsToolBindingTests(unittest.IsolatedAsyncioTestCase):
    """Per-agent / per-frame IFRS tool handler binding on POST /tools/execute (#32)."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.clock = [1798483200]
        self.ap_priv = Ed25519PrivateKey.generate()
        self.ap_pub = public_jwk_from_private(self.ap_priv)
        self.agent_a_priv = Ed25519PrivateKey.generate()
        self.agent_b_priv = Ed25519PrivateKey.generate()
        self.clone_a_priv = Ed25519PrivateKey.generate()
        self.ap_issuer = "https://lifecycle.local:8443"
        self.resource_issuer = "https://langchain.local:8510"
        self.agent_a_sub = "aauth:ifrs-steward@agents.realityengine.local"
        self.agent_b_sub = "aauth:other-agent@agents.realityengine.local"
        self.clone_a_sub = "aauth:ifrs-steward+clone-01@agents.realityengine.local"

        self.pinned_uri = "https://pod.local/ifrs/disclosure-01.md"
        self.pinned_body = b"IFRS 15 revenue recognition disclosure draft"
        self.pinned_sha = hashlib.sha256(self.pinned_body).hexdigest()
        self.unpinned_uri = "https://pod.local/ifrs/secret-other.md"
        self.pod_docs = {
            self.pinned_uri: self.pinned_body,
            self.unpinned_uri: b"Unpinned secret document",
        }
        self.seen_rag_requests: list[dict[str, Any]] = []
        self.gov_disposition = "allow"
        self.gov_hooks: list[tuple[str, dict[str, Any]]] = []

        async def _pod_fetcher(uri: str, *, revision: str, **_kwargs: Any) -> bytes:
            return self.pod_docs[uri]

        def _rag_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            self.seen_rag_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "passages": [
                        {
                            "uri": "https://rag.local/ifrs/standard-15.md",
                            "revision": "rev-15",
                            "text": "Recognise revenue to depict transfer of promised goods.",
                            "score": 0.94,
                        }
                    ]
                },
            )

        self.rag_client = ifrs_workflow.ScopedRagClient(
            base_url="https://localai.local:4000",
            client_kwargs={},
            transport=httpx.MockTransport(_rag_handler),
            require_signing=False,
        )

        class _GovPort:
            def __init__(self, parent: AAuthIfrsToolBindingTests) -> None:
                self._parent = parent

            async def evaluate(self, hook: str, payload: dict[str, Any]) -> dict[str, Any]:
                self._parent.gov_hooks.append((hook, payload))
                return {"disposition": self._parent.gov_disposition}

        self.verifier = aauth_resource.AAuthResourceVerifier(
            resource_issuer=self.resource_issuer,
            trusted_issuers={self.ap_issuer: [self.ap_pub]},
            now_fn=lambda: self.clock[0],
        )
        # Note: tool_handlers is omitted (production default) so /tools/execute
        # resolves per-assistant IFRS handlers from Runtime.assistants (#32).
        self.asgi_app = app_module.create_app(
            self._tmp.name,
            aauth_resource=self.verifier,
            rag_client=self.rag_client,
            pod_fetcher=_pod_fetcher,
            governance_port=_GovPort(self),
        )
        self.runtime = self.asgi_app.state.runtime
        await self.runtime.start()
        self.transport = httpx.ASGITransport(app=self.asgi_app)

    async def asyncTearDown(self) -> None:
        await self.runtime.stop()
        self._tmp.cleanup()

    def _signed_client(self, priv: Ed25519PrivateKey, sub: str, *, parent_agent: str | None = None) -> httpx.AsyncClient:
        tok = _mint_agent_jwt(self.ap_priv, priv, sub=sub, parent_agent=parent_agent, now=self.clock[0])
        signer = aauth_signing.AgentSigner(private_key=priv, agent_token=tok, now_fn=lambda: self.clock[0])
        return httpx.AsyncClient(transport=self.transport, base_url=self.resource_issuer, auth=signer)

    def _create_ifrs_assistant(
        self,
        assistant_id: str,
        *,
        aauth_agent: str,
        frame_id: str = "frame-ifrs-1",
        tools: tuple[str, ...] = ("ifrs.read_pinned_doc", "ifrs.rag_retrieve", "ifrs.stage_artifact"),
        capability_scope: tuple[str, ...] = ("frame.read", "pod.read"),
        allowed_rag_scope: str = "ifrs-accounting",
        generation: int = 2,
    ) -> None:
        self.runtime.assistants.create(
            assistant_id,
            graph_id="ifrs-stewardship",
            frame_id=frame_id,
            capability_scope=capability_scope,
            tools=tools,
            metadata={
                "aauthAgent": aauth_agent,
                "allowedRagScope": allowed_rag_scope,
                "frame": {
                    "documents": [
                        {"uri": self.pinned_uri, "revision": "rev-1", "sha256": self.pinned_sha}
                    ],
                    "continuation": {"continuationId": "cont-1", "generation": generation},
                },
            },
        )

    async def test_all_three_ifrs_tools_dispatch_per_agent_and_persist_cas_revisions(self) -> None:
        self._create_ifrs_assistant("asst-ifrs-a", aauth_agent=self.agent_a_sub)

        async with self._signed_client(self.agent_a_priv, self.agent_a_sub) as client:
            # 1. ifrs.read_pinned_doc (auto-resolved by agent.sub)
            r_doc = await client.post(
                "/tools/execute",
                json={
                    "dispatchId": "disp-1",
                    "operation": "ifrs.read_pinned_doc",
                    "arguments": {"uri": self.pinned_uri},
                },
            )
            self.assertEqual(r_doc.status_code, 200, r_doc.text)
            body_doc = r_doc.json()
            self.assertEqual(body_doc["assistantId"], "asst-ifrs-a")
            self.assertEqual(body_doc["frameId"], "frame-ifrs-1")
            self.assertEqual(body_doc["result"]["sha256"], self.pinned_sha)
            self.assertIn("IFRS 15", body_doc["result"]["text"])

            # 2. ifrs.rag_retrieve
            r_rag = await client.post(
                "/tools/execute",
                json={
                    "dispatchId": "disp-2",
                    "operation": "ifrs.rag_retrieve",
                    "arguments": {"query": "revenue recognition criteria", "topK": 3},
                },
            )
            self.assertEqual(r_rag.status_code, 200, r_rag.text)
            receipts = r_rag.json()["result"]["receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["scope"], "ifrs-accounting")
            self.assertEqual(self.seen_rag_requests[0]["filter"]["frameId"], "frame-ifrs-1")

            # 3. ifrs.stage_artifact (revision 0 -> 1)
            r_stage = await client.post(
                "/tools/execute",
                json={
                    "dispatchId": "disp-3",
                    "operation": "ifrs.stage_artifact",
                    "arguments": {
                        "artifactKey": "disclosure-note-15",
                        "content": "Final IFRS 15 note",
                        "expectedRevision": 0,
                    },
                },
            )
            self.assertEqual(r_stage.status_code, 200, r_stage.text)
            receipt = r_stage.json()["result"]["receipt"]
            self.assertEqual(receipt["revision"], 1)
            self.assertEqual(receipt["assistantId"], "asst-ifrs-a")
            self.assertEqual(receipt["frameId"], "frame-ifrs-1")

            # 4. Stale CAS revision -> 409 stale_revision
            r_stale = await client.post(
                "/tools/execute",
                json={
                    "dispatchId": "disp-4",
                    "operation": "ifrs.stage_artifact",
                    "arguments": {
                        "artifactKey": "disclosure-note-15",
                        "content": "Conflicting write",
                        "expectedRevision": 0,
                    },
                },
            )
            self.assertEqual(r_stale.status_code, 409)
            self.assertEqual(r_stale.json()["code"], "stale_revision")

        # Governance hooks fired for every allowed invocation
        self.assertIn("steps/toolCallRequest", [h[0] for h in self.gov_hooks])
        self.assertIn("steps/toolCallResult", [h[0] for h in self.gov_hooks])

    async def test_cross_agent_clone_frame_pin_tool_and_scope_isolation(self) -> None:
        self._create_ifrs_assistant(
            "asst-ifrs-a",
            aauth_agent=self.agent_a_sub,
            tools=("ifrs.read_pinned_doc", "ifrs.rag_retrieve"),
            capability_scope=("frame.read",),
        )
        self._create_ifrs_assistant(
            "asst-ifrs-clone-1",
            aauth_agent=self.clone_a_sub,
            frame_id="frame-ifrs-clone",
            tools=("ifrs.stage_artifact",),
            capability_scope=("frame.read", "pod.read"),
        )

        # 1. Agent B has no bound assistant -> 403 agent_not_bound; targeting A's assistant -> 403 agent_assistant_mismatch
        async with self._signed_client(self.agent_b_priv, self.agent_b_sub) as client_b:
            r_none = await client_b.post(
                "/tools/execute",
                json={"dispatchId": "d-b1", "operation": "ifrs.rag_retrieve", "arguments": {"query": "q"}},
            )
            self.assertEqual(r_none.status_code, 403)
            self.assertEqual(r_none.json()["code"], "agent_not_bound")

            r_hijack = await client_b.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-b2",
                    "operation": "ifrs.rag_retrieve",
                    "context": {"assistantId": "asst-ifrs-a"},
                    "arguments": {"query": "q"},
                },
            )
            self.assertEqual(r_hijack.status_code, 403)
            self.assertEqual(r_hijack.json()["code"], "agent_assistant_mismatch")

        # 2. Depth-1 clone cannot use parent's assistant, CAN use its own clone-bound assistant
        async with self._signed_client(self.clone_a_priv, self.clone_a_sub, parent_agent=self.agent_a_sub) as clone_client:
            r_parent = await clone_client.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-c1",
                    "operation": "ifrs.rag_retrieve",
                    "context": {"assistantId": "asst-ifrs-a"},
                    "arguments": {"query": "q"},
                },
            )
            self.assertEqual(r_parent.status_code, 403)
            self.assertEqual(r_parent.json()["code"], "agent_assistant_mismatch")

            r_own = await clone_client.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-c2",
                    "operation": "ifrs.stage_artifact",
                    "arguments": {"artifactKey": "clone-note", "content": "Clone draft", "expectedRevision": 0},
                },
            )
            self.assertEqual(r_own.status_code, 200, r_own.text)
            self.assertEqual(r_own.json()["assistantId"], "asst-ifrs-clone-1")
            self.assertEqual(r_own.json()["frameId"], "frame-ifrs-clone")

        # 3. Per-assistant tool/scope/frame/RAG/pin/governance enforcement for Agent A
        async with self._signed_client(self.agent_a_priv, self.agent_a_sub) as client_a:
            # Unbound tool -> 403 tool_not_bound
            r_unbound = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-a1",
                    "operation": "ifrs.stage_artifact",
                    "arguments": {"artifactKey": "k", "content": "v", "expectedRevision": 0},
                },
            )
            self.assertEqual(r_unbound.status_code, 403)
            self.assertEqual(r_unbound.json()["code"], "tool_not_bound")

            # Missing pod.read scope -> 403 scope_denied
            r_scope = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-a2",
                    "operation": "ifrs.read_pinned_doc",
                    "arguments": {"uri": self.pinned_uri},
                },
            )
            self.assertEqual(r_scope.status_code, 403)
            self.assertEqual(r_scope.json()["code"], "scope_denied")

            # Cross-frame mismatch -> 403 frame_mismatch
            r_frame = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-a3",
                    "operation": "ifrs.rag_retrieve",
                    "context": {"assistantId": "asst-ifrs-a", "frameId": "frame-other"},
                    "arguments": {"query": "q"},
                },
            )
            self.assertEqual(r_frame.status_code, 403)
            self.assertEqual(r_frame.json()["code"], "frame_mismatch")

            # Cross-RAG-scope -> 403 rag_scope_denied
            r_rag_scope = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-a4",
                    "operation": "ifrs.rag_retrieve",
                    "arguments": {"query": "q", "scope": "forbidden-scope"},
                },
            )
            self.assertEqual(r_rag_scope.status_code, 403)
            self.assertEqual(r_rag_scope.json()["code"], "rag_scope_denied")

            # Governance deny -> 403 forbidden
            self.gov_disposition = "deny"
            r_gov = await client_a.post(
                "/tools/execute",
                json={"dispatchId": "d-a5", "operation": "ifrs.rag_retrieve", "arguments": {"query": "q"}},
            )
            self.assertEqual(r_gov.status_code, 403)
            self.assertEqual(r_gov.json()["code"], "forbidden")
            self.gov_disposition = "allow"

            # Unknown operation -> 404
            r_unk = await client_a.post(
                "/tools/execute",
                json={"dispatchId": "d-a6", "operation": "ifrs.nonexistent", "arguments": {}},
            )
            self.assertEqual(r_unk.status_code, 404)

    async def test_caller_cannot_self_pin_unpinned_document_and_ambiguity_requires_assistant_id(self) -> None:
        self._create_ifrs_assistant("asst-a1", aauth_agent=self.agent_a_sub, frame_id="frame-1")
        self._create_ifrs_assistant("asst-a2", aauth_agent=self.agent_a_sub, frame_id="frame-2")

        async with self._signed_client(self.agent_a_priv, self.agent_a_sub) as client_a:
            # Ambiguous without assistantId -> 409 assistant_ambiguous
            r_amb = await client_a.post(
                "/tools/execute",
                json={"dispatchId": "d-amb", "operation": "ifrs.rag_retrieve", "arguments": {"query": "q"}},
            )
            self.assertEqual(r_amb.status_code, 409)
            self.assertEqual(r_amb.json()["code"], "assistant_ambiguous")

            # Caller attempts to inject an unpinned document via context.frame.documents -> ignored, 403 pinned_document_error
            forged_sha = hashlib.sha256(self.pod_docs[self.unpinned_uri]).hexdigest()
            r_pin = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-pin",
                    "operation": "ifrs.read_pinned_doc",
                    "context": {
                        "assistantId": "asst-a1",
                        "frame": {
                            "assetId": "frame-1",
                            "documents": [{"uri": self.unpinned_uri, "revision": "rev-1", "sha256": forged_sha}],
                        },
                    },
                    "arguments": {"uri": self.unpinned_uri},
                },
            )
            self.assertEqual(r_pin.status_code, 403)
            self.assertEqual(r_pin.json()["code"], "pinned_document_error")

            # Deleting an assistant immediately revokes its /tools/execute binding -> 404
            self.runtime.delete_assistant("asst-a2")
            r_del = await client_a.post(
                "/tools/execute",
                json={
                    "dispatchId": "d-del",
                    "operation": "ifrs.rag_retrieve",
                    "context": {"assistantId": "asst-a2"},
                    "arguments": {"query": "q"},
                },
            )
            self.assertEqual(r_del.status_code, 404)
            self.assertEqual(r_del.json()["code"], "assistant_not_found")


class ProductionGovernancePortTests(unittest.IsolatedAsyncioTestCase):
    """localLangChainStack#37: deployed create_app default governance port & fail-closed mutating tools."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = [1798483200]
        self.ap_priv = Ed25519PrivateKey.generate()
        self.ap_pub = public_jwk_from_private(self.ap_priv)
        self.agent_priv = Ed25519PrivateKey.generate()
        self.issuer = "https://agents.realityengine.local"
        self.agent_sub = "aauth:ifrs-steward@agents.realityengine.local"
        self.verifier = aauth_resource.AAuthResourceVerifier(
            trusted_issuers={self.issuer: [self.ap_pub]},
            resource_issuer="https://langchain.internal.test",
            now_fn=lambda: self.clock[0],
        )
        self.pinned_uri = "https://pod.internal.test/ifrs/tb.ttl"
        self.pinned_bytes = b"ifrs:Balance 2500 ."
        self.pinned_sha = hashlib.sha256(self.pinned_bytes).hexdigest()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _signed_client(self, app_obj) -> httpx.AsyncClient:
        token = _mint_agent_jwt(
            self.ap_priv,
            self.agent_priv,
            iss=self.issuer,
            sub=self.agent_sub,
            now=self.clock[0],
        )
        signer = aauth_signing.AgentSigner(
            private_key=self.agent_priv,
            agent_token=token,
            now_fn=lambda: self.clock[0],
        )
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_obj),
            base_url="https://langchain.internal.test",
            auth=signer,
        )

    def _seed_steward(self, app_obj) -> None:
        app_obj.state.runtime.assistants.create(
            "asst-prod-steward",
            graph_id="ifrs-stewardship",
            frame_id="frame-prod-1",
            capability_scope=("frame.read", "pod.read", "outbox.write"),
            tools=("ifrs.read_pinned_doc", "ifrs.rag_retrieve", "ifrs.stage_artifact"),
            metadata={
                "aauthAgent": self.agent_sub,
                "allowedRagScope": "ifrs-accounting",
                "frame": {
                    "documents": [{"uri": self.pinned_uri, "revision": "rev-1", "sha256": self.pinned_sha}],
                    "continuation": {"continuationId": "cont-prod-1", "generation": 1},
                },
            },
        )

    async def test_unconfigured_governance_port_refuses_mutating_tools_by_default_and_allows_explicit_opt_in(self) -> None:
        from app import create_app

        async def _pod_fetcher(uri: str, **_kwargs):
            return self.pinned_bytes

        saved = {
            k: os.environ.pop(k, None)
            for k in (
                "LANGSTACK_ACS_URL",
                "RE_ACS_URL",
                "LANGSTACK_ACS_MASTER_KEY",
                "RE_ACS_MASTER_KEY",
                "RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS",
            )
        }
        try:
            # Production create_app call with NO governance_port argument and NO ACS env
            app_obj = create_app(
                self.tmp.name,
                aauth_resource=self.verifier,
                pod_fetcher=_pod_fetcher,
            )
            await app_obj.state.runtime.start()
            try:
                self._seed_steward(app_obj)

                async with self._signed_client(app_obj) as client:
                    # Read-only tool still works
                    r_read = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-ro-1",
                            "operation": "ifrs.read_pinned_doc",
                            "arguments": {"uri": self.pinned_uri},
                        },
                    )
                    self.assertEqual(r_read.status_code, 200, r_read.text)

                    # Mutating tool (ifrs.stage_artifact) is refused fail-closed 403 governance_unconfigured
                    r_mut = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-mut-1",
                            "operation": "ifrs.stage_artifact",
                            "arguments": {
                                "artifactKey": "ifrs/note",
                                "content": "should not persist",
                                "expectedRevision": 0,
                            },
                        },
                    )
                    self.assertEqual(r_mut.status_code, 403, r_mut.text)
                    self.assertEqual(r_mut.json()["code"], "governance_unconfigured")
                    self.assertEqual(app_obj.state.runtime.outbox.list_revisions("frame-prod-1", "ifrs/note"), [])

                    # Explicit dev/test flag keeps ungoverned opt-in behavior
                    os.environ["RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS"] = "true"
                    r_opt_in = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-mut-2",
                            "operation": "ifrs.stage_artifact",
                            "arguments": {
                                "artifactKey": "ifrs/note",
                                "content": "explicit opt-in draft",
                                "expectedRevision": 0,
                            },
                        },
                    )
                    self.assertEqual(r_opt_in.status_code, 200, r_opt_in.text)
                    self.assertEqual(r_opt_in.json()["result"]["receipt"]["revision"], 1)
            finally:
                await app_obj.state.runtime.stop()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    async def test_production_create_app_wires_acs_governance_port_from_env_and_enforces_deny_and_hmac(self) -> None:
        import hmac as _hmac
        import unittest.mock as _mock
        from app import create_app
        from tools import AcsGovernancePort, _hkdf_sha256_session_key, _jcs_bytes

        master_hex = "0123456789abcdef" * 4
        master_bytes = bytes.fromhex(master_hex)
        calls: list[tuple[str, dict]] = []
        mode = {"disposition": "deny", "tamper": False}

        def _sign_reply(session_id: str, body: dict) -> dict:
            sk = _hkdf_sha256_session_key(master_bytes, session_id)
            sig = _hmac.new(sk, _jcs_bytes(body), hashlib.sha256).hexdigest()
            if mode["tamper"]:
                sig = "0" * 64
            return {**body, "signature": sig}

        def _guardian_handler(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            method = payload["method"]
            params = payload["params"]
            calls.append((method, params))
            if method == "handshake/hello":
                sid = params["session_id"]
                body = {"jsonrpc": "2.0", "id": payload["id"], "result": {"acs_version": "0.1.5", "ok": True}}
                return httpx.Response(200, json=_sign_reply(sid, body))
            sid = params["metadata"]["session_id"]
            body = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"disposition": mode["disposition"], "reason": f"test-{mode['disposition']}"},
            }
            return httpx.Response(200, json=_sign_reply(sid, body))

        mock_transport = httpx.MockTransport(_guardian_handler)
        orig_from_env = AcsGovernancePort.from_env

        def _from_env_with_transport(cls, **_kw):
            return orig_from_env(transport=mock_transport)

        saved = {
            k: os.environ.pop(k, None)
            for k in (
                "LANGSTACK_ACS_URL",
                "LANGSTACK_ACS_MASTER_KEY",
                "RE_LANGSTACK_ALLOW_UNGOVERNED_TOOLS",
            )
        }
        os.environ["LANGSTACK_ACS_URL"] = "https://acs.internal.test/acs"
        os.environ["LANGSTACK_ACS_MASTER_KEY"] = master_hex
        try:
            with _mock.patch.object(AcsGovernancePort, "from_env", classmethod(_from_env_with_transport)):
                # Production create_app call with NO injected governance_port
                app_obj = create_app(self.tmp.name, aauth_resource=self.verifier)
            await app_obj.state.runtime.start()
            try:
                self._seed_steward(app_obj)

                async with self._signed_client(app_obj) as client:
                    # 1. ACS Guardian returns deny -> 403 forbidden, nothing committed
                    mode["disposition"] = "deny"
                    r_deny = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-gov-deny",
                            "operation": "ifrs.stage_artifact",
                            "arguments": {"artifactKey": "ifrs/gov", "content": "blocked", "expectedRevision": 0},
                        },
                    )
                    self.assertEqual(r_deny.status_code, 403, r_deny.text)
                    self.assertEqual(r_deny.json()["code"], "forbidden")
                    self.assertEqual(app_obj.state.runtime.outbox.list_revisions("frame-prod-1", "ifrs/gov"), [])
                    self.assertEqual([m for m, _ in calls], ["handshake/hello", "steps/toolCallRequest"])

                    # 2. ACS Guardian returns signed allow -> 200 and commits revision 1
                    calls.clear()
                    mode["disposition"] = "allow"
                    r_allow = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-gov-allow",
                            "operation": "ifrs.stage_artifact",
                            "arguments": {"artifactKey": "ifrs/gov", "content": "approved", "expectedRevision": 0},
                        },
                    )
                    self.assertEqual(r_allow.status_code, 200, r_allow.text)
                    self.assertEqual(r_allow.json()["result"]["receipt"]["revision"], 1)
                    self.assertEqual([m for m, _ in calls], ["steps/toolCallRequest", "steps/toolCallResult"])

                    # 3. Tampered ACS Guardian HMAC signature -> fail-closed 403
                    mode["tamper"] = True
                    r_bad_sig = await client.post(
                        "/tools/execute",
                        json={
                            "dispatchId": "d-gov-tamper",
                            "operation": "ifrs.stage_artifact",
                            "arguments": {"artifactKey": "ifrs/gov", "content": "tampered", "expectedRevision": 1},
                        },
                    )
                    self.assertEqual(r_bad_sig.status_code, 403, r_bad_sig.text)
                    self.assertEqual(r_bad_sig.json()["code"], "forbidden")
            finally:
                await app_obj.state.runtime.stop()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    async def test_acs_governance_port_verifies_rfc8785_whole_number_floats_and_redacts_transport_errors(self) -> None:
        import hmac as _hmac
        from jcs import jcs_dumps
        from tools import AcsGovernancePort, _hkdf_sha256_session_key

        master_bytes = bytes.fromhex("fedcba9876543210" * 4)

        def _sign_jcs(session_id: str, body: dict) -> dict:
            sk = _hkdf_sha256_session_key(master_bytes, session_id)
            sig = _hmac.new(sk, jcs_dumps(body).encode("utf-8"), hashlib.sha256).hexdigest()
            return {**body, "signature": sig}

        # Verify ES6 / RFC 8785 §3.2.2.3 number formatting across boundary ranges
        # (matching Node/Guardian JSON.stringify).
        es6_vectors = [
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (1767139200000.0, "1767139200000"),
            (float(2**53), "9007199254740992"),
            (1e17, "100000000000000000"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (0.00001, "0.00001"),
            (0.00005, "0.00005"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
        ]
        for num, expected_text in es6_vectors:
            self.assertEqual(jcs_dumps(num), expected_text, f"RFC 8785 mismatch for {num!r}")

        # Guardian replies carry integral floats (1.0, 2.0**53), 1e17, and small
        # decimals (0.00001, 0.00005) signed with ES6/RFC 8785 canonical JSON.
        def _float_guardian(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            method = payload["method"]
            params = payload["params"]
            if method == "handshake/hello":
                sid = params["session_id"]
                body = {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"acs_version": "0.1.5", "ok": True, "timestamp": 1767139200000.0},
                }
                return httpx.Response(200, json=_sign_jcs(sid, body))
            sid = params["metadata"]["session_id"]
            body = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "disposition": "allow",
                    "reason": "jcs-float-ok",
                    "score": 0.00005,
                    "small": 0.00001,
                    "largeInt": float(2**53),
                    "scale": 1e17,
                    "timestamp": 1767139200000.0,
                },
            }
            return httpx.Response(200, json=_sign_jcs(sid, body))

        port = AcsGovernancePort(
            "https://acs.internal.test/acs",
            master_key=master_bytes,
            transport=httpx.MockTransport(_float_guardian),
        )
        decision = await port.evaluate(
            "steps/toolCallRequest",
            {"continuationId": "k-float", "assistantId": "a-1", "tool": "ifrs.stage_artifact"},
        )
        self.assertEqual(decision, {"disposition": "allow", "reason": "jcs-float-ok"})

        # Non-RFC-8785 signature (over plain json.dumps with 1.0) must be rejected.
        def _non_jcs_guardian(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            sid = payload["params"].get("session_id") or payload["params"]["metadata"]["session_id"]
            body = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"acs_version": "0.1.5", "ok": True, "score": 1.0},
            }
            sk = _hkdf_sha256_session_key(master_bytes, sid)
            non_jcs = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            sig = _hmac.new(sk, non_jcs, hashlib.sha256).hexdigest()
            return httpx.Response(200, json={**body, "signature": sig})

        bad_port = AcsGovernancePort(
            "https://acs.internal.test/acs",
            master_key=master_bytes,
            transport=httpx.MockTransport(_non_jcs_guardian),
        )
        denied = await bad_port.evaluate(
            "steps/toolCallRequest",
            {"continuationId": "k-bad-jcs", "assistantId": "a-1", "tool": "ifrs.stage_artifact"},
        )
        self.assertEqual(denied, {"disposition": "deny", "reason": "guardian_signature_invalid"})

        # Transport error must return a fixed reason code without leaking URL/exception text.
        def _failing_transport(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("secret-internal-url https://acs.secret.internal/acs refused")

        down_port = AcsGovernancePort(
            "https://acs.secret.internal/acs",
            master_key=master_bytes,
            transport=httpx.MockTransport(_failing_transport),
        )
        down = await down_port.evaluate(
            "steps/toolCallRequest",
            {"continuationId": "k-down", "assistantId": "a-1", "tool": "ifrs.stage_artifact"},
        )
        self.assertEqual(down, {"disposition": "deny", "reason": "guardian_unavailable"})


if __name__ == "__main__":
    unittest.main()
