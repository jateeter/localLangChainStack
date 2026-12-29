"""ASGI & unit tests for AAUTH-14 resource role on /tools/execute (#27)."""
from __future__ import annotations

import json
import tempfile
import unittest
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import aauth_resource
import aauth_signing
import app as app_module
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


if __name__ == "__main__":
    unittest.main()
