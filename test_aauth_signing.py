"""Unit and conformance-vector tests for AAUTH-10 agent request signing (#26)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import aauth_signing
import ifrs_workflow
import tools
from capability import (
    ALLOWED_ALG,
    CapabilityVerifier,
    _b64u_encode,
    issue_capability,
    jwk_thumbprint,
    public_jwk_from_private,
)


def _mint_test_agent_token(
    ap_priv: Ed25519PrivateKey,
    agent_priv: Ed25519PrivateKey,
    *,
    sub: str = "aauth:ifrs-steward@agents.realityengine.local",
    iss: str = "https://lifecycle.local:8443",
    now: int = 1791275958,
    ttl: int = 3600,
    parent_agent: str | None = None,
    alg: str = ALLOWED_ALG,
    typ: str = aauth_signing.AGENT_TOKEN_TYP,
    override_cnf_jwk: dict[str, Any] | None = None,
) -> str:
    ap_pub = public_jwk_from_private(ap_priv)
    agent_pub = override_cnf_jwk if override_cnf_jwk is not None else public_jwk_from_private(agent_priv)
    header = {"alg": alg, "typ": typ, "kid": ap_pub["kid"]}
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


# RFC 8037 test vector key used by the vendored aauth-go-v0.3.0 community suite
_RFC8037_D_B64U = "nWGxne_9WmC6hEr0kuwsxERJxWl7MmkZcDusAxyuf2A"
_RFC8037_PUB_JWK = {
    "kty": "OKP",
    "crv": "Ed25519",
    "x": "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo",
    "kid": "kPrK_qmxVWaYVA9wwBF6Iuo3vVzz7TxHCTwXBygrS4k",
    "alg": "Ed25519",
    "use": "sig",
}
_RFC8037_PRIV = Ed25519PrivateKey.from_private_bytes(
    base64.urlsafe_b64decode(_RFC8037_D_B64U + "=")
)


class CommunityVectorParityTests(unittest.TestCase):
    """Exact byte-for-byte parity with vendored aauth-go-v0.3.0 RFC 9421 / Signature-Key vectors."""

    def test_get_vector_matches_community_signature_bytes(self) -> None:
        jwt_val = "eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"
        signed = aauth_signing.sign_http_request(
            method="GET",
            url="https://resource.example/api/documents",
            private_key=_RFC8037_PRIV,
            agent_token=jwt_val,
            created=1791275958,
            include_nonce=False,
            include_alg=False,
        )
        self.assertEqual(
            signed["Signature-Input"],
            'sig=("@method" "@authority" "@path" "signature-key");created=1791275958',
        )
        self.assertEqual(
            signed["Signature"],
            "sig=:CM3sVqR9XUQWmhOyG14A3/mhmxb3Dc3MmemFxSqDhP29hcT+Him1BYsyVQzd+di7mvQckrJpOVw8XTQsGIbOBg==:",
        )
        self.assertNotIn("Content-Digest", signed)

        verified = aauth_signing.verify_http_request(
            method="GET",
            url="https://resource.example/api/documents",
            headers=signed,
            public_jwk=_RFC8037_PUB_JWK,
            now=1791275958 + 59,
            window_seconds=60,
        )
        self.assertEqual(verified["agent_token"], jwt_val)

    def test_post_with_body_matches_community_digest_and_signature_bytes(self) -> None:
        jwt_val = "eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"
        body = '{"resource_token":"x"}'
        signed = aauth_signing.sign_http_request(
            method="POST",
            url="https://ps.example/token",
            headers={"Content-Type": "application/json"},
            body=body,
            private_key=_RFC8037_PRIV,
            agent_token=jwt_val,
            created=1791275958,
            include_nonce=False,
            include_alg=False,
        )
        self.assertEqual(
            signed["Content-Digest"],
            "sha-256=:ybC6GsvdO/cjY2Rd5x9Ud8/pb3tqRjxfwwUqf9W21uA=:",
        )
        self.assertEqual(
            signed["Signature-Input"],
            'sig=("@method" "@authority" "@path" "signature-key" "content-digest" "content-type");created=1791275958',
        )
        self.assertEqual(
            signed["Signature"],
            "sig=:oPHeGWaHZ27TbxAFMUwoSUlbOVav6NoZP3RLAvOMpXmhNmamenWRYrSNV1wXfgAIMsyS6Pw2fN+loiRH1RXpBA==:",
        )

        req_headers = {"Content-Type": "application/json", **signed}
        verified = aauth_signing.verify_http_request(
            method="POST",
            url="https://ps.example/token",
            headers=req_headers,
            body=body,
            public_jwk=_RFC8037_PUB_JWK,
            now=1791275958,
            window_seconds=60,
        )
        self.assertEqual(verified["agent_token"], jwt_val)

    def test_negative_tamper_window_and_component_vectors_fail_closed(self) -> None:
        jwt_val = "eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"
        body = '{"resource_token":"x"}'
        signed = aauth_signing.sign_http_request(
            method="POST",
            url="https://ps.example/token",
            headers={"Content-Type": "application/json"},
            body=body,
            private_key=_RFC8037_PRIV,
            agent_token=jwt_val,
            created=1791275958,
            include_nonce=False,
            include_alg=False,
        )
        headers = {"Content-Type": "application/json", **signed}

        # Tampered path -> invalid_signature
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/admin",
                headers=headers,
                body=body,
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958,
                window_seconds=60,
            )
        self.assertEqual(ctx.exception.code, "invalid_signature")

        # Tampered body -> invalid_signature
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/token",
                headers=headers,
                body='{"resource_token":"y"}',
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958,
                window_seconds=60,
            )
        self.assertEqual(ctx.exception.code, "invalid_signature")

        # Swapped Signature-Key -> invalid_signature
        swapped = dict(headers)
        swapped["Signature-Key"] = 'sig=jwt; jwt="eyJhbGciOiJFZDI1NTE5In0.e30.b3RoZXI"'
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/token",
                headers=swapped,
                body=body,
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958,
                window_seconds=60,
            )
        self.assertEqual(ctx.exception.code, "invalid_signature")

        # Expired (> window) -> invalid_signature
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/token",
                headers=headers,
                body=body,
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958 + 61,
                window_seconds=60,
            )
        self.assertEqual(ctx.exception.code, "invalid_signature")

        # Ahead of verifier clock -> clock_skew
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/token",
                headers=headers,
                body=body,
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958 - 61,
                window_seconds=60,
            )
        self.assertEqual(ctx.exception.code, "clock_skew")

        # Missing required component -> invalid_input
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="POST",
                url="https://ps.example/token",
                headers=headers,
                body=body,
                public_jwk=_RFC8037_PUB_JWK,
                now=1791275958,
                window_seconds=60,
                required_components=("x-custom-required",),
            )
        self.assertEqual(ctx.exception.code, "invalid_input")

    def test_signature_key_header_vectors(self) -> None:
        for hdr in (
            'sig=jwt;jwt="eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"',
            'sig=jwt; jwt="eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"',
            'sig1=hwk;kty="OKP", sig=jwt;jwt="eyJhbGciOiJFZDI1NTE5In0.e30.c2ln";cache',
        ):
            scheme, params = aauth_signing.parse_signature_key(hdr)
            self.assertEqual(scheme, "jwt")
            self.assertEqual(params["jwt"], "eyJhbGciOiJFZDI1NTE5In0.e30.c2ln")

        for hdr, expected_err in (
            ('sig=jwks_uri;id="https://ps.example";dwk="aauth-person.json";kid="key-1"', "unsupported_scheme"),
            ('sig=hwk;kty="OKP";crv="Ed25519";x="11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo";alg="Ed25519"', "unsupported_scheme"),
            ("sig=x-unregistered", "unsupported_scheme"),
            ('sig1=jwt;jwt="eyJhbGciOiJFZDI1NTE5In0.e30.c2ln"', "invalid_signature"),
            ('sig="jwt";jwt="x"', "invalid_signature"),
            ("sig=jwt", "invalid_signature"),
        ):
            with self.subTest(header=hdr):
                with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
                    aauth_signing.parse_signature_key(hdr)
                self.assertEqual(ctx.exception.code, expected_err)


class ProfileDefaultsAndKeyCustodyTests(unittest.TestCase):
    def test_profile_defaults_include_nonce_alg_and_query(self) -> None:
        ap_priv = Ed25519PrivateKey.generate()
        agent_priv = Ed25519PrivateKey.generate()
        tok = _mint_test_agent_token(ap_priv, agent_priv, now=1798483200)
        signed = aauth_signing.sign_http_request(
            method="GET",
            url="https://resource.example:8443/api/items?frame=f-1&rev=2",
            private_key=agent_priv,
            agent_token=tok,
            created=1798483200,
        )
        self.assertIn('"@query"', signed["Signature-Input"])
        self.assertIn('alg="ed25519"', signed["Signature-Input"])
        self.assertIn("nonce=", signed["Signature-Input"])

        # Default window is ±60 s (owner ruling 2026-12-29): 59 s passes, 61 s fails
        self.assertEqual(aauth_signing.DEFAULT_CLOCK_SKEW_SECONDS, 60)
        verified = aauth_signing.verify_http_request(
            method="GET",
            url="https://resource.example:8443/api/items?frame=f-1&rev=2",
            headers=signed,
            public_jwk=public_jwk_from_private(agent_priv),
            now=1798483200 + 59,
            require_nonce=True,
            require_alg=True,
        )
        self.assertEqual(verified["params"]["alg"], "ed25519")
        self.assertTrue(verified["params"]["nonce"])

        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx_exp:
            aauth_signing.verify_http_request(
                method="GET",
                url="https://resource.example:8443/api/items?frame=f-1&rev=2",
                headers=signed,
                public_jwk=public_jwk_from_private(agent_priv),
                now=1798483200 + 61,
            )
        self.assertEqual(ctx_exp.exception.code, "invalid_signature")

        # Dynamically configurable via RE_AAUTH_SIGNATURE_WINDOW_SECONDS
        prev = os.environ.get("RE_AAUTH_SIGNATURE_WINDOW_SECONDS")
        try:
            os.environ["RE_AAUTH_SIGNATURE_WINDOW_SECONDS"] = "120"
            verified_wide = aauth_signing.verify_http_request(
                method="GET",
                url="https://resource.example:8443/api/items?frame=f-1&rev=2",
                headers=signed,
                public_jwk=public_jwk_from_private(agent_priv),
                now=1798483200 + 90,
            )
            self.assertEqual(verified_wide["agent_token"], tok)
        finally:
            if prev is None:
                os.environ.pop("RE_AAUTH_SIGNATURE_WINDOW_SECONDS", None)
            else:
                os.environ["RE_AAUTH_SIGNATURE_WINDOW_SECONDS"] = prev

        # Tampering query string fails verification
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            aauth_signing.verify_http_request(
                method="GET",
                url="https://resource.example:8443/api/items?frame=f-2&rev=2",
                headers=signed,
                public_jwk=public_jwk_from_private(agent_priv),
                now=1798483205,
            )
        self.assertEqual(ctx.exception.code, "invalid_signature")

    def test_load_or_create_instance_key_persists_0600_pem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "agent.key.pem"
            k1 = aauth_signing.load_or_create_instance_key(key_file)
            mode = stat.S_IMODE(os.stat(key_file).st_mode)
            self.assertEqual(mode, 0o600)
            k2 = aauth_signing.load_or_create_instance_key(key_file)
            self.assertEqual(
                jwk_thumbprint(public_jwk_from_private(k1)),
                jwk_thumbprint(public_jwk_from_private(k2)),
            )


class EnrollmentAndOutboundToolSigningTests(unittest.IsolatedAsyncioTestCase):
    async def test_enrollment_and_subagent_clone_distinct_key(self) -> None:
        ap_priv = Ed25519PrivateKey.generate()
        parent_priv = Ed25519PrivateKey.generate()
        clock = [1798483200]
        seen_requests: list[dict[str, Any]] = []

        def ap_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_requests.append(payload)
            # Validate PoP header & claims (AAUTH-07 contract)
            pop_parts = payload["pop"].split(".")
            self.assertEqual(len(pop_parts), 3)
            pop_hdr = json.loads(base64.urlsafe_b64decode(pop_parts[0] + "=="))
            pop_body = json.loads(base64.urlsafe_b64decode(pop_parts[1] + "=="))
            self.assertEqual(pop_hdr["alg"], "Ed25519")
            self.assertEqual(pop_hdr["typ"], "aauth-pop+jwt")
            self.assertEqual(pop_body["aud"], "https://lifecycle.local:8444/aauth/token")
            self.assertEqual(pop_body["sub"], payload["agent"])
            # Mint aa-agent+jwt bound to submitted cnf.jwk
            cnf_jwk = payload["cnf"]["jwk"]
            parent_sub = None
            if payload.get("parent_agent"):
                p_parts = payload["parent_agent"].split(".")
                p_claims = json.loads(base64.urlsafe_b64decode(p_parts[1] + "=="))
                parent_sub = p_claims["sub"]
            token = _mint_test_agent_token(
                ap_priv,
                parent_priv,
                sub=payload["agent"],
                now=clock[0],
                ttl=payload.get("ttl") or 3600,
                parent_agent=parent_sub,
                override_cnf_jwk=cnf_jwk,
            )
            return httpx.Response(200, json={"agent_token": token, "expires_in": 3600})

        enroll_client = aauth_signing.AgentEnrollmentClient(
            token_endpoint="https://lifecycle.local:8444/aauth/token",
            transport=httpx.MockTransport(ap_handler),
            now_fn=lambda: clock[0],
        )
        parent_signer = aauth_signing.AgentSigner(
            private_key=parent_priv,
            agent="aauth:ifrs-steward@agents.realityengine.local",
            enrollment_client=enroll_client,
            now_fn=lambda: clock[0],
        )
        tok1 = await parent_signer.ensure_token()
        self.assertTrue(tok1)
        self.assertEqual(len(seen_requests), 1)
        # Cached while fresh
        tok1_again = await parent_signer.ensure_token()
        self.assertEqual(tok1, tok1_again)
        self.assertEqual(len(seen_requests), 1)

        # Spawn depth-1 clone sub-agent derived strictly from parent sub (D4 / AAUTH-08 / draft 00 §5.2)
        clone_signer = await parent_signer.spawn_sub_agent(
            discriminator="clone-01",
            ttl=900,
        )
        self.assertEqual(len(seen_requests), 2)
        self.assertEqual(seen_requests[1]["agent"], "aauth:ifrs-steward+clone-01@agents.realityengine.local")
        self.assertEqual(seen_requests[1]["parent_agent"], tok1)
        self.assertEqual(clone_signer.agent, "aauth:ifrs-steward+clone-01@agents.realityengine.local")
        self.assertNotEqual(
            jwk_thumbprint(parent_signer.public_jwk),
            jwk_thumbprint(clone_signer.public_jwk),
        )

        # Malformed discriminator or depth-2 spawn refused fail-closed
        with self.assertRaises(aauth_signing.AAuthSigningError) as bad_disc:
            await parent_signer.spawn_sub_agent(discriminator="bad+nested")
        self.assertEqual(bad_disc.exception.code, "invalid_input")

        with self.assertRaises(aauth_signing.AAuthSigningError) as depth2:
            await clone_signer.spawn_sub_agent(discriminator="clone-02")
        self.assertEqual(depth2.exception.code, "sub_agent_depth_exceeded")

    async def test_enrollment_refuses_mismatched_cnf_key_fail_closed(self) -> None:
        ap_priv = Ed25519PrivateKey.generate()
        agent_priv = Ed25519PrivateKey.generate()
        wrong_priv = Ed25519PrivateKey.generate()

        def bad_ap(_req: httpx.Request) -> httpx.Response:
            bad_token = _mint_test_agent_token(ap_priv, wrong_priv, now=1798483200)
            return httpx.Response(200, json={"agent_token": bad_token})

        enroll_client = aauth_signing.AgentEnrollmentClient(
            token_endpoint="https://lifecycle.local:8444/aauth/token",
            transport=httpx.MockTransport(bad_ap),
            now_fn=lambda: 1798483200,
        )
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            await enroll_client.enroll(
                agent="aauth:ifrs-steward@agents.realityengine.local",
                private_key=agent_priv,
            )
        self.assertEqual(ctx.exception.code, "invalid_agent_token")

    async def test_scoped_rag_client_signs_every_outbound_request(self) -> None:
        ap_priv = Ed25519PrivateKey.generate()
        agent_priv = Ed25519PrivateKey.generate()
        now = 1798483200
        tok = _mint_test_agent_token(ap_priv, agent_priv, now=now)
        signer = aauth_signing.AgentSigner(
            private_key=agent_priv,
            agent_token=tok,
            now_fn=lambda: now,
        )
        verified_calls: list[dict[str, Any]] = []

        def rag_handler(request: httpx.Request) -> httpx.Response:
            self.assertNotIn("authorization", {k.lower() for k in request.headers})
            result = aauth_signing.verify_http_request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers.items()),
                body=request.content,
                public_jwk=signer.public_jwk,
                now=now,
                window_seconds=30,
                require_nonce=True,
                require_alg=True,
                require_body_coverage=True,
            )
            verified_calls.append(result)
            return httpx.Response(
                200,
                json={
                    "passages": [
                        {
                            "uri": "https://pod.test/ifrs/15.md",
                            "revision": "rev-1",
                            "text": "IFRS 15 five-step model",
                            "score": 0.95,
                            "scope": "ifrs-accounting",
                            "frameId": "frame-10",
                        }
                    ]
                },
            )

        rag = ifrs_workflow.ScopedRagClient(
            "https://localai.test:4000",
            transport=httpx.MockTransport(rag_handler),
            agent_signer=signer,
            require_signing=True,
        )
        receipts = await rag.retrieve(
            "IFRS 15 recognition",
            frame_id="frame-10",
            allowed_rag_scope="ifrs-accounting",
        )
        self.assertEqual(len(receipts), 1)
        self.assertEqual(len(verified_calls), 1)
        self.assertEqual(verified_calls[0]["agent_token"], tok)
        self.assertIn("content-digest", verified_calls[0]["components"])
        self.assertIn("content-type", verified_calls[0]["components"])

        # Fail closed when require_signing=True without a signer
        unsigned_rag = ifrs_workflow.ScopedRagClient(
            "https://localai.test:4000",
            transport=httpx.MockTransport(rag_handler),
            agent_signer=None,
            require_signing=True,
        )
        with self.assertRaises(aauth_signing.AAuthSigningError) as ctx:
            await unsigned_rag.retrieve(
                "IFRS 15 recognition",
                frame_id="frame-10",
                allowed_rag_scope="ifrs-accounting",
            )
        self.assertEqual(ctx.exception.code, "signer_required")

    async def test_signed_pod_fetcher_and_read_pinned_document(self) -> None:
        ap_priv = Ed25519PrivateKey.generate()
        agent_priv = Ed25519PrivateKey.generate()
        cap_priv = Ed25519PrivateKey.generate()
        now = 1798483200
        agent_tok = _mint_test_agent_token(ap_priv, agent_priv, now=now)
        signer = aauth_signing.AgentSigner(
            private_key=agent_priv,
            agent_token=agent_tok,
            now_fn=lambda: now,
        )
        cap_tok = issue_capability(
            cap_priv,
            frame_id="frame-20",
            continuation_id="knt-20",
            scopes=("pod.read", "frame.read"),
            now=now,
        )
        claims = CapabilityVerifier(
            public_jwks=[public_jwk_from_private(cap_priv)],
            now_fn=lambda: now,
        ).verify(f"Bearer {cap_tok}")

        doc_bytes = b"pinned-ifrs-ledger-content"
        doc_sha = hashlib.sha256(doc_bytes).hexdigest()
        doc_uri = "https://pod.test:8443/frames/frame-20/ledger.ttl?rev=3"
        seen_signed: list[dict[str, Any]] = []

        def pod_handler(request: httpx.Request) -> httpx.Response:
            self.assertNotIn("authorization", {k.lower() for k in request.headers})
            self.assertEqual(request.headers.get("X-RE-Pinned-Revision"), "rev-3")
            verified = aauth_signing.verify_http_request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers.items()),
                body=request.content,
                public_jwk=signer.public_jwk,
                now=now,
                window_seconds=30,
                require_nonce=True,
                require_alg=True,
            )
            seen_signed.append(verified)
            return httpx.Response(200, content=doc_bytes)

        fetcher = tools.make_signed_pod_fetcher(
            signer,
            client_kwargs={},
            transport=httpx.MockTransport(pod_handler),
        )
        frame = {
            "assetId": "frame-20",
            "documents": [{"uri": doc_uri, "revision": "rev-3", "sha256": doc_sha}],
        }
        got = await tools.read_pinned_document(
            doc_uri,
            frame=frame,
            capability=claims,
            pod_fetcher=fetcher,
        )
        self.assertEqual(got, doc_bytes)
        self.assertEqual(len(seen_signed), 1)
        self.assertIn("@query", seen_signed[0]["components"])
        self.assertEqual(seen_signed[0]["agent_token"], agent_tok)


if __name__ == "__main__":
    unittest.main()
