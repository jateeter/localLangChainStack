import hashlib
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import app
from capability import issue_capability, public_jwk_from_private
from tools import (
    GovernanceCallbackHandler,
    PinnedDocumentError,
    ScopeDeniedError,
    ScopedToolExecutor,
    ToolNotBoundError,
    ToolSpec,
    read_pinned_document,
)

EXT = app.RE_EXTENSION_URI


class FrameIsolationAndCapabilityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = tempfile.TemporaryDirectory()
        self.priv_key = Ed25519PrivateKey.generate()
        self.pub_jwk = public_jwk_from_private(self.priv_key)
        await self.start()

    async def start(self):
        self.app = app.create_app(
            self.state.name,
            capability_keys=[self.pub_jwk],
            require_capability=True,
        )
        self.runtime = self.app.state.runtime
        await self.runtime.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def stop(self):
        await self.client.aclose()
        await self.runtime.stop()

    async def asyncTearDown(self):
        await self.stop()
        self.state.cleanup()

    def _msg(self, frame_id: str, cont_id: str, context_id: str, dispatch_id: str, assistant_id: str | None = None):
        ext = {
            "profile": ["dispatch", "frame"],
            "dispatch": {"dispatchId": dispatch_id, **({"assistantId": assistant_id} if assistant_id else {})},
            "context": {"scope": "continuation", "contextId": context_id},
            "frame": {
                "assetId": frame_id,
                "documents": [
                    {
                        "uri": "https://assets.local.test/pods/r1.ttl",
                        "revision": "rev-1",
                        "sha256": hashlib.sha256(b"pinned-content").hexdigest(),
                    }
                ],
                "continuation": {"continuationId": cont_id, "generation": 1},
            },
        }
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendMessage",
            "params": {
                "message": {
                    "messageId": dispatch_id,
                    "role": "ROLE_USER",
                    "contextId": context_id,
                    "parts": [{"text": "execute step"}],
                    "metadata": {EXT: ext},
                },
                "configuration": {},
            },
        }

    async def test_valid_capability_and_negative_gates(self):
        self.runtime.assistants.create(
            "a-frame-1",
            frame_id="frame-1",
            capability_scope=["frame.read", "pod.read"],
            tools=["pod.read"],
        )
        # Missing capability -> 401
        r_missing = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-1"),
        )
        self.assertEqual(r_missing.status_code, 401)
        self.assertEqual(r_missing.json()["error"]["message"], "capability_missing")

        # Expired capability -> 401
        expired_tok = issue_capability(
            self.priv_key,
            frame_id="frame-1",
            continuation_id="k1",
            ttl=10,
            now=int(time.time()) - 120,
        )
        r_exp = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0", "Authorization": f"Bearer {expired_tok}"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-2"),
        )
        self.assertEqual(r_exp.status_code, 401)
        self.assertEqual(r_exp.json()["error"]["message"], "capability_expired")

        # Untrusted key -> 401
        forged_tok = issue_capability(Ed25519PrivateKey.generate(), frame_id="frame-1", continuation_id="k1")
        r_forged = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0", "Authorization": f"Bearer {forged_tok}"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-3"),
        )
        self.assertEqual(r_forged.status_code, 401)

        # Wrong frame -> 403
        wrong_frame_tok = issue_capability(self.priv_key, frame_id="frame-OTHER", continuation_id="k1")
        r_wrong = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0", "Authorization": f"Bearer {wrong_frame_tok}"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-4"),
        )
        self.assertEqual(r_wrong.status_code, 403)
        self.assertIn("frame_mismatch", r_wrong.json()["error"]["message"])

        # Valid token succeeds once
        good_tok = issue_capability(
            self.priv_key,
            frame_id="frame-1",
            continuation_id="k1",
            jti="unique-jti-1",
        )
        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="authorized reply"))
        with patch.object(app, "ChatOllama", return_value=model):
            r_ok = await self.client.post(
                "/assistants/a-frame-1/a2a",
                headers={"A2A-Version": "1.0", "A2A-Extensions": EXT, "Authorization": f"Bearer {good_tok}"},
                json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-ok"),
            )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["result"]["task"]["status"]["state"], "TASK_STATE_COMPLETED")

        # Replay same jti (even across restart!) -> 401 capability_replayed
        r_replay = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0", "Authorization": f"Bearer {good_tok}"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-replay"),
        )
        self.assertEqual(r_replay.status_code, 401)
        self.assertEqual(r_replay.json()["error"]["message"], "capability_replayed")

        await self.stop()
        await self.start()
        r_replay_restart = await self.client.post(
            "/assistants/a-frame-1/a2a",
            headers={"A2A-Version": "1.0", "Authorization": f"Bearer {good_tok}"},
            json=self._msg("frame-1", "k1", "re:ctx:cont:frame-1:k1", "d-replay-2"),
        )
        self.assertEqual(r_replay_restart.status_code, 401)
        self.assertEqual(r_replay_restart.json()["error"]["message"], "capability_replayed")

        # Cross-frame thread access blocked
        other_frame_tok = issue_capability(self.priv_key, frame_id="frame-2", continuation_id="k1")
        with patch.object(app, "ChatOllama", return_value=model):
            r_cross = await self.client.post(
                "/a2a",
                headers={"A2A-Version": "1.0", "Authorization": f"Bearer {other_frame_tok}"},
                json=self._msg("frame-2", "k1", "re:ctx:cont:frame-1:k1", "d-cross"),
            )
        self.assertEqual(r_cross.json()["result"]["task"]["status"]["state"], "TASK_STATE_REJECTED")
        self.assertIn("frame_isolation_cross_thread", r_cross.json()["result"]["task"]["status"]["message"]["parts"][0]["text"])

    async def test_scoped_tools_pinned_pod_read_and_governance_callbacks(self):
        priv = Ed25519PrivateKey.generate()
        from capability import CapabilityVerifier
        tok = issue_capability(priv, frame_id="f-pod", continuation_id="k1", scopes=("pod.read",))
        claims = CapabilityVerifier(public_jwks=[public_jwk_from_private(priv)]).verify(f"Bearer {tok}")
        self.runtime.assistants.create("a-tools", frame_id="f-pod", tools=["safe.echo"])
        assistant = self.runtime.assistants.get("a-tools")

        hooks: list[tuple[str, dict]] = []

        class _Port:
            async def evaluate(self, hook, payload):
                hooks.append((hook, payload))
                return {"disposition": "allow", "reason": "policy_ok"}

        executor = ScopedToolExecutor(
            assistant=assistant,
            capability=claims,
            frame={"assetId": "f-pod", "continuation": {"continuationId": "k1", "generation": 1}},
            registry={
                "safe.echo": ToolSpec("safe.echo", ("pod.read",), lambda a: {"echo": a["v"]}),
                "admin.write": ToolSpec("admin.write", ("pod.read",), lambda a: "danger"),
                "secret.action": ToolSpec("secret.action", ("admin.write",), lambda a: "nope"),
            },
            governance_port=_Port(),
        )
        self.assertEqual(executor.bound_tool_names(), ("safe.echo",))
        self.assertEqual(await executor.invoke("safe.echo", {"v": 42}), {"echo": 42})
        self.assertEqual([h[0] for h in hooks], ["steps/toolCallRequest", "steps/toolCallResult"])

        with self.assertRaises(ToolNotBoundError):
            await executor.invoke("admin.write", {})

        # Unscoped tool denied even if bound
        self.runtime.assistants.create("a-tools-2", frame_id="f-pod", tools=["secret.action"])
        exec2 = ScopedToolExecutor(
            assistant=self.runtime.assistants.get("a-tools-2"),
            capability=claims,
            frame={"assetId": "f-pod", "continuation": {"continuationId": "k1", "generation": 1}},
            registry={"secret.action": ToolSpec("secret.action", ("admin.write",), lambda a: "nope")},
        )
        with self.assertRaises(ScopeDeniedError):
            await exec2.invoke("secret.action", {})

        # Pinned pod read checks URI + SHA-256 + capability token forwarding
        pod_bytes = b"authentic-pod-doc"
        frame = {
            "assetId": "f-pod",
            "documents": [{"uri": "https://pod.test/a.ttl", "revision": "r7", "sha256": hashlib.sha256(pod_bytes).hexdigest()}],
        }
        seen_bearer: list[str] = []

        def fake_pod_fetch(uri, *, revision, bearer_token):
            seen_bearer.append(bearer_token)
            return pod_bytes if uri == "https://pod.test/a.ttl" and revision == "r7" else b"wrong"

        got = await read_pinned_document("https://pod.test/a.ttl", frame=frame, capability=claims, pod_fetcher=fake_pod_fetch)
        self.assertEqual(got, pod_bytes)
        self.assertEqual(seen_bearer, [tok])

        with self.assertRaises(PinnedDocumentError):
            await read_pinned_document("https://pod.test/unpinned.ttl", frame=frame, capability=claims, pod_fetcher=fake_pod_fetch)
        with self.assertRaises(PinnedDocumentError):
            await read_pinned_document(
                "https://pod.test/a.ttl",
                frame=frame,
                capability=claims,
                pod_fetcher=lambda *a, **kw: b"tampered",
            )

        cb_events: list[tuple[str, dict]] = []
        cb = GovernanceCallbackHandler(
            session_id="sess-1",
            assistant_id="a-tools",
            frame_id="f-pod",
            sink=lambda h, p: cb_events.append((h, p)),
        )
        await cb.on_tool_start({"name": "safe.echo"}, "hello")
        await cb.on_tool_end("world")
        self.assertEqual([e[0] for e in cb_events], ["steps/toolCallRequest", "steps/toolCallResult"])
        self.assertEqual(cb_events[0][1]["tool"], "safe.echo")


class JoseHygieneTests(unittest.TestCase):
    """AAUTH-05 (localLangChainStack#25): JOSE hygiene matching AAUTH-04."""

    def setUp(self):
        from capability import CapabilityError, CapabilityVerifier, _b64u_encode, validate_public_jwk

        self.CapabilityError = CapabilityError
        self.CapabilityVerifier = CapabilityVerifier
        self.validate_public_jwk = validate_public_jwk
        self.b64u = _b64u_encode
        self.priv = Ed25519PrivateKey.generate()
        self.pub_jwk = public_jwk_from_private(self.priv)

    def _raw_jwt(self, header: dict, payload: dict, sig: bytes) -> str:
        import json

        h_b64 = self.b64u(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        p_b64 = self.b64u(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        return f"{h_b64}.{p_b64}.{self.b64u(sig)}"

    def _valid_payload(self) -> dict:
        now = int(time.time())
        return {
            "iss": "urn:realityengine:lifecycle",
            "aud": "urn:realityengine:lifecycle",
            "sub": "lifecycle-agent",
            "frm": "f-jose",
            "knt": "k-jose",
            "scope": "frame.read",
            "iat": now,
            "exp": now + 600,
            "jti": "jti-jose-1",
        }

    def test_emits_ed25519_alg_and_explicit_jwk_fields(self):
        import json
        from capability import _b64u_decode_strict

        self.assertEqual(self.pub_jwk["kty"], "OKP")
        self.assertEqual(self.pub_jwk["crv"], "Ed25519")
        self.assertEqual(self.pub_jwk["alg"], "Ed25519")
        self.assertEqual(self.pub_jwk["use"], "sig")
        self.assertNotIn("d", self.pub_jwk)

        tok = issue_capability(self.priv, frame_id="f-jose", continuation_id="k-jose")
        header = json.loads(_b64u_decode_strict(tok.split(".")[0]).decode("utf-8"))
        self.assertEqual(header["alg"], "Ed25519")
        self.assertEqual(header["typ"], "JWT")
        self.assertEqual(header["kid"], self.pub_jwk["kid"])

        claims = self.CapabilityVerifier(public_jwks=[self.pub_jwk]).verify(f"Bearer {tok}")
        self.assertEqual(claims.frame_id, "f-jose")

    def test_rejects_none_hs_and_polymorphic_eddsa_headers(self):
        import hmac
        import json
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        verifier = self.CapabilityVerifier(public_jwks=[self.pub_jwk])
        payload = self._valid_payload()

        # Real Ed25519 signature wrapped in polymorphic EdDSA header MUST be rejected
        h_b64 = self.b64u(
            json.dumps({"alg": "EdDSA", "typ": "JWT", "kid": self.pub_jwk["kid"]}, separators=(",", ":")).encode()
        )
        p_b64 = self.b64u(json.dumps(payload, separators=(",", ":")).encode())
        eddsa_tok = f"{h_b64}.{p_b64}.{self.b64u(self.priv.sign(f'{h_b64}.{p_b64}'.encode()))}"
        with self.assertRaises(self.CapabilityError) as ctx:
            verifier.verify(f"Bearer {eddsa_tok}")
        self.assertEqual(ctx.exception.code, "capability_wrong_alg")

        # alg=none (unsigned and signed) MUST be rejected
        none_unsigned = f"{self.b64u(json.dumps({'alg': 'none', 'typ': 'JWT', 'kid': self.pub_jwk['kid']}).encode())}.{p_b64}."
        with self.assertRaises(self.CapabilityError):
            verifier.verify(f"Bearer {none_unsigned}")
        none_signed = self._raw_jwt({"alg": "none", "typ": "JWT", "kid": self.pub_jwk["kid"]}, payload, b"\x01" * 64)
        with self.assertRaises(self.CapabilityError) as ctx:
            verifier.verify(f"Bearer {none_signed}")
        self.assertEqual(ctx.exception.code, "capability_wrong_alg")

        # Symmetric HS* algorithm confusion (HMAC using raw public key bytes) MUST be rejected
        raw_pub = self.priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        for hs_alg, digest in (("HS256", "sha256"), ("HS384", "sha384"), ("HS512", "sha512")):
            hs_h = self.b64u(
                json.dumps({"alg": hs_alg, "typ": "JWT", "kid": self.pub_jwk["kid"]}, separators=(",", ":")).encode()
            )
            mac = hmac.new(raw_pub, f"{hs_h}.{p_b64}".encode(), digest).digest()
            hs_tok = f"{hs_h}.{p_b64}.{self.b64u(mac)}"
            with self.assertRaises(self.CapabilityError) as ctx:
                verifier.verify(f"Bearer {hs_tok}")
            self.assertEqual(ctx.exception.code, "capability_wrong_alg")

        # Missing alg in header MUST be rejected
        no_alg_tok = self._raw_jwt({"typ": "JWT", "kid": self.pub_jwk["kid"]}, payload, b"\x02" * 64)
        with self.assertRaises(self.CapabilityError) as ctx:
            verifier.verify(f"Bearer {no_alg_tok}")
        self.assertEqual(ctx.exception.code, "capability_wrong_alg")

        # Truncated signature & non-canonical base64url padding MUST be rejected
        good_tok = issue_capability(self.priv, frame_id="f-jose", continuation_id="k-jose")
        h, p, s = good_tok.split(".")
        with self.assertRaises(self.CapabilityError):
            verifier.verify(f"Bearer {h}.{p}.{s}=")
        with self.assertRaises(self.CapabilityError) as ctx:
            verifier.verify(f"Bearer {h}.{p}.{self.b64u(b'0' * 32)}")
        self.assertEqual(ctx.exception.code, "capability_invalid_signature")

    def test_rejects_missing_jwk_alg_private_fields_and_kty_crv_mismatch(self):
        # Missing alg on JWK rejected
        no_alg = {k: v for k, v in self.pub_jwk.items() if k != "alg"}
        with self.assertRaises(self.CapabilityError) as ctx:
            self.CapabilityVerifier(public_jwks=[no_alg])
        self.assertEqual(ctx.exception.code, "capability_jwk_missing_alg")

        # Unsupported / polymorphic alg on JWK rejected
        for bad_alg in ("EdDSA", "none", "HS256", "ES256", "RS256"):
            with self.assertRaises(self.CapabilityError) as ctx:
                self.CapabilityVerifier(public_jwks=[{**self.pub_jwk, "alg": bad_alg}])
            self.assertEqual(ctx.exception.code, "capability_wrong_alg")

        # Private key material rejected
        with self.assertRaises(self.CapabilityError) as ctx:
            self.CapabilityVerifier(public_jwks=[{**self.pub_jwk, "d": self.b64u(b"\x03" * 32)}])
        self.assertEqual(ctx.exception.code, "invalid_jwk_private_key")

        # kty-crv mismatches rejected
        for bad_jwk in (
            {**self.pub_jwk, "kty": "EC", "crv": "Ed25519"},
            {**self.pub_jwk, "kty": "OKP", "crv": "P-256"},
            {**self.pub_jwk, "kty": "OKP", "crv": "Ed448"},
            {**self.pub_jwk, "kty": "OKP", "crv": "X25519"},
            {**self.pub_jwk, "kty": "RSA"},
        ):
            with self.assertRaises(self.CapabilityError) as ctx:
                self.CapabilityVerifier(public_jwks=[bad_jwk])
            self.assertEqual(ctx.exception.code, "capability_jwk_kty_crv_mismatch")

        # Short x key rejected
        with self.assertRaises(self.CapabilityError) as ctx:
            self.CapabilityVerifier(public_jwks=[{**self.pub_jwk, "x": self.b64u(b"\x04" * 16)}])
        self.assertEqual(ctx.exception.code, "invalid_jwk")

    def test_cross_verification_with_lifecycle_both_directions(self):
        """Bidirectional Node (capabilityIssuer) <-> Python (capability.py) check when sibling checkout + node exist."""
        import json
        import os
        import shutil
        import subprocess
        from pathlib import Path

        node = shutil.which("node")
        lifecycle_dir = Path(
            os.getenv(
                "RE_LIFECYCLE_SRC_DIR",
                str(Path(__file__).resolve().parent.parent / "localAssetStorageStack" / "lifecycle" / "src"),
            )
        )
        if not node or not (lifecycle_dir / "identity.js").is_file():
            self.skipTest(f"sibling lifecycle source or node unavailable ({lifecycle_dir})")

        # 1. Node capabilityIssuer -> Python CapabilityVerifier
        js_issue = (
            f"import {{ capabilityIssuer }} from {json.dumps((lifecycle_dir / 'identity.js').as_uri())};"
            "const ci = capabilityIssuer();"
            "const token = ci.issue({ frameId: 'f-x1', continuationId: 'k-x1', scopes: ['frame.read', 'pod.read'] });"
            "process.stdout.write(JSON.stringify({ jwk: ci.jwk, token }));"
        )
        out = subprocess.check_output([node, "--input-type=module", "-e", js_issue], text=True)
        issued = json.loads(out)
        self.assertEqual(issued["jwk"]["alg"], "Ed25519")
        claims = self.CapabilityVerifier(public_jwks=[issued["jwk"]]).verify(f"Bearer {issued['token']}")
        self.assertEqual(claims.frame_id, "f-x1")
        self.assertEqual(claims.continuation_id, "k-x1")
        self.assertIn("pod.read", claims.scopes)

        # 2. Python issue_capability -> Node jose.verify + isCapability
        py_tok = issue_capability(self.priv, frame_id="f-x2", continuation_id="k-x2", scopes=("frame.read",))
        js_verify = (
            f"import {{ verify }} from {json.dumps((lifecycle_dir / 'jose.js').as_uri())};"
            f"import {{ isCapability }} from {json.dumps((lifecycle_dir / 'identity.js').as_uri())};"
            "const input = JSON.parse(process.env.XVERIFY_PAYLOAD);"
            "if (!isCapability(input.token)) throw new Error('isCapability=false');"
            "const res = verify(input.token, input.jwk, { allowedAlgs: ['Ed25519'], requireJwkAlg: true });"
            "process.stdout.write(JSON.stringify(res));"
        )
        env = {**os.environ, "XVERIFY_PAYLOAD": json.dumps({"jwk": self.pub_jwk, "token": py_tok})}
        ver_out = subprocess.check_output([node, "--input-type=module", "-e", js_verify], text=True, env=env)
        verified = json.loads(ver_out)
        self.assertEqual(verified["header"]["alg"], "Ed25519")
        self.assertEqual(verified["payload"]["frm"], "f-x2")
        self.assertEqual(verified["payload"]["knt"], "k-x2")


if __name__ == "__main__":
    unittest.main()
