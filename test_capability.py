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


if __name__ == "__main__":
    unittest.main()