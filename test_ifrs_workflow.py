import hashlib
import json
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import app
import ifrs_workflow
from capability import CapabilityVerifier, issue_capability, public_jwk_from_private
from mcp_acs import AcsMcpSession
from tools import ScopedToolExecutor, ToolNotBoundError

EXT = app.RE_EXTENSION_URI


class IfrsWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = tempfile.TemporaryDirectory()
        self.priv_key = Ed25519PrivateKey.generate()
        self.pub_jwk = public_jwk_from_private(self.priv_key)
        self.outbox = ifrs_workflow.VersionedArtifactOutbox(self.state.name)
        self.outbox.start()

    async def asyncTearDown(self):
        self.outbox.stop()
        self.state.cleanup()

    def test_document_workflow_binding_parsing_and_prompt_rendering(self):
        catalog = ifrs_workflow.ifrs_stewardship_behaviors()
        steward = catalog["ifrs-steward"]
        self.assertIsNotNone(steward.document_workflow_binding)
        self.assertEqual(steward.document_workflow_binding.role, "steward")
        self.assertEqual(steward.document_workflow_binding.rag_scope, "ifrs-accounting")
        prompt = steward.system_prompt()
        self.assertIn("DOCUMENT WORKFLOW BINDING (steward)", prompt)
        self.assertIn("ifrs.stage_artifact", prompt)
        self.assertIn("OUTPUT CONTRACT", prompt)

    def test_versioned_artifact_outbox_cas_and_staleness_guards(self):
        docs = [{"uri": "https://pod.test/ifrs/1.ttl", "revision": "rev-1", "sha256": "a" * 64}]
        r1 = self.outbox.commit_revision(
            frame_id="frame-ifrs-1",
            artifact_key="ifrs/note",
            content="draft v1",
            expected_revision=0,
            generation=1,
            frame_documents=docs,
            assistant_id="steward-1",
        )
        self.assertEqual(r1["revision"], 1)
        self.assertEqual(r1["previousRevision"], 0)

        with self.assertRaises(ifrs_workflow.StaleRevisionError):
            self.outbox.commit_revision(
                frame_id="frame-ifrs-1",
                artifact_key="ifrs/note",
                content="conflicting v1",
                expected_revision=0,
                generation=1,
                frame_documents=docs,
            )

        with self.assertRaises(ifrs_workflow.StaleRevisionError):
            self.outbox.commit_revision(
                frame_id="frame-ifrs-1",
                artifact_key="ifrs/note",
                content="bad sha advance",
                expected_revision=1,
                expected_sha256="0" * 64,
                generation=1,
                frame_documents=docs,
            )

        r2 = self.outbox.commit_revision(
            frame_id="frame-ifrs-1",
            artifact_key="ifrs/note",
            content="final v2",
            expected_revision=1,
            expected_sha256=r1["sha256"],
            generation=2,
            frame_documents=docs,
        )
        self.assertEqual(r2["revision"], 2)
        self.assertEqual(self.outbox.get_revision("frame-ifrs-1", "ifrs/note", 1)["content"], "draft v1")
        self.assertEqual(self.outbox.get_revision("frame-ifrs-1", "ifrs/note")["content"], "final v2")
        self.assertIsNone(self.outbox.get_revision("frame-OTHER", "ifrs/note"))

        with self.assertRaises(ifrs_workflow.StaleRevisionError):
            self.outbox.commit_revision(
                frame_id="frame-ifrs-1",
                artifact_key="ifrs/note",
                content="stale generation",
                expected_revision=2,
                generation=1,
                frame_documents=docs,
            )

    async def test_scoped_rag_client_receipts_and_scope_enforcement(self):
        captured_requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            if body["query"] == "leak-scope":
                return httpx.Response(
                    200,
                    json={
                        "passages": [
                            {"uri": "https://rag.test/other.md", "revision": "1", "scope": "secret-hr", "text": "x"}
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "passages": [
                        {
                            "uri": "https://rag.test/ias16.md",
                            "revision": "rev-4",
                            "scope": "ifrs-accounting",
                            "score": 0.94,
                            "text": "IAS 16 property plant and equipment",
                        }
                    ]
                },
            )

        rag = ifrs_workflow.ScopedRagClient("https://localai.test", transport=httpx.MockTransport(handler))
        receipts = await rag.retrieve(
            "IAS 16 depreciation policy",
            frame_id="frame-ifrs-2",
            allowed_rag_scope="ifrs-accounting",
        )
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0].scope, "ifrs-accounting")
        self.assertEqual(receipts[0].passage_sha256, hashlib.sha256(b"IAS 16 property plant and equipment").hexdigest())
        self.assertEqual(captured_requests[0]["filter"], {"frameId": "frame-ifrs-2", "scope": "ifrs-accounting"})

        with self.assertRaises(ifrs_workflow.RagScopeError):
            await rag.retrieve(
                "query",
                frame_id="frame-ifrs-2",
                allowed_rag_scope="ifrs-accounting",
                requested_scope="other-domain",
            )
        with self.assertRaises(ifrs_workflow.RagScopeError):
            await rag.retrieve(
                "leak-scope",
                frame_id="frame-ifrs-2",
                allowed_rag_scope="ifrs-accounting",
            )

    async def test_end_to_end_ifrs_stewardship_flow_over_a2a(self):
        application = app.create_app(
            self.state.name,
            capability_keys=[self.pub_jwk],
            require_capability=True,
        )
        # Register IFRS steward behaviors directly onto the app for end-to-end verification
        application.state.behaviors.update(ifrs_workflow.ifrs_stewardship_behaviors())
        await application.state.runtime.start()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test")
        try:
            steward = ifrs_workflow.ifrs_stewardship_behaviors()["ifrs-steward"]
            binding = steward.document_workflow_binding
            assert binding is not None
            rec = application.state.runtime.assistants.create(
                "clone-ifrs-steward",
                frame_id="frame-ifrs-e2e",
                capability_scope=binding.required_scopes,
                tools=binding.allowed_tools,
                behavior_id="ifrs-steward",
                system_prompt=steward.system_prompt(),
            )

            pod_bytes = b"Entity ledger: PPE 120000"
            frame = {
                "assetId": "frame-ifrs-e2e",
                "documents": [
                    {
                        "uri": "https://pod.test/ifrs/ledger.ttl",
                        "revision": "rev-1",
                        "sha256": hashlib.sha256(pod_bytes).hexdigest(),
                    }
                ],
                "continuation": {"continuationId": "k1", "generation": 1, "park": True},
            }
            tok = issue_capability(
                self.priv_key,
                frame_id="frame-ifrs-e2e",
                continuation_id="k1",
                scopes=("frame.read", "pod.read"),
                jti="e2e-jti-1",
            )
            claims = CapabilityVerifier(public_jwks=[self.pub_jwk]).verify(f"Bearer {tok}")

            # RAG + ACS-MCP + Scoped Tools + CAS Outbox
            def rag_handler(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "passages": [
                            {"uri": "https://rag.test/ias16.md", "revision": "r1", "scope": "ifrs-accounting", "score": 0.91, "text": "IAS 16 §43"}
                        ]
                    },
                )

            rag = ifrs_workflow.ScopedRagClient("https://localai.test", transport=httpx.MockTransport(rag_handler))
            tool_reg = ifrs_workflow.build_ifrs_tool_registry(
                outbox=self.outbox,
                rag_client=rag,
                frame=frame,
                assistant_id=rec.assistant_id,
                capability=claims,
                pod_fetcher=lambda *a, **kw: pod_bytes,
                allowed_rag_scope=binding.rag_scope or "ifrs-accounting",
            )

            class _Gov:
                async def evaluate(self, _hook, _payload):
                    return {"disposition": "allow", "reason": "policy_ok"}

            class _FakeMcp:
                async def read_resource(self, uri):
                    return {"uri": uri, "text": pod_bytes.decode("utf-8")}

                async def call_tool(self, name, args):
                    return await scoped_exec.invoke(name, args)

            scoped_exec = ScopedToolExecutor(
                assistant=rec,
                capability=claims,
                frame=frame,
                registry=tool_reg,
                governance_port=_Gov(),
            )
            mcp_session = AcsMcpSession(
                session_id="disp-e2e-1",
                assistant=rec,
                capability=claims,
                frame=frame,
                mcp_client=_FakeMcp(),
                governance_port=_Gov(),
            )
            await mcp_session.read_resource("https://pod.test/ifrs/ledger.ttl")
            rag_res = await mcp_session.call_tool("ifrs.rag_retrieve", {"query": "component depreciation"})
            stage_res = await mcp_session.call_tool(
                "ifrs.stage_artifact",
                {"artifactKey": "ifrs/reconciliation", "content": json.dumps(rag_res, sort_keys=True), "expectedRevision": 0},
            )
            self.assertEqual(stage_res["receipt"]["revision"], 1)
            self.assertTrue(mcp_session.audit.verify())
            with self.assertRaises(ToolNotBoundError):
                await scoped_exec.invoke("shell.exec", {})

            # Park over HTTP with fresh capability token, restart, and resume over HTTP
            tok_park = issue_capability(self.priv_key, frame_id="frame-ifrs-e2e", continuation_id="k1", jti="e2e-jti-2")
            model = Mock()
            model.ainvoke = AsyncMock(
                return_value=Mock(text="evidence_verified: 1\nstaging_ready: 1\nrationale: Staged revision 1 matches pinned PPE ledger.")
            )
            ctx_id = "re:ctx:cont:frame-ifrs-e2e:k1"
            with patch.object(app, "ChatOllama", return_value=model):
                r_park = await client.post(
                    "/assistants/clone-ifrs-steward/a2a",
                    headers={"A2A-Version": "1.0", "A2A-Extensions": EXT, "Authorization": f"Bearer {tok_park}"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "SendMessage",
                        "params": {
                            "message": {
                                "messageId": "m-e2e-park",
                                "role": "ROLE_USER",
                                "contextId": ctx_id,
                                "parts": [{"text": "Verify IFRS evidence"}],
                                "metadata": {
                                    EXT: {
                                        "profile": ["dispatch", "frame"],
                                        "dispatch": {"dispatchId": "d-e2e-1", "skill": "respond"},
                                        "context": {"scope": "continuation", "contextId": ctx_id},
                                        "frame": frame,
                                    }
                                },
                            },
                            "configuration": {},
                        },
                    },
                )
            self.assertEqual(r_park.json()["result"]["task"]["status"]["state"], "TASK_STATE_INPUT_REQUIRED")

            # Restart service and resume via lifecycle decision
            await client.aclose()
            await application.state.runtime.stop()
            application = app.create_app(self.state.name, capability_keys=[self.pub_jwk], require_capability=True)
            await application.state.runtime.start()
            client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test")

            tok_resume = issue_capability(self.priv_key, frame_id="frame-ifrs-e2e", continuation_id="k1", jti="e2e-jti-3")
            with patch.object(app, "ChatOllama", side_effect=AssertionError("Resume must use checkpoint")):
                r_done = await client.post(
                    "/assistants/clone-ifrs-steward/a2a",
                    headers={"A2A-Version": "1.0", "A2A-Extensions": EXT, "Authorization": f"Bearer {tok_resume}"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "SendMessage",
                        "params": {
                            "message": {
                                "messageId": "m-e2e-resume",
                                "role": "ROLE_USER",
                                "contextId": ctx_id,
                                "parts": [{"text": "Resume after review"}],
                                "metadata": {
                                    EXT: {
                                        "profile": ["dispatch", "frame"],
                                        "dispatch": {"dispatchId": "d-e2e-2", "skill": "respond"},
                                        "context": {"scope": "continuation", "contextId": ctx_id},
                                        "frame": {
                                            **frame,
                                            "continuation": {"continuationId": "k1", "generation": 1, "resume": {"decision": "approved"}},
                                        },
                                    }
                                },
                            },
                            "configuration": {},
                        },
                    },
                )
            task_done = r_done.json()["result"]["task"]
            self.assertEqual(task_done["status"]["state"], "TASK_STATE_COMPLETED")
            ret = [a for a in task_done["artifacts"] if a["name"] == "return"][0]["parts"][0]["data"]
            self.assertEqual(ret["outcome"], "return")
            self.assertEqual(ret["return"]["resume"], {"decision": "approved"})
            self.assertEqual(ret["echo"]["continuationId"], "k1")
        finally:
            await client.aclose()
            await application.state.runtime.stop()


if __name__ == "__main__":
    unittest.main()