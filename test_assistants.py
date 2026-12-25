import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

import app

EXT = app.RE_EXTENSION_URI


class AssistantRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = tempfile.TemporaryDirectory()
        await self.start()

    async def start(self):
        self.app = app.create_app(self.state.name)
        self.runtime = self.app.state.runtime
        await self.runtime.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def stop(self):
        await self.client.aclose()
        await self.runtime.stop()

    async def asyncTearDown(self):
        await self.stop()
        self.state.cleanup()

    async def test_create_version_persist_and_delete(self):
        bad = await self.client.post(
            "/assistants",
            json={"assistantId": "bad-tok", "metadata": {"bearerToken": "secret"}},
        )
        self.assertEqual(bad.status_code, 400)

        created = await self.client.post(
            "/assistants",
            json={
                "assistantId": "clone-ifrs-1",
                "graphId": "ifrs-review",
                "frameId": "frame-101",
                "capabilityScope": ["frame.read", "pod.read"],
                "tools": ["pod.read_pinned"],
                "systemPrompt": "Version 1 prompt",
            },
        )
        self.assertEqual(created.status_code, 201)
        doc1 = created.json()
        self.assertEqual(doc1["version"], 1)
        self.assertEqual(doc1["frameId"], "frame-101")
        self.assertEqual(doc1["capabilityScope"], ["frame.read", "pod.read"])
        self.assertEqual(doc1["tools"], ["pod.read_pinned"])

        card = (await self.client.get("/assistants/clone-ifrs-1/.well-known/agent-card.json")).json()
        self.assertEqual(card["version"], "1")
        self.assertTrue(card["supportedInterfaces"][0]["url"].endswith("/assistants/clone-ifrs-1/a2a"))
        exts = (card.get("capabilities") or {}).get("extensions") or []
        self.assertTrue(any(e.get("uri") == EXT and e.get("required") is True for e in exts))

        # Park a step while on v1
        ctx_v1 = "re:ctx:cont:frame-101:k1"
        park_ext = {
            "profile": ["dispatch", "frame"],
            "dispatch": {"dispatchId": "d-a1-park"},
            "context": {"scope": "continuation", "contextId": ctx_v1},
            "frame": {"assetId": "frame-101", "continuation": {"continuationId": "k1", "generation": 1, "park": True}},
        }
        model_v1 = Mock()
        model_v1.ainvoke = AsyncMock(return_value=Mock(text="v1 draft"))
        with patch.object(app, "ChatOllama", return_value=model_v1):
            r_park = await self.client.post(
                "/assistants/clone-ifrs-1/a2a",
                headers={"A2A-Version": "1.0", "A2A-Extensions": EXT},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "SendMessage",
                    "params": {
                        "message": {
                            "messageId": "m1",
                            "role": "ROLE_USER",
                            "contextId": ctx_v1,
                            "parts": [{"text": "step 1"}],
                            "metadata": {EXT: park_ext},
                        },
                        "configuration": {},
                    },
                },
            )
        self.assertEqual(r_park.json()["result"]["task"]["status"]["state"], "TASK_STATE_INPUT_REQUIRED")
        self.assertEqual(self.runtime.assistants.thread_version("clone-ifrs-1", ctx_v1), 1)

        # Bump assistant to v2 while the step is parked
        updated = await self.client.patch(
            "/assistants/clone-ifrs-1",
            json={"systemPrompt": "Version 2 prompt", "tools": ["pod.read_pinned", "rag.query"]},
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["version"], 2)

        # New dispatch runs on v2
        ctx_v2 = "re:ctx:cont:frame-101:k2"
        model_v2 = Mock()
        model_v2.ainvoke = AsyncMock(return_value=Mock(text="v2 done"))
        with patch.object(app, "ChatOllama", return_value=model_v2):
            r_v2 = await self.client.post(
                "/assistants/clone-ifrs-1/a2a",
                headers={"A2A-Version": "1.0", "A2A-Extensions": EXT},
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "SendMessage",
                    "params": {
                        "message": {
                            "messageId": "m2",
                            "role": "ROLE_USER",
                            "contextId": ctx_v2,
                            "parts": [{"text": "step 2"}],
                            "metadata": {
                                EXT: {
                                    "profile": ["dispatch", "frame"],
                                    "dispatch": {"dispatchId": "d-a1-v2"},
                                    "context": {"scope": "continuation", "contextId": ctx_v2},
                                    "frame": {"assetId": "frame-101", "continuation": {"continuationId": "k2", "generation": 1}},
                                }
                            },
                        },
                        "configuration": {},
                    },
                },
            )
        t_v2 = r_v2.json()["result"]["task"]
        ret_v2 = [a for a in t_v2["artifacts"] if a["name"] == "return"][0]["parts"][0]["data"]
        self.assertEqual(ret_v2["return"]["assistant"], {"assistantId": "clone-ifrs-1", "version": 2})

        # Store namespace + restart persistence
        self.runtime.assistants.put_store("clone-ifrs-1", "notes", "k", {"ok": True})
        await self.stop()
        await self.start()

        listed = (await self.client.get("/assistants?frameId=frame-101")).json()["assistants"]
        self.assertEqual([a["assistantId"] for a in listed], ["clone-ifrs-1"])
        self.assertEqual(listed[0]["version"], 2)
        self.assertEqual(self.runtime.assistants.get_store("clone-ifrs-1", "notes", "k"), {"ok": True})

        # Resuming parked v1 thread after restart keeps version 1
        with patch.object(app, "ChatOllama", side_effect=AssertionError("Resume must use checkpointed state")):
            r_res = await self.client.post(
                "/assistants/clone-ifrs-1/a2a",
                headers={"A2A-Version": "1.0", "A2A-Extensions": EXT},
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "SendMessage",
                    "params": {
                        "message": {
                            "messageId": "m3",
                            "role": "ROLE_USER",
                            "contextId": ctx_v1,
                            "parts": [{"text": "resume v1"}],
                            "metadata": {
                                EXT: {
                                    "profile": ["dispatch", "frame"],
                                    "dispatch": {"dispatchId": "d-a1-resume"},
                                    "context": {"scope": "continuation", "contextId": ctx_v1},
                                    "frame": {
                                        "assetId": "frame-101",
                                        "continuation": {"continuationId": "k1", "generation": 1, "resume": {"decision": "approved"}},
                                    },
                                }
                            },
                        },
                        "configuration": {},
                    },
                },
            )
        t_res = r_res.json()["result"]["task"]
        self.assertEqual(t_res["status"]["state"], "TASK_STATE_COMPLETED")
        ret_res = [a for a in t_res["artifacts"] if a["name"] == "return"][0]["parts"][0]["data"]
        self.assertEqual(ret_res["return"]["assistant"], {"assistantId": "clone-ifrs-1", "version": 1})

        # Delete assistant: purges card, store, threads, checkpoints, and refuses future A2A requests
        deleted = await self.client.delete("/assistants/clone-ifrs-1")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(set(deleted.json()["purgedThreads"]), {ctx_v1, ctx_v2})
        self.assertIsNone(self.runtime.assistants.get_store("clone-ifrs-1", "notes", "k"))
        ckpt_state = await self.runtime.graph.aget_state({"configurable": {"thread_id": ctx_v1}})
        self.assertEqual(ckpt_state.values, {})

        self.assertEqual((await self.client.get("/assistants/clone-ifrs-1/.well-known/agent-card.json")).status_code, 404)
        refused_route = await self.client.post(
            "/assistants/clone-ifrs-1/a2a",
            headers={"A2A-Version": "1.0"},
            json={"jsonrpc": "2.0", "id": 4, "method": "SendMessage", "params": {"message": {"messageId": "m4", "role": "ROLE_USER", "parts": [{"text": "hi"}]}, "configuration": {}}},
        )
        self.assertEqual(refused_route.status_code, 404)
        refused_ext = await self.client.post(
            "/a2a",
            headers={"A2A-Version": "1.0"},
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "SendMessage",
                "params": {
                    "message": {
                        "messageId": "m5",
                        "role": "ROLE_USER",
                        "parts": [{"text": "hi"}],
                        "metadata": {EXT: {"dispatch": {"assistantId": "clone-ifrs-1"}}},
                    },
                    "configuration": {},
                },
            },
        )
        self.assertEqual(refused_ext.json()["result"]["task"]["status"]["state"], "TASK_STATE_REJECTED")


def _clone_machine():
    """A clone as an engine serves it (SURFACE_SPEC "Cloneable machines"): the template's fields, moved regions."""
    return {
        "id": "machine-step-template.cpp-1.env-0001-g0",
        "cloneOf": "machine-step-template",
        "assetId": "frame-201",
        "envelopeId": "env-0001-g0",
        "name": "Step Template",
        "description": "Checks the step.",
        "perceptualMapping": {"input": {"offset": 20480, "length": 2}, "output": {"offset": 20496, "length": 1}},
        "metadata": {
            "triggerConfig": {"processId": "STX001", "rules": [{"sequenceId": "s1", "description": "Ready: both", "outputMatches": [1]}]},
            "sensorNormalization": {"evidence_ready": "0.0=none,0.5=some,1.0=all", "review_ready": "0.0=no,1.0=yes"},
        },
    }


class CloneAssistantTests(unittest.IsolatedAsyncioTestCase):
    """POST /assistants with the clone's machine: the behavior is derived from it (RealityEngine_CI#841)."""

    async def asyncSetUp(self):
        self.state = tempfile.TemporaryDirectory()
        self.app = app.create_app(self.state.name)
        self.runtime = self.app.state.runtime
        await self.runtime.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.runtime.stop()
        self.state.cleanup()

    async def test_behavior_derived_from_the_clone(self):
        created = await self.client.post("/assistants", json={
            "assistantId": "clone-step-1", "frameId": "frame-201", "capabilityScope": ["frame:read"],
            "machine": _clone_machine()})
        self.assertEqual(created.status_code, 201, created.text)
        doc = created.json()
        self.assertEqual(doc["behaviorId"], "step-template")
        self.assertEqual(doc["behavior"]["machine"]["cloneOf"], "machine-step-template")
        self.assertEqual(doc["behavior"]["agentBinding"]["writeBack"]["region"], {"offset": 20480, "length": 2})
        card = (await self.client.get("/assistants/clone-step-1/.well-known/agent-card.json")).json()
        self.assertEqual([s["id"] for s in card["skills"]], ["step-template"])

        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="evidence_ready: 0.8 review_ready: 1 rationale: ready"))
        ext = {
            "profile": ["dispatch", "frame"],
            "dispatch": {"dispatchId": "d-clone-1"},
            "context": {"scope": "frame", "contextId": "re:ctx:frame:frame-201:k0"},
            "frame": {"assetId": "frame-201", "continuation": {"continuationId": "k0", "generation": 0}},
        }
        with patch.object(app, "ChatOllama", return_value=model):
            r = await self.client.post("/assistants/clone-step-1/a2a", headers={"A2A-Version": "1.0", "A2A-Extensions": EXT}, json={
                "jsonrpc": "2.0", "id": 1, "method": "SendMessage",
                "params": {"message": {"messageId": "m1", "role": "ROLE_USER", "contextId": "re:ctx:frame:frame-201:k0",
                                       "parts": [{"text": "step"}], "metadata": {EXT: ext}}, "configuration": {}}})
        task = r.json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_COMPLETED", r.text)
        returned = [p["data"] for a in task["artifacts"] if a.get("name") == "return" for p in a["parts"] if "data" in p][0]
        self.assertEqual(returned["outcome"], "return")
        self.assertEqual(returned["values"], {"evidence_ready": 0.8, "review_ready": 1.0})
        self.assertEqual(returned["echo"], {"assetId": "frame-201", "continuationId": "k0", "generation": 0})
        system = model.ainvoke.call_args.args[0][0].content
        self.assertIn("input-analyst agent for the RealityEngine machine \"Step Template\"", system)

    async def test_refusals(self):
        both = await self.client.post("/assistants", json={"assistantId": "c2", "machine": _clone_machine(), "behaviorId": "x"})
        self.assertEqual(both.status_code, 400)
        bad = await self.client.post("/assistants", json={"assistantId": "c3", "machine": "nope"})
        self.assertEqual(bad.status_code, 400)
        m = _clone_machine()
        m["metadata"]["documentAssetWorkflow"] = {"familyId": "f", "duties": [], "contractRef": "x"}
        with patch.dict("os.environ", {"RE_MACHINES_ROOT": ""}):
            blind = await self.client.post("/assistants", json={"assistantId": "c4", "machine": m})
        self.assertEqual(blind.status_code, 422)
        self.assertIn("no corpus", blind.json()["error"])


if __name__ == "__main__":
    unittest.main()