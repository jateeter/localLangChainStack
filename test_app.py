import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

import app

EXT = app.RE_EXTENSION_URI


class AgentTests(unittest.IsolatedAsyncioTestCase):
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

    async def send(self, parts, metadata=None, context_id=None, task_id=None, extensions=None, **configuration):
        message = {"messageId": "test", "role": "ROLE_USER", "parts": parts}
        if metadata is not None:
            message["metadata"] = metadata
        if context_id is not None:
            message["contextId"] = context_id
        if task_id is not None:
            message["taskId"] = task_id
        headers = {"A2A-Version": "1.0"}
        if extensions is not None:
            headers["A2A-Extensions"] = extensions
        return await self.client.post(
            "/a2a",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "SendMessage",
                "params": {"message": message, "configuration": configuration},
            },
        )

    async def get_task(self, task_id):
        response = await self.client.post(
            "/a2a", headers={"A2A-Version": "1.0"},
            json={"jsonrpc": "2.0", "id": 2, "method": "GetTask", "params": {"id": task_id}},
        )
        return response.json()["result"]

    def stub_graph(self, **kwargs):
        return patch.object(self.runtime.graph, "ainvoke", new=AsyncMock(**kwargs))

    async def test_card_and_completed_task(self):
        card = (await self.client.get("/.well-known/agent-card.json")).json()
        self.assertEqual(card["supportedInterfaces"][0]["protocolVersion"], "1.0")
        exts = (card.get("capabilities") or {}).get("extensions") or []
        self.assertTrue(any(e.get("uri") == EXT and e.get("required") is True for e in exts))
        with self.stub_graph(return_value={"response": "answer"}) as invoke:
            response = await self.send([{"text": "question"}], context_id="ctx-1")
        task = response.json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_COMPLETED")
        self.assertEqual(task["artifacts"][0]["parts"][0]["text"], "answer")
        invoke.assert_awaited_once_with({"prompt": "question"}, {"configurable": {"thread_id": "ctx-1"}})
        self.assertEqual((await self.get_task(task["id"]))["status"]["state"], "TASK_STATE_COMPLETED")

    async def test_failure_and_unsupported_input(self):
        with self.stub_graph(side_effect=RuntimeError("model unavailable")):
            task = (await self.send([{"text": "question"}])).json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_FAILED")
        task = (await self.send([{"url": "https://example.com/file"}])).json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_REJECTED")

    async def test_graph_invokes_ollama(self):
        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="model response"))
        with patch.object(app, "ChatOllama", return_value=model):
            result = await app.graph.ainvoke({"prompt": "hello"})
        self.assertEqual(result["response"], "model response")
        model.ainvoke.assert_awaited_once_with("hello")

    def test_defaults_to_universe_model_without_format(self):
        with patch.dict(app.os.environ, {}, clear=False) as env:
            env.pop("OLLAMA_MODEL", None)
            with patch.object(app, "ChatOllama") as chat:
                app.chat_model()
        kwargs = chat.call_args.kwargs
        self.assertEqual(kwargs["model"], "nemotron-3-nano:4b-mlx")
        self.assertNotIn("format", kwargs)

    def test_model_override_from_environment(self):
        with patch.dict(app.os.environ, {"OLLAMA_MODEL": "other-model"}):
            with patch.object(app, "ChatOllama") as chat:
                app.chat_model()
        self.assertEqual(chat.call_args.kwargs["model"], "other-model")
        self.assertNotIn("format", chat.call_args.kwargs)

    async def test_unsupported_version(self):
        response = await self.client.post(
            "/a2a", headers={"A2A-Version": "9.0"},
            json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {}},
        )
        self.assertIn("error", response.json())

    async def test_thread_is_the_extension_context(self):
        for scope_id in ("re:ctx:frame:asset-7:k2", "re:ctx:cont:asset-7:ifrs-approval-case", "re:ctx:span:s-1"):
            metadata = {EXT: {"context": {"contextId": scope_id},
                              "frame": {"assetId": "asset-7", "continuation": {"continuationId": "k2"}}}}
            with self.stub_graph(return_value={"response": "ok"}) as invoke:
                await self.send([{"text": "step"}], metadata=metadata, context_id="minted-elsewhere")
            self.assertEqual(invoke.call_args.args[1], {"configurable": {"thread_id": scope_id}})

    async def test_duplicate_dispatch_is_rejected_not_rerun(self):
        metadata = {EXT: {"dispatch": {"dispatchId": "d-1"}}}
        with self.stub_graph(return_value={"response": "ok"}) as invoke:
            first = (await self.send([{"text": "q"}], metadata=metadata)).json()["result"]["task"]
            second = (await self.send([{"text": "q"}], metadata=metadata)).json()["result"]["task"]
        self.assertEqual(first["status"]["state"], "TASK_STATE_COMPLETED")
        self.assertEqual(second["status"]["state"], "TASK_STATE_REJECTED")
        self.assertIn(first["id"], second["status"]["message"]["parts"][0]["text"])
        invoke.assert_awaited_once()

    async def test_tasks_checkpoints_and_dispatches_survive_restart(self):
        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="kept"))
        metadata = {EXT: {"dispatch": {"dispatchId": "d-9"},
                          "context": {"contextId": "re:ctx:frame:asset-1:k0"}}}
        with patch.object(app, "ChatOllama", return_value=model):
            task = (await self.send([{"text": "before restart"}], metadata=metadata)).json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_COMPLETED")

        await self.stop()
        await self.start()

        self.assertEqual((await self.get_task(task["id"]))["status"]["state"], "TASK_STATE_COMPLETED")
        state = await self.runtime.graph.aget_state({"configurable": {"thread_id": "re:ctx:frame:asset-1:k0"}})
        self.assertEqual(state.values["response"], "kept")
        with self.stub_graph(return_value={"response": "x"}) as invoke:
            again = (await self.send([{"text": "q"}], metadata=metadata)).json()["result"]["task"]
        self.assertEqual(again["status"]["state"], "TASK_STATE_REJECTED")
        invoke.assert_not_awaited()

    async def test_extension_header_echo_and_frame_return_verbatim(self):
        golden_candidates = (
            pathlib.Path("/conformance_a2a/vectors/golden/V-X1-X7-frame-continuation.json"),
            pathlib.Path(__file__).resolve().parent.parent / "RealityEngine_CI" / "conformance" / "a2a" / "vectors" / "golden" / "V-X1-X7-frame-continuation.json",
        )
        golden_path = next((p for p in golden_candidates if p.is_file()), None)
        if golden_path is not None:
            ext = json.loads(golden_path.read_text(encoding="utf-8"))["extension"]
        else:
            ext = {
                "profile": ["dispatch", "frame"],
                "dispatch": {"instanceUuid": "inst-1", "dispatchId": "disp-1", "skill": "re.reply"},
                "context": {"scope": "continuation", "contextId": "re:ctx:cont:asset-99:k2"},
                "frame": {
                    "assetId": "asset-99",
                    "documents": [{"uri": "https://assets.local.test/pods/r.ttl", "revision": "rev-3", "sha256": "a" * 64}],
                    "continuation": {"continuationId": "k2", "generation": 3, "resumableBy": ["reviewer"]},
                },
            }

        with self.stub_graph(return_value={"response": "step reviewed"}) as invoke:
            response = await self.send(
                [{"text": "review"}],
                metadata={EXT: ext},
                context_id=ext["context"]["contextId"],
                extensions=EXT,
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("a2a-extensions"), EXT)
        task = response.json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_COMPLETED")
        artifacts = {a["name"]: a for a in task["artifacts"]}
        self.assertEqual(set(artifacts), {"response", "return"})
        for art in artifacts.values():
            returned_ext = art["metadata"][EXT]
            self.assertEqual(app.jcs_dumps(returned_ext), app.jcs_dumps(ext))
        ret_data = artifacts["return"]["parts"][0]["data"]
        self.assertEqual(ret_data["outcome"], "return")
        self.assertEqual(ret_data["echo"]["assetId"], ext["frame"]["assetId"])
        self.assertEqual(ret_data["echo"]["continuationId"], ext["frame"]["continuation"]["continuationId"])
        self.assertEqual(int(ret_data["echo"]["generation"]), ext["frame"]["continuation"]["generation"])
        self.assertEqual(len(ret_data["echo"]["documents"]), len(ext["frame"]["documents"]))
        invoke.assert_awaited_once()

    async def test_extension_negative_checks_fail_closed(self):
        with self.stub_graph(return_value={"response": "never"}) as invoke:
            bad_hdr = await self.send(
                [{"text": "q"}],
                extensions="https://github.com/jateeter/RealityEngine_CI/blob/re-a2a-v0.0/docs/A2A_FRAMEWORK_SPEC.md",
            )
            self.assertEqual(bad_hdr.status_code, 400)
            self.assertIn("error", bad_hdr.json())

            bad_uri = await self.send(
                [{"text": "q"}],
                metadata={"https://github.com/jateeter/RealityEngine_CI/blob/re-a2a-v0.0/docs/A2A_FRAMEWORK_SPEC.md": {}},
            )
            self.assertEqual(bad_uri.json()["result"]["task"]["status"]["state"], "TASK_STATE_REJECTED")

            base_ext = {
                "profile": ["dispatch", "frame"],
                "dispatch": {"dispatchId": "d-neg", "principal": "reviewer"},
                "context": {"scope": "continuation", "contextId": "re:ctx:cont:a1:k1"},
                "frame": {
                    "assetId": "a1",
                    "documents": [{"uri": "https://assets.local.test/pods/doc.ttl", "revision": "r1", "sha256": "b" * 64}],
                    "continuation": {"continuationId": "k1", "generation": 1, "resumableBy": ["reviewer"]},
                },
            }

            tok_ext = copy.deepcopy(base_ext)
            tok_ext["frame"]["capabilityToken"] = "secret-bearer"
            t_tok = (await self.send([{"text": "q"}], metadata={EXT: tok_ext})).json()["result"]["task"]
            self.assertEqual(t_tok["status"]["state"], "TASK_STATE_REJECTED")
            self.assertIn("token_in_extension_forbidden", t_tok["status"]["message"]["parts"][0]["text"])

            pin_ext = copy.deepcopy(base_ext)
            del pin_ext["frame"]["documents"][0]["sha256"]
            t_pin = (await self.send([{"text": "q"}], metadata={EXT: pin_ext})).json()["result"]["task"]
            self.assertEqual(t_pin["status"]["state"], "TASK_STATE_REJECTED")

            gen_ext = copy.deepcopy(base_ext)
            gen_ext["frame"]["continuation"]["generation"] = -1
            t_gen = (await self.send([{"text": "q"}], metadata={EXT: gen_ext})).json()["result"]["task"]
            self.assertEqual(t_gen["status"]["state"], "TASK_STATE_REJECTED")

            prin_ext = copy.deepcopy(base_ext)
            prin_ext["dispatch"]["principal"] = "agent:untrusted"
            t_prin = (await self.send([{"text": "q"}], metadata={EXT: prin_ext})).json()["result"]["task"]
            self.assertEqual(t_prin["status"]["state"], "TASK_STATE_REJECTED")
            self.assertIn("principal_not_resumable", t_prin["status"]["message"]["parts"][0]["text"])

        invoke.assert_not_awaited()

    async def test_park_and_resume_identical_across_restart(self):
        async def _run_park_resume(restart_between: bool) -> list[dict]:
            state_dir = tempfile.TemporaryDirectory()
            try:
                application = app.create_app(state_dir.name)
                await application.state.runtime.start()
                client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test")
                ctx_id = "re:ctx:cont:asset-park-1:k1"
                park_ext = {
                    "profile": ["dispatch", "frame"],
                    "dispatch": {"instanceUuid": "inst-1", "dispatchId": "disp-park-1"},
                    "context": {"scope": "continuation", "contextId": ctx_id},
                    "frame": {
                        "assetId": "asset-park-1",
                        "documents": [{"uri": "https://assets.local.test/pods/doc.ttl", "revision": "r1", "sha256": "c" * 64}],
                        "continuation": {"continuationId": "k1", "generation": 1, "park": True, "parkReason": "reviewer_signoff"},
                    },
                }
                model = Mock()
                model.ainvoke = AsyncMock(return_value=Mock(text="draft assessment awaiting signoff"))
                with patch.object(app, "ChatOllama", return_value=model):
                    park_resp = await client.post(
                        "/a2a",
                        headers={"A2A-Version": "1.0", "A2A-Extensions": EXT},
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "SendMessage",
                            "params": {
                                "message": {
                                    "messageId": "m-park",
                                    "role": "ROLE_USER",
                                    "contextId": ctx_id,
                                    "parts": [{"text": "assess doc"}],
                                    "metadata": {EXT: park_ext},
                                },
                                "configuration": {},
                            },
                        },
                    )
                self.assertEqual(park_resp.status_code, 200)
                parked_task = park_resp.json()["result"]["task"]
                self.assertEqual(parked_task["status"]["state"], "TASK_STATE_INPUT_REQUIRED")
                park_artifacts = {a["name"]: a for a in parked_task["artifacts"]}
                self.assertEqual(park_artifacts["return"]["parts"][0]["data"]["outcome"], "park")
                self.assertEqual(park_artifacts["return"]["parts"][0]["data"]["echo"]["continuationId"], "k1")
                model.ainvoke.assert_awaited_once()

                if restart_between:
                    await client.aclose()
                    await application.state.runtime.stop()
                    application = app.create_app(state_dir.name)
                    await application.state.runtime.start()
                    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test")
                    persisted = (
                        await client.post(
                            "/a2a",
                            headers={"A2A-Version": "1.0"},
                            json={"jsonrpc": "2.0", "id": 2, "method": "GetTask", "params": {"id": parked_task["id"]}},
                        )
                    ).json()["result"]
                    self.assertEqual(persisted["status"]["state"], "TASK_STATE_INPUT_REQUIRED")

                resume_ext = {
                    "profile": ["dispatch", "frame"],
                    "dispatch": {"instanceUuid": "inst-1", "dispatchId": "disp-resume-1"},
                    "context": {"scope": "continuation", "contextId": ctx_id},
                    "frame": {
                        "assetId": "asset-park-1",
                        "documents": [{"uri": "https://assets.local.test/pods/doc.ttl", "revision": "r1", "sha256": "c" * 64}],
                        "continuation": {
                            "continuationId": "k1",
                            "generation": 1,
                            "resume": {"decision": "approved", "reviewer": "bob"},
                        },
                    },
                }
                with patch.object(app, "ChatOllama", side_effect=AssertionError("Resume must not re-run LLM")):
                    resume_resp = await client.post(
                        "/a2a",
                        headers={"A2A-Version": "1.0", "A2A-Extensions": EXT},
                        json={
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "SendMessage",
                            "params": {
                                "message": {
                                    "messageId": "m-resume",
                                    "role": "ROLE_USER",
                                    "contextId": ctx_id,
                                    "parts": [{"text": "resume k1"}],
                                    "metadata": {EXT: resume_ext},
                                },
                                "configuration": {},
                            },
                        },
                    )
                resumed_task = resume_resp.json()["result"]["task"]
                self.assertEqual(resumed_task["status"]["state"], "TASK_STATE_COMPLETED")
                out = [
                    {
                        "name": a["name"],
                        "parts": a["parts"],
                        "returnBody": a["parts"][0].get("data") if a["name"] == "return" else None,
                    }
                    for a in resumed_task["artifacts"]
                ]
                await client.aclose()
                await application.state.runtime.stop()
                return out
            finally:
                state_dir.cleanup()

        without_restart = await _run_park_resume(restart_between=False)
        with_restart = await _run_park_resume(restart_between=True)
        self.assertEqual(app.jcs_dumps(without_restart), app.jcs_dumps(with_restart))
        self.assertEqual(without_restart[1]["returnBody"]["outcome"], "return")
        self.assertEqual(
            without_restart[1]["returnBody"]["return"]["resume"],
            {"decision": "approved", "reviewer": "bob"},
        )

    async def test_unauthorized_or_mismatched_resume_is_rejected(self):
        unparked_resume = {
            EXT: {
                "profile": ["dispatch", "frame"],
                "dispatch": {"dispatchId": "d-no-park"},
                "context": {"scope": "continuation", "contextId": "re:ctx:cont:never-parked:k1"},
                "frame": {
                    "assetId": "never-parked",
                    "continuation": {"continuationId": "k1", "generation": 1, "resume": {"decision": "approved"}},
                },
            }
        }
        task = (await self.send([{"text": "resume"}], metadata=unparked_resume)).json()["result"]["task"]
        self.assertEqual(task["status"]["state"], "TASK_STATE_REJECTED")

        ctx_id = "re:ctx:cont:asset-park-2:k1"
        park_meta = {
            EXT: {
                "profile": ["dispatch", "frame"],
                "dispatch": {"dispatchId": "d-park-2"},
                "context": {"scope": "continuation", "contextId": ctx_id},
                "frame": {"assetId": "asset-park-2", "continuation": {"continuationId": "k1", "generation": 1, "park": True}},
            }
        }
        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="outcome: park"))
        with patch.object(app, "ChatOllama", return_value=model):
            parked = (await self.send([{"text": "work"}], metadata=park_meta, context_id=ctx_id)).json()["result"]["task"]
        self.assertEqual(parked["status"]["state"], "TASK_STATE_INPUT_REQUIRED")

        non_resume = (
            await self.send(
                [{"text": "try overwrite"}],
                metadata={
                    EXT: {
                        "profile": ["dispatch", "frame"],
                        "dispatch": {"dispatchId": "d-overwrite"},
                        "context": {"scope": "continuation", "contextId": ctx_id},
                        "frame": {"assetId": "asset-park-2", "continuation": {"continuationId": "k1", "generation": 1}},
                    }
                },
                context_id=ctx_id,
            )
        ).json()["result"]["task"]
        self.assertEqual(non_resume["status"]["state"], "TASK_STATE_REJECTED")

        wrong_frame_resume = (
            await self.send(
                [{"text": "resume wrong frame"}],
                metadata={
                    EXT: {
                        "profile": ["dispatch", "frame"],
                        "dispatch": {"dispatchId": "d-wrong-frame"},
                        "context": {"scope": "continuation", "contextId": ctx_id},
                        "frame": {
                            "assetId": "other-asset",
                            "continuation": {"continuationId": "k1", "generation": 1, "resume": {"decision": "approved"}},
                        },
                    }
                },
                context_id=ctx_id,
            )
        ).json()["result"]["task"]
        self.assertEqual(wrong_frame_resume["status"]["state"], "TASK_STATE_REJECTED")


class OutboundSwitchTests(unittest.TestCase):
    def test_unset_or_false_starts(self):
        app.refuse_outbound_switches({})
        app.refuse_outbound_switches({"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "0"})

    def test_tracing_or_gateway_refuses(self):
        for name in (
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING_V2",
            "LANGSMITH_GATEWAY",
            "LANGSMITH_GATEWAY_API_KEY",
            "LANGSMITH_API_KEY",
            "LANGCHAIN_API_KEY",
            "LANGSMITH_ENDPOINT",
            "LANGCHAIN_ENDPOINT",
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                app.refuse_outbound_switches({name: "true"})

    def test_graph_makes_no_outbound_connections_when_model_stubbed(self):
        import asyncio
        import socket

        model = Mock()
        model.ainvoke = AsyncMock(return_value=Mock(text="offline ok"))
        with patch.object(socket, "create_connection", side_effect=AssertionError("Unexpected outbound connection")):
            with patch.object(app, "ChatOllama", return_value=model):
                res = asyncio.run(app.graph.ainvoke({"prompt": "offline ping"}))
        self.assertEqual(res["response"], "offline ok")


if __name__ == "__main__":
    unittest.main()
