import tempfile
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from assistants import AssistantRegistry
from capability import CapabilityVerifier, issue_capability, public_jwk_from_private
from mcp_acs import AcsMcpSession, McpGovernanceDenied
from tools import ScopeDeniedError, ToolNotBoundError


class _FakeMcpClient:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []

    async def initialize(self, params):
        self.calls.append(("initialize", params))
        return {"protocolVersion": "2025-03-26"}

    async def list_resources(self, params):
        self.calls.append(("resources/list", params))
        return {"resources": [{"uri": "https://pod.test/doc.ttl"}]}

    async def read_resource(self, uri):
        self.calls.append(("resources/read", uri))
        return {"uri": uri, "contents": [{"text": "ifrs evidence"}]}

    async def list_prompts(self, params):
        self.calls.append(("prompts/list", params))
        return {"prompts": [{"name": "review-prompt"}]}

    async def get_prompt(self, name, args):
        self.calls.append(("prompts/get", (name, args)))
        return {"messages": [{"role": "user", "content": "check compliance"}]}

    async def notify(self, method, params):
        self.calls.append((method, params))
        return {"ok": True}

    async def call_tool(self, name, args):
        self.calls.append(("tools/call", (name, args)))
        return {"result": f"ran:{name}"}


class AcsMcpSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = AssistantRegistry(self.tmp.name)
        self.registry.start()
        self.assistant = self.registry.create(
            "a-mcp",
            frame_id="frame-mcp-1",
            capability_scope=["frame.read", "pod.read"],
            tools=["ifrs.lookup"],
        )
        priv = Ed25519PrivateKey.generate()
        tok = issue_capability(priv, frame_id="frame-mcp-1", continuation_id="k1", scopes=("frame.read", "pod.read"))
        self.claims = CapabilityVerifier(public_jwks=[public_jwk_from_private(priv)]).verify(f"Bearer {tok}")
        self.frame = {
            "assetId": "frame-mcp-1",
            "documents": [{"uri": "https://pod.test/doc.ttl", "revision": "r1", "sha256": "a" * 64}],
            "continuation": {"continuationId": "k1", "generation": 1},
        }

    def tearDown(self):
        self.registry.stop()
        self.tmp.cleanup()

    async def test_wraps_mcp_surfaces_and_builds_tamper_evident_audit_chain(self):
        seen_hooks: list[str] = []

        class _AllowPort:
            async def evaluate(self, hook, payload):
                seen_hooks.append(hook)
                # Secrets/tokens must never enter the governance envelope
                self.assert_no_token(payload)
                return {"disposition": "allow", "reason": "rule_ok", "policyDigest": "sha256:pol1"}

            @staticmethod
            def assert_no_token(obj):
                assert "raw_token" not in str(obj) and "Bearer " not in str(obj)

        mcp = _FakeMcpClient()
        session = AcsMcpSession(
            session_id="disp-mcp-1",
            assistant=self.assistant,
            capability=self.claims,
            frame=self.frame,
            mcp_client=mcp,
            governance_port=_AllowPort(),
        )
        await session.initialize({"clientInfo": {"name": "langgraph"}})
        await session.list_resources()
        doc = await session.read_resource("https://pod.test/doc.ttl")
        self.assertEqual(doc["contents"][0]["text"], "ifrs evidence")
        await session.list_prompts()
        await session.get_prompt("review-prompt", {"section": "IAS 16"})
        await session.handle_notification("notifications/resources/updated", {"uri": "https://pod.test/doc.ttl"})
        res = await session.call_tool("ifrs.lookup", {"q": "depreciation"})
        self.assertEqual(res["result"], "ran:ifrs.lookup")

        self.assertEqual(
            seen_hooks,
            [
                "protocols/MCP/initialize",
                "protocols/MCP/resources/list",
                "protocols/MCP/resources/read",
                "protocols/MCP/prompts/list",
                "protocols/MCP/prompts/get",
                "protocols/MCP/notifications/resources/updated",
                "steps/toolCallRequest",
                "steps/toolCallResult",
            ],
        )
        self.assertTrue(session.audit.verify())
        session.audit.entries[2]["target"] = "https://pod.test/tampered.ttl"
        self.assertFalse(session.audit.verify())

    async def test_negative_deny_modify_exception_and_scope_isolation(self):
        mcp = _FakeMcpClient()

        class _DenyPort:
            async def evaluate(self, hook, payload):
                if hook == "protocols/MCP/prompts/get":
                    return {"disposition": "modify", "reason": "modify_disallowed_per_A3"}
                raise RuntimeError("governance unavailable")

        session = AcsMcpSession(
            session_id="disp-mcp-neg",
            assistant=self.assistant,
            capability=self.claims,
            frame=self.frame,
            mcp_client=mcp,
            governance_port=_DenyPort(),
        )
        with self.assertRaises(McpGovernanceDenied) as ctx:
            await session.get_prompt("review-prompt")
        self.assertEqual(ctx.exception.decision.disposition, "deny")

        with self.assertRaises(McpGovernanceDenied):
            await session.list_prompts()

        with self.assertRaises(ScopeDeniedError):
            await session.read_resource("https://pod.test/unpinned-other-frame.ttl")

        with self.assertRaises(ToolNotBoundError):
            await session.call_tool("unbound.shell", {})
        self.assertEqual(mcp.calls, [])
        self.assertTrue(session.audit.verify())


if __name__ == "__main__":
    unittest.main()