import os
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import lane_tls


class LaneTlsUnitTests(unittest.TestCase):
    def setUp(self):
        lane_tls.client_context.cache_clear()

    def tearDown(self):
        lane_tls.client_context.cache_clear()

    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(lane_tls.enabled())
            self.assertEqual(lane_tls.ollama_client_kwargs(), {})

    def test_missing_material_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            cert = Path(td) / "chain.pem"
            cert.write_text("dummy", encoding="utf-8")
            with patch.dict(os.environ, {"RE_TLS_CERT": str(cert)}, clear=True):
                self.assertTrue(lane_tls.enabled())
                with self.assertRaises(lane_tls.LaneTlsError):
                    lane_tls.material()
                with self.assertRaises(lane_tls.LaneTlsError):
                    lane_tls.server_context()

    def test_groups_include_pq_hybrid_on_openssl_35_plus(self):
        self.assertEqual(
            lane_tls.groups_for((3, 5, 0)),
            ("X25519MLKEM768", "X25519", "secp384r1"),
        )
        self.assertEqual(
            lane_tls.groups_for((3, 4, 0)),
            ("X25519", "secp384r1"),
        )

    def test_chat_model_passes_lane_tls_verify_without_format(self):
        sentinel_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "https://host.docker.internal:11443"}, clear=False):
            with patch.object(lane_tls, "enabled", return_value=True):
                with patch.object(lane_tls, "client_context", return_value=sentinel_ctx):
                    with patch.object(app, "ChatOllama") as chat:
                        app.chat_model()
        kwargs = chat.call_args.kwargs
        self.assertEqual(kwargs["model"], "nemotron-3-nano:4b-mlx")
        self.assertEqual(kwargs["base_url"], "https://host.docker.internal:11443")
        self.assertEqual(kwargs["client_kwargs"], {"verify": sentinel_ctx})
        self.assertNotIn("format", kwargs)

    def test_build_card_advertises_https_when_lane_tls_active(self):
        with patch.dict(os.environ, {"RE_TLS_CERT": "/tmp/fake.pem"}, clear=False) as env:
            env.pop("A2A_PUBLIC_URL", None)
            card = app.build_card({})
        self.assertTrue(card.supported_interfaces[0].url.startswith("https://"))
        self.assertTrue(card.supported_interfaces[0].url.endswith("/a2a"))

    def test_tls_card_declares_required_mtls_and_plain_card_does_not(self):
        with patch.dict(os.environ, {"RE_TLS_CERT": "/tmp/metadata-only.pem"}, clear=False):
            card = app.build_card({})
            self.assertTrue(card.security_schemes["re-mtls"].HasField("mtls_security_scheme"))
            self.assertIn("re-mtls", card.security_requirements[0].schemes)
            from types import SimpleNamespace
            assistant = SimpleNamespace(assistant_id="energy-advisory", version=1, behavior_id=None, graph_id="respond", frame_id=None)
            scoped = app.build_assistant_card(assistant, {})
            self.assertIn("re-mtls", scoped.security_schemes)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(app.build_card({}).security_schemes)


if __name__ == "__main__":
    unittest.main()
