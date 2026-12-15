"""The signature list on the wire (RealityEngine_CI#1059).

Real handshakes against a throwaway CA: the listener's CertificateRequest and
the client's ClientHello carry the profile's signature list, in order. OpenSSL
3's s_client prints the first and s_server -www echoes the second; LibreSSL
prints neither, so this needs the OpenSSL 3 CLI (RE_OPENSSL, else Homebrew's).
"""

import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import lane_tls

OPENSSL3 = next(
    (
        p
        for p in (
            os.environ.get("RE_OPENSSL"),
            "/opt/homebrew/opt/openssl@3/bin/openssl",
            "/usr/local/opt/openssl@3/bin/openssl",
            "/usr/bin/openssl",
        )
        if p
        and os.access(p, os.X_OK)
        and subprocess.run(
            [p, "version"], capture_output=True, text=True
        ).stdout.startswith("OpenSSL 3")
    ),
    None,
)
LEGACY = {
    "ECDSA+SHA256": "ecdsa_secp256r1_sha256",
    "ECDSA+SHA384": "ecdsa_secp384r1_sha384",
    "ECDSA+SHA512": "ecdsa_secp521r1_sha512",
    "RSA-PSS+SHA256": "rsa_pss_rsae_sha256",
    "RSA-PSS+SHA384": "rsa_pss_rsae_sha384",
    "RSA-PSS+SHA512": "rsa_pss_rsae_sha512",
    "RSA+SHA256": "rsa_pkcs1_sha256",
    "RSA+SHA384": "rsa_pkcs1_sha384",
    "RSA+SHA512": "rsa_pkcs1_sha512",
    "Ed25519": "ed25519",
}


def schemes(text, label):
    for line in text.splitlines():
        if line.startswith(label):
            return [LEGACY.get(n, n) for n in line[len(label) :].strip().split(":")]
    return None


def profile_schemes():
    return [LEGACY.get(n, n) for n in lane_tls.PROFILE_SIGALGS.split(":")]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipIf(OPENSSL3 is None, "needs the OpenSSL 3 CLI (RE_OPENSSL)")
class SignatureListOnTheWire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)

        def run(*args):
            subprocess.run([OPENSSL3, *args], cwd=d, check=True, capture_output=True)

        run("ecparam", "-name", "secp384r1", "-genkey", "-noout", "-out", "ca.key")
        run(
            "req",
            "-x509",
            "-new",
            "-key",
            "ca.key",
            "-sha384",
            "-days",
            "2",
            "-subj",
            "/CN=test lane CA",
            "-out",
            "ca.crt",
        )
        for name in ("service", "peer"):
            run(
                "ecparam",
                "-name",
                "prime256v1",
                "-genkey",
                "-noout",
                "-out",
                f"{name}.key",
            )
            run(
                "req",
                "-new",
                "-key",
                f"{name}.key",
                "-subj",
                f"/CN={name}",
                "-out",
                f"{name}.csr",
            )
            (d / f"{name}.ext").write_text(
                "basicConstraints=CA:FALSE\nkeyUsage=digitalSignature\n"
                "extendedKeyUsage=serverAuth,clientAuth\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n"
            )
            run(
                "x509",
                "-req",
                "-in",
                f"{name}.csr",
                "-CA",
                "ca.crt",
                "-CAkey",
                "ca.key",
                "-CAcreateserial",
                "-days",
                "2",
                "-sha384",
                "-extfile",
                f"{name}.ext",
                "-out",
                f"{name}.crt",
            )
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        d = self.d
        env = {
            "RE_TLS_CERT": str(d / "service.crt"),
            "RE_TLS_KEY": str(d / "service.key"),
            "RE_TLS_CA": str(d / "ca.crt"),
        }
        p = patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("RE_TLS_CRL", None)
        lane_tls.client_context.cache_clear()
        self.addCleanup(lane_tls.client_context.cache_clear)

    def test_listener_requests_the_profile_signature_list(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        ctx = lane_tls.server_context()

        def serve():
            conn, _ = sock.accept()
            try:
                with ctx.wrap_socket(conn, server_side=True) as s:
                    s.recv(1)
            except OSError:
                pass
            sock.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        d = self.d
        out = subprocess.run(
            [
                OPENSSL3,
                "s_client",
                "-tls1_3",
                "-connect",
                f"127.0.0.1:{sock.getsockname()[1]}",
                "-servername",
                "localhost",
                "-CAfile",
                str(d / "ca.crt"),
                "-cert",
                str(d / "peer.crt"),
                "-key",
                str(d / "peer.key"),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        t.join(5)
        self.assertEqual(
            schemes(out.stdout, "Requested Signature Algorithms:"), profile_schemes()
        )

    def test_client_offers_the_profile_signature_list(self):
        d, port = self.d, free_port()
        server = subprocess.Popen(
            [
                OPENSSL3,
                "s_server",
                "-tls1_3",
                "-accept",
                f"127.0.0.1:{port}",
                "-cert",
                str(d / "peer.crt"),
                "-key",
                str(d / "peer.key"),
                "-CAfile",
                str(d / "ca.crt"),
                "-Verify",
                "1",
                "-www",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        page = b""
        for _ in range(50):
            try:
                raw = socket.create_connection(("127.0.0.1", port), timeout=5)
            except OSError:
                time.sleep(0.1)
                continue
            with lane_tls.client_context().wrap_socket(
                raw, server_hostname="localhost"
            ) as s:
                s.sendall(b"GET / HTTP/1.0\r\n\r\n")
                while chunk := s.recv(65536):
                    page += chunk
            break
        self.assertEqual(
            schemes(page.decode(errors="replace"), "Signature Algorithms:"),
            profile_schemes(),
        )


if __name__ == "__main__":
    unittest.main()
