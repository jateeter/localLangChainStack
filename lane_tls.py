"""Lane TLS: localLangChainStack on the transport profile (#8, RealityEngine_CI#668).

Runtime contract (`RealityEngine_CI/docs/TRANSPORT_SECURITY.md`):

- ``RE_TLS_CERT`` / ``RE_TLS_KEY``: certificate chain and key issued by the
  lane CA. Setting ``RE_TLS_CERT`` turns TLS on: the A2A listener serves TLS 1.3
  with mTLS (``CERT_REQUIRED``), and outbound calls to Ollama's TLS front
  verify against the lane CA and present this client certificate.
- ``RE_TLS_CA``: the lane CA trust anchor.
- ``RE_TLS_CRL``: optional CRL checked against every peer certificate.

When ``RE_TLS_CERT`` is unset, behavior stays plaintext on loopback until the
plain lane is removed. When ``RE_TLS_CERT`` is set, missing or unreadable files
raise ``LaneTlsError`` rather than falling back.
"""

from __future__ import annotations

import os
import ssl
from functools import lru_cache

PROFILE_ID = "re-transport-2026.11"
CIPHER_SUITES = ("TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256")
PREFERRED_GROUPS = ("X25519MLKEM768",)
FALLBACK_GROUPS = ("X25519", "secp384r1")


class LaneTlsError(RuntimeError):
    """RE_TLS_CERT is set but the lane's TLS material cannot be used."""


def enabled() -> bool:
    """Return True when the lane TLS switch (RE_TLS_CERT) is active."""
    return bool(os.environ.get("RE_TLS_CERT"))


def material() -> dict[str, str | None]:
    """Validate and return RE_TLS_CERT, RE_TLS_KEY, RE_TLS_CA, and RE_TLS_CRL paths."""
    found = {
        name: os.environ.get(name, "")
        for name in ("RE_TLS_CERT", "RE_TLS_KEY", "RE_TLS_CA")
    }
    missing = [
        name for name, val in found.items() if not val or not os.path.isfile(val)
    ]
    if missing:
        raise LaneTlsError(
            "RE_TLS_CERT is set but " + ", ".join(missing) + " is unset or not a file; "
            "a TLS lane never falls back to plaintext or unverified TLS"
        )
    crl = os.environ.get("RE_TLS_CRL") or None
    if crl and not os.path.isfile(crl):
        raise LaneTlsError(f"RE_TLS_CRL names {crl}, which is not a file")
    return {
        "cert": found["RE_TLS_CERT"],
        "key": found["RE_TLS_KEY"],
        "ca": found["RE_TLS_CA"],
        "crl": crl,
    }


# The TLS 1.3 signature schemes this endpoint offers and accepts, in order: the
# localAssetStorageStack lifecycle library's transport-profile/signature-algorithms
# entry (owner, 2026-12-14: no endpoint offers its TLS library's default).
# RealityEngine_CI scripts/check-transport-signatures.py holds it to the entry.
PROFILE_SIGALGS = "ECDSA+SHA256:ECDSA+SHA384:ECDSA+SHA512:ed25519:rsa_pss_rsae_sha256:rsa_pss_rsae_sha384:rsa_pss_rsae_sha512:RSA+SHA256:RSA+SHA384:RSA+SHA512"


def groups_for(openssl_version: tuple[int, ...]) -> tuple[str, ...]:
    """Return key exchange groups permitted by the profile for the linked OpenSSL."""
    if tuple(openssl_version[:2]) >= (3, 5):
        return PREFERRED_GROUPS + FALLBACK_GROUPS
    return FALLBACK_GROUPS


def _apply_profile(ctx: ssl.SSLContext) -> ssl.SSLContext:
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    if not all(
        hasattr(ctx, a)
        for a in (
            "set_ciphersuites",
            "set_groups",
            "set_server_sigalgs",
            "set_client_sigalgs",
        )
    ):
        raise LaneTlsError(
            "this Python cannot set TLS 1.3 cipher suites, groups and signature schemes "
            "(SSLContext.set_ciphersuites / set_groups / set_*_sigalgs need Python 3.15+)"
        )
    ctx.set_ciphersuites(":".join(CIPHER_SUITES))  # type: ignore[attr-defined]
    ctx.set_groups(":".join(groups_for(ssl.OPENSSL_VERSION_INFO)))  # type: ignore[attr-defined]
    # Both directions: the schemes for the handshake signature and for a client certificate.
    ctx.set_server_sigalgs(PROFILE_SIGALGS)  # type: ignore[attr-defined]
    ctx.set_client_sigalgs(PROFILE_SIGALGS)  # type: ignore[attr-defined]
    return ctx


def _load(ctx: ssl.SSLContext, paths: dict[str, str | None]) -> ssl.SSLContext:
    ctx.load_cert_chain(paths["cert"], paths["key"])  # type: ignore[arg-type]
    ctx.load_verify_locations(cafile=paths["ca"])
    if paths["crl"]:
        ctx.load_verify_locations(cafile=paths["crl"])
        ctx.verify_flags |= ssl.VERIFY_CRL_CHECK_LEAF
    return ctx


@lru_cache(maxsize=1)
def client_context() -> ssl.SSLContext:
    """TLS 1.3 client context: lane CA only, hostname verified, client cert presented."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return _load(_apply_profile(ctx), material())


def server_context() -> ssl.SSLContext:
    """TLS 1.3 mTLS server context requiring a client certificate from the lane CA."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.verify_mode = ssl.CERT_REQUIRED
    return _load(_apply_profile(ctx), material())


def uvicorn_context_factory(config, default_factory) -> ssl.SSLContext:
    """uvicorn ``ssl_context_factory`` holding the listener to re-transport-2026.11."""
    del config, default_factory
    return server_context()


def ollama_client_kwargs() -> dict:
    """``client_kwargs`` for ChatOllama (httpx underneath) when lane TLS is active."""
    return {"verify": client_context()} if enabled() else {}
