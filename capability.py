"""Ed25519 step capability verification and frame isolation (#5, AAUTH-05).

Compatible with localAssetStorageStack's capabilityIssuer (D8 JWT with
fully-specified `Ed25519` JWS alg per RFC 9864 / AAuth draft 00, RFC 7638
OKP/Ed25519 JWK thumbprint `kid`, explicit `alg: "Ed25519"` on every JWK,
issuer/audience `urn:realityengine:lifecycle`, subject `lifecycle-agent`,
frame claim `frm`, continuation claim `knt`, `scope`, `iat`, `exp`, and
single-use `jti`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

DEFAULT_ISSUER = "urn:realityengine:lifecycle"
AGENT_PRINCIPAL = "lifecycle-agent"
ALLOWED_ALG = "Ed25519"
_B64U_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_PRIVATE_JWK_FIELDS = ("d", "p", "q", "dp", "dq", "qi", "k")


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode_strict(text: str) -> bytes:
    if not isinstance(text, str) or not text or not _B64U_RE.match(text):
        raise CapabilityError("capability_malformed", 401)
    pad = "=" * (-len(text) % 4)
    try:
        raw = base64.urlsafe_b64decode(text + pad)
    except Exception as exc:
        raise CapabilityError("capability_malformed", 401) from exc
    if _b64u_encode(raw) != text:
        raise CapabilityError("capability_malformed", 401)
    return raw


def validate_public_jwk(jwk: Any, *, require_alg: bool = True) -> bytes:
    """Validate an OKP/Ed25519 public JWK fail-closed and return its 32-byte raw key.

    Rejects private key fields (`d`, etc.), missing `alg` (when `require_alg` is
    True), unsupported/polymorphic algorithms (`none`, `HS*`, `EdDSA`, etc.),
    `kty`–`crv` mismatches, and non-canonical or non-32-byte `x`.
    """
    if not isinstance(jwk, dict):
        raise CapabilityError("invalid_jwk", 401)
    for field in _PRIVATE_JWK_FIELDS:
        if field in jwk and jwk[field] is not None:
            raise CapabilityError("invalid_jwk_private_key", 401)
    jwk_alg = jwk.get("alg")
    if require_alg and (not isinstance(jwk_alg, str) or not jwk_alg):
        raise CapabilityError("capability_jwk_missing_alg", 401)
    if jwk_alg is not None and jwk_alg != ALLOWED_ALG:
        raise CapabilityError("capability_wrong_alg", 401)
    if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
        raise CapabilityError("capability_jwk_kty_crv_mismatch", 401)
    x_val = jwk.get("x")
    if not isinstance(x_val, str) or not x_val:
        raise CapabilityError("invalid_jwk", 401)
    try:
        raw_x = _b64u_decode_strict(x_val)
    except CapabilityError as exc:
        raise CapabilityError("invalid_jwk", 401) from exc
    if len(raw_x) != 32:
        raise CapabilityError("invalid_jwk", 401)
    return raw_x


def jwk_thumbprint(jwk: dict[str, Any]) -> str:
    """RFC 7638 SHA-256 thumbprint for an OKP Ed25519 public JWK."""
    validate_public_jwk(jwk, require_alg=False)
    canon = json.dumps({"crv": "Ed25519", "kty": "OKP", "x": jwk["x"]}, separators=(",", ":"), sort_keys=False)
    return _b64u_encode(hashlib.sha256(canon.encode("utf-8")).digest())


def public_jwk_from_private(private_key: Ed25519PrivateKey) -> dict[str, str]:
    raw_pub = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    jwk = {"kty": "OKP", "crv": "Ed25519", "x": _b64u_encode(raw_pub)}
    jwk["kid"] = jwk_thumbprint(jwk)
    jwk["alg"] = ALLOWED_ALG
    jwk["use"] = "sig"
    return jwk


def issue_capability(
    private_key: Ed25519PrivateKey,
    *,
    frame_id: str,
    continuation_id: str,
    scopes: list[str] | tuple[str, ...] = ("frame.read", "pod.read"),
    ttl: int = 900,
    now: int | None = None,
    issuer: str = DEFAULT_ISSUER,
    audience: str | None = None,
    subject: str = AGENT_PRINCIPAL,
    jti: str | None = None,
    kid: str | None = None,
) -> str:
    """Issue a D8-compatible Ed25519 capability JWT (primarily for tests)."""
    pub_jwk = public_jwk_from_private(private_key)
    resolved_kid = kid or pub_jwk["kid"]
    iat = int(time.time()) if now is None else int(now)
    header = {"alg": ALLOWED_ALG, "typ": "JWT", "kid": resolved_kid}
    payload = {
        "iss": issuer,
        "aud": audience if audience is not None else issuer,
        "sub": subject,
        "frm": frame_id,
        "knt": continuation_id,
        "scope": " ".join(str(s) for s in scopes),
        "iat": iat,
        "exp": iat + int(ttl),
        "jti": jti or str(uuid.uuid4()),
    }
    h_b64 = _b64u_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig_b64 = _b64u_encode(private_key.sign(signing_input))
    return f"{h_b64}.{p_b64}.{sig_b64}"


class CapabilityError(Exception):
    def __init__(self, code: str, status_code: int = 401) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class CapabilityClaims:
    frame_id: str
    continuation_id: str
    scopes: frozenset[str]
    jti: str
    subject: str
    issuer: str
    exp: int
    raw_token: str

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


class CapabilityVerifier:
    """Verifies D8 Ed25519 step capability JWTs and persists spent `jti` replay state."""

    def __init__(
        self,
        *,
        public_jwks: list[dict[str, Any]] | None = None,
        jwks_file: str | os.PathLike[str] | None = None,
        issuer: str = DEFAULT_ISSUER,
        require_capability: bool = False,
        clock_skew_seconds: int = 0,
        now_fn=None,
    ) -> None:
        self.issuer = issuer
        self.require_capability = require_capability
        self.clock_skew_seconds = int(clock_skew_seconds)
        self._now = now_fn or (lambda: int(time.time()))
        self._keys: dict[str, tuple[dict[str, Any], Ed25519PublicKey]] = {}
        self._conn: sqlite3.Connection | None = None
        for jwk in public_jwks or ():
            self.add_jwk(jwk)
        if jwks_file:
            self._load_jwks_file(Path(jwks_file))

    @classmethod
    def from_env(
        cls,
        *,
        public_jwks: list[dict[str, Any]] | None = None,
        require_capability: bool | None = None,
    ) -> "CapabilityVerifier":
        env_jwks: list[dict[str, Any]] = list(public_jwks or ())
        raw_jwk = os.getenv("RE_CAPABILITY_JWK", "").strip()
        if raw_jwk:
            parsed = json.loads(raw_jwk)
            if isinstance(parsed, dict) and "keys" in parsed:
                env_jwks.extend(parsed["keys"])
            elif isinstance(parsed, dict):
                env_jwks.append(parsed)
            elif isinstance(parsed, list):
                env_jwks.extend(parsed)
        jwks_file = os.getenv("RE_CAPABILITY_JWKS_FILE", "").strip() or None
        req_env = os.getenv("RE_REQUIRE_CAPABILITY", "").strip().lower() in ("1", "true", "on", "yes")
        enforced = req_env if require_capability is None else bool(require_capability)
        issuer = os.getenv("RE_CAPABILITY_ISSUER", DEFAULT_ISSUER).strip() or DEFAULT_ISSUER
        return cls(public_jwks=env_jwks, jwks_file=jwks_file, issuer=issuer, require_capability=enforced)

    def _load_jwks_file(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Capability JWKS file not found: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        keys = doc.get("keys") if isinstance(doc, dict) and "keys" in doc else ([doc] if isinstance(doc, dict) else doc)
        for jwk in keys:
            self.add_jwk(jwk)

    def add_jwk(self, jwk: dict[str, Any]) -> None:
        raw_x = validate_public_jwk(jwk, require_alg=True)
        thumb = jwk_thumbprint(jwk)
        kid = str(jwk.get("kid") or thumb)
        pub = Ed25519PublicKey.from_public_bytes(raw_x)
        self._keys[kid] = (dict(jwk), pub)

    @property
    def enforced(self) -> bool:
        return bool(self.require_capability or self._keys)

    def attach_db(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS seen_jti (jti TEXT PRIMARY KEY, expires_at INTEGER NOT NULL)"
            )

    def verify(self, authorization_header: str | None) -> CapabilityClaims:
        if not self._keys:
            raise CapabilityError("capability_keys_unconfigured", 401)
        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise CapabilityError("capability_missing", 401)
        token = authorization_header[len("Bearer "):].strip()
        parts = token.split(".")
        if len(parts) != 3 or not all(parts):
            raise CapabilityError("capability_malformed", 401)
        h_b64, p_b64, s_b64 = parts
        try:
            header = json.loads(_b64u_decode_strict(h_b64).decode("utf-8"))
            payload = json.loads(_b64u_decode_strict(p_b64).decode("utf-8"))
            sig = _b64u_decode_strict(s_b64)
        except CapabilityError:
            raise
        except Exception as exc:
            raise CapabilityError("capability_malformed", 401) from exc
        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise CapabilityError("capability_malformed", 401)
        if header.get("alg") != ALLOWED_ALG or header.get("typ") != "JWT":
            raise CapabilityError("capability_wrong_alg", 401)
        if len(sig) != 64:
            raise CapabilityError("capability_invalid_signature", 401)
        kid = header.get("kid")
        if not isinstance(kid, str) or kid not in self._keys:
            raise CapabilityError("capability_unknown_key", 401)
        jwk, pub_key = self._keys[kid]
        if jwk.get("alg") != header.get("alg"):
            raise CapabilityError("capability_wrong_alg", 401)
        try:
            pub_key.verify(sig, f"{h_b64}.{p_b64}".encode("ascii"))
        except InvalidSignature as exc:
            raise CapabilityError("capability_invalid_signature", 401) from exc

        if payload.get("iss") != self.issuer or payload.get("aud") != self.issuer:
            raise CapabilityError("capability_wrong_issuer", 401)
        if payload.get("sub") != AGENT_PRINCIPAL:
            raise CapabilityError("capability_wrong_subject", 401)
        exp = payload.get("exp")
        now = int(self._now())
        if not isinstance(exp, int) or isinstance(exp, bool) or (exp + self.clock_skew_seconds) < now:
            raise CapabilityError("capability_expired", 401)
        frm = payload.get("frm")
        knt = payload.get("knt")
        jti = payload.get("jti")
        if not isinstance(frm, str) or not frm.strip():
            raise CapabilityError("capability_missing_frame", 401)
        if not isinstance(knt, str) or not knt.strip():
            raise CapabilityError("capability_missing_continuation", 401)
        if not isinstance(jti, str) or not jti.strip():
            raise CapabilityError("capability_missing_jti", 401)

        if self._conn is not None:
            with self._conn:
                self._conn.execute("DELETE FROM seen_jti WHERE expires_at < ?", (now,))
                try:
                    self._conn.execute(
                        "INSERT INTO seen_jti (jti, expires_at) VALUES (?, ?)",
                        (jti, exp + self.clock_skew_seconds),
                    )
                except sqlite3.IntegrityError as exc:
                    raise CapabilityError("capability_replayed", 401) from exc

        raw_scope = str(payload.get("scope") or "")
        scopes = frozenset(s for s in raw_scope.split() if s)
        return CapabilityClaims(
            frame_id=frm.strip(),
            continuation_id=knt.strip(),
            scopes=scopes,
            jti=jti.strip(),
            subject=AGENT_PRINCIPAL,
            issuer=self.issuer,
            exp=exp,
            raw_token=token,
        )


def verify_frame_alignment(
    claims: CapabilityClaims,
    *,
    frame: dict[str, Any] | None = None,
    assistant_frame_id: str | None = None,
) -> None:
    """Enforce that the request frame and assistant stay strictly within `claims.frm`/`knt`."""
    if assistant_frame_id is not None and assistant_frame_id != claims.frame_id:
        raise CapabilityError("frame_isolation_assistant_mismatch", 403)
    if frame is not None:
        asset_id = frame.get("assetId")
        cont_id = (frame.get("continuation") or {}).get("continuationId")
        if asset_id != claims.frame_id:
            raise CapabilityError("frame_isolation_frame_mismatch", 403)
        if cont_id != claims.continuation_id:
            raise CapabilityError("frame_isolation_continuation_mismatch", 403)
