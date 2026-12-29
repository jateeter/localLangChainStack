"""AAuth Resource Role for localLangChainStack tools (AAUTH-14, #27; AAUTH_PROFILE §5.2, §5.5).

Verifies inbound RFC 9421 + RFC 9530 (`Content-Digest`) + OpenID Signature Keys 1.0
(`Signature-Key: sig=jwt; jwt="<aa-agent+jwt>"`) signed agent requests on
`/tools/execute`, emits canonical `401` challenge headers (`Signature-Error`,
`AAuth-Requirement`, `Accept-Signature-Scheme`, `Accept-Signature-Alg`), serves
`/.well-known/aauth-resource.json` (draft 00 member names + suite extras), and
exposes runtime verification policy controls (`signatureWindowSeconds` in
`[1, 3600]`, `requireNonce`, `requireAlg`; owner ruling 2026-12-29).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

import aauth_signing
from capability import (
    ALLOWED_ALG,
    CapabilityError,
    _b64u_decode_strict,
    jwk_thumbprint,
    validate_public_jwk,
)

DEFAULT_SIGNATURE_WINDOW_SECONDS = 60
MIN_SIGNATURE_WINDOW_SECONDS = 1
MAX_SIGNATURE_WINDOW_SECONDS = 3600


def format_signature_error(code: str, required_input: list[str] | tuple[str, ...] | None = None) -> str:
    out = f"error={code}"
    if required_input:
        comps = " ".join(f'"{c}"' for c in required_input)
        out += f", required_input=({comps})"
    return out


def format_aauth_requirement(
    requirement: str = "agent-token",
    params: Mapping[str, str] | None = None,
) -> str:
    out = f"requirement={requirement}"
    if params:
        for k, v in params.items():
            escaped = str(v).replace("\\", "\\\\").replace('"', '\\"')
            out += f'; {k}="{escaped}"'
    return out


class AAuthResourceError(ValueError):
    """Fail-closed AAuth resource verification or policy error."""

    def __init__(
        self,
        code: str,
        message: str | None = None,
        *,
        status_code: int = 401,
        required_input: list[str] | tuple[str, ...] | None = None,
        requirement: str = "agent-token",
    ) -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code
        self.status_code = int(status_code)
        self.required_input = list(required_input) if required_input else None
        self.requirement = requirement

    def headers(self) -> dict[str, str]:
        return {
            "Signature-Error": format_signature_error(self.code, self.required_input),
            "AAuth-Requirement": format_aauth_requirement(self.requirement),
            "Accept-Signature-Scheme": "jwt",
            "Accept-Signature-Alg": ALLOWED_ALG,
        }


@dataclass(frozen=True)
class VerifiedAgentIdentity:
    sub: str
    iss: str
    parent_agent: str | None
    jti: str
    cnf_kid: str
    exp: int
    nonce: str | None
    agent_token: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub": self.sub,
            "iss": self.iss,
            **({"parentAgent": self.parent_agent} if self.parent_agent else {}),
            "jti": self.jti,
            "cnfKid": self.cnf_kid,
            "exp": self.exp,
        }


def _parse_window_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer in [{MIN_SIGNATURE_WINDOW_SECONDS}, {MAX_SIGNATURE_WINDOW_SECONDS}]") from exc
    if val < MIN_SIGNATURE_WINDOW_SECONDS or val > MAX_SIGNATURE_WINDOW_SECONDS:
        raise ValueError(f"{name} out of range [{MIN_SIGNATURE_WINDOW_SECONDS}, {MAX_SIGNATURE_WINDOW_SECONDS}]: {val}")
    return val


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean {name}: {raw!r}")


def _resolve_https_issuer(url: str | None) -> str | None:
    raw = (url or "").strip().rstrip("/")
    if not raw:
        return None
    if not raw.startswith("https://"):
        raise ValueError(f"AAuth resource issuer must use https://: {raw!r}")
    return raw


def _normalize_authority(raw: str) -> str | None:
    s = str(raw or "").strip()
    if not s:
        return None
    target = s if "://" in s else f"https://{s}"
    return aauth_signing._derive_authority(target)


def _build_allowed_authorities(
    resource_issuer: str | None,
    accepted_authorities: list[str] | tuple[str, ...] | set[str] | None,
) -> set[str]:
    allowed: set[str] = set()
    if resource_issuer:
        norm = _normalize_authority(resource_issuer)
        if norm:
            allowed.add(norm)
    raw_env = os.getenv("RE_AAUTH_RESOURCE_AUTHORITIES", "").strip()
    if raw_env:
        for part in raw_env.split(","):
            norm = _normalize_authority(part)
            if norm:
                allowed.add(norm)
    if accepted_authorities:
        for entry in accepted_authorities:
            norm = _normalize_authority(entry)
            if norm:
                allowed.add(norm)
    return allowed


class AAuthResourceVerifier:
    """AAuth draft 00 resource verifier for `/tools/execute` (AAUTH-14, AAUTH_PROFILE §5.2/§5.5)."""

    def __init__(
        self,
        *,
        resource_issuer: str | None = None,
        accepted_authorities: list[str] | tuple[str, ...] | set[str] | None = None,
        trusted_issuers: Mapping[str, list[dict[str, Any]]] | None = None,
        jwks_resolver: Callable[[str, str], Awaitable[list[dict[str, Any]] | None] | list[dict[str, Any]] | None] | None = None,
        signature_window_seconds: int | None = None,
        require_nonce: bool | None = None,
        require_alg: bool | None = None,
        now_fn=None,
    ) -> None:
        self.resource_issuer = _resolve_https_issuer(resource_issuer)
        self._allowed_authorities = _build_allowed_authorities(self.resource_issuer, accepted_authorities)
        self._trusted: dict[str, list[dict[str, Any]]] = {
            k.rstrip("/"): list(v) for k, v in (trusted_issuers or {}).items()
        }
        self._jwks_resolver = jwks_resolver
        self._now = now_fn or (lambda: int(time.time()))
        win = (
            _parse_window_env("RE_AAUTH_SIGNATURE_WINDOW_SECONDS", DEFAULT_SIGNATURE_WINDOW_SECONDS)
            if signature_window_seconds is None
            else int(signature_window_seconds)
        )
        if win < MIN_SIGNATURE_WINDOW_SECONDS or win > MAX_SIGNATURE_WINDOW_SECONDS:
            raise ValueError(
                f"signature_window_seconds must be in [{MIN_SIGNATURE_WINDOW_SECONDS}, {MAX_SIGNATURE_WINDOW_SECONDS}]"
            )
        self._window = win
        self._require_nonce = (
            _parse_bool_env("RE_AAUTH_REQUIRE_NONCE", False)
            if require_nonce is None
            else bool(require_nonce)
        )
        self._require_alg = (
            _parse_bool_env("RE_AAUTH_REQUIRE_ALG", False)
            if require_alg is None
            else bool(require_alg)
        )
        self._seen_nonces: dict[str, int] = {}

    @classmethod
    def from_env(cls) -> "AAuthResourceVerifier":
        raw_issuer = os.getenv("RE_AAUTH_RESOURCE_ISSUER", "").strip()
        if not raw_issuer:
            pub = os.getenv("RE_PUBLIC_URL", "").strip()
            if pub.startswith("https://"):
                raw_issuer = pub
        trusted: dict[str, list[dict[str, Any]]] = {}
        raw_file = os.getenv("RE_AAUTH_TRUSTED_JWKS_FILE", "").strip()
        if raw_file and Path(raw_file).is_file():
            doc = json.loads(Path(raw_file).read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                for iss, entry in doc.items():
                    keys = entry.get("keys") if isinstance(entry, dict) else entry
                    if isinstance(keys, list):
                        trusted[iss.rstrip("/")] = keys
        return cls(resource_issuer=raw_issuer or None, trusted_issuers=trusted)

    def get_config(self) -> dict[str, Any]:
        return {
            "signatureWindowSeconds": self._window,
            "requireNonce": self._require_nonce,
            "requireAlg": self._require_alg,
        }

    def set_config(self, patch: Any) -> dict[str, Any]:
        """Update runtime verification policy atomically (AAUTH_PROFILE §5.5)."""
        if not isinstance(patch, dict):
            raise AAuthResourceError("invalid_input", "verification policy must be a JSON object", status_code=400)
        next_window = self._window
        next_nonce = self._require_nonce
        next_alg = self._require_alg
        if "signatureWindowSeconds" in patch:
            raw_w = patch["signatureWindowSeconds"]
            if (
                isinstance(raw_w, bool)
                or not isinstance(raw_w, int)
                or raw_w < MIN_SIGNATURE_WINDOW_SECONDS
                or raw_w > MAX_SIGNATURE_WINDOW_SECONDS
            ):
                raise AAuthResourceError(
                    "invalid_input",
                    f"signatureWindowSeconds must be an integer in [{MIN_SIGNATURE_WINDOW_SECONDS}, {MAX_SIGNATURE_WINDOW_SECONDS}]",
                    status_code=400,
                )
            next_window = raw_w
        if "requireNonce" in patch:
            if not isinstance(patch["requireNonce"], bool):
                raise AAuthResourceError("invalid_input", "requireNonce must be a boolean", status_code=400)
            next_nonce = patch["requireNonce"]
        if "requireAlg" in patch:
            if not isinstance(patch["requireAlg"], bool):
                raise AAuthResourceError("invalid_input", "requireAlg must be a boolean", status_code=400)
            next_alg = patch["requireAlg"]
        self._window = next_window
        self._require_nonce = next_nonce
        self._require_alg = next_alg
        return self.get_config()

    def metadata(self) -> dict[str, Any] | None:
        """Draft 00 `/.well-known/aauth-resource.json` member names + suite extras."""
        if not self.resource_issuer:
            return None
        return {
            "issuer": self.resource_issuer,
            "access_mode": "agent-token",
            "signature_window": self._window,
            "additional_signature_components": ["content-type", "content-digest"],
            "resource": self.resource_issuer,
            "signing_algorithms_supported": [ALLOWED_ALG],
            "signature_schemes_supported": ["jwt"],
        }

    async def _resolve_ap_key(self, iss: str, kid: str) -> dict[str, Any]:
        norm_iss = iss.rstrip("/")
        keys: list[dict[str, Any]] | None = self._trusted.get(norm_iss)
        if keys is None and self._jwks_resolver is not None:
            resolved = self._jwks_resolver(norm_iss, kid)
            if hasattr(resolved, "__await__"):
                resolved = await resolved  # type: ignore[misc]
            keys = resolved  # type: ignore[assignment]
        if keys is None:
            raise AAuthResourceError("issuer_mismatch", f"untrusted Agent Provider issuer: {iss}")
        match = next((k for k in keys if isinstance(k, dict) and k.get("kid") == kid), None)
        if match is None:
            raise AAuthResourceError("unknown_key", f"unknown Agent Provider kid: {kid}")
        return match

    async def _verify_agent_jwt(self, agent_token: str, now_ts: int) -> dict[str, Any]:
        parts = agent_token.split(".")
        if len(parts) != 3 or not all(parts):
            raise AAuthResourceError("invalid_signature", "malformed aa-agent+jwt")
        try:
            header = json.loads(_b64u_decode_strict(parts[0]).decode("utf-8"))
            payload = json.loads(_b64u_decode_strict(parts[1]).decode("utf-8"))
            sig = _b64u_decode_strict(parts[2])
        except Exception as exc:
            raise AAuthResourceError("invalid_signature", "malformed aa-agent+jwt") from exc
        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise AAuthResourceError("invalid_signature", "aa-agent+jwt header and payload must be objects")
        if header.get("alg") != ALLOWED_ALG:
            raise AAuthResourceError(
                "unsupported_algorithm",
                f"aa-agent+jwt alg must be {ALLOWED_ALG}, got {header.get('alg')!r}",
            )
        if header.get("typ") != aauth_signing.AGENT_TOKEN_TYP:
            raise AAuthResourceError(
                "invalid_signature",
                f"aa-agent+jwt typ must be {aauth_signing.AGENT_TOKEN_TYP}",
            )
        if len(sig) != 64:
            raise AAuthResourceError("invalid_signature", "Ed25519 signature must be 64 bytes")

        iss = payload.get("iss")
        kid = header.get("kid")
        if not isinstance(iss, str) or not iss:
            raise AAuthResourceError("issuer_mismatch", "aa-agent+jwt missing iss")
        if not isinstance(kid, str) or not kid:
            raise AAuthResourceError("unknown_key", "aa-agent+jwt missing kid")

        ap_jwk = await self._resolve_ap_key(iss, kid)
        try:
            raw_ap_pub = validate_public_jwk(ap_jwk, require_alg=False)
        except CapabilityError as exc:
            raise AAuthResourceError("invalid_signature", f"invalid AP JWK: {exc}") from exc
        try:
            Ed25519PublicKey.from_public_bytes(raw_ap_pub).verify(
                sig, f"{parts[0]}.{parts[1]}".encode("ascii")
            )
        except InvalidSignature as exc:
            raise AAuthResourceError("invalid_signature", "aa-agent+jwt signature verification failed") from exc

        sub = payload.get("sub")
        if not aauth_signing.is_valid_agent_identifier(sub):
            raise AAuthResourceError("invalid_signature", f"invalid aa-agent+jwt sub: {sub!r}")
        jti = payload.get("jti")
        if not isinstance(jti, str) or not jti.strip():
            raise AAuthResourceError("invalid_signature", "aa-agent+jwt missing jti")
        iat = payload.get("iat")
        exp = payload.get("exp")
        if isinstance(iat, bool) or isinstance(exp, bool) or not isinstance(iat, int) or not isinstance(exp, int):
            raise AAuthResourceError("invalid_signature", "aa-agent+jwt iat/exp must be integers")
        lifetime = exp - iat
        if lifetime <= 0 or lifetime > 86400:
            raise AAuthResourceError("invalid_signature", "aa-agent+jwt lifetime exceeds 24 h")
        if exp <= now_ts:
            raise AAuthResourceError("expired_jwt", "aa-agent+jwt expired")
        if iat > now_ts + self._window:
            raise AAuthResourceError("clock_skew", "aa-agent+jwt iat is in the future")

        cnf = payload.get("cnf")
        cnf_jwk = cnf.get("jwk") if isinstance(cnf, dict) else None
        try:
            validate_public_jwk(cnf_jwk, require_alg=False)
        except CapabilityError as exc:
            raise AAuthResourceError("invalid_signature", f"aa-agent+jwt cnf.jwk invalid: {exc}") from exc

        parent = payload.get("parent_agent")
        if parent is not None:
            if not aauth_signing.is_valid_agent_identifier(parent) or parent == sub:
                raise AAuthResourceError("invalid_signature", "aa-agent+jwt parent_agent invalid")
            parent_local, parent_domain = parent[len("aauth:"):].split("@", 1)
            sub_local, sub_domain = sub[len("aauth:"):].split("@", 1)
            if (
                "+" in parent_local
                or sub_domain != parent_domain
                or not sub_local.startswith(f"{parent_local}+")
                or len(sub_local) <= len(parent_local) + 1
            ):
                raise AAuthResourceError(
                    "invalid_signature",
                    "aa-agent+jwt sub must derive from parent_agent as aauth:<parent-local>+<discriminator>@<parent-domain>",
                )

        return payload

    async def verify_request(
        self,
        *,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> VerifiedAgentIdentity:
        """Verify an inbound HTTP request strictly under AAuth (never accepts Bearer)."""
        norm = {str(k).lower(): str(v) for k, v in headers.items()}
        required = ["@method", "@authority", "@path"]
        if "?" in url:
            required.append("@query")
        required.append("signature-key")
        if body:
            required.append("content-digest")
            if "content-type" in norm:
                required.append("content-type")

        if not (norm.get("signature-key") and norm.get("signature-input") and norm.get("signature")):
            raise AAuthResourceError(
                "invalid_input",
                "AAuth signed request headers (Signature-Key, Signature-Input, Signature) required",
                required_input=required,
            )

        # Bind signed @authority to this resource (RFC 9421 §7.2; AAUTH-14).
        # Agent tokens carry no `aud`, so @authority is the sole resource binding
        # preventing cross-resource replay within the signature window.
        if not self._allowed_authorities:
            raise AAuthResourceError("invalid_signature", "AAuth resource authority is not configured")
        try:
            req_authority = aauth_signing._derive_authority(url)
        except aauth_signing.AAuthSigningError as exc:
            raise AAuthResourceError("invalid_signature", exc.detail) from exc
        if req_authority not in self._allowed_authorities:
            raise AAuthResourceError(
                "invalid_signature",
                f"request @authority {req_authority} does not match this resource",
            )

        try:
            _, sig_key_params = aauth_signing.parse_signature_key(norm["signature-key"])
        except aauth_signing.AAuthSigningError as exc:
            raise AAuthResourceError(exc.code, exc.detail) from exc

        agent_token = str(sig_key_params["jwt"])
        now_ts = int(self._now())
        claims = await self._verify_agent_jwt(agent_token, now_ts)

        try:
            http_res = aauth_signing.verify_http_request(
                method=method,
                url=url,
                headers=headers,
                body=body,
                public_jwk=claims["cnf"]["jwk"],
                now=now_ts,
                window_seconds=self._window,
                require_nonce=self._require_nonce,
                require_alg=self._require_alg,
                require_body_coverage=True,
            )
        except aauth_signing.AAuthSigningError as exc:
            code = exc.code
            if code == "invalid_input" and "alg" in exc.detail:
                code = "unsupported_algorithm"
            req_inp = required if code == "invalid_input" else None
            raise AAuthResourceError(code, exc.detail, required_input=req_inp) from exc

        nonce = http_res["params"].get("nonce")
        if isinstance(nonce, str) and nonce:
            expired_keys = [k for k, exp_at in self._seen_nonces.items() if exp_at <= now_ts]
            for k in expired_keys:
                del self._seen_nonces[k]
            replay_key = f"{claims['sub']}:{nonce}"
            if replay_key in self._seen_nonces:
                raise AAuthResourceError("invalid_signature", "Signature-Input nonce replay detected")
            self._seen_nonces[replay_key] = now_ts + self._window * 2

        return VerifiedAgentIdentity(
            sub=str(claims["sub"]),
            iss=str(claims["iss"]),
            parent_agent=claims.get("parent_agent"),
            jti=str(claims["jti"]),
            cnf_kid=jwk_thumbprint(claims["cnf"]["jwk"]),
            exp=int(claims["exp"]),
            nonce=nonce if isinstance(nonce, str) else None,
            agent_token=agent_token,
        )
