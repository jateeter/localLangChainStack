"""AAuth agent request signing and enrollment client (AAUTH-10, #26).

Implements outbound HTTP request signing for localLangChainStack agents per:
- AAuth Protocol 1.0 draft 00 (§11.3) & Reality Engine AAUTH_PROFILE §5.1
- RFC 9421 (HTTP Message Signatures)
- RFC 9530 (Digest Fields: `Content-Digest` with `sha-256`)
- OpenID Signature Keys 1.0 draft 00 (`Signature-Key: sig=jwt; jwt="<aa-agent+jwt>"`)
- RFC 9864 (`Ed25519` JWS alg / `ed25519` RFC 9421 alg)

Custody rules (AAUTH_PROFILE D3 / D4):
- One Ed25519 keypair per agent instance (not per dispatch).
- Enrollment against the lifecycle Agent Provider (`POST /aauth/token`, AAUTH-07)
  uses lane mTLS (`lane_tls.client_context()`) plus an `aauth-pop+jwt` proof of
  possession bound to the agent's `cnf.jwk`.
- Clones enroll as depth-1 sub-agents (`parent_agent`) with a distinct Ed25519
  keypair (AAUTH-08).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, AsyncGenerator, Mapping, Sequence
from urllib.parse import urlsplit

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    load_pem_private_key,
)

import lane_tls
from capability import (
    ALLOWED_ALG,
    CapabilityError,
    _b64u_decode_strict,
    _b64u_encode,
    jwk_thumbprint,
    public_jwk_from_private,
    validate_public_jwk,
)

AGENT_TOKEN_TYP = "aa-agent+jwt"
POP_TOKEN_TYP = "aauth-pop+jwt"
RFC9421_ED25519_ALG = "ed25519"
DEFAULT_SIGNATURE_LABEL = "sig"
DEFAULT_CLOCK_SKEW_SECONDS = 60
DEFAULT_REFRESH_MARGIN_SECONDS = 60
POP_TTL_SECONDS = 60

_LABEL_RE = re.compile(r"^[a-z*][a-z0-9_.*-]*$")
_COMPACT_JWS_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$")
_SF_TOKEN_RE = re.compile(r"^[A-Za-z*][A-Za-z0-9:!#$%&'*+\-.^_`|~/]*$")
_AGENT_LABEL_SRC = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_AGENT_DOMAIN_RE = re.compile(rf"^{_AGENT_LABEL_SRC}(?:\.{_AGENT_LABEL_SRC})*$")
_AGENT_LOCAL_RE = re.compile(r"^[A-Za-z0-9._-]+(?:\+[A-Za-z0-9._-]+)?$")
_DISCRIMINATOR_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def configured_signature_window_seconds() -> int:
    """Return the configured RFC 9421 signature window in seconds (default 60s).

    Reads `RE_AAUTH_SIGNATURE_WINDOW_SECONDS` so the window is dynamically
    configurable (owner ruling 2026-12-29); fails closed on non-positive values.
    """
    raw = os.getenv("RE_AAUTH_SIGNATURE_WINDOW_SECONDS", "").strip()
    if not raw:
        return DEFAULT_CLOCK_SKEW_SECONDS
    try:
        val = int(raw)
    except ValueError as exc:
        raise AAuthSigningError(
            "invalid_config",
            f"RE_AAUTH_SIGNATURE_WINDOW_SECONDS must be a positive integer, got {raw!r}",
        ) from exc
    if val <= 0:
        raise AAuthSigningError(
            "invalid_config",
            f"RE_AAUTH_SIGNATURE_WINDOW_SECONDS must be positive, got {val}",
        )
    return val


class AAuthSigningError(ValueError):
    """Raised when AAuth signing, verification, or enrollment fails closed."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail or code


def is_valid_agent_identifier(value: Any) -> bool:
    """Validate AAuth draft 00 §5.2 / §11.1.1 agent identifier (`aauth:<local>@<domain>`)."""
    if not isinstance(value, str) or not value.startswith("aauth:"):
        return False
    rest = value[len("aauth:") :]
    at = rest.rfind("@")
    if at <= 0 or at == len(rest) - 1:
        return False
    local = rest[:at]
    domain = rest[at + 1 :]
    if len(local) > 255 or len(domain) > 253:
        return False
    return bool(_AGENT_LOCAL_RE.match(local) and _AGENT_DOMAIN_RE.match(domain))


def compute_content_digest(body: bytes) -> str:
    """Compute an RFC 9530 `Content-Digest` header value (`sha-256=:<base64>:`)."""
    digest = hashlib.sha256(body).digest()
    return f"sha-256=:{base64.b64encode(digest).decode('ascii')}:"


def verify_content_digest(header_value: str | None, body: bytes) -> bool:
    """Verify an RFC 9530 `Content-Digest` header contains a matching `sha-256` member."""
    if not isinstance(header_value, str) or not header_value.strip():
        return False
    expected = base64.b64encode(hashlib.sha256(body).digest()).decode("ascii")
    for part in header_value.split(","):
        item = part.strip()
        if "=" not in item:
            continue
        alg, val = item.split("=", 1)
        if alg.strip().lower() == "sha-256":
            val = val.strip()
            if len(val) >= 2 and val[0] == ":" and val[-1] == ":":
                return val[1:-1] == expected
    return False


def format_signature_key(agent_jwt: str, *, label: str = DEFAULT_SIGNATURE_LABEL) -> str:
    """Format an OpenID Signature Keys 1.0 `Signature-Key` header for the `jwt` scheme."""
    if not _LABEL_RE.match(label):
        raise AAuthSigningError("invalid_signature_label", f"invalid signature label: {label!r}")
    if not isinstance(agent_jwt, str) or not _COMPACT_JWS_RE.match(agent_jwt):
        raise AAuthSigningError("invalid_agent_token", "agent token must be a valid compact JWS")
    return f'{label}=jwt; jwt="{agent_jwt}"'


def _split_sf_outside_quotes(text: str, delimiter: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quotes:
            if ch == "\\":
                buf.append(ch)
                escaped = True
            elif ch == '"':
                buf.append(ch)
                in_quotes = False
            else:
                buf.append(ch)
        else:
            if ch == '"':
                buf.append(ch)
                in_quotes = True
            elif ch == delimiter:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
    if in_quotes or escaped:
        raise AAuthSigningError("invalid_signature", "unterminated quoted string in structured field")
    parts.append("".join(buf))
    return parts


def _unquote_sf_string(raw: str) -> str:
    if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
        raise AAuthSigningError("invalid_signature", f"expected quoted string: {raw!r}")
    out: list[str] = []
    i = 1
    end = len(raw) - 1
    while i < end:
        ch = raw[i]
        if ch == "\\":
            i += 1
            if i >= end:
                raise AAuthSigningError("invalid_signature", "dangling escape in quoted string")
            out.append(raw[i])
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _quote_sf_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def parse_signature_key(
    header_value: str | None,
    *,
    label: str = DEFAULT_SIGNATURE_LABEL,
) -> tuple[str, dict[str, str | bool]]:
    """Parse an OpenID Signature Keys 1.0 `Signature-Key` dictionary member.

    Returns `(scheme, params)` for `label`. Fails closed with `AAuthSigningError`
    using standard `Signature-Error` codes (`invalid_signature`, `unsupported_scheme`).
    """
    if not isinstance(header_value, str) or not header_value.strip():
        raise AAuthSigningError("invalid_signature", "missing Signature-Key header")

    for member in _split_sf_outside_quotes(header_value, ","):
        member = member.strip()
        if not member:
            continue
        eq = member.find("=")
        if eq <= 0:
            raise AAuthSigningError("invalid_signature", "malformed Signature-Key dictionary member")
        key = member[:eq].strip()
        rhs = member[eq + 1 :].strip()
        if key != label:
            continue
        segments = _split_sf_outside_quotes(rhs, ";")
        scheme = segments[0].strip()
        if not scheme or scheme.startswith('"') or not _SF_TOKEN_RE.match(scheme):
            raise AAuthSigningError("invalid_signature", "Signature-Key scheme must be an RFC 8941 Token")
        params: dict[str, str | bool] = {}
        for seg in segments[1:]:
            seg = seg.strip()
            if not seg:
                continue
            if "=" in seg:
                pk, pv = seg.split("=", 1)
                pk = pk.strip()
                pv = pv.strip()
                if pv.startswith('"'):
                    params[pk] = _unquote_sf_string(pv)
                else:
                    params[pk] = pv
            else:
                params[seg] = True
        if scheme != "jwt":
            raise AAuthSigningError("unsupported_scheme", f"unsupported Signature-Key scheme: {scheme}")
        jwt_val = params.get("jwt")
        if not isinstance(jwt_val, str) or not _COMPACT_JWS_RE.match(jwt_val):
            raise AAuthSigningError("invalid_signature", "Signature-Key jwt parameter missing or malformed")
        return scheme, params

    raise AAuthSigningError("invalid_signature", f"Signature-Key missing label {label!r}")


def _derive_authority(url: str) -> str:
    parts = urlsplit(url)
    if not parts.hostname:
        raise AAuthSigningError("invalid_input", f"URL missing host: {url!r}")
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    default_port = 443 if parts.scheme.lower() == "https" else (80 if parts.scheme.lower() == "http" else None)
    if port is not None and port != default_port:
        return f"{host}:{port}"
    return host


def _derive_path(url: str) -> str:
    parts = urlsplit(url)
    return parts.path or "/"


def _derive_query(url: str) -> str:
    parts = urlsplit(url)
    return f"?{parts.query}"


def _normalize_header_map(headers: Mapping[str, str] | Sequence[tuple[str, str]]) -> dict[str, str]:
    items = headers.items() if isinstance(headers, Mapping) else headers
    grouped: dict[str, list[str]] = {}
    for k, v in items:
        lk = str(k).strip().lower()
        collapsed = re.sub(r"[ \t]*\r?\n[ \t]+", " ", str(v)).strip()
        grouped.setdefault(lk, []).append(collapsed)
    return {k: ", ".join(vals) for k, vals in grouped.items()}


def _component_value(
    component: str,
    *,
    method: str,
    url: str,
    norm_headers: dict[str, str],
) -> str:
    if component == "@method":
        return method.upper()
    if component == "@authority":
        return _derive_authority(url)
    if component == "@path":
        return _derive_path(url)
    if component == "@query":
        return _derive_query(url)
    if component.startswith("@"):
        raise AAuthSigningError("invalid_input", f"unsupported derived component: {component!r}")
    if component not in norm_headers:
        raise AAuthSigningError("invalid_input", f"covered header {component!r} missing from request")
    return norm_headers[component]


def build_signature_base(
    *,
    method: str,
    url: str,
    headers: Mapping[str, str] | Sequence[tuple[str, str]],
    components: Sequence[str],
    signature_params: str,
) -> bytes:
    """Build the canonical RFC 9421 §2.5 signature base bytes."""
    norm_headers = _normalize_header_map(headers)
    lines: list[str] = []
    for comp in components:
        val = _component_value(comp, method=method, url=url, norm_headers=norm_headers)
        lines.append(f'"{comp}": {val}')
    lines.append(f'"@signature-params": {signature_params}')
    return "\n".join(lines).encode("utf-8")


def sign_http_request(
    *,
    method: str,
    url: str,
    headers: Mapping[str, str] | None = None,
    body: bytes | str | None = None,
    private_key: Ed25519PrivateKey,
    agent_token: str,
    label: str = DEFAULT_SIGNATURE_LABEL,
    created: int | None = None,
    nonce: str | None = None,
    include_nonce: bool = True,
    include_alg: bool = True,
    extra_components: Sequence[str] = (),
) -> dict[str, str]:
    """Sign an outbound HTTP request under RFC 9421 + RFC 9530 + OpenID Signature Keys 1.0.

    Returns the dictionary of signature headers to attach (`Signature-Key`,
    `Content-Digest` when body is non-empty, `Signature-Input`, `Signature`).
    """
    if not _LABEL_RE.match(label):
        raise AAuthSigningError("invalid_signature_label", f"invalid signature label: {label!r}")

    body_bytes = b"" if body is None else (body.encode("utf-8") if isinstance(body, str) else bytes(body))
    created_ts = int(time.time()) if created is None else int(created)

    sig_key_val = format_signature_key(agent_token, label=label)
    working_headers = dict(headers or {})
    # Replace any pre-existing case-variants of headers we produce
    for drop_lower in ("signature-key", "signature-input", "signature"):
        for existing in [k for k in working_headers if k.lower() == drop_lower]:
            del working_headers[existing]
    working_headers["Signature-Key"] = sig_key_val

    out_headers: dict[str, str] = {"Signature-Key": sig_key_val}

    if body_bytes:
        digest_val = compute_content_digest(body_bytes)
        for existing in [k for k in working_headers if k.lower() == "content-digest"]:
            del working_headers[existing]
        working_headers["Content-Digest"] = digest_val
        out_headers["Content-Digest"] = digest_val

    norm_headers = _normalize_header_map(working_headers)
    parts = urlsplit(url)
    components: list[str] = ["@method", "@authority", "@path"]
    if parts.query or "?" in url:
        components.append("@query")
    components.append("signature-key")
    if body_bytes:
        components.append("content-digest")
    if "content-type" in norm_headers:
        components.append("content-type")
    for extra in extra_components:
        comp = str(extra).strip().lower()
        if comp and comp not in components:
            components.append(comp)

    comp_list = " ".join(f'"{c}"' for c in components)
    params_parts = [f"({comp_list})", f"created={created_ts}"]
    if include_nonce:
        resolved_nonce = nonce if nonce is not None else secrets.token_urlsafe(24)
        if not resolved_nonce:
            raise AAuthSigningError("invalid_input", "nonce must be non-empty")
        params_parts.append(f"nonce={_quote_sf_string(resolved_nonce)}")
    if include_alg:
        params_parts.append(f'alg="{RFC9421_ED25519_ALG}"')
    signature_params = ";".join(params_parts)

    sig_base = build_signature_base(
        method=method,
        url=url,
        headers=working_headers,
        components=components,
        signature_params=signature_params,
    )
    raw_sig = private_key.sign(sig_base)
    sig_b64 = base64.b64encode(raw_sig).decode("ascii")

    out_headers["Signature-Input"] = f"{label}={signature_params}"
    out_headers["Signature"] = f"{label}=:{sig_b64}:"
    return out_headers


def _parse_signature_input(
    header_value: str | None,
    *,
    label: str = DEFAULT_SIGNATURE_LABEL,
) -> tuple[list[str], dict[str, Any], str]:
    if not isinstance(header_value, str) or not header_value.strip():
        raise AAuthSigningError("invalid_input", "missing Signature-Input header")

    for member in _split_sf_outside_quotes(header_value, ","):
        member = member.strip()
        if not member:
            continue
        eq = member.find("=")
        if eq <= 0:
            raise AAuthSigningError("invalid_input", "malformed Signature-Input member")
        key = member[:eq].strip()
        rhs = member[eq + 1 :].strip()
        if key != label:
            continue
        if not rhs.startswith("("):
            raise AAuthSigningError("invalid_input", "Signature-Input value must start with inner list")
        close = rhs.find(")")
        if close < 0:
            raise AAuthSigningError("invalid_input", "unterminated Signature-Input inner list")
        inner = rhs[1:close].strip()
        components: list[str] = []
        if inner:
            for token in inner.split():
                components.append(_unquote_sf_string(token))
        params_raw = rhs[close + 1 :]
        params: dict[str, Any] = {}
        for seg in _split_sf_outside_quotes(params_raw, ";"):
            seg = seg.strip()
            if not seg:
                continue
            if "=" not in seg:
                params[seg] = True
                continue
            pk, pv = seg.split("=", 1)
            pk = pk.strip()
            pv = pv.strip()
            if pv.startswith('"'):
                params[pk] = _unquote_sf_string(pv)
            elif re.match(r"^-?\d+$", pv):
                params[pk] = int(pv)
            else:
                params[pk] = pv
        return components, params, rhs

    raise AAuthSigningError("invalid_input", f"Signature-Input missing label {label!r}")


def _parse_signature_bytes(
    header_value: str | None,
    *,
    label: str = DEFAULT_SIGNATURE_LABEL,
) -> bytes:
    if not isinstance(header_value, str) or not header_value.strip():
        raise AAuthSigningError("invalid_signature", "missing Signature header")
    for member in _split_sf_outside_quotes(header_value, ","):
        member = member.strip()
        if not member:
            continue
        eq = member.find("=")
        if eq <= 0:
            raise AAuthSigningError("invalid_signature", "malformed Signature member")
        key = member[:eq].strip()
        rhs = member[eq + 1 :].strip()
        if key != label:
            continue
        if len(rhs) < 2 or rhs[0] != ":" or rhs[-1] != ":":
            raise AAuthSigningError("invalid_signature", "Signature value must be an RFC 8941 byte sequence")
        try:
            return base64.b64decode(rhs[1:-1], validate=True)
        except Exception as exc:
            raise AAuthSigningError("invalid_signature", "Signature byte sequence invalid base64") from exc
    raise AAuthSigningError("invalid_signature", f"Signature missing label {label!r}")


def verify_http_request(
    *,
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | str | None = None,
    public_jwk: dict[str, Any],
    label: str = DEFAULT_SIGNATURE_LABEL,
    now: int | None = None,
    window_seconds: int | None = None,
    require_nonce: bool = False,
    require_alg: bool = False,
    require_body_coverage: bool = True,
    required_components: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify an RFC 9421 + Signature-Key (`jwt`) signed HTTP request with an Ed25519 public JWK.

    Returns parsed verification metadata (`components`, `params`, `agent_token`)
    or raises `AAuthSigningError` with a `Signature-Error` code (`invalid_input`,
    `invalid_signature`, `unsupported_scheme`, `clock_skew`).
    """
    try:
        raw_pub = validate_public_jwk(public_jwk, require_alg=False)
    except CapabilityError as exc:
        raise AAuthSigningError("invalid_signature", str(exc)) from exc
    pub_key = Ed25519PublicKey.from_public_bytes(raw_pub)

    norm_headers = _normalize_header_map(headers)
    _, sig_key_params = parse_signature_key(norm_headers.get("signature-key"), label=label)
    components, params, signature_params = _parse_signature_input(
        norm_headers.get("signature-input"), label=label
    )
    raw_sig = _parse_signature_bytes(norm_headers.get("signature"), label=label)
    if len(raw_sig) != 64:
        raise AAuthSigningError("invalid_signature", "Ed25519 signature must be 64 bytes")

    comp_set = set(components)
    if len(comp_set) != len(components):
        raise AAuthSigningError("invalid_input", "duplicate covered components in Signature-Input")

    must_cover = {"@method", "@authority", "@path", "signature-key"}
    parts = urlsplit(url)
    if parts.query:
        must_cover.add("@query")
    body_bytes = b"" if body is None else (body.encode("utf-8") if isinstance(body, str) else bytes(body))
    if body_bytes and require_body_coverage:
        must_cover.add("content-digest")
        if "content-type" in norm_headers:
            must_cover.add("content-type")
    for extra in required_components:
        must_cover.add(str(extra).strip().lower())

    missing = sorted(must_cover - comp_set)
    if missing:
        raise AAuthSigningError("invalid_input", f"missing required covered components: {', '.join(missing)}")

    created = params.get("created")
    if not isinstance(created, int) or isinstance(created, bool):
        raise AAuthSigningError("invalid_input", "Signature-Input missing integer created parameter")

    alg = params.get("alg")
    if require_alg and alg != RFC9421_ED25519_ALG:
        raise AAuthSigningError("invalid_input", f"Signature-Input alg must be {RFC9421_ED25519_ALG!r}")
    if alg is not None and alg != RFC9421_ED25519_ALG:
        raise AAuthSigningError("invalid_input", f"unsupported Signature-Input alg: {alg!r}")

    nonce = params.get("nonce")
    if require_nonce and (not isinstance(nonce, str) or not nonce):
        raise AAuthSigningError("invalid_input", "Signature-Input missing required nonce parameter")

    effective_window = (
        configured_signature_window_seconds()
        if window_seconds is None
        else int(window_seconds)
    )
    now_ts = int(time.time()) if now is None else int(now)
    if created > now_ts + effective_window:
        raise AAuthSigningError("clock_skew", "Signature-Input created timestamp is ahead of verifier clock")
    if (now_ts - created) > effective_window:
        raise AAuthSigningError("invalid_signature", "Signature-Input created timestamp is outside window")

    if body_bytes and ("content-digest" in comp_set or "content-digest" in norm_headers):
        if not verify_content_digest(norm_headers.get("content-digest"), body_bytes):
            raise AAuthSigningError("invalid_signature", "Content-Digest does not match request body")

    sig_base = build_signature_base(
        method=method,
        url=url,
        headers=headers,
        components=components,
        signature_params=signature_params,
    )
    try:
        pub_key.verify(raw_sig, sig_base)
    except InvalidSignature as exc:
        raise AAuthSigningError("invalid_signature", "HTTP message signature verification failed") from exc

    return {
        "components": components,
        "params": params,
        "agent_token": sig_key_params["jwt"],
    }


def build_pop_jwt(
    private_key: Ed25519PrivateKey,
    *,
    agent: str,
    token_endpoint: str,
    now: int | None = None,
    jti: str | None = None,
) -> str:
    """Build an `aauth-pop+jwt` proof-of-possession JWT for `POST /aauth/token` (AAUTH-07)."""
    if not isinstance(agent, str) or not agent.strip():
        raise AAuthSigningError("invalid_input", "agent identifier required for PoP")
    if not isinstance(token_endpoint, str) or not token_endpoint.startswith("https://"):
        raise AAuthSigningError("invalid_input", "token_endpoint must be an https:// URL")
    pub_jwk = public_jwk_from_private(private_key)
    iat = int(time.time()) if now is None else int(now)
    header = {"alg": ALLOWED_ALG, "typ": POP_TOKEN_TYP, "kid": pub_jwk["kid"]}
    payload = {
        "iss": agent.strip(),
        "sub": agent.strip(),
        "aud": token_endpoint.rstrip("/"),
        "iat": iat,
        "exp": iat + POP_TTL_SECONDS,
        "jti": jti or str(uuid.uuid4()),
    }
    h_b64 = _b64u_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig_b64 = _b64u_encode(private_key.sign(f"{h_b64}.{p_b64}".encode("ascii")))
    return f"{h_b64}.{p_b64}.{sig_b64}"


def inspect_agent_token_binding(agent_token: str, expected_jwk: dict[str, Any]) -> dict[str, Any]:
    """Decode and validate an `aa-agent+jwt` token's structure and `cnf.jwk` binding."""
    parts = agent_token.split(".")
    if len(parts) != 3 or not all(parts):
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt must have 3 compact JWS segments")
    try:
        header = json.loads(_b64u_decode_strict(parts[0]).decode("utf-8"))
        payload = json.loads(_b64u_decode_strict(parts[1]).decode("utf-8"))
    except Exception as exc:
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt header or payload invalid JSON") from exc
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt header and payload must be JSON objects")
    if header.get("alg") != ALLOWED_ALG or header.get("typ") != AGENT_TOKEN_TYP:
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt must use alg=Ed25519 and typ=aa-agent+jwt")
    cnf_jwk = (payload.get("cnf") or {}).get("jwk") if isinstance(payload.get("cnf"), dict) else None
    try:
        actual_thumb = jwk_thumbprint(cnf_jwk)  # type: ignore[arg-type]
        expected_thumb = jwk_thumbprint(expected_jwk)
    except CapabilityError as exc:
        raise AAuthSigningError("invalid_agent_token", f"aa-agent+jwt cnf.jwk invalid: {exc}") from exc
    if actual_thumb != expected_thumb:
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt cnf.jwk does not match agent signing key")
    exp = payload.get("exp")
    iat = payload.get("iat")
    if not isinstance(exp, int) or not isinstance(iat, int) or exp <= iat or (exp - iat) > 86400:
        raise AAuthSigningError("invalid_agent_token", "aa-agent+jwt has invalid iat/exp bounds")
    sub = payload.get("sub")
    if not is_valid_agent_identifier(sub):
        raise AAuthSigningError("invalid_agent_token", f"aa-agent+jwt sub invalid: {sub!r}")
    return payload


def load_or_create_instance_key(key_path: str | os.PathLike[str] | None = None) -> Ed25519PrivateKey:
    """Load an existing Ed25519 PEM private key or create one with `0600` permissions (D3)."""
    if key_path is None:
        return Ed25519PrivateKey.generate()
    path = Path(key_path)
    if path.is_file():
        loaded = load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise AAuthSigningError("invalid_key", f"{path} is not an Ed25519 private key")
        return loaded
    key = Ed25519PrivateKey.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    pem = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, pem)
    finally:
        os.close(fd)
    return key


@dataclass
class EnrolledToken:
    token: str
    sub: str
    iss: str
    exp: int
    parent_agent: str | None = None


class AgentEnrollmentClient:
    """Enrolls an agent instance (or depth-1 clone sub-agent) against `POST /aauth/token` over lane mTLS."""

    def __init__(
        self,
        *,
        token_endpoint: str,
        client_kwargs: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        now_fn=None,
    ) -> None:
        if not isinstance(token_endpoint, str) or not token_endpoint.startswith("https://"):
            raise AAuthSigningError("invalid_input", "AAuth token_endpoint must use https://")
        self.token_endpoint = token_endpoint.rstrip("/")
        self.client_kwargs = (
            dict(client_kwargs)
            if client_kwargs is not None
            else ({"verify": lane_tls.client_context()} if lane_tls.enabled() else {})
        )
        self.transport = transport
        self._now = now_fn or (lambda: int(time.time()))

    async def enroll(
        self,
        *,
        agent: str,
        private_key: Ed25519PrivateKey,
        ttl: int | None = None,
        parent_agent_token: str | None = None,
    ) -> EnrolledToken:
        pub_jwk = public_jwk_from_private(private_key)
        pop = build_pop_jwt(
            private_key,
            agent=agent,
            token_endpoint=self.token_endpoint,
            now=int(self._now()),
        )
        body: dict[str, Any] = {
            "agent": agent,
            "cnf": {"jwk": pub_jwk},
            "pop": pop,
        }
        if ttl is not None:
            body["ttl"] = int(ttl)
        if parent_agent_token is not None:
            body["parent_agent"] = parent_agent_token

        opts = dict(self.client_kwargs)
        if self.transport is not None:
            opts["transport"] = self.transport
        async with httpx.AsyncClient(**opts) as client:
            resp = await client.post(self.token_endpoint, json=body, timeout=15.0)
            if resp.status_code != 200:
                raise AAuthSigningError(
                    "enrollment_failed",
                    f"Agent Provider returned HTTP {resp.status_code}: {resp.text[:200]}",
                )
            data = resp.json()

        raw_token = data.get("agent_token") or data.get("token")
        if not isinstance(raw_token, str) or not raw_token:
            raise AAuthSigningError("enrollment_failed", "Agent Provider response missing agent_token")
        claims = inspect_agent_token_binding(raw_token, pub_jwk)
        return EnrolledToken(
            token=raw_token,
            sub=str(claims["sub"]),
            iss=str(claims.get("iss") or ""),
            exp=int(claims["exp"]),
            parent_agent=claims.get("parent_agent"),
        )


class AgentSigner(httpx.Auth):
    """Per-instance AAuth RFC 9421 request signer and `httpx.Auth` flow (D3/D4, AAUTH-10).

    Attaching an `AgentSigner` as `auth=signer` on `httpx.AsyncClient` signs every
    outbound request with `Signature-Key` (`jwt`), `Content-Digest` (when body is
    present), `Signature-Input` (covering `@method`, `@authority`, `@path`,
    `@query` when present, `signature-key`, `content-digest` when body present,
    and `content-type` when present, with `created`, `nonce`, `alg="ed25519"`),
    and `Signature`. Never emits `Authorization: Bearer`.
    """

    requires_request_body = True

    def __init__(
        self,
        *,
        private_key: Ed25519PrivateKey,
        agent: str | None = None,
        agent_token: str | None = None,
        enrollment_client: AgentEnrollmentClient | None = None,
        ttl: int | None = None,
        parent_agent_token: str | None = None,
        refresh_margin_seconds: int = DEFAULT_REFRESH_MARGIN_SECONDS,
        label: str = DEFAULT_SIGNATURE_LABEL,
        now_fn=None,
    ) -> None:
        self.private_key = private_key
        self.public_jwk = public_jwk_from_private(private_key)
        self.agent = agent
        self.enrollment_client = enrollment_client
        self.ttl = ttl
        self.parent_agent_token = parent_agent_token
        self.refresh_margin_seconds = int(refresh_margin_seconds)
        self.label = label
        self._now = now_fn or (lambda: int(time.time()))
        self._enrolled: EnrolledToken | None = None
        if agent_token is not None:
            claims = inspect_agent_token_binding(agent_token, self.public_jwk)
            self._enrolled = EnrolledToken(
                token=agent_token,
                sub=str(claims["sub"]),
                iss=str(claims.get("iss") or ""),
                exp=int(claims["exp"]),
                parent_agent=claims.get("parent_agent"),
            )
            if self.agent is None:
                self.agent = self._enrolled.sub
        elif enrollment_client is None or not agent:
            raise AAuthSigningError(
                "signer_unconfigured",
                "AgentSigner requires either agent_token or (agent + enrollment_client)",
            )

    @classmethod
    def from_env(cls) -> "AgentSigner | None":
        """Build an instance-level `AgentSigner` from `RE_AAUTH_*` environment variables."""
        agent_token = os.getenv("RE_AAUTH_AGENT_TOKEN", "").strip() or None
        token_endpoint = (
            os.getenv("RE_AAUTH_TOKEN_ENDPOINT", "").strip()
            or os.getenv("AAUTH_TOKEN_ENDPOINT", "").strip()
            or None
        )
        agent_id = os.getenv("RE_AAUTH_AGENT_ID", "").strip() or None
        if not agent_token and not (token_endpoint and agent_id):
            return None
        key_file = os.getenv("RE_AAUTH_AGENT_KEY_FILE", "").strip() or None
        private_key = load_or_create_instance_key(key_file)
        enrollment = AgentEnrollmentClient(token_endpoint=token_endpoint) if token_endpoint else None
        return cls(
            private_key=private_key,
            agent=agent_id,
            agent_token=agent_token,
            enrollment_client=enrollment,
        )

    def _token_fresh(self) -> bool:
        if self._enrolled is None:
            return False
        now = int(self._now())
        return (self._enrolled.exp - now) > self.refresh_margin_seconds

    async def ensure_token(self) -> str:
        if self._token_fresh():
            assert self._enrolled is not None
            return self._enrolled.token
        if self.enrollment_client is None or not self.agent:
            if self._enrolled is not None and self._enrolled.exp > int(self._now()):
                return self._enrolled.token
            raise AAuthSigningError("agent_token_expired", "agent token expired and no enrollment client configured")
        self._enrolled = await self.enrollment_client.enroll(
            agent=self.agent,
            private_key=self.private_key,
            ttl=self.ttl,
            parent_agent_token=self.parent_agent_token,
        )
        return self._enrolled.token

    def sign_headers(
        self,
        *,
        method: str,
        url: str,
        headers: Mapping[str, str] | None = None,
        body: bytes | str | None = None,
        token: str,
        nonce: str | None = None,
    ) -> dict[str, str]:
        return sign_http_request(
            method=method,
            url=url,
            headers=headers,
            body=body,
            private_key=self.private_key,
            agent_token=token,
            label=self.label,
            created=int(self._now()),
            nonce=nonce,
            include_nonce=True,
            include_alg=True,
        )

    def _apply_to_request(self, request: httpx.Request, token: str) -> None:
        # Remove any stale Authorization: Bearer header so outbound calls use AAuth only.
        if "authorization" in request.headers and request.headers["authorization"].startswith("Bearer "):
            del request.headers["authorization"]
        body = request.content
        signed = self.sign_headers(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers.items()),
            body=body,
            token=token,
        )
        for key, value in signed.items():
            request.headers[key] = value

    def sync_auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        if self._enrolled is None or self._enrolled.exp <= int(self._now()):
            raise AAuthSigningError("agent_token_expired", "sync_auth_flow requires a valid pre-enrolled agent token")
        self._apply_to_request(request, self._enrolled.token)
        yield request

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        token = await self.ensure_token()
        self._apply_to_request(request, token)
        yield request

    async def spawn_sub_agent(
        self,
        *,
        discriminator: str,
        ttl: int | None = None,
    ) -> "AgentSigner":
        """Create a depth-1 clone sub-agent signer derived from the parent's `sub` (D4, AAUTH-08).

        Derives `aauth:<parent-local>+<discriminator>@<parent-domain>` per AAuth
        draft 00 §5.2 with its own distinct Ed25519 keypair, refusing depth-2
        nesting or malformed discriminators fail-closed.
        """
        if self.enrollment_client is None:
            raise AAuthSigningError("enrollment_required", "spawn_sub_agent requires an enrollment_client")
        if not isinstance(discriminator, str) or not _DISCRIMINATOR_RE.match(discriminator):
            raise AAuthSigningError(
                "invalid_input",
                f"sub-agent discriminator must match [A-Za-z0-9._-]+: {discriminator!r}",
            )
        parent_token = await self.ensure_token()
        assert self._enrolled is not None
        if self._enrolled.parent_agent is not None:
            raise AAuthSigningError(
                "sub_agent_depth_exceeded",
                "sub-agent depth exceeds maximum of 1",
            )
        parent_sub = self._enrolled.sub
        rest = parent_sub[len("aauth:") :]
        parent_local, parent_domain = rest.rsplit("@", 1)
        if "+" in parent_local:
            raise AAuthSigningError(
                "sub_agent_depth_exceeded",
                "parent agent identifier already carries a sub-agent discriminator",
            )
        child_local = f"{parent_local}+{discriminator}"
        if len(child_local) > 255:
            raise AAuthSigningError("invalid_input", "derived sub-agent local part exceeds 255 characters")
        clone_agent = f"aauth:{child_local}@{parent_domain}"

        child_key = Ed25519PrivateKey.generate()
        child_enrolled = await self.enrollment_client.enroll(
            agent=clone_agent,
            private_key=child_key,
            ttl=ttl,
            parent_agent_token=parent_token,
        )
        return AgentSigner(
            private_key=child_key,
            agent=child_enrolled.sub,
            agent_token=child_enrolled.token,
            enrollment_client=self.enrollment_client,
            ttl=ttl,
            parent_agent_token=parent_token,
            refresh_margin_seconds=self.refresh_margin_seconds,
            label=self.label,
            now_fn=self._now,
        )
