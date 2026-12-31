"""RFC 8785 JSON Canonicalization Scheme (JCS) shared by app, tools, and mcp_acs."""
from __future__ import annotations

from decimal import Decimal
import json
import math
from typing import Any


def _es6_number(value: float) -> str:
    """ECMAScript Number::toString (RFC 8785 3.2.2.3) from repr's shortest round-trip digits."""
    if not math.isfinite(value):
        raise ValueError(f"JCS does not permit non-finite numbers: {value!r}")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    raw = "".join(map(str, digit_tuple))
    digits = raw.rstrip("0")
    exponent += len(raw) - len(digits)
    k = len(digits)
    n = exponent + k
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        out = digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))
    return sign + out


def _jcs_number(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        # Python ints beyond 2^53 serialize verbatim; JS/Guardian payloads never emit them.
        return str(value)
    return _es6_number(value)


def jcs_dumps(value: Any) -> str:
    """Serialize any JSON-compatible value according to RFC 8785 (JCS)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _jcs_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, list):
        return "[" + ",".join(jcs_dumps(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        parts = [f"{json.dumps(str(k), ensure_ascii=False, allow_nan=False)}:{jcs_dumps(v)}" for k, v in items]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for JCS serialization: {type(value).__name__}")


def jcs_bytes(value: Any) -> bytes:
    """Encode a JSON-compatible value as UTF-8 RFC 8785 (JCS) bytes."""
    return jcs_dumps(value).encode("utf-8")
