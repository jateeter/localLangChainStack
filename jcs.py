"""RFC 8785 JSON Canonicalization Scheme (JCS) shared by app, tools, and mcp_acs."""
from __future__ import annotations

import json
import math
from typing import Any


def _jcs_number(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"JCS does not permit non-finite numbers: {value!r}")
    if value == 0.0:
        return "0"
    if value.is_integer() and abs(value) < (1 << 53):
        return str(int(value))
    text = repr(value)
    if "e" in text or "E" in text:
        mantissa, exp = text.lower().split("e", 1)
        exp_num = int(exp)
        sign = "+" if exp_num >= 0 else "-"
        return f"{mantissa}e{sign}{abs(exp_num)}"
    return text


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
