"""Container healthcheck: GET /healthz over the lane's mTLS when RE_TLS_CERT is set."""

from __future__ import annotations

import sys
import urllib.request

import lane_tls


def main(port: int = 8090) -> int:
    on = lane_tls.enabled()
    scheme = "https" if on else "http"
    url = f"{scheme}://localhost:{port}/healthz"
    ctx = lane_tls.client_context() if on else None
    try:
        with urllib.request.urlopen(url, timeout=5, context=ctx) as resp:
            return 0 if 200 <= resp.status < 300 else 1
    except Exception as exc:  # noqa: BLE001 — any failure is unhealthy
        print(f"healthcheck: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8090))
