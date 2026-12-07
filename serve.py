"""Run localLangChainStack: plain HTTP, or TLS 1.3 with mTLS when RE_TLS_CERT is set."""

from __future__ import annotations

import argparse

import uvicorn

import lane_tls


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--reload", action="store_true", help="development: reload on source change")
    args = parser.parse_args(argv)
    kwargs: dict = {}
    if lane_tls.enabled():
        lane_tls.server_context()  # fail closed at startup if material is missing
        kwargs["ssl_context_factory"] = lane_tls.uvicorn_context_factory
    uvicorn.run("app:app", host=args.host, port=args.port, reload=args.reload, **kwargs)


if __name__ == "__main__":
    main()
