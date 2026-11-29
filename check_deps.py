"""The dependency and licence check for the release (#2, A14).

Run in the image, against the resolved tree that ships, not `requirements.txt`:

    python check_deps.py --bom /app/bom/python-licences.json

It fails (exit 1) when:
- a refused package is installed: the LangGraph Agent Server (`langgraph-api`,
  Elastic-2.0, licence key, online check), its CLI and runtimes, or a sunset
  LangChain package;
- a package's licence is restrictive (Elastic, SSPL, BUSL, GPL family, Commons
  Clause, PolyForm, proprietary) or names no licence on the allowed list.

It writes the licence inventory of every installed distribution, for the
release bill of materials. The Dockerfile runs it, so an image that fails it
is never built.
"""

import argparse
import importlib.metadata as md
import json
import re
import sys

# The Agent Server path was ruled out (owner, 2026-11-23), and only maintained
# LangChain packages are used (CLAUDE.md, "Rules That Bite").
REFUSED_PACKAGES = {
    "langgraph-api": "the LangGraph Agent Server (Elastic-2.0, licence key, online check)",
    "langgraph-cli": "the LangGraph Agent Server CLI",
    "langgraph-runtime-inmem": "a LangGraph Agent Server runtime",
    "langgraph-runtime-postgres": "a LangGraph Agent Server runtime",
    "langchain-community": "sunset: unmaintained community integrations",
    "langchain-experimental": "sunset: unmaintained experimental package",
    "langserve": "sunset: replaced by the Agent Server",
}

RESTRICTIVE = re.compile(
    r"elastic|sspl|server side public|busl|business source|gpl|commons clause|polyform|proprietary",
    re.IGNORECASE,
)
# Permissive licences, and MPL-2.0 (file-level copyleft; shipped unmodified).
ALLOWED = re.compile(
    r"\bmit\b|\bbsd\b|bsd-[23]-clause|apache|\bisc\b|isc license|psf|python software foundation"
    r"|mpl-2\.0|mozilla public license 2\.0",
    re.IGNORECASE,
)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def licence_of(metadata) -> tuple[str, str]:
    """The licence a distribution declares, and where it was read from."""
    expression = (metadata.get("License-Expression") or "").strip()
    if expression:
        return expression, "License-Expression"
    # Some packages put the whole licence text here; the first line names it.
    field = (metadata.get("License") or "").strip()
    if field:
        return field.splitlines()[0][:120], "License"
    classifiers = [
        c.split("::")[-1].strip() for c in (metadata.get_all("Classifier") or []) if c.startswith("License ::")
    ]
    if classifiers:
        return " OR ".join(classifiers), "Classifier"
    return "", "none"


def inventory(distributions=None) -> list[dict]:
    rows = []
    for dist in distributions if distributions is not None else md.distributions():
        metadata = dist.metadata
        licence, source = licence_of(metadata)
        rows.append({"name": metadata["Name"], "version": metadata["Version"], "licence": licence, "source": source})
    return sorted(rows, key=lambda r: normalize(r["name"]))


def problems(rows: list[dict]) -> list[str]:
    found = []
    for row in rows:
        name = normalize(row["name"])
        if name in REFUSED_PACKAGES:
            found.append(f"{row['name']} {row['version']}: refused, {REFUSED_PACKAGES[name]}")
        elif RESTRICTIVE.search(row["licence"]):
            found.append(f"{row['name']} {row['version']}: restrictive licence {row['licence']!r}")
        elif not ALLOWED.search(row["licence"]):
            found.append(f"{row['name']} {row['version']}: licence not on the allowed list {row['licence']!r}")
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bom", help="write the licence inventory to this JSON file")
    args = parser.parse_args(argv)
    rows = inventory()
    if args.bom:
        with open(args.bom, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")
    for row in rows:
        print(f"{row['name']:32} {row['version']:14} {row['licence']}")
    found = problems(rows)
    for problem in found:
        print(f"FAIL {problem}", file=sys.stderr)
    print(f"{len(rows)} distributions, {len(found)} problems", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
