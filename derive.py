"""A clone's agent behavior, derived from the clone's own machine (RealityEngine_CI#841).

A workflow step runs on a clone of a template machine, and its agent is
derived from that clone, as localOpenClawStack's per-clone agent is a copy of
its template machine's agent (localOpenClawStack#91). Manager's instantiation
component reads the clone from its engine (`GET /api/machines/:cloneId`) and
passes it on `POST /assistants`. This module derives the runtime-neutral
behavior (RealityEngine_Machines `schemas/agent-behavior.schema.json`) the
assistant runs.

It is a port of localOpenClawStack `machine-behaviors/oc_agent_template.py`
`derive_behavior`, with the helpers it takes from `derive_agents.py` and
`document_binding.py` (localOpenClawStack 4e83e80), so the derivation moves
here as OpenClaw is sunset (owner, 2026-12-24). It differs in two ways:
- it takes the machine as the engine serves it, not a corpus file, so a
  clone's regions are the ones moved into its block, and the behavior's
  write-back is the clone's own input quarter;
- `provenance.deriver` names this module.

The document-workflow binding reads the IFRS document catalog, runbook
resolution and templates from the corpus at `corpus_root`
(`RE_MACHINES_ROOT`). A machine with a document-workflow duty and no corpus
to bind it against is refused, never bound blind.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

PORTED_FROM = "localOpenClawStack/machine-behaviors/oc_agent_template.py@4e83e80"
DEFAULT_TTL_MS = 300000

_ANALYST_MODE = "advise"
AGENT_ID_MAX = 64
_AGENT_ID_HASH = 8
_AGENT_ID_PREFIX = AGENT_ID_MAX - _AGENT_ID_HASH - 1

DOCUMENT_OPERATIONS = [
    "inspect-current-head", "assess-document-impact", "resolve-owned-assessment",
    "request-authentic-evidence", "submit-contribution", "resolve-owned-contribution",
    "calculate-reviewed-controls", "create-draft-for-owned-type", "revise-owned-draft",
    "reconcile-and-invalidate", "request-independent-review",
]
DOCUMENT_FORBIDDEN = [
    "approve-own-or-other-draft", "forge-issuer-evidence", "post-journal", "file-report",
    "publish", "release-financial-statements",
]


class DerivationError(ValueError):
    """The machine cannot be given an agent behavior."""


def as_object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def primary_domain(metadata: dict[str, Any]) -> str:
    tagging = as_object(metadata.get("tagging"))
    return str(tagging.get("primaryDomain") or metadata.get("category")
               or metadata.get("domain") or "missing")


def machine_code(metadata: dict[str, Any], stem: str) -> str:
    trig = as_object(metadata.get("triggerConfig"))
    if trig.get("processId"):
        return str(trig["processId"]).lower()
    match = re.match(r"([A-Za-z]+[-_]?\d+)", stem)
    return (match.group(1) if match else stem).replace("_", "-").lower()


def _output_index(matches: list[Any]) -> int:
    for idx, value in enumerate(matches):
        if value:
            return idx
    return 0


def _action_for_sequence(machine: dict[str, Any], sequence_id: str) -> str:
    for seq in as_list(machine.get("sequences")):
        seq = as_object(seq)
        if seq.get("id") != sequence_id:
            continue
        for vec in as_list(seq.get("events")):
            for out in as_list(as_object(vec).get("outputEvents")):
                action = as_object(as_object(out).get("metadata")).get("action")
                if action:
                    return str(action)
    return ""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def agent_id_for(name: str, machine_id: str) -> str:
    slug = _slug(name)
    if len(slug) <= AGENT_ID_MAX:
        return slug
    digest = hashlib.sha256(machine_id.encode("utf-8")).hexdigest()[:_AGENT_ID_HASH]
    return f"{slug[:_AGENT_ID_PREFIX].rstrip('-')}-{digest}"


def _split_anchors(spec: str) -> dict[str, str]:
    out = {"low": "", "mid": "", "high": ""}
    if not spec:
        return out
    parts = re.split(r"(0\.0=|0\.5=|1\.0=)", spec)
    bucket = {"0.0=": "low", "0.5=": "mid", "1.0=": "high"}
    i = 1
    while i < len(parts):
        marker = parts[i]
        if marker in bucket:
            text = parts[i + 1] if i + 1 < len(parts) else ""
            out[bucket[marker]] = text.strip().strip(",").strip()
            i += 2
        else:
            i += 1
    return out


_ORDINAL_RE = re.compile(r"\b0\s*=.*?\b1\s*=", re.S)


def _axis_value_type(key: str, text: str) -> tuple[str, str]:
    blob = f"{key} {text}".lower()
    if "ordinal" in blob or _ORDINAL_RE.search(blob):
        return "ordinal", "machine-native-ordinal"
    if key.lower().endswith("count") or re.search(r"\b(count|number of|tally|samples?)\b", blob):
        return "count", "machine-native-count"
    return "scalar", "scalar-0-1"


_POSITIONAL = re.compile(r"(_input_\d+$|-input-\d+$|\binput \d+$|^reserved_\d+$)", re.I)


def _canonical_axis(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")).lower()


def _all_positional(names: list[str]) -> bool:
    return bool(names) and all(_POSITIONAL.search(n or "") for n in names)


def _input_axes(metadata: dict[str, Any], length: int) -> tuple[list[dict[str, Any]], str]:
    """One reasoning axis per input position; `openClawProjection.semantics` first (as the source)."""
    norm = as_object(metadata.get("sensorNormalization"))
    keys = list(norm.keys())
    projection = as_object(metadata.get("openClawProjection"))
    declared = [str(s) for s in as_list(projection.get("semantics"))]
    sem_names = [str(s) for s in as_list(metadata.get("inputSemantics"))]
    better_exists = (
        (len(keys) == length and not _all_positional(keys))
        or (len(sem_names) == length and not _all_positional(sem_names))
    )
    if len(declared) == length and not (_all_positional(declared) and better_exists):
        anchors = [_split_anchors(str(norm[keys[i]])) if len(keys) == length
                   else {"low": "", "mid": "", "high": ""}
                   for i in range(length)]
        axes = [{"index": i, "key": _canonical_axis(declared[i]) or f"input_{i}",
                 "anchors": anchors[i]} for i in range(length)]
        return axes, "openClawProjection"
    if len(keys) == length:
        axes = [{"index": i, "key": keys[i], "anchors": _split_anchors(str(norm[keys[i]]))}
                for i in range(length)]
        return axes, "sensorNormalization"
    if len(sem_names) == length:
        axes = [{"index": i, "key": _canonical_axis(sem_names[i]) or f"input_{i}",
                 "anchors": {"low": "", "mid": "", "high": ""}} for i in range(length)]
        return axes, "inputSemantics"
    axes = [{"index": i, "key": f"input_{i}", "anchors": {"low": "", "mid": "", "high": ""}}
            for i in range(length)]
    return axes, "positional-fallback"


def _sequence_catalog(machine: dict[str, Any], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    trig = as_object(metadata.get("triggerConfig"))
    catalog: list[dict[str, Any]] = []
    for rule in as_list(trig.get("rules")):
        rule = as_object(rule)
        seq_id = str(rule.get("sequenceId"))
        desc = str(rule.get("description", ""))
        label = desc.split(":")[0].strip() if ":" in desc else seq_id
        catalog.append({
            "sequenceId": seq_id,
            "label": label,
            "rag": str(rule.get("ragStatusCode", "")),
            "outputIndex": _output_index(as_list(rule.get("outputMatches"))),
            "action": _action_for_sequence(machine, seq_id),
        })
    return catalog


def _system_prompt(name: str, description: str, axes: list[dict[str, Any]],
                   catalog: list[dict[str, Any]], population: str) -> str:
    lines = [
        f"You are the input-analyst agent for the RealityEngine machine \"{name}\".",
        "",
        "OBJECTIVE",
        f"Reason over the currently available observations and produce a "
        f"normalized assessment of the machine's input axes. {description}".strip(),
    ]
    if population:
        lines += ["", f"POPULATION: {population}"]
    lines += ["", "INPUT AXES (return one value in [0.0, 1.0] for each; anchors define the scale):"]
    for ax in axes:
        a = ax["anchors"]
        anchor = ""
        if a.get("low") or a.get("mid") or a.get("high"):
            anchor = f"  0.0 = {a['low']} | 0.5 = {a['mid']} | 1.0 = {a['high']}"
        lines.append(f"- {ax['key']} (index {ax['index']}):{anchor}")
    lines += ["", "WHAT YOUR INPUTS TRIGGER (RE evaluates the CES deterministically; "
              "you assert your expectation, RE decides):"]
    for c in catalog:
        act = f" -> action: {c['action']}" if c["action"] else ""
        lines.append(f"- {c['label']} ({c['rag'] or 'n/a'}){act}")
    return "\n".join(lines)


def _autonomy_policy() -> dict[str, Any]:
    return {
        "mode": _ANALYST_MODE, "stage": 1, "writeBackType": "pe-sensor",
        "canWriteBack": True, "canStageActions": False, "canExecuteActions": False,
        "requiresHumanApproval": False, "requiresRunbook": False, "blockedWhenRag": [],
    }


def _risk_controls() -> dict[str, Any]:
    return {"requiresHumanApproval": False, "requiresRunbook": False,
            "maxAutonomy": _ANALYST_MODE, "blockedWhenRag": []}


def _write_back(code: str, region: dict[str, int], ttl: int,
                semantics: list[str]) -> tuple[dict[str, Any], str]:
    # The identifiers keep the derivation's spelling (acp.openclaw.*), so a
    # clone's completion Source is the one its template's agent names.
    sensor_id = f"acp.openclaw.{code}.input-analyst.assessment"
    name = f"OpenClaw {code} input-analyst assessment"
    src_id = f"acp-{code}-input-assessment"
    return {
        "type": "pe-sensor",
        "provider": "acp",
        "sensorId": sensor_id,
        "name": name,
        "region": dict(region),
        "semantics": list(semantics),
        "ttlMs": ttl,
        "normalization": "already-normalized-0-1",
        "ingest": {"endpoint": "/api/integrations/completions", "method": "POST",
                   "triggerPush": False, "compactPush": True},
        "sourceMapping": {"id": src_id, "sensorId": sensor_id, "name": name,
                          "region": dict(region), "ttlMs": ttl},
    }, sensor_id


_AXIS_PHRASES = {
    "crisis": 0.05, "severe": 0.15, "very high": 0.15, "high": 0.3, "elevated": 0.3,
    "poor": 0.3, "significant": 0.35, "moderate": 0.5, "borderline": 0.5,
    "manageable": 0.6, "fair": 0.6, "mild": 0.7, "low": 0.8, "stable": 0.8,
    "controlled": 0.8, "good": 0.85, "minimal": 0.9, "none": 1.0, "absent": 1.0,
}


def _response_mapping(axes: list[dict[str, Any]], sensor_id: str, region: dict[str, int],
                      norm: dict[str, Any]) -> dict[str, Any]:
    fields = []
    for ax in axes:
        value_type, normalization = _axis_value_type(ax["key"], str(norm.get(ax["key"], "")))
        fields.append({
            "semantic": ax["key"],
            "valueType": value_type,
            "normalization": normalization,
            "extract": {
                "jsonPointer": f"/{ax['key']}",
                "responseKey": ax["key"],
                "textFallback": {"type": "scalar-phrase",
                                 "onUnresolved": "divert-to-analysis",
                                 "phrases": _AXIS_PHRASES,
                                 "numberRegex": r"(\d+(?:\.\d+)?)"},
            },
            "target": {"sensorId": sensor_id, "region": dict(region), "index": ax["index"]},
        })
    return {"schemaVersion": "1.0.0", "responseContract": "structured-keys-or-text",
            "mode": _ANALYST_MODE, "fields": fields}


def _document_binding(metadata: dict[str, Any], corpus_root: Path | None) -> dict[str, Any]:
    """localOpenClawStack document_binding.derive: the machine's document-workflow duty, bound to the corpus."""
    duty = metadata.get("documentAssetWorkflow")
    if not duty:
        return {}
    if corpus_root is None:
        raise DerivationError("the machine has a document-workflow duty and no corpus is mounted (RE_MACHINES_ROOT)")
    root = corpus_root / "machine_factory/domains/ifrs-accounting"
    try:
        assets = {a["assetTypeId"]: a for a in
                  json.loads((root / "document-asset-catalog.json").read_text())["assetTypes"]}
        resolver = json.loads((root / "runbook-resolution.json").read_text())
    except (OSError, ValueError, KeyError) as exc:
        raise DerivationError(f"the document catalog cannot be read under {root}: {exc}") from exc
    if not resolver:
        raise DerivationError("Missing runbook resolution")
    runbook = resolver.get("runbooks", {}).get(as_object(metadata.get("governance")).get("runbook"))
    if not runbook:
        raise DerivationError("Unknown versioned runbook")
    if hashlib.sha256((root / runbook["path"]).read_bytes()).hexdigest() != runbook["sha256"]:
        raise DerivationError("Runbook hash mismatch")
    family = duty["familyId"]
    references = {d["assetTypeId"] for d in duty["duties"]} | set(metadata.get("documentStewardship", []))
    if not references <= assets.keys():
        raise DerivationError("Unknown document asset reference")
    owned = sorted(a for a in references if assets[a]["familyId"] == family)
    for aid in references:
        if not (root / "templates" / (aid + ".json")).is_file():
            raise DerivationError("Missing template " + aid)
    return {"documentAssetWorkflow": duty, "documentWorkflowBinding": {
        "contractRef": duty["contractRef"], "mode": "draft-and-maintain",
        "familyId": family, "actorOwnerName": metadata["governance"]["ownerTeam"],
        "ownedAssetTypeIds": owned, "requestOnlyAssetTypeIds": sorted(references - set(owned)),
        "allowedOperations": DOCUMENT_OPERATIONS, "forbiddenOperations": DOCUMENT_FORBIDDEN,
        "outputChannel": "document-task-and-artifact-sidecar", "nativeCompletionContractUnchanged": True}}


def corpus_root_from_env() -> Path | None:
    raw = os.getenv("RE_MACHINES_ROOT", "").strip()
    return Path(raw) if raw else None


def derive_behavior(served: dict[str, Any], *, corpus_root: Path | None = None,
                    ttl_ms: int = DEFAULT_TTL_MS, file_stem: str | None = None) -> dict[str, Any]:
    """The behavior of the machine an engine serves (a clone, or any machine).

    `served` is `GET /api/machines/:id`'s machine, bare or under `machine`.
    A clone is named by its template (`cloneOf`), whose agent it copies, and
    keeps its own regions.

    `file_stem` is the template's corpus file stem, when the caller has it.
    The source derivation reads the machine code (when `triggerConfig` names
    no `processId`) and a missing id from the stem; an engine serves no stem,
    so without one both come from the served id, `machine-` removed.
    """
    machine = as_object(served.get("machine")) if isinstance(served.get("machine"), dict) else as_object(served)
    if not machine:
        raise DerivationError("no machine given")
    metadata = as_object(machine.get("metadata"))
    mapping = as_object(machine.get("perceptualMapping"))
    in_region = as_object(mapping.get("input"))
    out_region = as_object(mapping.get("output"))
    length = int(in_region.get("length", 0) or 0)

    machine_id = str(machine.get("id") or file_stem or "")
    template_id = str(machine.get("cloneOf") or machine_id)
    if not template_id:
        raise DerivationError("the machine has no id")
    stem = file_stem or re.sub(r"^machine-", "", template_id)
    code = machine_code(metadata, stem)
    name = str(machine.get("name") or code)
    agent_id = agent_id_for(name, template_id)
    domain = primary_domain(metadata)
    machine_class = str(metadata.get("machineClass", "signal-monitor"))

    warnings: list[str] = []
    if length < 1:
        warnings.append("machine has no usable perceptualMapping.input region")
        length = 0
    axes, axis_basis = _input_axes(metadata, length)
    if axis_basis not in ("openClawProjection", "sensorNormalization"):
        warnings.append(f"input axes derived from {axis_basis}; "
                        "openClawProjection.semantics does not name these "
                        "positions, so the agent's axis names are unverified")
    catalog = _sequence_catalog(machine, metadata)
    if not catalog:
        warnings.append("machine has no triggerConfig.rules (no CES catalog)")

    semantics = [ax["key"] for ax in axes]
    write_back, sensor_id = _write_back(code, in_region, ttl_ms, semantics)
    region = dict(in_region)
    objective = (f"Produce the normalized input vector for \"{name}\" from current "
                 f"observations so RE can evaluate its CES sequences.")
    population = str(metadata.get("populationFocus", ""))
    system_prompt = _system_prompt(name, str(machine.get("description", "")), axes, catalog, population)
    output_contract = (
        "Return one structured line per input axis as `<axis_key>: <0.0-1.0>`, "
        "then `asserted_sequence: <sequenceId>`, `confidence: <low|moderate|high|0-1>`, "
        "and `rationale: <one sentence>`. RE re-evaluates the CES from the written "
        "input vector and is authoritative for which sequence fires."
    )
    allowed_action = (f"Assess current \"{name}\" state from available observations and "
                      f"write the normalized input vector to the PE input region "
                      f"[{region.get('offset')}:{region.get('offset', 0) + region.get('length', 0)}] "
                      f"for RE to evaluate.")
    agent_binding = {
        "agent": agent_id,
        "mode": _ANALYST_MODE,
        "trigger": f"{code}-input-assessment",
        "allowedActions": [allowed_action],
        "writeBack": write_back,
        "autonomyPolicy": _autonomy_policy(),
        "riskControls": _risk_controls(),
    }
    response_mapping = _response_mapping(axes, sensor_id, region, as_object(metadata.get("sensorNormalization")))
    machine_doc: dict[str, Any] = {
        "id": machine_id, "name": name, "machineClass": machine_class,
        "inputRegion": in_region, "outputRegion": out_region,
    }
    if machine.get("cloneOf"):
        machine_doc["cloneOf"] = template_id
    for key in ("assetId", "envelopeId"):
        if machine.get(key):
            machine_doc[key] = machine[key]
    return {
        **_document_binding(metadata, corpus_root),
        "schemaVersion": "1.0.0",
        "behaviorId": agent_id,
        "role": "input-analyst",
        "agentId": agent_id,
        "displayName": name,
        "domain": domain,
        "machine": machine_doc,
        "dispatch": {"mode": "observation-request", "trigger": agent_binding["trigger"]},
        "capabilities": ["pe.completion.write", "pe.observations.read"],
        "reasoning": {
            "objective": objective, "instructions": system_prompt,
            "outputContract": output_contract, "inputAxes": axes,
            "sequenceCatalog": catalog,
        },
        "agentBinding": agent_binding,
        "responseMapping": response_mapping,
        "provenance": {"deriver": "localLangChainStack/derive.py", "portedFrom": PORTED_FROM,
                       "diagnostics": {"axisBasis": axis_basis, "warnings": warnings,
                                       "inputLength": length, "sequenceCount": len(catalog)}},
    }
