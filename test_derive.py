"""derive.py: a clone's behavior from its own machine (RealityEngine_CI#841)."""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path

from behaviors import from_document
from derive import DerivationError, derive_behavior

HERE = Path(__file__).resolve().parent
MACHINES = Path(os.getenv("RE_MACHINES_ROOT") or HERE.parent / "RealityEngine_Machines")
OCS_BEHAVIORS = HERE.parent / "localOpenClawStack" / "machine-behaviors"


def corpus_machine(stem: str) -> tuple[Path, dict]:
    hits = list((MACHINES / "machines").rglob(f"{stem}.json"))
    if not hits:
        raise unittest.SkipTest(f"{stem}.json is not in {MACHINES}")
    return hits[0], json.loads(hits[0].read_text())


def as_served(doc: dict, clone_of: str | None = None, block_offset: int = 20480) -> dict:
    """The machine as an engine serves a clone of it: regions moved into the block."""
    m = copy.deepcopy(doc.get("machine", doc))
    if clone_of:
        m["cloneOf"] = clone_of
        m["id"] = f"{clone_of}.cpp-1.env-0001-g0"
        pm = m["perceptualMapping"]
        pm["input"] = {"offset": block_offset, "length": pm["input"]["length"]}
        pm["output"] = {"offset": block_offset + 16, "length": pm["output"]["length"]}
        m["assetId"], m["envelopeId"] = "frame-1", "env-0001-g0"
    return m


class CloneBehavior(unittest.TestCase):
    def test_clone_writes_back_into_its_own_block(self):
        _, doc = corpus_machine("IFRS_Sec18_Derecognition_Disposal_Engine")
        template = doc.get("machine", doc)["id"]
        b = derive_behavior(as_served(doc, clone_of=template), corpus_root=MACHINES)
        self.assertEqual(b["machine"]["cloneOf"], template)
        self.assertEqual(b["machine"]["assetId"], "frame-1")
        region = b["agentBinding"]["writeBack"]["region"]
        self.assertEqual(region["offset"], 20480)
        self.assertEqual(region, b["machine"]["inputRegion"])
        for f in b["responseMapping"]["fields"]:
            self.assertEqual(f["target"]["region"]["offset"], 20480)
        self.assertIn("documentWorkflowBinding", b)
        behavior = from_document(b)
        self.assertIsNone(behavior.refusal)
        self.assertEqual(behavior.document_workflow_binding.role, "draft-and-maintain")
        self.assertIn("DOCUMENT WORKFLOW BINDING", behavior.system_prompt())

    def test_document_duty_without_a_corpus_is_refused(self):
        _, doc = corpus_machine("IFRS_Sec18_Derecognition_Disposal_Engine")
        with self.assertRaises(DerivationError):
            derive_behavior(as_served(doc), corpus_root=None)

    def test_behavior_id_is_the_template_agent(self):
        _, doc = corpus_machine("IFRS_Sec18_Derecognition_Disposal_Engine")
        m = doc.get("machine", doc)
        plain = derive_behavior(as_served(doc), corpus_root=MACHINES)
        clone = derive_behavior(as_served(doc, clone_of=m["id"]), corpus_root=MACHINES)
        self.assertEqual(plain["behaviorId"], clone["behaviorId"])

    def test_no_machine(self):
        with self.assertRaises(DerivationError):
            derive_behavior({}, corpus_root=None)


class PortParity(unittest.TestCase):
    """The port derives what localOpenClawStack's derive_behavior does, for corpus machines."""

    @classmethod
    def setUpClass(cls):
        if not (OCS_BEHAVIORS / "oc_agent_template.py").is_file():
            raise unittest.SkipTest("localOpenClawStack is not checked out beside this repo")
        sys.path.insert(0, str(OCS_BEHAVIORS))
        os.environ.setdefault("MACHINES_DIR", str(MACHINES / "machines"))
        import oc_agent_template  # noqa: PLC0415
        cls.ocs = oc_agent_template

    def _compare(self, stem: str):
        path, doc = corpus_machine(stem)
        theirs = self.ocs.derive_behavior(path)
        ours = derive_behavior(as_served(doc), corpus_root=MACHINES, file_stem=path.stem)
        for d in (theirs, ours):
            d.pop("provenance", None)
            d.pop("runtimeBindings", None)
            d["machine"].pop("file", None)
        self.assertEqual(ours, theirs)

    def test_ifrs_templates(self):
        for stem in ("IFRS_Sec18_Derecognition_Disposal_Engine", "IFRS_Sec03_GoingConcern_12Mo_Assessor"):
            with self.subTest(stem=stem):
                self._compare(stem)

    def test_a_sample_of_the_corpus(self):
        files = sorted((MACHINES / "machines").rglob("*.json"))[::97][:12]
        compared = 0
        for path in files:
            doc = json.loads(path.read_text())
            if not isinstance(doc.get("machine", doc), dict) or "perceptualMapping" not in doc.get("machine", doc):
                continue
            with self.subTest(file=path.name):
                self._compare(path.stem)
                compared += 1
        self.assertGreater(compared, 0)


if __name__ == "__main__":
    unittest.main()
