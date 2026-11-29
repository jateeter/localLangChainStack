import unittest
from email.message import Message

import check_deps


class FakeDist:
    def __init__(self, name, version="1.0", expression=None, licence=None, classifiers=()):
        self.metadata = Message()
        self.metadata["Name"] = name
        self.metadata["Version"] = version
        if expression:
            self.metadata["License-Expression"] = expression
        if licence:
            self.metadata["License"] = licence
        for c in classifiers:
            self.metadata["Classifier"] = c


def check(*dists):
    return check_deps.problems(check_deps.inventory(dists))


class CheckDepsTests(unittest.TestCase):
    def test_permissive_tree_passes(self):
        self.assertEqual(
            check(
                FakeDist("langgraph", expression="MIT"),
                FakeDist("orjson", expression="MPL-2.0 AND (Apache-2.0 OR MIT)"),
                FakeDist("protobuf", licence="3-Clause BSD License"),
                FakeDist("aiologic", classifiers=["License :: OSI Approved :: ISC License (ISCL)"]),
                FakeDist("typing_extensions", expression="PSF-2.0"),
            ),
            [],
        )

    def test_agent_server_is_refused_by_name(self):
        [problem] = check(FakeDist("langgraph_api", expression="Elastic-2.0"))
        self.assertIn("refused", problem)

    def test_sunset_package_is_refused(self):
        [problem] = check(FakeDist("langchain-community", expression="MIT"))
        self.assertIn("sunset", problem)

    def test_restrictive_licence_fails(self):
        for licence in ("Elastic-2.0", "SSPL-1.0", "BUSL-1.1", "AGPL-3.0-only", "LGPL-2.1-or-later"):
            with self.subTest(licence=licence):
                [problem] = check(FakeDist("x", expression=licence))
                self.assertIn("restrictive", problem)

    def test_unknown_licence_fails(self):
        [problem] = check(FakeDist("x"))
        self.assertIn("not on the allowed list", problem)

    def test_full_licence_text_reads_its_first_line(self):
        self.assertEqual(check(FakeDist("x", licence="MIT License\n\nPermission is hereby granted...")), [])


if __name__ == "__main__":
    unittest.main()
