"""The image ships every runtime module (#31 shipped aauth_resource.py without one).

A module app.py imports at load but the Dockerfile omits crashes the container
at boot (ModuleNotFoundError), which only a live universe start would show.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Build-stage only: copied separately for the dependency/licence check.
BUILD_ONLY = {"check_deps.py"}


def copied_modules() -> set[str]:
    names: set[str] = set()
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^COPY\s+(?!--)(.+?)\s+\./?\s*$", line.strip())
        if m:
            names.update(n for n in m.group(1).split() if n.endswith(".py"))
    return names


class DockerfileModulesTest(unittest.TestCase):
    def test_every_runtime_module_is_copied(self):
        runtime = {p.name for p in ROOT.glob("*.py")
                   if not p.name.startswith("test_") and p.name not in BUILD_ONLY}
        missing = sorted(runtime - copied_modules())
        self.assertEqual(missing, [], f"Dockerfile does not COPY: {missing}")


if __name__ == "__main__":
    unittest.main()
