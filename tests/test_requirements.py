"""Keep dependency pins independent of the separately installed torch build."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestRequirements(unittest.TestCase):
    def test_requirements_pin_everything_but_torch(self) -> None:
        lines = [line.split("#", 1)[0].strip()
                 for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
        specs = [line for line in lines if line]
        self.assertTrue(specs)
        self.assertTrue(all("==" in spec for spec in specs), specs)
        names = {re.sub(r"[-_.]+", "-", spec.split("==", 1)[0].strip()).lower()
                 for spec in specs}
        self.assertNotIn("torch", names)


if __name__ == "__main__":
    unittest.main()
