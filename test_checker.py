import json
from pathlib import Path
import subprocess
import sys
import unittest

from checker import check


ROOT = Path(__file__).resolve().parent


class CheckerTest(unittest.TestCase):
    def test_examples_through_cli(self):
        cases = {
            "supported": ["supported", "supported"],
            "unsupported": ["unsupported", "unsupported"],
            "mixed": ["supported", "unsupported"],
        }
        for case, expected in cases.items():
            with self.subTest(case=case):
                folder = ROOT / "examples" / case
                completed = subprocess.run(
                    [sys.executable, str(ROOT / "checker.py"),
                     str(folder / "reference.txt"), str(folder / "answer.txt")],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                results = json.loads(completed.stdout)
                self.assertEqual([result["verdict"] for result in results], expected)
                for result in results:
                    if result["verdict"] == "supported":
                        self.assertIn(result["evidence"], (folder / "reference.txt").read_text())
                    else:
                        self.assertIsNone(result["evidence"])

    def test_normalization_preserves_policy_conditions_and_amounts(self):
        reference = "Refunds of $5.50 apply to unopened items only."
        self.assertEqual(
            check(reference, "REFUNDS of  $5.50 apply to unopened items only"),
            [{"claim": "REFUNDS of  $5.50 apply to unopened items only",
              "verdict": "supported", "evidence": reference}],
        )
        for claim in ("Refunds of $55 apply to unopened items only.",
                      "Refunds of $5.50 apply to unopened items."):
            with self.subTest(claim=claim):
                self.assertEqual(check(reference, claim)[0]["verdict"], "unsupported")
        self.assertEqual(check(reference, " \n "), [])


if __name__ == "__main__":
    unittest.main()
