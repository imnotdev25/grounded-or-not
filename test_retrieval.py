import csv
import json
import subprocess
import sys
import unittest
from collections import Counter

from checker import normalize, statements
from retrieval import METHODS, PassageIndex
from run_benchmark import DATA, evaluate


class RetrievalTest(unittest.TestCase):
    def test_rankers_return_relevant_passages_and_break_ties_by_position(self):
        index = PassageIndex(["Refunds apply to card payments.", "Read the shipping policy.",
                              "Refunds apply to card payments."])
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual([i for i, _ in index.rank("card refunds", method)], [0, 2])
                self.assertEqual(index.rank("unmatched", method), [])
                self.assertEqual(len(index.rank("card refunds", method, limit=1)), 1)
                self.assertEqual(PassageIndex([]).rank("card refunds", method), [])

    def test_cli_retrieval_keeps_unsupported_verdict(self):
        root = DATA.parent
        example = root / "examples" / "mixed"
        result = subprocess.run(
            [sys.executable, str(root / "checker.py"), str(example / "reference.txt"),
             str(example / "answer.txt"), "--retrieve", "bm25", "--top-k", "1"],
            capture_output=True, text=True, check=True,
        )
        unsupported = json.loads(result.stdout)[1]
        self.assertEqual(unsupported["verdict"], "unsupported")
        self.assertIsNone(unsupported["evidence"])
        self.assertEqual(len(unsupported["candidates"]), 1)
        self.assertIn("damaged in transit", unsupported["candidates"][0]["passage"])

    def test_benchmark_annotations_and_report(self):
        policies = json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
        with (DATA / "claims.tsv").open(encoding="utf-8", newline="") as handle:
            cases = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(cases), 124)
        self.assertEqual(len({case["id"] for case in cases}), 124)
        self.assertEqual(len({normalize(case["claim"]) for case in cases}), 124)
        self.assertEqual(Counter(case["label"] for case in cases),
                         {"supported": 62, "contradicted": 44, "absent": 18})
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertIn(case["document"], policies)
                self.assertEqual(len(statements(case["claim"])), 1)
                self.assertTrue(case["rationale"].strip())
                if case["label"] == "absent":
                    self.assertFalse(case["section"])
                else:
                    self.assertIn(case["label"], {"supported", "contradicted"})
                    self.assertIn(case["section"], policies[case["document"]]["passages"])
        report = evaluate()
        self.assertEqual(report["claims"], len(cases))
        self.assertEqual(sum(report["exact_verdicts"].values()), len(cases))
        for method, metrics in report["retrieval"].items():
            with self.subTest(method=method):
                hits_by_label = sum(report["by_label"][label]["hit_at_3"][method]
                                    for label in ("supported", "contradicted"))
                self.assertEqual(metrics["hit_at_3"], hits_by_label)
                self.assertLessEqual(metrics["hit_at_1"], metrics["hit_at_3"])
                self.assertLessEqual(metrics["hit_at_3"], report["evidence_cases"])
