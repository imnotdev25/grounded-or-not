import csv
import json
import subprocess
import sys
import unittest
from collections import Counter, defaultdict

from checker import normalize, statements
from retrieval import METHODS, PassageIndex
from run_benchmark import DATA, compare_similarity, evaluate
from similarity import cosine_similarity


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

    def test_adversarial_suite_cli_reports_matched_groups(self):
        result = subprocess.run(
            [sys.executable, str(DATA.parent / "run_benchmark.py"), "--suite", "adversarial"],
            capture_output=True, text=True, check=True,
        )
        report = json.loads(result.stdout)
        cases = report["cases"]
        policies = json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
        self.assertEqual(report["claims"], 100)
        self.assertEqual(len({case["id"] for case in cases}), 100)
        self.assertEqual(len({case["claim"] for case in cases}), 100)
        self.assertEqual(report["evidence_cases"], 80)
        expected = {"format": "supported", "paraphrase": "supported", "near_miss": "contradicted",
                    "scope_flip": "contradicted", "invention": "absent"}
        groups = defaultdict(list)
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertEqual(len(statements(case["claim"])), 1)
                self.assertTrue(case["rationale"].strip())
                self.assertEqual(case["label"], expected[case["variant"]])
                if case["label"] == "absent":
                    self.assertIsNone(case["gold_section"])
                else:
                    self.assertIn(case["gold_section"], policies[case["document"]]["passages"])
                groups[case["group"]].append(case)
        self.assertEqual(len(groups), 20)
        for group, members in groups.items():
            with self.subTest(group=group):
                self.assertCountEqual([case["variant"] for case in members], list(expected))
                self.assertEqual(len({case["document"] for case in members}), 1)
                self.assertEqual(len({case["gold_section"] for case in members
                                      if case["gold_section"]}), 1)
                source = {case["source_clause"] for case in members}
                self.assertEqual(len(source), 1)
                anchor = next(case for case in members if case["variant"] == "format")
                passages = policies[anchor["document"]]["passages"][anchor["gold_section"]]
                self.assertIn(source.pop(), statements(passages))
        summary = report["stress_test"]
        self.assertEqual(summary["groups"], len(groups))
        self.assertEqual(sum(item["claims"] for item in summary["by_variant"].values()), 100)
        verdicts = report["exact_verdicts"]
        self.assertEqual(sum(item["correct"] for item in summary["by_variant"].values()),
                         verdicts["true_positive"] + verdicts["true_negative"])
        for counts in report["similarity"].values():
            self.assertEqual(sum(counts.values()), len(groups))

    def test_similarity_distinguishes_wins_losses_and_ties(self):
        cases = [
            {"group": "A01", "variant": "paraphrase", "cosine_similarity": 0.5},
            {"group": "A01", "variant": "near_miss", "cosine_similarity": 0.5},
            {"group": "A01", "variant": "scope_flip", "cosine_similarity": 0.2},
            {"group": "A02", "variant": "paraphrase", "cosine_similarity": 0.4},
            {"group": "A02", "variant": "near_miss", "cosine_similarity": 0.8},
            {"group": "A02", "variant": "scope_flip", "cosine_similarity": 0.1},
        ]
        results = compare_similarity(cases)
        self.assertEqual(results["near_miss"],
                         {"paraphrase_higher": 0, "tied": 1, "contradiction_higher": 1})
        self.assertEqual(results["scope_flip"],
                         {"paraphrase_higher": 2, "tied": 0, "contradiction_higher": 0})

    def test_direct_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity("Refunds apply", "refunds APPLY!"), 1.0)
        self.assertEqual(cosine_similarity("refunds", "shipping"), 0.0)
        self.assertEqual(cosine_similarity("", "refunds"), 0.0)
        score = cosine_similarity("card refunds", "refunds require a receipt")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)
        self.assertAlmostEqual(score, cosine_similarity("refunds require a receipt", "card refunds"))
