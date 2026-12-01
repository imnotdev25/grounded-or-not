"""Evaluate evidence retrieval and exact-match verdicts on labeled policy claims."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from checker import check, normalize, statements
from retrieval import METHODS, PassageIndex


DATA = Path(__file__).resolve().parent / "benchmark"
SUITES = {"core": "claims.tsv", "adversarial": "adversarial.tsv"}


def evaluate(suite: str = "core") -> dict:
    policies = json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
    with (DATA / SUITES[suite]).open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle, delimiter="\t"))

    indexes = {}
    for name, policy in policies.items():
        sections = []
        passages = []
        for section, text in policy["passages"].items():
            candidates = statements(text)
            sections.extend([section] * len(candidates))
            passages.extend(candidates)
        indexes[name] = (sections, PassageIndex(passages))

    verdicts = {"true_positive": 0, "true_negative": 0, "false_positive": 0, "false_negative": 0}
    retrieval = {method: {"hit_at_1": 0, "hit_at_3": 0, "reciprocal_rank_sum_at_3": 0.0,
                          "unsupported_with_candidates": 0}
                 for method in ("exact", *METHODS)}
    details = []
    for case in claims:
        claim, label, gold = case["claim"], case["label"], case["section"]
        sections, index = indexes[case["document"]]
        document = "\n".join(index.passages)
        predicted = check(document, claim)[0]["verdict"]
        positive = label == "supported"
        accepted = predicted == "supported"
        correctness = "true" if accepted == positive else "false"
        decision = "positive" if accepted else "negative"
        verdicts[f"{correctness}_{decision}"] += 1

        rankings = {"exact": [i for i, text in enumerate(index.passages)
                              if normalize(text) == normalize(claim)][:3]}
        for method in METHODS:
            rankings[method] = [i for i, _ in index.rank(claim, method)]

        ranks = {}
        for method, positions in rankings.items():
            rank = next((n for n, i in enumerate(positions, 1) if sections[i] == gold), None)
            ranks[method] = rank
            retrieval[method]["hit_at_1"] += rank == 1
            retrieval[method]["hit_at_3"] += rank is not None
            retrieval[method]["reciprocal_rank_sum_at_3"] += 1 / rank if rank else 0
            retrieval[method]["unsupported_with_candidates"] += not positive and bool(positions)
        details.append({
            "id": case["id"], "document": case["document"], "label": label,
            "claim": claim, "verdict": predicted, "gold_section": gold or None,
            "rationale": case["rationale"],
            "rank_at_3": ranks,
            "candidate_sections": {
                method: [sections[i] for i in positions]
                for method, positions in rankings.items()
            },
        })
        if suite == "adversarial":
            details[-1].update(group=case["group"], variant=case["variant"])

    evidence_cases = sum(bool(case["section"]) for case in claims)
    for metrics in retrieval.values():
        reciprocal_sum = metrics.pop("reciprocal_rank_sum_at_3")
        metrics["mrr_at_3"] = round(reciprocal_sum / evidence_cases, 3)
    by_label = {}
    for label in ("supported", "contradicted", "absent"):
        cases = [case for case in details if case["label"] == label]
        summary = {
            "claims": len(cases),
            "accepted": sum(case["verdict"] == "supported" for case in cases),
        }
        if label != "absent":
            summary["hit_at_3"] = {
                method: sum(case["rank_at_3"][method] is not None for case in cases)
                for method in retrieval
            }
        by_label[label] = summary
    report = {"claims": len(claims), "evidence_cases": evidence_cases, "retrieval": retrieval,
              "exact_verdicts": verdicts, "by_label": by_label, "cases": details}
    if suite == "adversarial":
        report["stress_test"] = summarize_perturbations(details)
    return report


def summarize_perturbations(cases: list[dict]) -> dict:
    by_variant = defaultdict(lambda: {"claims": 0, "correct": 0})
    group_results = defaultdict(list)
    for case in cases:
        expected_support = case["label"] == "supported"
        correct = (case["verdict"] == "supported") == expected_support
        summary = by_variant[case["variant"]]
        summary["claims"] += 1
        summary["correct"] += correct
        group_results[case["group"]].append(correct)
    return {"by_variant": dict(by_variant), "groups": len(group_results),
            "groups_all_correct": sum(all(results) for results in group_results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="core")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.suite), indent=2))
