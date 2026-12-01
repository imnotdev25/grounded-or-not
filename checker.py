"""Check answer statements against a reference using conservative text matching."""

import argparse
import json
import re
from pathlib import Path
from typing import Literal, TypedDict

from retrieval import METHODS, PassageIndex


class Verdict(TypedDict):
    claim: str
    verdict: Literal["supported", "unsupported"]
    evidence: str | None


def statements(text: str) -> list[str]:
    """Split at line breaks and at sentence-ending punctuation followed by whitespace."""
    pieces = re.split(r"(?<=[.!?])\s+|[\r\n]+", text.strip())
    return [piece.strip() for piece in pieces if piece.strip()]


def normalize(statement: str) -> str:
    return " ".join(statement.removesuffix(".").casefold().split())


def check(reference: str, answer: str) -> list[Verdict]:
    """Return an ordered verdict per answer statement, with matching reference text."""
    reference_by_text: dict[str, str] = {}
    for statement in statements(reference):
        reference_by_text.setdefault(normalize(statement), statement)

    results: list[Verdict] = []
    for claim in statements(answer):
        evidence = reference_by_text.get(normalize(claim))
        results.append({
            "claim": claim,
            "verdict": "supported" if evidence is not None else "unsupported",
            "evidence": evidence,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="UTF-8 reference file")
    parser.add_argument("answer", type=Path, help="UTF-8 answer file")
    parser.add_argument("--retrieve", choices=METHODS, help="rank possible evidence passages")
    parser.add_argument("--top-k", type=int, default=3, help="maximum candidates per claim")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        reference = args.reference.read_text(encoding="utf-8")
        answer = args.answer.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    verdicts = check(reference, answer)
    if args.retrieve:
        index = PassageIndex(statements(reference))
        verdicts = [
            {**result, "candidates": [
                {"passage": index.passages[position], "score": score}
                for position, score in index.rank(result["claim"], args.retrieve, args.top_k)
            ]}
            for result in verdicts
        ]
    print(json.dumps(verdicts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
