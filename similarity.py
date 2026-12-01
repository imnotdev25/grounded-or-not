"""Compare two texts using TF-IDF cosine similarity."""

import argparse
from pathlib import Path

from retrieval import PassageIndex


def cosine_similarity(first: str, second: str) -> float:
    """Fit TF-IDF on both texts and return a symmetric score from 0 to 1."""
    index = PassageIndex([first, second])
    scores = dict(index.rank(first, "tfidf", limit=2))
    return min(scores.get(1, 0.0), 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--files", action="store_true", help="read each input as a UTF-8 file")
    args = parser.parse_args()
    first, second = args.first, args.second
    if args.files:
        try:
            first = Path(first).read_text(encoding="utf-8")
            second = Path(second).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(str(error))
    print(cosine_similarity(first, second))


if __name__ == "__main__":
    main()
