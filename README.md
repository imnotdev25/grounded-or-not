# Grounded or not

Check which statements in a support answer appear in a policy document. Requires Python 3.10 or later and uses the standard library.

## Run the checker

```sh
python3 checker.py examples/mixed/reference.txt examples/mixed/answer.txt
```

The command prints a JSON array in answer order. Each entry contains the original statement in `claim`, a `verdict`, and the matching reference statement in `evidence` (or `null` for an unsupported statement). For Python callers, use `checker.check(reference, answer)` with two strings.

## Run the tests

```sh
python3 -m unittest -v
```

The CLI test exercises three fictional policy and answer pairs in [examples](examples). The supported case repeats two return rules, the unsupported case changes the shipping terms, and the mixed case repeats a conditional replacement rule before making a broader claim.

## How it works

The checker treats each sentence or nonempty line as one claim. It compares whole statements after normalizing case, whitespace, and a final period. An `unsupported` verdict means the checker found no matching statement. Keeping the whole statement helps preserve conditions such as “damaged in transit.”

The checker misses paraphrases and facts that require combining multiple statements. It can also split at abbreviations or hard-wrapped lines and treats compound sentences as a single claim. The first change I’d make is to improve claim extraction so that a sentence with two independent facts can get two verdicts while keeping each fact’s conditions attached.

## Retrieve candidate evidence

```sh
python3 checker.py examples/mixed/reference.txt examples/mixed/answer.txt --retrieve bm25 --top-k 3
```

Use `bm25` for keyword ranking with term-frequency saturation and passage-length normalization, or `tfidf` for cosine similarity on TF-IDF term vectors. Each adds a ranked `candidates` array of passage text and scores. Scores measure lexical relevance, and exact matching still determines the verdict. A candidate may contradict the claim. The original command and Python function are unchanged.

## Benchmark on published policy documents

```sh
python3 run_benchmark.py
```

The benchmark runs offline against [2025 annual CFR snapshots](benchmark/policies.json) from GovInfo. The snapshots include section headings and paragraph text, with XML markup and layout whitespace removed. Each of the [24 hand-labeled claims](benchmark/claims.tsv) is evaluated against its assigned document. There are 12 supported claims (three verbatim and nine paraphrases), nine contradictions, and three claims with no labeled evidence.

- [FTC cooling-off rule, 16 CFR Part 429](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/xml/CFR-2025-title16-vol1-part429.xml)
- [Oversales and denied boarding, 14 CFR Part 250](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/xml/CFR-2025-title14-vol4-part250.xml)
- [Airline refunds, 14 CFR Part 260](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/xml/CFR-2025-title14-vol4-part260.xml)

The rankers score the same sentence and line passages used by the CLI. A hit means at least one returned passage came from the hand-labeled section, which may support or contradict the claim. This section-level metric uses the 21 claims with a labeled section. MRR@3 averages the reciprocal rank of the first hit, counting misses as zero.

| Method | Hits at 1 | Hits at 3 | MRR@3 |
| --- | ---: | ---: | ---: |
| Exact match | 3/21 | 3/21 | 0.143 |
| TF-IDF cosine | 18/21 | 20/21 | 0.897 |
| BM25 | 20/21 | 20/21 | 0.952 |

The exact-match verdict accepted 3 of 12 supported claims and rejected all 12 unsupported claims. Both rankers returned candidates for all 12 unsupported claims. Both missed the labeled section for R07, the claim that silence can count as accepting a travel voucher. This benchmark is a small, authored sample with section-level labels. A next experiment would test a local entailment model on the retrieved evidence using independently labeled claims, including low-overlap paraphrases and close contradictions.
