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

## Compare two texts

```sh
python3 similarity.py "Refunds take seven days" "Refunds take ten days"
python3 similarity.py --files examples/mixed/reference.txt examples/mixed/answer.txt
```

The command prints a symmetric score from 0 to 1. It fits TF-IDF weights on the two inputs and computes cosine similarity between their word vectors. A score of 0 means the texts share no tokens or one has no tokens. A score of 1 means their weighted word vectors point in the same direction. For Python callers, use `similarity.cosine_similarity(first, second)`.

## Benchmark on published policy documents

```sh
python3 run_benchmark.py
```

The benchmark runs offline against [2025 annual CFR snapshots](benchmark/policies.json) from GovInfo. Each of the [124 labeled claims](benchmark/claims.tsv) is evaluated against its assigned document. The set contains 62 supported claims (three verbatim and 59 paraphrases), 44 contradictions, and 18 claims whose facts are absent from the assigned snapshot. Every label has a rationale. Supported and contradicted claims also identify a reference section.

- FTC cooling-off rule, 16 CFR Part 429. [PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/pdf/CFR-2025-title16-vol1-part429.pdf) · [XML](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/xml/CFR-2025-title16-vol1-part429.xml)
- Oversales and denied boarding, 14 CFR Part 250. [PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/pdf/CFR-2025-title14-vol4-part250.pdf) · [XML](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/xml/CFR-2025-title14-vol4-part250.xml)
- Airline refunds, 14 CFR Part 260. [PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/pdf/CFR-2025-title14-vol4-part260.pdf) · [XML](https://www.govinfo.gov/content/pkg/CFR-2025-title14-vol4/xml/CFR-2025-title14-vol4-part260.xml)
- Mail, Internet, or telephone orders, 16 CFR Part 435. [PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/pdf/CFR-2025-title16-vol1-part435.pdf) · [XML](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/xml/CFR-2025-title16-vol1-part435.xml)
- Written consumer product warranties, 16 CFR Part 701. [PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/pdf/CFR-2025-title16-vol1-part701.pdf) · [XML](https://www.govinfo.gov/content/pkg/CFR-2025-title16-vol1/xml/CFR-2025-title16-vol1-part701.xml)

The rankers score the same sentence and line passages used by the CLI. A hit means at least one returned passage came from the labeled section, which can contain both relevant and irrelevant passages. This section-level metric uses the 106 claims with a labeled section. MRR@3 averages the reciprocal rank of the first hit, counting misses as zero. The JSON report includes a breakdown by label and the candidate sections for each claim.

| Method | Hits at 1 | Hits at 3 | MRR@3 |
| --- | ---: | ---: | ---: |
| Exact match | 3/106 | 3/106 | 0.028 |
| TF-IDF cosine | 92/106 | 102/106 | 0.910 |
| BM25 | 91/106 | 102/106 | 0.906 |

The exact-match verifier accepted 3 of 62 supported claims and rejected all 62 unsupported claims. Both rankers returned candidates for all 62 unsupported claims. Both also missed the designated section for B10, which tests whether accepting compensation makes an involuntarily bumped passenger a volunteer.

The snapshots contain extracted regulatory text, including section headings and paragraphs. The claims were authored for this benchmark and have had one labeling pass. Results describe these five documents and may change on authentic support answers or new policies.

## Adversarial stress test

```sh
python3 run_benchmark.py --suite adversarial
```

The [100 stress inputs](benchmark/adversarial.tsv) are separate from the 124-claim benchmark. Each of 20 matched groups starts from the same source clause and changes one aspect of the input. The expected verdict stays supported after formatting changes and paraphrases. It becomes unsupported after a factual change, a scope change, or the introduction of a fact absent from the document.

| Perturbation | Correct verifier decisions |
| --- | ---: |
| Formatting only (capitalization, spacing, or punctuation) | 15/20 |
| Meaning-preserving paraphrase | 0/20 |
| Near miss (such as 48 hours instead of 24) | 20/20 |
| Scope or condition change | 20/20 |
| Invented policy detail | 20/20 |
| Total | 75/100 |

There were 25 false rejections, zero false acceptances, and zero groups with all five decisions correct. A baseline that always returns `unsupported` would score 60/100. The five formatting failures changed straight or curly quotation marks or apostrophes.

TF-IDF found the labeled section at rank one for 69/80 claims with evidence, and BM25 for 73/80. Both found it in the top three for 80/80 and returned candidates for all 60 unsupported claims. Section matches measure where retrieval looked. A result from the correct section can still contain the wrong passage or contradict the claim. This suite uses single authored claims, shared source clauses, and the same five policy documents as the core set.

### Cosine similarity on matched claims

For each of the 20 groups, compare the supported paraphrase and the two contradictions against the same original source clause. The adversarial JSON report includes each pair of texts, its cosine score, and the totals for wins, losses, and ties.

| Comparison | Paraphrase scores higher | Contradiction scores higher |
| --- | ---: | ---: |
| Paraphrase vs. near miss | 6/20 | 14/20 |
| Paraphrase vs. scope change | 14/20 | 6/20 |

There were no ties. Against a source clause that prohibits processing fees, removing the word “not” scored 0.927, and the supported paraphrase scored 0.507. Cosine measures word overlap here, so the verifier keeps its separate exact-match decision.

## What to try next

1. **Test a local three-way entailment model.** Compare the model on hand-labeled evidence and on retrieved passages. The gap would help identify how much error comes from retrieval. Track false support on contradictions and absent claims alongside macro F1. [ContractNLI](https://aclanthology.org/2021.findings-emnlp.164/) · [DeBERTa NLI model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small)
2. **Label exact evidence spans and test retrieval with surrounding context.** Some rules depend on a nearby exception or definition. Compare whole paragraphs and a reranker against BM25 and TF-IDF, and measure the exact evidence found as well as runtime. [FEVER](https://aclanthology.org/N18-1074/) · [BEIR](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html)
3. **Evaluate full answers on held-out documents.** Use public-service dialogue from Doc2Dial to test claim extraction and separately score required facts that the answer leaves out. Reserve entire documents for final evaluation so related claims stay together. [Doc2Dial](https://aclanthology.org/2020.emnlp-main.652/) · [RAGChecker](https://arxiv.org/abs/2408.08067)
