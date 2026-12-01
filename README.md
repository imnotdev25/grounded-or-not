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
