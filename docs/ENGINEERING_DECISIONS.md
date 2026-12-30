# Engineering decisions in Sift

## Keep exact identifiers visible

A search for CS-417 can retrieve a passage about CS-471 because the surrounding language is similar. [Search](../backend/search.py) combines lexical and semantic signals and gives requested identifiers coverage during ranking. A useful diagnostic is to inspect the top passages for both roles before evaluating the final answer.

## Separate arithmetic from text generation

[Reasoning](../backend/reasoning.py) collects amounts and durations from source passages. Check both operands against the cited page. A copied quote can be accurate while the conclusion uses the wrong duration.

A query for three roles used to bypass the comparison helper. A passage containing two codes could also be skipped, even when each sentence described one offer. The local pay path now runs a bounded search for each of three to five requested roles. If single-role evidence is incomplete, the helper also reads self-contained sentences that begin with exactly one role code in a shared passage. A sentence with two codes and an amount remains ambiguous.

Consider a ₹30,000 monthly offer for three months and a ₹24,000 offer for five. The first leads on monthly pay, the second on total pay. [Regression tests](../tests/test_offer_rows.py) check the ordering, exact source quotes, missing roles and conflicting figures. [Manual checks](../qa/sift/README.md) exercise retrieval as well. The changes do not cover arbitrary tables or amounts split across pages.

## Development history

- [Initial Sift upgrade](https://github.com/snehaagarwal05/RAG_CHATBOT/pull/1) introduced hybrid retrieval and page citations.
- [Benchmark work](https://github.com/snehaagarwal05/RAG_CHATBOT/pull/2) added the public article evaluation.
- [Reader changes](https://github.com/snehaagarwal05/RAG_CHATBOT/pull/3) paired results against the previous run.
- [Workspace release](https://github.com/snehaagarwal05/RAG_CHATBOT/pull/4) added linked and multilingual retrieval.
- [Comparison changes](https://github.com/snehaagarwal05/RAG_CHATBOT/pull/5) added shared passage handling, pay rankings and regression tests.

## Interpret the latency trade-off

[The paired run](../reports/squad2-v3/README.md) reports a lower median retrieval time, from 1,244 ms to 531 ms, under differing CPU loads. Development exact matches fell from 256 to 253 out of 350. Several search changes landed together. The measurements cannot isolate which change caused either result.

To isolate the effect, freeze the corpus, question IDs, hardware, model revisions and concurrency. Compare BM25, dense retrieval, hybrid retrieval and hybrid with reranking. Keep cold starts separate. Report Hit@5, reciprocal rank, median and p95 latency alongside per-question changes. Inspect the queries that lose their correct passage.

## Separate a scoring check from validation

The local RAGAS run used three fictional answers. Two received zero relevancy. Inspect the generated questions and source answers before interpreting the judge. For a broader check, preselect unseen documents and label expected passages, acceptable answers and unanswerable questions before tuning. Report each language and answer mode separately.

## Where retrieval improves

Run `python scripts/retrieval_table.py` from the repository root. These results use the [stored v3 rankings](../reports/squad2-v3/queries.csv) for the same 350 answerable development questions. A hit means the annotated paragraph appears in the first five positions. MRR@5 averages the reciprocal of its first rank, counting misses as zero. The calculation keeps the original positions, including duplicate paragraph IDs from separate chunks.

| Ranking | Correct paragraph in top 5 | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | 315/350 | 90.0% | 0.819 |
| Dense | 314/350 | 89.7% | 0.780 |
| Hybrid | 328/350 | 93.7% | 0.851 |
| Reranked | 333/350 | 95.1% | 0.906 |

The hybrid ranking found 13 more correct paragraphs than BM25 on net. Reranking added another five and tended to move correct evidence closer to the top. The saved rows contain one retrieval duration per query across the pipeline. They cannot establish the latency cost of each method.
