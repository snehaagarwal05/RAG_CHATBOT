# Sift on SQuAD 2.0

> **Baseline run.** This report preserves the original sentence extractor and timings. See the [new local reader comparison](../squad2-qa/README.md) for the current run. To reproduce this baseline, use [the original benchmark revision](https://github.com/snehaagarwal05/RAG_CHATBOT/tree/af5faa10f13193db4da1c00846d56fbad3e5107d).

**120 documents · 3,860 source paragraphs · 5,121 indexed chunks · 1,440 distinct questions**

Every query searched the entire corpus. The main retrieval target is the annotated paragraph within the correct article. Sift ranked this paragraph first on **1,053/1,200 (87.75%)** of the answerable questions and retrieved it in the top five on **1,157/1,200 (96.42%)**.

[Per-query rankings](queries.csv) · [Document manifest](articles.csv) · [Machine-readable counts and settings](summary.json) · [Runner](../../scripts/benchmark_squad.py)

## Retrieval on 1,200 answerable questions

| Method | Paragraph Hit@1 | Paragraph Hit@5 | MRR@5 | Article Hit@1 | Article Hit@5 |
|:--|--:|--:|--:|--:|--:|
| BM25 | 876/1,200 (73.00%) | 1,071/1,200 (89.25%) | 0.7972 | 87.67% | 95.58% |
| Vector | 814/1,200 (67.83%) | 1,065/1,200 (88.75%) | 0.7620 | 88.00% | 94.58% |
| Hybrid (RRF) | 925/1,200 (77.08%) | 1,119/1,200 (93.25%) | 0.8365 | 91.00% | 97.17% |
| Hybrid + rerank | 1,053/1,200 (87.75%) | 1,157/1,200 (96.42%) | 0.9152 | 95.42% | 98.42% |

Reranking moved the correct paragraph into first place for 157 questions where RRF alone missed it. It also lost 29 first-place hits that RRF had found. The net change was +10.67 percentage points.

Each question has one labeled source paragraph. Hit@5 therefore equals Recall@5 for this task. MRR@5 averages the reciprocal rank of the first matching chunk, with zero for a miss. Repeated chunks of one paragraph consume separate ranks. Article-level hits allow any paragraph in the correct document.

<details>
<summary>Separate scores by question source</summary>

### Dev · 35 articles · 350 answerable questions

| Method | Paragraph Hit@1 | Paragraph Hit@5 | MRR@5 | Article Hit@1 | Article Hit@5 |
|:--|--:|--:|--:|--:|--:|
| BM25 | 265/350 (75.71%) | 315/350 (90.00%) | 0.8190 | 89.71% | 95.71% |
| Vector | 243/350 (69.43%) | 314/350 (89.71%) | 0.7798 | 89.71% | 95.43% |
| Hybrid (RRF) | 277/350 (79.14%) | 328/350 (93.71%) | 0.8510 | 91.71% | 96.86% |
| Hybrid + rerank | 304/350 (86.86%) | 336/350 (96.00%) | 0.9094 | 94.57% | 97.71% |

### Train · 85 articles · 850 answerable questions

| Method | Paragraph Hit@1 | Paragraph Hit@5 | MRR@5 | Article Hit@1 | Article Hit@5 |
|:--|--:|--:|--:|--:|--:|
| BM25 | 611/850 (71.88%) | 756/850 (88.94%) | 0.7882 | 86.82% | 95.53% |
| Vector | 571/850 (67.18%) | 751/850 (88.35%) | 0.7547 | 87.29% | 94.24% |
| Hybrid (RRF) | 648/850 (76.24%) | 791/850 (93.06%) | 0.8306 | 90.71% | 97.29% |
| Hybrid + rerank | 749/850 (88.12%) | 821/850 (96.59%) | 0.9175 | 95.76% | 98.71% |

Both groups searched the same 120 documents. These labels identify question provenance. No Sift component was trained or tuned on these questions during this run. Prior exposure by pretrained models is unknown.

</details>

## What the local extractor returned

| Measurement | Result |
|:--|--:|
| Returned an extract on answerable questions | 1,103/1,200 (91.92%) |
| Cited the annotated paragraph | 984/1,200 (82.00%) |
| Extract contained a reference answer | 847/1,200 (70.58%) |
| Both a reference span and the annotated citation | 837/1,200 (69.75%) |
| Exact match with a short reference answer | 3/1,200 (0.25%) |
| Mean token F1 | 0.1501 |

The local mode returns whole sentences, while SQuAD answers are often a name, number or short phrase. Exact match and token F1 penalize additional words. Span containment can also count a correct string in an incorrect context. None of these measures establishes factual correctness by itself.

For each answerable question, the scorer lowercases, removes ASCII punctuation and English articles, and collapses whitespace. It takes the best match over non-empty normalized references. A span match requires a contiguous sequence of whole normalized tokens. Skipped answers score zero. The citation check uses the original article and paragraph ID. Gemini and RAGAS were outside this run.

### Three rows worth inspecting

These are examples from the dev split. The IDs join directly to the original SQuAD annotations and to [queries.csv](queries.csv).

| SQuAD ID | Observed result |
|:--|:--|
| `56e1c2eee3433e1400423135` | For a question about multi-tape Turing machines, RRF put the annotated paragraph second. Reranking moved it to first, and the returned sentence included the reference span. |
| `56e1bc3ae3433e1400423107` | For a time-complexity question, reranking moved the annotated paragraph from first to second. The returned text missed the reference span. |
| `57273d8bf1498d1400e8f501` | All four methods put the correct construction paragraph first. The extractor selected a sentence listing examples and omitted the sector name. This is an extraction error even though retrieval succeeded. |

## When the paragraph has no answer

| Test on the same 240 SQuAD negative questions | Declined | Returned text |
|:--|--:|--:|
| All 120 articles searchable | 32/240 (13.33%) | 208 |
| Restricted to the annotated paragraph | 41/240 (17.08%) | 199 |

SQuAD labels these questions unanswerable with respect to the supplied paragraph. Another paragraph might contain an answer. The first row measures behavior only. The second row isolates the known no-answer condition by filtering both search branches to that paragraph. These repeated controls do not increase the question count. The extractor often returns related text even when evidence is insufficient. An answerability check is a priority for future work.

## How the run was constructed

1. Download the original [Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) dev and train JSON files and verify the two SHA-256 digests in [the sampler](../../scripts/squad_data.py). The sample uses every dev article and the first 85 eligible train articles in seeded hash order. Each article supplies 10 answerable and two adversarial questions. Within each group the paragraphs are distinct. Duplicate question IDs and repeated question text are excluded.
2. Build one UTF-8 text document per article from **all paragraphs supplied by SQuAD** in source order. A form feed separates paragraphs so Sift's section numbers preserve the one-based annotations. Question text, reference answers and gold locations stay outside the index. The source text is a set of Wikipedia excerpts. This test covers retrieval and extraction, excluding PDF parsing, OCR and the web UI.
3. Freeze the existing [search code](../../backend/search.py) at [d85a1ae](https://github.com/snehaagarwal05/RAG_CHATBOT/commit/d85a1aec9ef6182b0f1d0f9c8f8968bb8fb2085f) and use the local neural encoder, Sift chunker, SQLite and Qdrant. The CLI uses the same rewrite, similarity search, ranking and local answer functions as the application. Each question starts with empty history. Each worker loads the fixed document scope once.
4. Compare BM25, MiniLM cosine retrieval, RRF and reranking. RRF considers up to 20 candidates from each list. The cross-encoder rescores up to 20 fused chunks, followed by the existing identifier rules. Keep up to five per method. Only the reranked list feeds the local answer extractor.
5. Join predictions to the labels by SQuAD ID after retrieval. Report raw counts by split as well as totals. This is a custom retrieval experiment on public data, separate from Stanford's hidden test and the 20-question demo.

**Timing.** With 2 concurrent CPU workers on this host, median retrieval time was 1,720.55 ms per question and p95 was 3,033.35 ms. Timing covers query rewriting, query embedding, filtered Qdrant search, BM25, fusion and reranking for all 1,440 queries. It excludes document loading, initial scope enumeration, local extraction, HTTP and rendering. The separate negative control ran concurrently for part of this measurement. Timing depends on hardware and concurrency.

## Reproduce or audit

From the repository root, use Python 3.11–3.13. Recompute the published aggregates offline with the Python standard library.

```bash
python scripts/benchmark_squad.py --verify --output reports/squad2
```

For a fresh run, use an empty output path. The first run downloads the public dataset and model weights. No API key is required.

```bash
python -m pip install -r requirements-ai.txt
python scripts/benchmark_squad.py --workers 2 --output data/squad2-run
```

The two files can also be placed in `data/squad2` as `dev-v2.0.json` and `train-v2.0.json` before starting. Use `--workers 1` to reduce parallel resource use. The index and prediction text are temporary. The summary captures package versions and backend hashes. Minor rank differences can occur across runtime versions or ties.

Each row of [queries.csv](queries.csv) uses the original question ID. A key such as `dev-001/3` denotes the third SQuAD paragraph in the document mapped by [articles.csv](articles.csv). The four ranking columns list up to five such keys in order. Blank EM, F1 and span columns mark negatives. The control flag is populated only on negatives. Offline verification checks the IDs, references, counts and aggregate calculations. To independently reproduce predictions, run the model.

### Source and attribution

Rajpurkar, Jia and Liang, [Know What You Don't Know: Unanswerable Questions for SQuAD](https://aclanthology.org/P18-2124/), 2018. Stanford distributes the [dataset](https://rajpurkar.github.io/SQuAD-explorer/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The manifests select and reorganize identifiers and article titles and add measured rankings and metrics. These derived data tables are shared under the same license. The full corpus and model weights are excluded from this repository.
