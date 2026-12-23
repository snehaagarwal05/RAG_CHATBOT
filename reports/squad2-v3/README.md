# Sift v3 evaluation

**1,440 SQuAD questions in one 120-article index, 1,920 additional retrieval questions in separate pools, and 20 scanned pages.** The sources, labels and tasks differ. Reporting a single accuracy across these experiments would be misleading.

[Article manifest](articles.csv) · [Query rankings and scores](queries.csv) · [Environment and aggregates](summary.json) · [Paired changes](comparison.json) · [Additional results](domains.csv) · [Prior run](../squad2-qa/README.md)

## What changed

The new search path runs lexical scoring alongside dense search over normalized vectors from the authorized Qdrant snapshot. It reranks up to 12 candidates for non-code queries on collections over 100 chunks, and up to 20 otherwise. Short parent sections help the reader recover surrounding text. The speed gain came with a small retrieval regression. The dev subset also lost three exact answers. The benchmark does not isolate the effect of each change.

## 1. English question answering

The seed, paragraph labels, question IDs and indexed documents match the previous run. We reused the frozen text index with 3,860 paragraphs and 5,121 chunks. Two independent CPU workers searched copies of the full index. The reader was fine-tuned on SQuAD 2.0. **Use the 35 dev articles for the more informative comparison.** The remaining 85 articles come from the training split. Both subsets have been evaluated before, so neither serves as a new blind test.

| Metric | Previous dev | Current dev | Previous combined | Current combined |
|---|---:|---:|---:|---:|
| Annotated paragraph in top 5 | 336/350 | 333/350 (95.14%) | 1,157/1,200 | 1,150/1,200 (95.83%) |
| Exact match | 256/350 | 253/350 (72.29%) | 797/1,200 | 799/1,200 (66.58%) |
| Mean token F1 | 0.7879 | 0.7838 | 0.7626 | 0.7648 |
| Exact match with annotated citation | 253/350 | 250/350 | 788/1,200 | 792/1,200 |
| Reference contained in response | 273/350 | 273/350 | 868/1,200 | 874/1,200 |
| Refusal on the labeled paragraph alone | 61/70 | 59/70 | 216/240 | 216/240 (90%) |
| Refusal when searching the full index | 57/70 | 56/70 | 196/240 | 197/240 |

Top-5 success means finding the annotated paragraph at least once. Exact match and token overlap use the best normalized reference. An empty answer to an answerable question scores zero. All 1,200 answerable questions count, including 107 refusals. The 240 negative prompts were repeated on the labeled paragraph alone. The same question can have an answer elsewhere in the corpus, so the full-index refusal count measures behavior only.

The new system gained 22 exact answers and lost 20. It cited the gold paragraph 995 times. Of 1,200 answerable cases, 50 missed that paragraph entirely in the first five. Finding a source still leaves a reading problem. Short answers can miss a unit or an important qualification. The extraction script checks quote membership and source IDs, which cannot establish that every claim is semantically correct.

| Ranking on 1,200 answerable questions | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | 876 | 1,071 | 0.7972 |
| MiniLM | 814 | 1,065 | 0.7620 |
| Reciprocal rank fusion | 925 | 1,119 | 0.8365 |
| Cross-encoder | 1,048 | 1,150 | 0.9109 |

| CPU timing across 1,440 questions | Previous median | Current median | Previous p95 | Current p95 |
|---|---:|---:|---:|---:|
| Retrieval | 1,243.50 ms | 531.27 ms | 2,773.34 ms | 1,014.12 ms |
| Local extraction | 269.64 ms | 165.09 ms | 1,018.02 ms | 525.64 ms |

Retrieval includes query rewriting and the four rankings. The CLI invokes local extraction directly. HTTP, disk ingestion, model startup, PDF parsing, chat tools, translation, linked search and Gemini are outside this test. CPU contention and concurrent jobs varied between runs. These timings describe the measured runs only.

## 2. Additional retrieval checks

[Row data](domains.csv) · [Summary](domains.json) · [Dataset revisions and checksums](../../scripts/benchmark_domains.py)

Each task uses its own candidate pool. Hit@5 requires at least one relevant item. All@5 requires every labeled item in the first five. The sampler excludes repeated case-folded, whitespace-normalized question texts and excludes matching SQuAD IDs for XQuAD. Related articles can overlap across datasets. These checks measure evidence retrieval only.

| Source | Scope | Questions | Hit@5 | All@5 |
|---|---|---:|---:|---:|
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Validation distractor sets, 4,433 distinct titles across question-specific contexts | 450 | 444 | 345 |
| [QASPER](https://allenai.org/data/qasper) | Within 119 dev papers, text evidence present verbatim | 150 | 92 | 59 |
| [FinQA](https://github.com/czyssrs/FinQA) | Within 177 test sources, table rows and prose | 220 | 202 | 160 |
| [XQuAD](https://huggingface.co/datasets/google/xquad) Hindi → Hindi | Vector search over 240 Hindi paragraphs | 450 | 386 | 386 |
| XQuAD Hindi → English | Different questions over 240 aligned English paragraphs | 450 | 379 | 379 |
| [Natural Questions pairs](https://huggingface.co/datasets/sentence-transformers/natural-questions) | 200 selected train pairs searched together | 200 | 188 | 188 |

HotpotQA uses an entity-based second search after BM25. Complete evidence rose from 316/450 (70.22%) to 345/450 (76.67%). These are supporting **titles** in the provided distractor contexts. QASPER, FinQA and the paired Natural Questions subset use BM25. FinQA uses pre-parsed tables, so this score says nothing about PDF table extraction or arithmetic accuracy. The XQuAD runs use multilingual MiniLM and distinct sets of questions. They do not measure generated Hindi answers. Long research papers remain a weak point.

Tesseract returned nonempty text for **20/20** distinct [ViDoRe DocVQA](https://huggingface.co/datasets/vidore/docvqa_test_subsampled) test images. The test split lacks answer labels here. A nonempty page can still contain errors. No OCR character or answer accuracy is claimed.

## 3. Reading confidence, model review and load

The [margin study](bands.json) sampled 400 separate SQuAD train examples outside the 120 articles, with 300 positives and 100 negatives. The reader saw only the individual paragraph. It emitted 292 spans. Exact matches were 17/33 below a margin of 3, 60/88 from 3 up to 7 and 148/171 at 7 or above. These are descriptive group frequencies, independent of the application retrieval step. They cannot predict whether an individual answer is correct.

[Local RAGAS output](ragas.json) records a CPU run with RAGAS 0.4.4, llama-cpp-python 0.3.38 and [Qwen2.5 1.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). On **three fictional sample answers only**, mean faithfulness was 1.000, answer relevancy 0.325, context precision 0.883 and context recall 1.000. Two relevancy scores were zero. A small model judging three answers is a smoke test for the scoring pipeline. These numbers cannot establish general reliability. Gemini was not called.

[Lite requests](load-lite.json) · [Neural requests](load-neural.json)

| Concurrent clients | HTTP 200 in each mode | Exact cache hits in each mode | Lite p95 | Neural p95 |
|---|---:|---:|---:|---:|
| 10 | 10/10 | 0 | 39.36 ms | 1,137.94 ms |
| 25 | 25/25 | 15 | 74.61 ms | 1,790.74 ms |
| 50 | 50/50 | 50 | 115.60 ms | 237.56 ms |

One loopback FastAPI server per mode, one request per guest per burst after initialization, 20 repeated prompts and three shared sample PDFs. Bursts ran in ascending order while other tests shared the CPU. The final burst reused cached rankings throughout. HTTP success includes appropriate refusals. A production throughput estimate needs sustained, varied traffic with cold caches and larger private collections.

## Reproduce

Run the first command offline in the repository. It recomputes the two SQuAD tables and paired differences, the retrieval counts, OCR coverage, score bands and load summaries, and checks judge score ranges. Original model outputs and corpus membership require the source datasets to regenerate. Counts of distinct underlying sources come from the full data run.

```bash
python scripts/verify_release.py
python -m pip install -r requirements-bench.txt
python scripts/benchmark_squad.py --workers 2 --dataset data/squad2 --output data/v3-run
python scripts/compare_squad.py reports/squad2-qa data/v3-run
python scripts/benchmark_domains.py data/domains data/domains-run
python scripts/calibrate.py data/squad2 data/bands.json
python scripts/load_test.py lite data/load-lite.json
python scripts/load_test.py neural data/load-neural.json
```

Use Python 3.12 with Tesseract and English language data. Choose fresh output directories. The benchmark downloads datasets and model weights and checks source file hashes. Runtime versions, source hashes and reader revision are in the JSON summary. To repeat the optional judge, use a separate environment with requirements-eval.txt and llama-cpp-python 0.3.38. Download qwen2.5-1.5b-instruct-q4_k_m.gguf from the linked model repository and pass its path to `python scripts/local_judge.py PATH_TO_GGUF`. Check the file digest against ragas.json. Model output and timing can vary.

Credit goes to the authors of [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), HotpotQA, XQuAD, QASPER, FinQA, Natural Questions and ViDoRe. Each linked source retains its own terms. The report contains derived scores, identifiers and hashes. Dataset text, user uploads and model weights are excluded.
