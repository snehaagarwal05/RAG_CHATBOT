# Sift local answer evaluation

> Historical comparison with the original sentence extractor. See the [current results](../squad2-v3/README.md) for the newer retrieval path.

**120 articles · 3,860 paragraphs · 5,121 chunks · 1,440 distinct questions**

Sift now extracts short answers to English factual questions and can decline when the evidence is weak. On the **350 answerable dev questions**, normalized exact match rose from 0/350 (0.00%) to **256/350 (73.14%)**. On the 70 dev questions with a known no-answer paragraph, the number of correct refusals in that paragraph rose from 14 to **61**.

[Query results](queries.csv) · [Article manifest](articles.csv) · [Runtime and metrics](summary.json) · [Code revision](https://github.com/snehaagarwal05/RAG_CHATBOT/tree/ef211a480eab4dcf3721d30354c209df9bf74cdc) · [Paired changes](comparison.json) · [Baseline report](../squad2/README.md)

## Start with the dev questions

The [pretrained English reader](https://huggingface.co/deepset/roberta-base-squad2) was fine-tuned on SQuAD 2.0. The 85 train articles come from the split used for training and may include examples the reader has seen. Their results are reported for continuity with the original benchmark. The dev slice provides the better check outside the training split. This is a custom benchmark reusing public questions, with no hidden test set. No weights were trained in this project.

All 35 dev articles contributed 350 answerable questions and 70 negative probes. Every query searched the same 120 articles, including the 85 train articles.

| Measure | Sentence baseline | Updated Sift |
|:--|--:|--:|
| Annotated paragraph ranked first | 304/350 (86.86%) | 304/350 (86.86%) |
| Annotated paragraph in the top five | 336/350 (96.00%) | 336/350 (96.00%) |
| Answer returned | 327/350 (93.43%) | 318/350 (90.86%) |
| Normalized exact answer | 0/350 (0.00%) | 256/350 (73.14%) |
| Mean token F1 | 0.1525 | 0.7879 |
| Exact answer and annotated citation | 0/350 (0.00%) | 253/350 (72.29%) |
| Reference in answer text | 241/350 (68.86%) | 273/350 (78.00%) |
| Annotated paragraph cited | 283/350 (80.86%) | 284/350 (81.14%) |
| Reference in answer text and annotated citation | 237/350 (67.71%) | 269/350 (76.86%) |
| Declined on the no-answer paragraph alone | 14/70 (20.00%) | 61/70 (87.14%) |
| Declined on negative probes across all articles | 10/70 (14.29%) | 57/70 (81.43%) |

## Comparison on the entire original sample

The same 1,200 answerable questions and 240 negative probes were paired by original ID. Blank responses on answerable questions score zero. Each negative probe was also repeated once in its labeled paragraph. These 240 controls do not increase the count of unique questions.

| Measure | Sentence baseline | Updated Sift |
|:--|--:|--:|
| Annotated paragraph ranked first | 1,053/1,200 (87.75%) | 1,053/1,200 (87.75%) |
| Annotated paragraph in the top five | 1,157/1,200 (96.42%) | 1,157/1,200 (96.42%) |
| Answer returned | 1,103/1,200 (91.92%) | 1,096/1,200 (91.33%) |
| Normalized exact answer | 3/1,200 (0.25%) | 797/1,200 (66.42%) |
| Mean token F1 | 0.1501 | 0.7626 |
| Exact answer and annotated citation | 3/1,200 (0.25%) | 788/1,200 (65.67%) |
| Reference in answer text | 847/1,200 (70.58%) | 868/1,200 (72.33%) |
| Annotated paragraph cited | 984/1,200 (82.00%) | 992/1,200 (82.67%) |
| Reference in answer text and annotated citation | 837/1,200 (69.75%) | 855/1,200 (71.25%) |
| Declined on the no-answer paragraph alone | 41/240 (17.08%) | 216/240 (90.00%) |
| Declined on negative probes across all articles | 32/240 (13.33%) | 196/240 (81.67%) |

The supporting quote included a reference answer from the annotated paragraph in **962/1,200 (80.17%)** of the answerable cases, including **280/350 (80.00%)** on dev. This is separate from the answer text itself. The script verifies the answer is drawn from the quote and the quote occurs in its retrieved chunk after whitespace normalization. An exact string match can still omit context.

The baseline returned full sentences. Even a good sentence rarely matches a short reference exactly. The more comparable containment metric rose from **70.58% to 72.33%**. On the dev slice it rose from **68.86% to 78.00%**. The reader also declined 104 answerable questions, up from 97. These trade-offs matter when interpreting the jump in exact match.

### What changed per question

| Outcome | Newly achieved | Previously achieved and now lost |
|:--|--:|--:|
| Exact match | 797 | 3 |
| Exact match plus annotated citation | 788 | 3 |
| Reference in answer text | 175 | 154 |
| Annotated citation | 89 | 81 |
| Answered a positive question | 64 | 71 |
| Declined on a no-answer paragraph | 176 | 1 |

All four retrieval methods returned the same ordered top-five paragraph IDs as before for all 1,440 questions. The comparison checks IDs, source paragraphs, answerability, dataset hashes and the document manifest before pairing.

<details>
<summary>Training split diagnostics · 850 answerable questions and 170 negative probes</summary>

| Measure | Sentence baseline | Updated Sift |
|:--|--:|--:|
| Annotated paragraph ranked first | 749/850 (88.12%) | 749/850 (88.12%) |
| Annotated paragraph in the top five | 821/850 (96.59%) | 821/850 (96.59%) |
| Answer returned | 776/850 (91.29%) | 778/850 (91.53%) |
| Normalized exact answer | 3/850 (0.35%) | 541/850 (63.65%) |
| Mean token F1 | 0.1492 | 0.7522 |
| Exact answer and annotated citation | 3/850 (0.35%) | 535/850 (62.94%) |
| Reference in answer text | 606/850 (71.29%) | 595/850 (70.00%) |
| Annotated paragraph cited | 701/850 (82.47%) | 708/850 (83.29%) |
| Reference in answer text and annotated citation | 600/850 (70.59%) | 586/850 (68.94%) |
| Declined on the no-answer paragraph alone | 27/170 (15.88%) | 155/170 (91.18%) |
| Declined on negative probes across all articles | 22/170 (12.94%) | 139/170 (81.76%) |

</details>

### Examples to audit by question ID

| ID | Observation |
|:--|:--|
| `5725d34aec44d21400f3d63c` | The BankAmericard question now returns the reference year, 1976, from the annotated Fresno paragraph. The earlier extract missed the year. |
| `572ffa79a23a5019007fcbeb` | The reader returns “Jurassic” and omits “Period”. The source quotation contains the full reference. |
| `56de15104396321400ee25b7` | The reader declined the peace treaty location question. The earlier extract contained the reference. |
| `5ad2447dd7d075001a428a68` | The new reader answered a negative control about the Gallicans that the original extractor correctly declined. |

## Interpreting the scores

- **Retrieval** counts the first matching annotated paragraph within the correct article. Each chunk consumes a rank. Search does not receive a gold article, paragraph, answerability flag or answer.
- **Answer scoring** follows the [original normalization](../../scripts/squad_scores.py). Lowercase the answer, remove ASCII punctuation and English articles, and collapse whitespace. Exact match accepts any normalized reference. Token F1 uses multiset overlap and the best reference. Span containment requires consecutive whole tokens. Shorter answers benefit on exact match and F1. Longer quotes can retain more conditions. A citation is checked by article and paragraph ID.
- **Negative probes** have a no-answer label only for their supplied paragraph. With the full corpus available, the refusal count measures behavior. Another paragraph could contain a valid answer. In the paragraph-only controls, Sift still answered **24 of 240** questions without labeled support.
- **Scope** covers English Wikipedia excerpts represented as text documents. These numbers do not estimate PDF parsing, OCR, multilingual or Gemini quality. The separate 20-question placement demo returned evidence for all 16 positives and declined all four unknowns. Its questions were used for development.

## Run details

1. Reuse the fixed [SQuAD 2.0 sample](../../scripts/squad_data.py) and the original closed SQLite/Qdrant index. The sampler verifies both release hashes, selects 10 answerable questions and two negative probes per article, and preserves every paragraph. The standalone runner builds a fresh index.
2. Run BM25, MiniLM cosine search, reciprocal rank fusion and cross-encoder reranking again with empty history. Two retrieval processes open independent copies. BM25 reuses term postings for a fixed scope. Only exact identifiers earn reranking bonuses. The final identifier check was rerun on the three questions with codes.
3. Feed the actual top five chunks to [the same local answer logic as chat](../../backend/search.py). This run streamed ranked chunks to a separate CPU reader. The standalone runner calls the reader in each worker. Neither path supplies references to the reader. For the 240 controls, restrict both search branches to the labeled paragraph, then rerank and answer.
4. The [quantized ONNX reader](https://huggingface.co/onnx-community/roberta-base-squad2-ONNX/tree/6d1aeed784b6386659454d3be72de76fad8b73db) considers at most three chunks, with at most two overlapping 512-token windows per chunk. Spans use up to 32 passage tokens. A nonpositive difference between the best span score and the no-answer score rejects that window. At a margin of 3 or more, the reader stops before the next chunk. Inputs over 192 question tokens are declined on this route. The longest question in this sample used 33 tokens. Conditional queries can take the sentence route described in the [project README](../../README.md).
5. [The scorer](../../scripts/squad_scores.py) joins the outputs to their annotations. The published tables contain identifiers and scores. Temporary prediction text, uploaded files, source corpus and models stay outside Git.

| Statistic | Baseline retrieval | Current retrieval | Current extraction |
|:--|--:|--:|--:|
| median | 1,720.55 ms | 1,243.50 ms | 269.64 ms |
| p95 | 3,033.35 ms | 2,773.34 ms | 1,018.02 ms |

Times are per question across all 1,440 searches. Retrieval includes rewriting, vector search, keyword scoring, fusion and cross-encoding. Extraction covers the local answer function. Startup, scope construction, disk handoff, indexing, controls, network and browser time are excluded. Concurrent CPU workloads differed between runs. These timings are descriptive and cannot establish an end-to-end speedup.

## Reproduce or verify

Run from the repository root. Offline checks need only Python. They validate the CSVs and recompute aggregate and paired metrics. They cannot recreate model predictions without inference.

```bash
python scripts/benchmark_squad.py --verify --output reports/squad2
python scripts/benchmark_squad.py --verify --output reports/squad2-qa
python scripts/compare_squad.py reports/squad2 reports/squad2-qa
```

To run inference again, use the default `SIFT_READER=qa` setting and a fresh output directory. Package versions and backend hashes are in [summary.json](summary.json). Use one worker if memory is limited. Timing, floating point results and tied rankings can vary.

```bash
python -m pip install -r requirements-ai.txt
python scripts/benchmark_squad.py --workers 2 --output data/squad2-new
python scripts/compare_squad.py reports/squad2 data/squad2-new
```

### Attribution

Rajpurkar, Jia and Liang, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), 2018. The article manifest and query tables select and reorganize the original identifiers and titles and add measured results. These derived tables are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Reader weights are downloaded separately. See the [model card](https://huggingface.co/deepset/roberta-base-squad2) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
