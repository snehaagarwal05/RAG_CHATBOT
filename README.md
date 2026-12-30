# Sift · Document search with page citations

[![Verify Sift](https://github.com/snehaagarwal05/RAG_CHATBOT/actions/workflows/ci.yml/badge.svg)](https://github.com/snehaagarwal05/RAG_CHATBOT/actions/workflows/ci.yml)

[Try the sample demo](https://sift-document-search.sneha-agarwa-4027.chatgpt.site/) · [Walkthrough](docs/DEMO.md) · [Evaluation](reports/squad2-v3/README.md) · [Engineering decisions](docs/ENGINEERING_DECISIONS.md)

Which internship pays more over the full term? A monthly stipend alone can give the wrong answer. Sift finds the stipend and duration in each notice, calculates the totals and links back to the pages so you can check both inputs.

Try **Compare total compensation for CS-417 and CS-471**. The sample totals are ₹96,000 and ₹1,80,000 respectively. Check page four of both notices. Then ask **What is the PPO conversion rate for CS-417?** The notices leave that out, so a reliable answer should say the information is missing.

![Sift workspace in the original release](docs/workspace.png)

## Choose a version

| | Browser sample | Full local app |
|---|---|---|
| Documents | Three fictional placement notices | Your PDFs, Word files, text, Markdown and scans |
| Search | BM25 | BM25, dense retrieval and cross-encoder reranking in neural mode |
| Answers | Sample passages and pay calculations | Local extraction, supported calculations and optional Gemini generation |
| Uploads | Disabled | Enabled |

## Run on Windows

1. Extract the complete repository into a writable folder. Install 64-bit Python 3.11–3.13.
2. Run [Start_Sift.bat](Start_Sift.bat). The first neural launch downloads dependencies and about 300 MiB of model files. Keep the terminal open.
3. Upload a document, ask a question and open the cited page. Stop the server with Ctrl+C.

For a lighter first run, [Quick_Demo.bat](Quick_Demo.bat) skips the neural models. It still needs internet for initial package installation. Reload documents after switching encoders because each uses its own index.

[Linux and macOS](docs/GUIDE.md#developer-setup) · [Docker and server setup](docs/GUIDE.md#server-options) · [Privacy and limits](docs/GUIDE.md#scope-and-privacy)

## How a question becomes an answer

```mermaid
flowchart TD
    A[Selected documents] --> B[Text extraction and OCR]
    B --> C[Chunks with page references]
    C --> D[BM25]
    C --> E[Dense search]
    D --> F[Combine and rerank]
    E --> F
    F --> G[Read passages or calculate]
    F --> H[Optional Gemini answer]
    G --> I[Check evidence]
    H --> I
    I --> J[Show sources or flag missing evidence]
```

For questions about pay, the local app can search separately for up to five role codes. A total needs a monthly amount and a duration together in the evidence. Check the quoted numbers before using the result.

![Viewing a source passage](docs/citation.png)

The default neural reader extracts English text. For cross-language search, set `SIFT_ENCODER=multi` and re-index. Hindi and Hinglish queries can retrieve English passages. Answer quality depends on the document and language.

Local search needs no API key. Enabling Gemini answers sends the question and selected evidence to Google. Cloud embeddings are a separate setting and can send document text. Keep confidential files out of cloud modes.

## How well does it work?

On 350 answerable SQuAD 2.0 development questions, the annotated paragraph appeared in the top five for **90.0% with BM25** and **95.1% after reranking**. [Compare all four rankings](docs/ENGINEERING_DECISIONS.md#where-retrieval-improves). **72.3%** received an exact answer. For 250 of 350, both the answer and citation were correct. On 70 separate no-answer controls with the paragraph supplied, the reader declined 59 times.

These scores describe different parts of the pipeline. The reader was fine-tuned on SQuAD. The [full report](reports/squad2-v3/README.md) separates development and training examples, includes regressions and describes the other retrieval datasets.

The reader returned three fewer exact answers on the development subset after a search change. Median retrieval time also fell, but CPU loads differed. [See the trade-offs and a plan for isolating the changes](docs/ENGINEERING_DECISIONS.md).

Run `python -m unittest discover -s tests -v` for tests and `python scripts/verify_release.py` to check published results offline. See the [setup and configuration guide](docs/GUIDE.md) for dependencies, OCR, answer modes, optional services and the 20-question exercise.

For a fresh check using fictional notices with different role codes, follow the [manual regression exercise](qa/sift/README.md).
