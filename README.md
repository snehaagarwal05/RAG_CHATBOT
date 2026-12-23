# Sift · Document question answering

Ask questions across PDFs, Word files, plain text, Markdown and images. Open a source to see the exact page and supporting passage. Select one document to restrict retrieval, or select several to compare them.

![Document workspace](docs/workspace.png)

## SQuAD 2.0 benchmark

Sift searched **120 article documents** for each of **1,440 questions**. Of the 1,200 answerable questions, the reranker placed the annotated paragraph in the top five for **1,157/1,200 (96.42%)**. The local reader returned an exact answer with the annotated citation for **788/1,200 (65.67%)**.

**Start with the dev results.** The pretrained reader was fine-tuned on SQuAD 2.0. This custom sample includes 85 train articles and 35 dev articles, all searched together. The 240 negative probes are also run against their annotated paragraph alone to test abstention.

| Metric | Dev baseline | Dev updated | All articles, updated |
|:--|--:|--:|--:|
| Paragraph Hit@5 | 336/350 (96.00%) | 336/350 (96.00%) | 1,157/1,200 (96.42%) |
| Normalized exact match | 0/350 (0.00%) | 256/350 (73.14%) | 797/1,200 (66.42%) |
| Mean token F1 | 0.1525 | 0.7879 | 0.7626 |
| Exact answer and annotated citation | 0/350 (0.00%) | 253/350 (72.29%) | 788/1,200 (65.67%) |
| Declined on a no-answer paragraph | 14/70 (20.00%) | 61/70 (87.14%) | 216/240 (90.00%) |

The earlier version returned full sentences, which rarely match a short answer exactly. The share of dev responses containing the reference answer increased from **68.86% to 78.00%**. A short answer can omit a qualifier. Open its source to read the supporting sentence. The in-app benchmark still uses 20 placement questions. These SQuAD scores cover English text retrieval and local extraction only.

[Results and limitations](reports/squad2-qa/README.md) · [Per-question scores](reports/squad2-qa/queries.csv) · [Original run](reports/squad2/README.md) · [Runner](scripts/benchmark_squad.py)

## Run on Windows

Use **Code → Download ZIP** on GitHub and extract the complete archive to a short, writable path such as `D:\Sift`. You can also clone this repository. Use 64-bit Python 3.11 through 3.13. Double-click **Start_Sift.bat**. It creates a private virtual environment, installs packages, starts FastAPI and opens [the workspace](http://127.0.0.1:8000). Leave the window open until you finish. Use Ctrl+C to stop it.

The first neural launch downloads Python packages and about 300 MiB of local models and tokenizer files from Hugging Face. Allow additional disk space for the environment and your documents. The compiled React app and its fonts are included. No separate database server, GPU, Node.js or API key is needed to use local search.

**Quick_Demo.bat** skips neural downloads. It uses hashed word features and a lexical scoring rule. It needs internet for the first Python package installation. Each encoder has a separate document index, so reload your files if you change encoder.

If the terminal reports a busy port, close the other instance or run `Start_Sift.bat --port 8050` from Command Prompt. If the browser does not appear, open the URL printed by the launcher. If a long-path error occurs, extract to a shorter path and rerun. To repair package installation, run `.venv\Scripts\python.exe -m pip install -r requirements-ai.txt` after setup. The app needs a single running server per storage directory.

## First demonstration

1. Click the suggested stipend comparison. Sift imports the three fictional PDFs from `sample/` and selects them.
2. Open both source chips. Each figure has its own PDF and page reference.
3. Click **New chat**. Ask “When does CS-417 close?” and then “What about its stipend?” Inspect **Retrieval details** to see the rewritten query.
4. Ask “What is the PPO conversion rate for CS-417?” The sample notices omit this information.
5. Select **Evaluation → Run benchmark**. Export the CSV and inspect questions that require two documents.

Changing the file selection or starting a new chat clears current conversational context. Chat history is held in the current tab. The app uses the five previous questions for simple follow-ups. It can carry forward a role code or topic, but ambiguous follow-ups can still need an explicit subject.

![Evidence drawer](docs/citation.png)

## Choose an answer mode

| Mode | What happens |
| --- | --- |
| Local extracts | The default neural mode can return a short answer with a longer supporting quote. Comparisons and conditional questions retain the passage wording. Check the source for units and conditions. |
| Gemini | An optional model composes answers from up to five retrieved passages. The server checks source IDs, exact quotes after whitespace normalization, and numerical consistency. A matching quote does not establish semantic entailment. Always inspect important evidence. |

To enable generation in Windows PowerShell, run the following once from the project folder, then paste your key into the new file. Keep it on your own machine.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `GEMINI_API_KEY` and restart the full launcher. Open the search settings next to the paperclip and choose **Gemini**. The default model is `gemini-3.1-flash-lite`. Change `GEMINI_MODEL` in the environment file if needed. When you choose Gemini, the question with any resolved context, source filenames and retrieved text are sent to Google. This may consume quota or incur charges. Avoid sending confidential documents.

The default `SIFT_ENCODER=neural` keeps embeddings local. Set `SIFT_ENCODER=gemini` only if you want to send document text, sentences and questions to Google for `gemini-embedding-001` embeddings. This also affects benchmark input. Cloud embedding is independent of answer generation. Changing embedding models requires a fresh index. The optional cloud encoder still uses the local cross-encoder.

### Local reading and abstention

In neural mode, `SIFT_READER=qa` uses an English extractive reader on CPU. It reads up to three ranked chunks. Each answer comes from a contiguous span of at most 32 model tokens. A span must beat the no-answer score. A margin of at least 3 ends the search early. The margin measures the difference between the span score and the no-answer score. A rejected span leaves the answer empty. Open the source chip to see the surrounding quotation.

Summaries, comparisons, yes/no questions, recognized Hinglish prompts and coded placement notices use the sentence extractor to preserve context. This route can still select related but unhelpful text. For placement questions, Sift checks selected fields such as age, joining date and stipend against the actual quote. It can display competing stipend figures from separate retrieved documents for the same code. It cannot decide which notice is authoritative or compute differences between offers.

Set `SIFT_READER=sentences` in `.env` and restart to skip the additional reader download and keep the same neural index. Lite and cloud-embedding modes use the sentence extractor for local answers. `GET /api/info` lists the available local reader. The new reader uses [deepset's RoBERTa SQuAD 2.0 model](https://huggingface.co/deepset/roberta-base-squad2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) via the [quantized ONNX conversion](https://huggingface.co/onnx-community/roberta-base-squad2-ONNX/tree/6d1aeed784b6386659454d3be72de76fad8b73db). Weights download to the local model cache.

## How search works

| Step | Implementation |
| --- | --- |
| Extract | PyMuPDF preserves physical PDF page numbers. Word paragraphs and tables retain section order. Text and Markdown use section references. Ruled PDF tables get a row-wise extraction when possible. |
| OCR | Tesseract processes image files and PDF pages without extractable text. Install the Tesseract executable with English data and put it on PATH. Sift also checks common Windows locations. The information button shows detection status. For additional languages install their data and set OCR_LANGUAGE, for example eng+hin. |
| Chunk | Split on sentence and paragraph boundaries within each page. On long pages, compare neighboring vectors to detect topic shifts. Bound passages to 155 words and reuse a short trailing sentence on size splits. |
| Index | SQLite stores file bytes and extracted pages. Embedded Qdrant stores chunk metadata and cosine vectors. Duplicate bytes are detected per browser workspace. |
| Retrieve | BM25 reuses a keyword index for the most recent document selection. Workspace and document access are checked on every request. Adding or removing a file clears the index. Local MiniLM ranks by vector similarity. Both branches use the same selected document IDs. Reciprocal rank fusion adds 1 / (60 + rank) over up to 20 hits per list. |
| Rerank | The MS MARCO MiniLM cross-encoder jointly scores the query and up to 20 fused hits. Exact letter-number codes receive a bonus. When several codes occur, the system attempts to keep one passage for each. The final context contains up to five passages. |
| Answer | Return an answer span with its surrounding quote, selected sentences, or validated Gemini claims. A source chip opens the page. Highlights depend on searchable PDF text. OCR, table and image results also provide a text excerpt. |

Ranking scores measure relevance. They are not calibrated probabilities. English is the main language of the local models. The keyword normalizer includes a few common Hinglish terms. No guarantee of full multilingual support is implied.

## Reproduce the 20-question in-app demo

The built-in development set contains 12 pages across three fictional placement notices, 16 answerable questions and four questions without evidence. All four methods use the same corpus and page labels. The dataset was used during development, so report these as sample results only. Do not describe these figures as production answer accuracy or as a measured improvement over an earlier repository.

| Search method | Hit@1 | Recall@5 | Precision@5 | All required pages@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 81.25% | 90.625% | 20.00% | 87.50% |
| Vector | 56.25% | 90.625% | 21.25% | 87.50% |
| Hybrid | 81.25% | 96.875% | 22.50% | 93.75% |
| Hybrid + rerank | 93.75% | 100.00% | 23.75% | 100.00% |

The original [in-app demo run](reports/neural-20261219-102357.json) correctly declined the four missing-answer questions and returned passages for all 16 answerable questions. Median combined search time was 111.7 ms on the test machine. This measures a warm pipeline that computes all four rankings. It excludes ingestion, generation, startup and browser time. Results vary with hardware and package versions. The dashboard image is from a separate run.

Hit@1 counts questions whose first page was relevant. Recall@5 averages the fraction of required pages found. Precision@5 divides the number of matching pages by five, with empty positions counting as misses. Most questions require only one page. All required pages@5 counts a comparison as successful only if both pages are present. Unsupported questions are excluded from these four metrics.

Run these after installation from Windows PowerShell. The tests use temporary storage and simulate Gemini responses. OCR tests skip when Tesseract is unavailable.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:SIFT_TEST_NEURAL = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\benchmark.py
```

The command writes CSV and JSON reports to `reports/`. JSON includes the questions, gold labels, top pages, excerpts and timings. Use `--lite` for a lightweight comparison. The original sample answers are in `sample/questions.json`. For a better estimate, freeze your pipeline first, then collect independent documents and questions with manually verified page labels and answer checks.

![Evaluation dashboard](docs/evaluation.png)

### Optional RAGAS review

With the Gemini key configured, install the optional dependency set and restart. RAGAS is excluded from the standard setup to save time and disk space.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
```

Run a benchmark. The optional **Score three samples** button uses Gemini as a judge for the first three non-empty local sample answers, evaluating faithfulness and answer relevancy. It sends example data to Google and can incur charges across several calls. It does not evaluate your private uploads. These model-based estimates need human review. The adapters were exercised with simulated responses. No live Gemini or RAGAS scores are included.

## Developer setup

For Linux or macOS with Python 3.12, use the following commands from the project root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ai.txt
.venv/bin/python run.py
```

To edit the frontend, install Node.js 22.12+ and use `npm ci` inside `frontend/`. Run `npm run dev` while the backend runs on port 8000. The development server proxies API requests. Run `npm run build` to replace the static app in `web/`.

For a local container, run `docker compose up --build`. The compose file binds the service to the host's loopback address and persists data in a named volume. Tesseract is included in the Dockerfile. The container definition is supplied for local use and was not run during packaging.

| Folder | Contents |
| --- | --- |
| backend | FastAPI, extraction, ranking, Qdrant and SQLite storage, evaluation, optional judge |
| frontend | React source and npm lockfile |
| web | Built assets served by FastAPI |
| sample | Three fictional notices and the evaluation questions |
| reports | SQuAD 2.0 evaluation and in-app demo results |
| tests | Integration tests for both modes |
| scripts | Command-line benchmark |
| docs | Screenshots and demo notes |

## Scope and privacy

This is a local portfolio app. It uses a random browser cookie to separate document collections. It has no account login or production access controls. Keep the server on localhost. Local files and embeddings are unencrypted under `data/`. Clearing cookies loses access to that browser collection without removing the stored data. Remove documents through the sidebar before clearing browser data. Never commit `.env`, local data or model caches. Upload trusted files only. Limits are 15 MB per upload, 120 PDF pages and 600,000 characters per document. Highly complex scans and borderless tables can need manual extraction checks.

This version replaces the original Mini RAG demo. Run it from the repository root. It does not read legacy pickle files. Upload the originals to create fresh, page-aware embeddings. See `notices/` for bundled frontend licenses and the AGPL text for the PyMuPDF dependency. Review third-party licensing before distributing a modified or hosted application.

[FastEmbed models](https://qdrant.github.io/fastembed/examples/Supported_Models/) · [Qdrant](https://github.com/qdrant/qdrant-client) · [Gemini SDK](https://ai.google.dev/gemini-api/docs/libraries) · [RAGAS](https://docs.ragas.io/) · [PyMuPDF](https://pymupdf.readthedocs.io/)
