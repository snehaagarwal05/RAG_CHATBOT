# Sift · Document question answering

[Try the browser demo](https://sift-document-search.sneha-agarwa-4027.chatgpt.site) · [Read the evaluation](reports/squad2-v3/README.md) · [Run on Windows](#run-on-windows) · [Three-minute walkthrough](docs/DEMO.md)

Ask questions about PDFs, Word documents, text, Markdown or scans. Sift shows the supporting passage and opens the original page. Ask **“Compare total compensation for CS-417 and CS-471.”** The sample gives ₹96,000 and ₹1,80,000 from two different PDFs. Inspect both fourth pages to check the monthly stipends and durations.

The [public demo](demo/) searches 12 pages from three fictional placement notices with browser-side BM25 and a pay calculator. It has no account, upload or remote inference service. The full React and FastAPI application runs locally with neural search, document upload, saved conversations and optional cloud answers.

## What the full app does

- **Find the right passage.** Choose files, a filename fragment or a page. Combine BM25 with dense vectors and a cross-encoder. Optional linked search uses entities from the first pass for a second retrieval.
- **Check the answer.** Follow source chips, compare role codes, inspect conflicting stipends and see the retrieval, reading and cache timings. Rule-based tools handle supported stipend totals, date differences, common programming languages and simple arithmetic.
- **Work in English, Hindi or Hinglish.** Some placement terms expand into English. For cross-language passage search, set `SIFT_ENCODER=multi` and re-index files. This encoder uses multilingual MiniLM with similarity scoring. The English extractive reader runs in neural mode.
- **Return to a conversation.** Create an account or use a separate guest workspace. Background uploads, a chat history panel, mobile layout, light and dark themes, and streamed progress are included. The server checks quotes before streaming answer text.
- **Evaluate changes.** The Evaluation tab separates the 20-question placement exercise from the published real-data runs. The [verification script](scripts/verify_release.py) checks the published tables offline.

## Results on real questions

**3,360 distinct questions** across separate tests. The main SQuAD 2.0 run searches one index of **120 articles, 3,860 paragraphs and 5,121 chunks** for 1,440 questions. Another 1,920 test retrieval on HotpotQA, QASPER, FinQA, XQuAD and Natural Questions. A separate OCR check covers 20 scanned pages.

| SQuAD metric | Previous dev | Current dev | Current train + dev |
|---|---:|---:|---:|
| Paragraph in top 5 | 96.00% | 95.14% | 95.83% |
| Exact answer | 73.14% | 72.29% | 66.58% |
| Mean token F1 | 0.7879 | 0.7838 | 0.7648 |
| Exact answer with correct citation | 253/350 | 250/350 | 792/1,200 |
| Refusal on a known no-answer paragraph | 61/70 | 59/70 | 216/240 |

The reader was trained on SQuAD. Start with the 35 dev articles. Across the full sample the new version retrieved the annotated paragraph seven fewer times and returned two more exact answers. Median retrieval time went from 1,243.50 ms to 531.27 ms in separate CPU runs. Workload varied. Linked search on HotpotQA improved complete supporting-title coverage from 316/450 to 345/450. [Read the methods, regressions, load tests and three-answer local RAGAS review](reports/squad2-v3/README.md).

![Document workspace from the original release](docs/workspace.png)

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

Start a new chat to clear the current context. Reopen a conversation from the sidebar. Follow-ups use recent questions to carry forward a role code or topic. Use an explicit subject when the reference is ambiguous. Sign in before uploading files that you want to revisit from another browser. Guest collections stay separate from your account.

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
| Extract | PyMuPDF preserves physical PDF page numbers. Word paragraphs and tables retain section order. Text and Markdown use section references. Two-column pages use block ordering when a column gap is detected. Ruled tables retain header labels when detected. |
| OCR | Tesseract processes image files and PDF pages without extractable text. Install the Tesseract executable with English data and put it on PATH. Sift also checks common Windows locations. The information button shows detection status. For additional languages install their data and set OCR_LANGUAGE, for example eng+hin. |
| Chunk | Split on sentence and paragraph boundaries within each page. On long pages, compare neighboring vectors to detect topic shifts. Bound passages to 155 words and reuse a short trailing sentence on size splits. |
| Index | SQLite stores file bytes and extracted pages. Embedded Qdrant stores chunk metadata and cosine vectors. Duplicate bytes are detected within a workspace. Short parent sections supply context for reading. |
| Retrieve | BM25 and exact cosine search run concurrently on the most recent authorized selection. Up to 128 query embeddings and 64 rankings are cached within the selection. Near-match reuse requires the same ordered terms and numbers plus cosine similarity of at least 0.995. Workspace and document access are checked on every request. Adding or removing a file clears the index. Local MiniLM ranks by vector similarity. Both branches use the same selected document IDs. Reciprocal rank fusion adds 1 / (60 + rank) over up to 20 hits per list. |
| Rerank | Neural mode scores up to 20 fused hits with MS MARCO MiniLM. For ordinary queries without codes on collections above 100 chunks, the limit is 12. Exact letter-number codes receive a bonus. When several codes occur, the system attempts to keep one passage for each. A normal ranking returns five passages at most. Two-code comparisons may add evidence from separate searches. |
| Answer | Return an answer span with its surrounding quote, selected sentences, or validated Gemini claims. A source chip opens the page. Highlights depend on searchable PDF text. OCR, table and image results also provide a text excerpt. |

Ranking scores measure relevance. Reader confidence bands show historical exact matches on a separate 400-example sample. Each group includes only emitted spans. Always inspect dates, units, conditions and conflicting sources. Linked search is a two-pass heuristic, and complex tables and cross-document reasoning can fail.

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

Run a benchmark. The optional **Score three samples** button uses Gemini as a judge for the first three non-empty local sample answers, evaluating faithfulness, answer relevancy, context precision and context recall. It sends example data to Google and can incur charges across several calls. It does not evaluate your private uploads. These model-based estimates need human review. The Gemini adapter was exercised with simulated responses. A separate [local RAGAS run](reports/squad2-v3/ragas.json) used Qwen on three sample answers.

## Developer setup

For Linux or macOS with Python 3.12, use the following commands from the project root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ai.txt
.venv/bin/python run.py
```

To edit the frontend, install Node.js 22.12+ and use `npm ci` inside `frontend/`. Run `npm run dev` while the backend runs on port 8000. The development server proxies API requests. Run `npm run build` to replace the static app in `web/`.

## Server options

Run `docker compose up --build` for one local instance with Tesseract, English and Hindi OCR data, a persistent volume and a loopback port. For PostgreSQL and Redis, put a long URL-safe `SIFT_POSTGRES_PASSWORD` in a private .env file and run the following command.

```bash
docker compose -f compose.yaml -f compose.server.yaml up --build
```

For native server connections install `requirements-server.txt` and set `DATABASE_URL` and `REDIS_URL`. PostgreSQL stores accounts, revocable sessions and chat turns. Redis stores request counters. The defaults are SQLite and in-process counters. Files and pages stay in SQLite and vectors stay in embedded Qdrant with either setup. Keep one worker per data directory. The indexing queue is in process and pending jobs can be lost on restart. Changing storage backends or encoders does not migrate existing accounts or collections.

The [Render blueprint](render.yaml) describes a sample-only Lite service with HTTPS cookies. Its deployment requires a connected Render account. The public browser demo above runs independently. Set `SIFT_DEMO=1` for a sample-only server that disables private uploads, persistence of conversations, signup and cloud answers. `GET /healthz` reports the encoder and `GET /api/metrics` exposes process-level counts. See the running [API reference](http://127.0.0.1:8000/docs) for authentication, document, job, conversation, streaming chat and evaluation endpoints.

## Verification

Run `python -m unittest discover -s tests -v` for the default suite and `python scripts/verify_release.py` to check published scores. The release passed 115 tests in both the default and neural-enabled configurations locally. Workspace tests always use Lite to isolate business logic. Additional browser checks covered signup, comparisons, citations, history and mobile layout. PostgreSQL and Redis were exercised with local servers. Container execution requires a Docker engine.

## Scope and privacy

Use trusted files and keep the full service local by default. The app hashes passwords with Argon2 and uses signed, revocable sessions. The generated local signing key lives in the data directory unless `SIFT_SECRET` is set. For an HTTPS reverse proxy configure `SIFT_HTTPS=1` and exact allowed hosts in `SIFT_HOSTS`. The default write limit is 120 requests per minute per workspace identity. Account attempts have a separate limit. There is no password recovery, document encryption at rest, durable distributed queue or independent security audit.

Guest access depends on the browser cookie. Clearing cookies or logging out can lose access to a guest collection without erasing files. Remove sensitive documents and chats through the application before leaving. Keep .env, data and model caches private. Upload limits are 15 MB per file, 120 PDF pages and 600,000 characters per document. OCR and table extraction require manual checks. The app does not load legacy pickle files.

See [notices](notices/) for frontend licenses and the AGPL text for PyMuPDF. Review the terms for each dependency, model and dataset before redistribution or hosting.

[FastEmbed](https://qdrant.github.io/fastembed/examples/Supported_Models/) · [Qdrant](https://github.com/qdrant/qdrant-client) · [Gemini SDK](https://ai.google.dev/gemini-api/docs/libraries) · [RAGAS](https://docs.ragas.io/) · [PyMuPDF](https://pymupdf.readthedocs.io/)
