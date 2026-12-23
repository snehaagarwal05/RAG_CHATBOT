import snapshot from "../../reports/squad2-v3/summary.json";
import domains from "../../reports/squad2-v3/domains.json";
import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Moon,
  Sun,
  UserRound,
  History,
  Calculator,
  ArrowUp,
  ArrowUpRight,
  BarChart3,
  BookOpen,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clipboard,
  CloudUpload,
  Download,
  Layers3,
  LoaderCircle,
  MessageCircle,
  PanelLeft,
  Paperclip,
  Play,
  Plus,
  ScanText,
  Trash2,
  X,
  FlaskConical,
  Clock3,
  BookCopy,
  SlidersHorizontal,
  MessageSquareText,
  Info,
} from "lucide-react";
import "./style.css";

const methodNames = {
  rerank: "Hybrid + rerank",
  hybrid: "Hybrid",
  vector: "Vector",
  bm25: "BM25",
};
const examples = [
  "What is the application deadline for CS-417?",
  "Compare the total compensation for CS-417 and CS-471.",
  "AI-208 mein ghar se kaam kar sakti hu kya?",
];
const prompts = [
  "Summarize the main points.",
  "What are the important deadlines?",
  "What are the eligibility requirements?",
];
const post = (url, obj) =>
  api(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(obj),
  });
async function api(path, opts = {}) {
  const r = await fetch("/api/" + path, opts);
  if (!r.ok) {
    let m;
    try {
      m = (await r.json()).detail;
    } catch {}
    throw new Error(
      typeof m === "string"
        ? m
        : "Could not complete that request. Check the local server.",
    );
  }
  return r.json();
}
async function streamChat(body, onEvent) {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const message = (await response.json().catch(() => ({}))).detail;
    throw new Error(
      typeof message === "string"
        ? message
        : "Check your question and filters.",
    );
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.result) return event.result;
        onEvent(event);
      }
    }
  } finally {
    reader.releaseLock();
  }
  throw new Error(
    "The response ended early. Check chat history before retrying.",
  );
}

function Account({ close, current }) {
  const [signup, toggle] = useState(false),
    [err, error] = useState(""),
    [busy, wait] = useState(false);
  async function submit(e) {
    e.preventDefault();
    wait(true);
    error("");
    const form = new FormData(e.currentTarget);
    try {
      await post(
        "auth/" + (current ? "logout" : signup ? "signup" : "login"),
        current ? {} : Object.fromEntries(form),
      );
      window.location.reload();
    } catch (x) {
      error(x.message);
      wait(false);
    }
  }
  return (
    <div className="veil" onClick={close}>
      <form
        role="dialog"
        aria-label="Account"
        className="modal account"
        onClick={(e) => e.stopPropagation()}
        onSubmit={submit}
      >
        <div className="row between">
          <h2>
            {current
              ? "Signed in as " + current
              : signup
                ? "Create account"
                : "Sign in"}
          </h2>
          <button type="button" aria-label="Close" onClick={close}>
            <X />
          </button>
        </div>
        {!current && (
          <>
            <p>
              Access saved chats and documents on this server. Guest files stay
              in the guest workspace.
            </p>
            <label>
              Username
              <input
                required
                autoComplete="username"
                name="username"
                minLength={3}
                maxLength={40}
              />
            </label>
            <label>
              Password
              <input
                type="password"
                required
                minLength={10}
                maxLength={128}
                placeholder="10 or more characters"
                name="password"
                autoComplete={signup ? "new-password" : "current-password"}
              />
            </label>
          </>
        )}
        {err && <p role="alert">{err}</p>}
        <button className="primary" disabled={busy}>
          {current ? "Sign out" : signup ? "Create account" : "Sign in"}
        </button>
        {!current && (
          <button
            type="button"
            onClick={() => {
              toggle(!signup);
              error("");
            }}
          >
            {signup ? "Use existing account" : "Create an account"}
          </button>
        )}
      </form>
    </div>
  );
}

function Illustration() {
  return (
    <svg className="illustration" viewBox="0 0 212 134" aria-hidden="true">
      <defs>
        <linearGradient id="fold" x1=".2" y1="0" x2=".85" y2="1">
          <stop stopColor="#ffd677" />
          <stop offset="1" stopColor="#efad35" />
        </linearGradient>
        <linearGradient id="sheet">
          <stop stopColor="#fff" />
          <stop offset="1" stopColor="#fffbef" />
        </linearGradient>
      </defs>
      <ellipse cx="105" cy="119" rx="79" ry="6" fill="#deddd3" opacity=".56" />
      <g
        stroke="#244738"
        strokeWidth="2.2"
        strokeLinejoin="round"
        strokeLinecap="round"
      >
        <path
          d="M51 111 38 43q-1-7 5-7l32-3 10 10 65-4q6 0 7 8l7 61-98 6Z"
          fill="#e4a139"
        />
        <g transform="rotate(-10 100 60)">
          <rect x="65" y="16" width="64" height="79" rx="5" fill="#cee6d3" />
          <path d="m78 30 32 0M78 39h42M78 48h19" stroke="#6b9c89" />
        </g>
        <g transform="rotate(9 115 55)">
          <path d="M93 12h39l18 17v67H87V18q0-6 6-6Z" fill="url(#sheet)" />
          <path d="M132 12v16h18" fill="#e7eadf" />
          <path d="M99 29h18m-18 9h36m-36 9h26" stroke="#668f78" />
        </g>
        <path
          d="M53 114Q48 114 49 106L53 65q1-7 8-7l107-3q6 0 4 7l-10 47q-1 6-7 6Z"
          fill="url(#fold)"
        />
        <path d="m64 70 27-1" stroke="#ffefbf" strokeWidth="5" />
        <circle cx="141" cy="78" r="24" fill="#2c8064" />
        <circle cx="141" cy="78" r="18.5" fill="#f1fff6" />
        <path d="m159 95 8 9" strokeWidth="6" />
        <path d="m164 101 5-4 16 14q5 4 0 9-4 4-8 0l-15-15z" fill="#245f4a" />
        <path
          d="M130 78q1-8 9-10"
          fill="none"
          stroke="#9dceba"
          strokeWidth="3"
        />
        <path
          d="M25 61q0 10 10 11-10 1-10 11-1-10-11-11 10-1 11-11Zm154-43q1 12 12 13-11 1-12 13-1-12-12-13 11-1 12-13Z"
          fill="#e9bf53"
          strokeWidth="1.6"
        />
        <path d="m33 20-6-6m16 4-1-8M19 26l7 2m161 44 5-3" stroke="#4e836a" />
      </g>
    </svg>
  );
}
function Spinner() {
  return <LoaderCircle className="spin" size={16} />;
}
function SourcePanel({ source, close }) {
  const [page, setPage] = useState(source.page),
    [data, setData] = useState(null),
    [image, setImage] = useState(null),
    [error, setError] = useState("");
  useEffect(() => {
    let live = true,
      url;
    setImage(null);
    setData(null);
    setError("");
    const key = "documents/" + source.doc_id + "/" + page;
    api(key)
      .then((d) => {
        if (!live) return;
        setData(d);
        if (d.preview)
          fetch("/api/" + key + "/preview", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              quote: page === source.page ? source.quote : "",
            }),
          })
            .then((r) => {
              if (!r.ok) throw Error();
              return r.blob();
            })
            .then((b) => {
              if (live) {
                url = URL.createObjectURL(b);
                setImage(url);
              }
            })
            .catch(() => {});
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [source, page]);
  return (
    <div className="veil" onClick={close}>
      <section
        className="drawer"
        onClick={(e) => e.stopPropagation()}
        aria-label="Source details"
      >
        <div className="row between">
          <b className="row">
            <ScanText size={17} /> Source details
          </b>
          <button onClick={close} aria-label="Close source">
            <X />
          </button>
        </div>
        <h2>{source.name}</h2>
        {source.quote && page === source.page && (
          <blockquote>
            <small>SUPPORTING TEXT</small>
            {source.quote}
          </blockquote>
        )}
        {error ? (
          <p>{error}</p>
        ) : !data ? (
          <Spinner />
        ) : (
          <>
            <div className="row between paging">
              <button disabled={page < 2} onClick={() => setPage(page - 1)}>
                <ChevronLeft /> Previous
              </button>
              <span>
                {data.label} {page} / {data.count}
              </span>
              <button
                disabled={page >= data.count}
                onClick={() => setPage(page + 1)}
              >
                Next <ChevronRight />
              </button>
            </div>
            {image && (
              <img alt={"Original " + data.label + " " + page} src={image} />
            )}
            <details open={!image}>
              <summary>Extracted text · {data.method}</summary>
              <div className="pageText">
                {data.text || "No text extracted on this page."}
              </div>
            </details>
          </>
        )}
      </section>
    </div>
  );
}
function Answer({ item, open }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="turn">
      <div className="question">{item.question}</div>
      <div className="answer">
        <div className="row author">
          <img src="/mark.svg" alt="" />
          Sift <span>{item.gemini ? "Gemini" : "Local extracts"}</span>
        </div>
        {item.summary && (
          <div className="insight">
            <Calculator size={18} />
            <strong>{item.summary}</strong>
          </div>
        )}
        {item.claims.length ? (
          item.claims.map((c, i) => (
            <div key={i} className="claim">
              <p>{c.text}</p>
              <button className="cite" onClick={() => open(c.source)}>
                <BookOpen /> <span>{c.source.name}</span> · {c.source.label}{" "}
                {c.source.page}
                <ArrowUpRight />
              </button>
            </div>
          ))
        ) : (
          <p>{item.answer}</p>
        )}
        <div className="proof">
          {item.confidence && <span>{item.confidence}</span>}
          {item.tools?.map((t) => (
            <span key={t}>{t}</span>
          ))}
        </div>
        <div className="row meta">
          <span>{item.elapsed} ms</span>
          <span>·</span>
          <span>{methodNames[item.method]}</span>
          <button
            aria-label="Copy answer"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(item.answer);
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              } catch {
                setCopied(false);
              }
            }}
          >
            {copied ? <Check /> : <Clipboard />}
          </button>
        </div>
        <details>
          <summary>Retrieval details</summary>
          <div className="debug">
            {item.timings && (
              <p>
                Scope {item.timings.scope} ms · Retrieval{" "}
                {item.timings.retrieval} ms · Answer {item.timings.answer} ms ·
                Cache {item.cache}
              </p>
            )}
            {item.calibration && <p>{item.calibration}</p>}
            Search query · {item.query}
            {item.trace.map((t, i) => (
              <p key={i}>
                {i + 1}. {t.name} · {t.label} {t.page}
                <br />
                BM25 {t.bm25}{" "}
                {item.method !== "bm25" && " · cosine " + t.cosine}{" "}
                {t.rerank != null && " · adjusted rank score " + t.rerank}
              </p>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
}
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
function saveReport(data) {
  const lines = [
    [
      "Question ID",
      "Question",
      "Expected answer",
      "Expected pages",
      "Method",
      "Top pages",
      "Hit@1",
      "Recall@5",
      "Precision@5",
      "All pages@5",
      "Pipeline ms",
      "Local extract",
    ],
  ];
  for (const r of data.results)
    for (const [key, v] of Object.entries(r.scores))
      lines.push([
        r.id,
        r.question,
        r.expected,
        r.pages.join(" | "),
        key,
        v.pages.join(" | "),
        v.hit1,
        v.recall,
        v.precision,
        v.all5,
        r.elapsed,
        key === "rerank" ? r.response : "",
      ]);
  const csv = lines
    .map((line) =>
      line
        .map((x) => '"' + String(x ?? "").replaceAll('"', '""') + '"')
        .join(","),
    )
    .join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\ufeff" + csv], { type: "text/csv" }),
  );
  a.download = "sift-" + data.mode + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}
function PublishedResults() {
  const { all, dev } = snapshot.metrics;
  const percent = (k, n) => ((100 * k) / n).toFixed(2) + "%";
  const count = Object.values(domains).reduce(
    (n, s) => n + (s.questions || 0),
    0,
  );
  return (
    <details className="published">
      <summary>
        Published results · {all.queries.toLocaleString("en-US")} SQuAD
        questions + {count.toLocaleString("en-US")} retrieval checks
      </summary>
      <p>
        Recorded with the local English reader on {snapshot.documents} articles.
        The dev subset is more informative because the reader was trained on
        SQuAD.
      </p>
      <div className="tiles">
        {[
          [
            percent(dev.retrieval_counts.rerank.paragraph_hit5, dev.answerable),
            "Dev · paragraph in top 5",
          ],
          [
            percent(dev.local_answer.exact_match, dev.answerable),
            "Dev · exact answer",
          ],
          [
            percent(all.local_answer.exact_match, all.answerable),
            "Train + dev · exact answer",
          ],
          [
            percent(
              all.local_answer.negative_declined_control,
              all.negative_probes,
            ),
            "Single-paragraph refusals",
          ],
        ].map(([n, label]) => (
          <div key={label}>
            <strong>{n}</strong>
            <span>{label}</span>
          </div>
        ))}
      </div>
      <p>
        On HotpotQA, linked search found all supporting titles in the top five
        for {domains.hotpot.all5} of {domains.hotpot.questions} questions, up
        from {domains.hotpot.initial_all5}. The additional checks each use
        different sources and settings.
      </p>
      <a
        href="https://github.com/snehaagarwal05/RAG_CHATBOT/tree/main/reports/squad2-v3"
        target="_blank"
        rel="noreferrer"
      >
        Inspect scores and limitations ↗
      </a>
    </details>
  );
}

function Evaluation({ report, run, busy, mode, judge, judgeResults }) {
  return (
    <div className="evaluations">
      <div className="row between wrap">
        <div>
          <small>RETRIEVAL LAB</small>
          <h1>Evaluation</h1>
        </div>
        <div className="row">
          {report && (
            <button className="secondary" onClick={() => saveReport(report)}>
              <Download /> CSV
            </button>
          )}
          <button disabled={busy} className="primary" onClick={run}>
            {busy ? <Spinner /> : <Play />}
            {busy ? "Testing…" : report ? "Run again" : "Run benchmark"}
          </button>
        </div>
      </div>
      <p>
        Compare four search methods on 20 questions about three fictional
        placement notices. Your uploads stay separate.
      </p>
      <PublishedResults />
      {mode === "gemini" && (
        <p>
          Running this test sends the sample texts and questions to Gemini for
          embedding.
        </p>
      )}
      {!report ? (
        <section className="testintro">
          <FlaskConical size={35} />
          <h2>
            {busy
              ? "Checking the top five passages…"
              : "Which search method works best?"}
          </h2>
          <p>
            16 questions have known source pages. The other 4 check whether
            local mode declines questions with missing evidence.
          </p>
          <div className="steps">
            {[
              "BM25 keyword search",
              "Vector similarity",
              "Hybrid rank fusion",
              mode === "lite"
                ? "Keyword reranking"
                : mode === "multi"
                  ? "Multilingual similarity"
                  : "Cross-encoder reranking",
            ].map((t, i) => (
              <div key={t}>
                <small>0{i + 1}</small>
                {t}
              </div>
            ))}
          </div>
        </section>
      ) : (
        <>
          <div className="tiles">
            {[
              [pct(report.metrics.rerank.recall), "Reranked recall@5"],
              [report.refusals + "/" + report.unknown, "Correct refusals"],
              [report.median + " ms", "Median pipeline time"],
            ].map(([v, k]) => (
              <div key={k}>
                <strong>{v}</strong>
                <span>{k}</span>
              </div>
            ))}
          </div>
          <div className="result">
            <h3>Retrieval by method</h3>
            <div className="table">
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Hit@1</th>
                    <th>Recall@5</th>
                    <th>Precision@5</th>
                    <th>All pages@5</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.metrics).map(([k, m]) => (
                    <tr key={k}>
                      <td>{methodNames[k]}</td>
                      {["hit1", "recall", "precision", "all5"].map((n) => (
                        <td key={n}>{pct(m[n])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              Recall measures the share of required pages found. “All pages”
              requires every relevant page in the top five. This tests
              retrieval, not answer accuracy. Local extracts skipped{" "}
              {report.missed} of {report.n} answerable questions.
            </p>
          </div>
          {judge && (
            <div className="result">
              <h3>Optional RAGAS review</h3>
              <p>
                Judge the first three non-empty local extracts. This sends
                example questions, passages and answers to Google and can
                trigger multiple paid requests.
              </p>
              <button className="secondary" disabled={busy} onClick={judge}>
                Score three samples
              </button>
              {judgeResults?.map((v) => (
                <p key={v.id}>
                  {v.id} · Faithfulness {pct(v.faithfulness)} · Answer relevancy{" "}
                  {pct(v.relevance)} · Context precision{" "}
                  {pct(v.context_precision)} · Context recall{" "}
                  {pct(v.context_recall)}
                </p>
              ))}
            </div>
          )}
          <div className="result">
            <h3>Inspect each question</h3>
            {report.results.map((r) => (
              <details key={r.id}>
                <summary>
                  {r.id} · {r.question}
                </summary>
                <p>Expected · {r.expected}</p>
                <p>Required pages · {r.pages.join(", ") || "None"}</p>
                <p>Reranked pages · {r.scores.rerank.pages.join(", ")}</p>
                <p>Local extract · {r.response || "No answer"}</p>
              </details>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
function App() {
  const [info, setInfo] = useState({ documents: [] }),
    [selected, setSelected] = useState([]),
    [input, setInput] = useState(""),
    [pending, setPending] = useState(""),
    [waiting, setWaiting] = useState(""),
    [error, setError] = useState(""),
    [chat, setChat] = useState([]),
    [panel, setPanel] = useState(null),
    [mode, setMode] = useState("rerank"),
    [useAI, setAI] = useState(false),
    [view, setView] = useState("chat"),
    [report, setReport] = useState(null),
    [menu, setMenu] = useState(false),
    [sidebar, setSidebar] = useState(window.innerWidth > 800),
    [remove, setRemove] = useState(null),
    [drag, setDrag] = useState(false);
  const [scores, setScores] = useState(null);
  const [threads, setThreads] = useState([]),
    [account, showAccount] = useState(false),
    [dark, setDark] = useState(localStorage.getItem("sift-theme") === "dark");
  const [status, setStatus] = useState(""),
    [partial, setPartial] = useState(""),
    [linked, setLinked] = useState(false),
    [page, setPage] = useState(""),
    [filename, setFilename] = useState("");
  const refresh = () => api("threads").then(setThreads);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("sift-theme", dark ? "dark" : "light");
  }, [dark]);
  function reopen(id) {
    perform("Opening", async () => {
      const turns = await api("threads/" + id);
      setChat(turns);
      setSelected(turns.at(-1).ids || docs.map((d) => d.id));
      setPage("");
      setFilename("");
      navigate("chat");
    });
  }
  const upload = useRef(null),
    flow = useRef(null),
    field = useRef(null);
  const docs = info.documents,
    busy = !!pending,
    mobile = () => window.innerWidth <= 800;
  const demo =
    docs.length === 0 ||
    docs.every((d) => /^(Orbit_CS-4(17|71)|Cedar_AI-208)\.pdf$/.test(d.name));
  useEffect(() => {
    api("info")
      .then((x) => {
        setInfo(x);
        setSelected(x.documents.map((d) => d.id));
        return refresh();
      })
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (flow.current) flow.current.scrollTop = flow.current.scrollHeight;
  }, [chat, waiting, view, partial]);
  useEffect(() => {
    function key(e) {
      if (e.key === "Escape") {
        setPanel(null);
        setMenu(false);
        setRemove(null);
        if (mobile()) setSidebar(false);
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  async function perform(label, action) {
    if (busy) return;
    setPending(label);
    setError("");
    try {
      await action();
    } catch (e) {
      setError(e.message);
    } finally {
      setPending("");
      setWaiting("");
      setStatus("");
      setPartial("");
    }
  }
  function navigate(k) {
    setView(k);
    setMenu(false);
    if (mobile()) setSidebar(false);
  }
  function reset() {
    setFilename("");
    setPage("");
    setLinked(false);
    setChat([]);
    setInput("");
    setError("");
    navigate("chat");
    field.current?.focus();
  }
  async function samples() {
    const data = await post("sample", {});
    setInfo(data);
    setSelected(data.sample_ids);
    setChat([]);
    navigate("chat");
    return data.sample_ids;
  }
  function handleFiles(files) {
    if (!files.length || busy || info.demo) return;
    perform("Indexing files", async () => {
      navigate("chat");
      setChat([]);
      for (const f of files) {
        const form = new FormData();
        form.append("file", f);
        const { job } = await api("jobs", { method: "POST", body: form });
        let d;
        do {
          await new Promise((resolve) => setTimeout(resolve, 400));
          d = await api("jobs/" + job);
        } while (d.state === "working");
        if (d.state !== "ready") throw new Error(d.reason);
        setInfo(await api("info"));
        setSelected((s) => [...new Set([...s, d.id])]);
      }
    });
  }
  function ask(q, example = false) {
    if (!q.trim() || busy) return;
    if (!docs.length && !example) {
      setError("Add your files or load the example documents first.");
      return;
    }
    perform("Searching", async () => {
      setMenu(false);
      setWaiting(q);
      setInput("");
      let ids = selected;
      if (!docs.length && example) ids = await samples();
      if (!ids.length) throw new Error("Select a document first.");
      setStatus("Searching selected passages");
      setPartial("");
      const r = await streamChat(
        {
          thread: info.demo ? null : chat.at(-1)?.thread,
          filename,
          page: page ? Number(page) : null,
          multihop: linked,
          question: q,
          ids,
          history: chat.slice(-5).map((c) => c.question),
          method: mode,
          gemini: useAI,
        },
        (event) => {
          if (event.status) setStatus(event.status);
          if (event.text) setPartial((previous) => previous + event.text);
        },
      );
      if (!info.demo) await refresh();
      setChat((c) => [...c, { ...r, question: q }]);
    });
  }
  const composer = (
    <div className="composer">
      <textarea
        ref={field}
        aria-label="Ask a question"
        rows={2}
        maxLength={1400}
        placeholder="Ask a question about your documents…"
        value={input}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            ask(input);
          }
        }}
        onChange={(e) => setInput(e.target.value)}
      />
      <div className="row between">
        <div className="row controls">
          <button
            aria-label="Attach files"
            disabled={busy || info.demo}
            onClick={() => upload.current.click()}
          >
            <Paperclip />
          </button>
          <i />
          <button aria-label="Search settings" onClick={() => setMenu(!menu)}>
            <SlidersHorizontal />
            {methodNames[mode]}
            {filename || page || linked ? " · Filtered" : ""}
            <ChevronDown size={14} />
          </button>
          {menu && (
            <div className="popover">
              <small>FILTER EVIDENCE</small>
              <div className="filters">
                <input
                  aria-label="File name filter"
                  placeholder="File name contains"
                  value={filename}
                  onChange={(e) => setFilename(e.target.value)}
                />
                <input
                  aria-label="Page filter"
                  placeholder="Page"
                  type="number"
                  min="1"
                  max="500"
                  value={page}
                  onChange={(e) => setPage(e.target.value)}
                />
              </div>
              <label className="linkcheck">
                <input
                  type="checkbox"
                  checked={linked}
                  onChange={(e) => setLinked(e.target.checked)}
                />{" "}
                Search linked passages
              </label>
              <hr />
              <small>SEARCH METHOD</small>
              {Object.keys(methodNames).map((k) => (
                <button
                  key={k}
                  onClick={() => {
                    setMode(k);
                    setMenu(false);
                  }}
                >
                  {methodNames[k]}
                  {mode === k && <Check />}
                </button>
              ))}
              <hr />
              <small>ANSWER MODE</small>
              <button
                onClick={() => {
                  setAI(false);
                  setMenu(false);
                }}
              >
                Local extracts{!useAI && <Check />}
              </button>
              <button
                disabled={!info.gemini}
                onClick={() => {
                  setAI(true);
                  setMenu(false);
                }}
              >
                Gemini{useAI && <Check />}
              </button>
              <p>
                {info.gemini
                  ? "Gemini sends selected passages and your question to Google."
                  : "To enable Gemini, add the key in .env and restart."}
              </p>
            </div>
          )}
        </div>
        <div className="row">
          <span className="engine">{useAI ? "Gemini" : "Local"}</span>
          <button
            className="send"
            disabled={busy || !input.trim()}
            aria-label="Send question"
            onClick={() => ask(input)}
          >
            {pending === "Searching" ? <Spinner /> : <ArrowUp />}
          </button>
        </div>
      </div>
    </div>
  );
  return (
    <div
      className="layout"
      onDragOver={(e) => {
        e.preventDefault();
        if (!busy) setDrag(true);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        handleFiles(Array.from(e.dataTransfer.files));
      }}
      onDragLeave={(e) => {
        if (!e.relatedTarget) setDrag(false);
      }}
      onClick={(e) => {
        if (!e.target.closest(".controls")) setMenu(false);
      }}
    >
      <input
        hidden
        ref={upload}
        type="file"
        multiple
        accept=".pdf,.docx,.txt,.md,.png,.jpg,.jpeg"
        onChange={(e) => {
          handleFiles(Array.from(e.target.files));
          e.target.value = "";
        }}
      />
      {sidebar && (
        <>
          <div className="mobileveil" onClick={() => setSidebar(false)} />
          <aside>
            <div className="brand row">
              <img src="/mark.svg" />
              Sift
              <button
                className="mobile"
                aria-label="Hide sidebar"
                onClick={() => setSidebar(false)}
              >
                <X />
              </button>
            </div>
            <nav>
              {[
                ["chat", MessageSquareText, "Chat"],
                ["eval", BarChart3, "Evaluation"],
              ].map(([k, Icon, title]) => (
                <button
                  className={view === k ? "active" : ""}
                  key={k}
                  onClick={() => navigate(k)}
                >
                  <Icon />
                  {title}
                </button>
              ))}
            </nav>
            {!!threads.length && (
              <details className="recents" open>
                <summary>
                  <History size={15} /> Recent chats
                </summary>
                <div>
                  {threads.map((t) => (
                    <div key={t.id} className="threadrow">
                      <button
                        disabled={busy}
                        className={
                          chat.at(-1)?.thread === t.id ? "current" : ""
                        }
                        onClick={() => reopen(t.id)}
                        title={t.title}
                      >
                        {t.title}
                      </button>
                      <button
                        disabled={busy}
                        aria-label={"Delete chat " + t.title}
                        onClick={() =>
                          perform("Deleting", async () => {
                            if (
                              !window.confirm("Delete this saved conversation?")
                            )
                              return;
                            await api("threads/" + t.id, { method: "DELETE" });
                            if (chat.at(-1)?.thread === t.id) reset();
                            await refresh();
                          })
                        }
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              </details>
            )}
            <div className="row between sectionTitle">
              <div className="row">
                Documents <span>{docs.length}</span>
              </div>
              {!!docs.length && (
                <button
                  disabled={busy}
                  onClick={() => {
                    setSelected(
                      selected.length === docs.length
                        ? []
                        : docs.map((d) => d.id),
                    );
                    setChat([]);
                  }}
                >
                  {selected.length === docs.length
                    ? "Clear selection"
                    : "Select all"}
                </button>
              )}
            </div>
            <button
              className="drop"
              hidden={info.demo}
              disabled={busy}
              onClick={() => upload.current.click()}
            >
              {pending === "Indexing files" ? <Spinner /> : <CloudUpload />}
              <b>{pending === "Indexing files" ? pending : "Upload files"}</b>
              <span>PDF, DOCX, TXT, MD, or images</span>
            </button>
            <div className="docList">
              {docs.map((d) => (
                <div key={d.id} className="doc">
                  <input
                    aria-label={"Select " + d.name}
                    type="checkbox"
                    disabled={busy}
                    checked={selected.includes(d.id)}
                    onChange={() => {
                      setSelected(
                        selected.includes(d.id)
                          ? selected.filter((x) => x !== d.id)
                          : [...selected, d.id],
                      );
                      setChat([]);
                    }}
                  />
                  <button
                    className="docName"
                    title={d.name}
                    onClick={() =>
                      setPanel({ name: d.name, doc_id: d.id, page: 1 })
                    }
                  >
                    <b>{d.name}</b>
                    <span>
                      {d.parts} passage{d.parts === 1 ? "" : "s"}
                      {d.issues ? " · " + d.issues + " unreadable" : ""}
                    </span>
                  </button>
                  <button
                    className="trash"
                    hidden={info.demo}
                    disabled={busy}
                    aria-label={"Remove " + d.name}
                    onClick={() => setRemove(d)}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
            <button
              className="examples"
              hidden={info.demo}
              disabled={busy}
              onClick={() => perform("Loading examples", samples)}
            >
              {pending === "Loading examples" ? <Spinner /> : <BookCopy />}
              <div>
                <b>Load sample files</b>
                <span>3 placement notices</span>
              </div>
              <Plus />
            </button>
            <div className="status">
              <span className="dot" />
              {info.mode === "multi"
                ? "Multilingual"
                : info.mode === "lite"
                  ? "Offline lite"
                  : info.mode === "gemini"
                    ? "Gemini embeddings"
                    : info.mode
                      ? "Local neural search"
                      : "Connecting…"}
              <button
                aria-label="About this workspace"
                onClick={() => setPanel("help")}
              >
                <Info />
              </button>
            </div>
          </aside>
        </>
      )}
      <main>
        <header>
          <div className="row">
            <button
              aria-label="Toggle sidebar"
              onClick={() => setSidebar(!sidebar)}
            >
              <PanelLeft />
            </button>
            <i />
            <span>Workspace</span>
            <ChevronRight size={14} />
            <b>
              {view === "eval"
                ? "Evaluation"
                : chat.length
                  ? "Chat"
                  : "New chat"}
            </b>
          </div>
          <div className="row actions">
            <button
              aria-label={dark ? "Light mode" : "Dark mode"}
              onClick={() => setDark(!dark)}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
            {!info.demo && (
              <button
                className="signin"
                aria-label="Account"
                disabled={busy}
                onClick={() => showAccount(true)}
              >
                <UserRound />
                <span>{info.username || "Sign in"}</span>
              </button>
            )}
            <button className="secondary" disabled={busy} onClick={reset}>
              <Plus /> New chat
            </button>
          </div>
        </header>
        {error && (
          <div role="alert">
            {error}
            <button aria-label="Dismiss" onClick={() => setError("")}>
              <X />
            </button>
          </div>
        )}
        {view === "eval" ? (
          <Evaluation
            judgeResults={scores}
            judge={
              info.judge
                ? () =>
                    perform("Scoring", async () =>
                      setScores(await post("judge", {})),
                    )
                : null
            }
            report={report}
            run={() =>
              perform("Benchmark", async () => {
                setScores(null);
                setReport(await post("benchmark", {}));
              })
            }
            busy={busy}
            mode={info.mode}
          />
        ) : chat.length || waiting ? (
          <>
            <div className="conversation" ref={flow}>
              <div className="center">
                {chat.map((item, i) => (
                  <Answer key={i} item={item} open={setPanel} />
                ))}
                {waiting && (
                  <>
                    <div className="question">{waiting}</div>
                    <div className="row loading">
                      {partial || (
                        <>
                          <Spinner />
                          {status || "Finding supporting passages"}…
                        </>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>
            <div className="bottom center">
              {composer}
              <small>
                {selected.length} selected · Check citations for important
                details
              </small>
            </div>
          </>
        ) : (
          <section className="welcome">
            <div className="center">
              <Illustration />
              <h1>Ask your documents</h1>
              <p>
                {docs.length
                  ? selected.length +
                    " of " +
                    docs.length +
                    " documents selected. Open a citation to inspect its source."
                  : "Upload your files or try a question with the sample documents."}
              </p>
              {composer}
              <div className="suggest">
                {!docs.length ? "Try with sample files" : "Suggested questions"}
              </div>
              <div className="prompts">
                {(demo && (!docs.length || selected.length === 3)
                  ? examples
                  : prompts
                ).map((q, i) => {
                  const Icon = [Clock3, Layers3, MessageCircle][i];
                  return (
                    <button
                      disabled={busy}
                      key={q}
                      onClick={() => ask(q, true)}
                    >
                      <Icon />
                      <span>{q}</span>
                      <ArrowUpRight />
                    </button>
                  );
                })}
              </div>
            </div>
          </section>
        )}
      </main>
      {account && (
        <Account close={() => showAccount(false)} current={info.username} />
      )}
      {panel === "help" ? (
        <div className="veil" onClick={() => setPanel(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h2>About this workspace</h2>
            <p>
              Search uses{" "}
              {info.mode === "multi"
                ? "multilingual MiniLM and BM25"
                : info.mode === "neural"
                  ? "MiniLM, BM25 and a cross-encoder"
                  : info.mode === "lite"
                    ? "local hashed features and BM25"
                    : "Gemini embeddings, BM25 and a cross-encoder"}
              .{" "}
              {info.mode === "gemini"
                ? "Text and queries go to Google for embedding."
                : "Embeddings stay on this computer."}
            </p>
            <p>
              Scanned pages ·{" "}
              {info.ocr
                ? "Tesseract detected"
                : "Install Tesseract and restart for OCR"}
            </p>
            <p>
              Use Recent chats to reopen a conversation. Guest access depends on
              this browser’s cookies. Removing a document clears saved turns
              that use it.
            </p>
            <button className="primary" onClick={() => setPanel(null)}>
              Got it
            </button>
          </div>
        </div>
      ) : (
        panel && (
          <SourcePanel
            key={panel.id || panel.doc_id}
            source={panel}
            close={() => setPanel(null)}
          />
        )
      )}
      {remove && (
        <div className="veil" onClick={() => setRemove(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h2>Remove this file?</h2>
            <p>
              {remove.name} and its search index will be removed. This will also
              remove saved turns using this file.
            </p>
            <div className="row">
              <button className="secondary" onClick={() => setRemove(null)}>
                Cancel
              </button>
              <button
                className="primary"
                onClick={() =>
                  perform("Removing", async () => {
                    const d = await api("documents/" + remove.id, {
                      method: "DELETE",
                    });
                    setInfo(d);
                    setSelected(selected.filter((id) => id !== remove.id));
                    setChat([]);
                    setRemove(null);
                    await refresh();
                  })
                }
              >
                Remove
              </button>
            </div>
          </div>
        </div>
      )}
      {drag && <div className="drag">Drop files to add them</div>}
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
