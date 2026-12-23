"""Integration checks with disposable storage. Cloud calls are mocked and optional."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from backend import main
from backend.documents import TESS, chunk_pages, extract
from backend.search import Model, checked_claims, generated, rewrite
from backend.store import Store
from docx import Document
from fastapi.testclient import TestClient


class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.old = main.DATA, main.MODE
        main.DATA = Path(cls.folder.name)
        main.MODE = "neural" if os.getenv("SIFT_TEST_NEURAL") == "1" else "lite"
        cls.ctx = TestClient(main.app)
        cls.c = cls.ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)
        main.DATA, main.MODE = cls.old
        cls.folder.cleanup()

    def setUp(self):
        self.c.cookies.clear()
        self.c.get("/api/info")

    def add(self, name, raw):
        r = self.c.post("/api/documents", files={"file": (name, raw)})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["id"]

    def ask(self, q, **kw):
        r = self.c.post("/api/chat", json={"question": q, **kw})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def seed(self):
        return self.c.post("/api/sample").json()["sample_ids"]

    def test_assets(self):
        self.assertIn("Sift", self.c.get("/").text)
        self.assertEqual(self.c.get("/mark.svg").status_code, 200)

    def test_validation(self):
        self.assertEqual(
            self.c.post("/api/chat", json={"question": "test"}).status_code, 422
        )
        for n, b in [
            ("bad.exe", b"not supported"),
            ("empty.txt", b""),
            ("bad.pdf", b"oops"),
        ]:
            self.assertEqual(
                self.c.post("/api/documents", files={"file": (n, b)}).status_code, 422
            )
        self.assertEqual(
            self.c.post("/api/chat", json={"question": "  "}).status_code, 422
        )

    def test_session_isolation(self):
        key = self.add("private.txt", b"Private file for one browser only.")
        self.c.cookies.clear()
        self.assertEqual(self.c.get("/api/info").json()["documents"], [])
        self.assertEqual(self.c.get(f"/api/documents/{key}/1").status_code, 404)
        self.assertEqual(self.c.delete(f"/api/documents/{key}").status_code, 404)
        self.assertEqual(
            self.c.post(
                "/api/chat", json={"ids": [key], "question": "private"}
            ).status_code,
            422,
        )

    def test_scope_and_duplicates(self):
        x = self.add("a.txt", b"The venue is Paris for the evening concert.")
        self.assertEqual(
            x, self.add("again.txt", b"The venue is Paris for the evening concert.")
        )
        y = self.add("b.txt", b"The venue is Berlin for the same concert.")
        self.assertEqual(len(self.c.get("/api/info").json()["documents"]), 2)
        self.assertIn(
            "Paris", self.ask("What is the concert venue?", ids=[x])["answer"]
        )
        self.assertNotIn(
            "Paris", self.ask("What is the concert venue?", ids=[y])["answer"]
        )

    def test_remove(self):
        x = self.add("file.md", b"Project details from the meeting.")
        self.assertEqual(self.c.delete(f"/api/documents/{x}").json()["documents"], [])
        self.assertEqual(self.c.get(f"/api/documents/{x}/1").status_code, 404)

    def test_word_tables(self):
        doc = Document()
        doc.add_heading("Offer", level=1)
        t = doc.add_table(rows=1, cols=2)
        t.cell(0, 0).text = "Budget"
        t.cell(0, 1).text = "7000"
        out = io.BytesIO()
        doc.save(out)
        key = self.add("offer.docx", out.getvalue())
        self.assertIn(
            "Budget | 7000", self.c.get(f"/api/documents/{key}/1").json()["text"]
        )

    def test_pdf_and_preview(self):
        self.seed()
        r = self.ask("What is the application deadline for CS-417?")
        self.assertIn("14 March", r["answer"])
        ev = r["claims"][0]["source"]
        self.assertEqual(ev["page"], 1)
        url = "/api/documents/" + ev["doc_id"] + "/1/preview"
        with_quote = self.c.post(url, json={"quote": ev["quote"]}).content
        self.assertTrue(with_quote.startswith(b"\x89PNG"))
        self.assertNotEqual(with_quote, self.c.post(url, json={}).content)

    def test_comparison(self):
        self.seed()
        r = self.ask("Compare the monthly stipends for CS-417 and CS-471.")
        self.assertEqual(len(r["claims"]), 2)
        self.assertIn("24,000", r["answer"])
        self.assertIn("30,000", r["answer"])

    def test_history(self):
        self.assertIn(
            "CS-417", rewrite("What about its stipend?", ["When does CS-417 close?"])
        )
        self.assertNotIn("CS-417", rewrite("What is CS-471?", ["What about CS-417?"]))
        self.seed()
        self.assertIn(
            "24,000",
            self.ask("What about its stipend?", history=["When does CS-417 close?"])[
                "answer"
            ],
        )

    def test_unknown(self):
        self.seed()
        res = self.ask("What is the PPO conversion rate for CS-417?")
        self.assertTrue(res["abstained"])
        self.assertFalse(res["claims"])

    def test_notice_fields_and_identifier_scope(self):
        self.seed()
        for question in (
            "What is the maximum age for CS-471?",
            "What is the exact joining date of CS-471?",
            "What is the stipend for CS-47?",
        ):
            self.assertTrue(self.ask(question)["abstained"], question)
        self.assertIn("5 pm IST", self.ask("When does CS-417 close?")["answer"])

    def test_local_answer_and_citation(self):
        self.add("event.txt", b"The concert took place in Berlin on Sunday.")
        result = self.ask("Where did the concert take place?")
        self.assertIn("Berlin", result["answer"])
        claim = result["claims"][0]
        self.assertIn(claim["text"], claim["source"]["quote"])
        if self.c.get("/api/info").json()["reader"] == "qa":
            self.assertEqual(result["answer"], "Berlin")
            self.assertIn("Sunday", claim["source"]["quote"])
            self.assertTrue(self.ask("What was the ticket price?")["abstained"])
            self.assertTrue(self.ask("word " * 270)["abstained"])
            self.assertTrue(self.ask("a " * 620, method="vector")["abstained"])

    def test_chunk_limits(self):
        m = Model("lite", ".")
        chunks = chunk_pages(
            [{"page": 1, "text": "token " * 430}, {"page": 2, "text": "Next section."}],
            m,
        )
        self.assertEqual(chunks[-1]["page"], 2)
        self.assertTrue(all(len(r["text"].split()) <= 155 for r in chunks))

    def test_all_search_options(self):
        self.add("guide.txt", b"The camp closes on Friday in the evening.")
        for choice in ("vector", "bm25", "hybrid", "rerank"):
            self.assertIn(
                "Friday", self.ask("When does the camp close?", method=choice)["answer"]
            )

    def test_source_validation(self):
        docs = [
            dict(
                doc_id="x",
                id="1",
                page=1,
                name="a.pdf",
                label="Page",
                method="text",
                text="We close at 5 pm today.",
            )
        ]
        valid = dict(source=1, quote="close at 5 pm", answer="Closes at 5 pm.")
        for bad in (
            dict(valid, source=2),
            dict(valid, quote="close at 6 pm"),
            dict(valid, answer="At 7 pm"),
        ):
            self.assertFalse(checked_claims([bad], docs))
        self.assertEqual(len(checked_claims([valid], docs)), 1)
        try:
            __import__("google.genai")
        except ImportError:
            return
        mock = SimpleNamespace(text=json.dumps([valid]))
        with patch("backend.search.google_client") as client:
            client.return_value.models.generate_content.return_value = mock
            self.assertEqual(
                generated("Closing time?", docs)[0]["source"]["quote"], "close at 5 pm"
            )
            mock.text = "not-json"
            self.assertFalse(generated("Closing time?", docs))

    def test_index_reopen(self):
        m = Model("lite", ".")
        with tempfile.TemporaryDirectory() as folder:
            s = Store(Path(folder), m)
            key = s.add("one", "note.txt", b"The room is on floor seven.")
            s.close()
            s = Store(Path(folder), m)
            try:
                items, filt = s.scope("one", [key])
                self.assertIn(items[0]["id"], s.similarities("room", filt))
            finally:
                s.close()

    @unittest.skipUnless(TESS, "Tesseract is optional")
    def test_ocr(self):
        with pymupdf.open() as f:
            page = f.new_page(width=420, height=130)
            page.insert_text((24, 70), "Campus Library", fontsize=32)
            raw = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        self.assertIn("library", extract("photo.png", raw)[0]["text"].lower())

    def test_evaluation(self):
        data = self.c.post("/api/benchmark").json()
        self.assertEqual((data["n"], data["unknown"]), (16, 4))
        self.assertEqual(len(data["metrics"]), 4)
        if main.MODE == "neural":
            self.assertEqual((data["missed"], data["refusals"]), (0, 4))
        self.assertTrue(0 <= data["metrics"]["rerank"]["recall"] <= 1)
        self.assertFalse(self.c.get("/api/info").json()["documents"])
        if os.getenv("SIFT_REPORT"):
            Path(os.environ["SIFT_REPORT"]).write_text(
                json.dumps(data, indent=2), encoding="utf-8"
            )
