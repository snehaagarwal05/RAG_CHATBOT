"""Local-only regression checks for session boundaries, async indexing and retrieval."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import main
from backend.search import SearchScope
from backend.workspace import Workspace
from backend.documents import table_lines
from backend.bridge import bridge


class WorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.orig = main.DATA, main.MODE, main.PUBLIC
        main.DATA, main.MODE, main.PUBLIC = Path(cls.tmp.name), "lite", False
        cls.ctx = TestClient(main.app)
        cls.c = cls.ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)
        main.DATA, main.MODE, main.PUBLIC = cls.orig
        cls.tmp.cleanup()

    def setUp(self):
        self.c.cookies.clear()
        self.c.get("/api/info")
        self.login = {
            "username": self._testMethodName[:38],
            "password": "test-workspace-123",
        }

    def chat(self, question="What is the stipend for CS-417?", **extra):
        return self.c.post("/api/chat", json=dict(question=question, **extra))

    def sample(self):
        return self.c.post("/api/sample").json()["sample_ids"]

    def register(self):
        self.assertEqual(
            self.c.post("/api/auth/signup", json=self.login).status_code, 200
        )

    def test_health(self):
        self.assertEqual(self.c.get("/healthz").json()["status"], "ok")

    def test_signup(self):
        self.register()
        self.assertEqual(
            self.c.get("/api/info").json()["username"], self.login["username"]
        )

    def test_invalid_user(self):
        self.assertEqual(
            self.c.post(
                "/api/auth/signup", json={**self.login, "username": "?"}
            ).status_code,
            422,
        )

    def test_short_password(self):
        self.assertEqual(
            self.c.post(
                "/api/auth/signup", json={**self.login, "password": "tiny"}
            ).status_code,
            422,
        )

    def test_duplicate(self):
        self.register()
        self.assertEqual(
            self.c.post("/api/auth/signup", json=self.login).status_code, 409
        )

    def test_password_mismatch(self):
        self.register()
        self.assertEqual(
            self.c.post(
                "/api/auth/login", json={**self.login, "password": "incorrect-123"}
            ).status_code,
            401,
        )

    def test_logout_revokes_session(self):
        self.register()
        old = self.c.cookies["sift_token"]
        self.c.post("/api/auth/logout")
        self.assertIsNone(main.app.state.accounts.identify(old))

    def test_account_reopen(self):
        self.register()
        ids = self.sample()
        thread = self.chat().json()["thread"]
        self.c.post("/api/auth/logout")
        self.assertFalse(self.c.get("/api/threads").json())
        self.assertEqual(
            self.c.post("/api/auth/login", json=self.login).status_code, 200
        )
        self.assertEqual(len(self.c.get("/api/threads/" + thread).json()), 1)
        self.assertEqual(
            {x["id"] for x in self.c.get("/api/info").json()["documents"]}, set(ids)
        )

    def test_guest_is_separate_from_account(self):
        self.sample()
        self.register()
        self.assertFalse(self.c.get("/api/info").json()["documents"])

    def test_job_upload(self):
        data = self.c.post(
            "/api/jobs", files={"file": ("book.txt", b"Chennai has a library.")}
        ).json()
        for _ in range(100):
            status = self.c.get("/api/jobs/" + data["job"]).json()
            if status["state"] != "working":
                break
            time.sleep(0.01)
        self.assertEqual(status["state"], "ready")
        self.assertEqual(
            self.c.get("/api/info").json()["documents"][0]["id"], status["id"]
        )

    def test_job_owner(self):
        job = self.c.post(
            "/api/jobs", files={"file": ("doc.txt", b"Page text.")}
        ).json()["job"]
        self.c.cookies.clear()
        self.assertEqual(self.c.get("/api/jobs/" + job).status_code, 404)

    def test_job_error(self):
        job = self.c.post("/api/jobs", files={"file": ("doc.exe", b"Test")}).json()[
            "job"
        ]
        for _ in range(100):
            d = self.c.get("/api/jobs/" + job).json()
            if d["state"] != "working":
                break
            time.sleep(0.01)
        self.assertEqual(d["state"], "failed")

    def test_job_empty(self):
        self.assertEqual(
            self.c.post("/api/jobs", files={"file": ("doc.txt", b"")}).status_code, 422
        )

    def test_thread_listing(self):
        self.sample()
        x = self.chat().json()
        y = self.chat("CS-471 deadline?").json()
        self.assertNotEqual(x["thread"], y["thread"])
        self.assertEqual(self.c.get("/api/threads").json()[0]["id"], y["thread"])

    def test_thread_history(self):
        self.sample()
        first = self.chat("When does CS-417 close?").json()
        second = self.chat("What about its stipend?", thread=first["thread"]).json()
        self.assertIn("CS-417", second["query"])
        self.assertIn("24,000", second["answer"])

    def test_thread_owner(self):
        self.sample()
        thread = self.chat().json()["thread"]
        self.c.cookies.clear()
        self.assertEqual(self.c.get("/api/threads/" + thread).status_code, 404)
        self.assertEqual(self.chat(thread=thread).status_code, 404)

    def test_forget_chat(self):
        self.sample()
        thread = self.chat().json()["thread"]
        self.c.delete("/api/threads/" + thread)
        self.assertFalse(self.c.get("/api/threads").json())

    def test_delete_evidence_clears_turn(self):
        self.sample()
        data = self.chat().json()
        self.c.delete("/api/documents/" + data["claims"][0]["source"]["doc_id"])
        self.assertEqual(self.c.get("/api/threads/" + data["thread"]).status_code, 404)

    def test_filename_filter(self):
        self.sample()
        x = self.chat(filename="417").json()
        self.assertTrue(all("417" in r["name"] for r in x["trace"]))

    def test_page_filter(self):
        self.sample()
        self.assertEqual({r["page"] for r in self.chat(page=4).json()["trace"]}, {4})

    def test_empty_filter(self):
        self.sample()
        self.assertEqual(self.chat(page=5).status_code, 422)

    def test_invalid_page(self):
        self.sample()
        self.assertEqual(self.chat(page=0).status_code, 422)

    def test_price_comparison(self):
        self.sample()
        data = self.chat("Compare total compensation for CS-417 and CS-471").json()
        self.assertIn("84,000", data["summary"])
        self.assertIn("87.50%", data["summary"])
        self.assertEqual(len(data["claims"]), 2)

    def test_pay_evidence_below_second_rank(self):
        self.sample()

        def reordered(scope, question, model, method):
            code = question.lower().split()[0]
            pool = [r for r in scope if code in r["text"].lower()]
            ranked = [
                dict(r, cosine=0.5, bm25=0.0, rerank=None)
                for r in sorted(pool, key=lambda r: r["page"])
            ]
            return {method: ranked[:5]}, "miss"

        with patch.object(SearchScope, "search", reordered):
            result = self.chat(
                "Compare total compensation for cs-417 and CS-471."
            ).json()
        self.assertIn("84,000", result["summary"])
        self.assertEqual([x["source"]["page"] for x in result["claims"]], [4, 4])

    def test_comparison_respects_page_constraint(self):
        self.sample()
        result = self.chat(
            "Compare total compensation for CS-417 and CS-471.", page=2
        ).json()
        self.assertNotIn("84,000", result["answer"])
        self.assertNotIn("multiply", result["tools"])
        self.assertTrue(all(x["page"] == 2 for x in result["trace"]))

    def test_deadline_comparison(self):
        self.sample()
        data = self.chat("Which closes earlier, CS-417 or AI-208?").json()
        self.assertIn("5 hours", data["summary"])
        self.assertIn("AI-208 closes", data["summary"])

    def test_language_intersection(self):
        self.sample()
        data = self.chat(
            "Which programming language is permitted in both Orbit coding tests?"
        ).json()
        self.assertIn("Java", data["answer"])

    def test_linked_search(self):
        self.sample()
        self.assertIn("linked search", self.chat(multihop=True).json()["tools"])

    def test_calculator(self):
        self.sample()
        d = self.chat("calculate 12.5% of 200").json()
        self.assertFalse(d["abstained"])
        self.assertEqual(d["answer"], "12.5 % of 200 = 25")
        self.assertFalse(d["claims"])

    def test_stream(self):
        self.sample()
        res = self.c.post("/api/chat/stream", json={"question": "CS-417 deadline?"})
        events = [json.loads(line) for line in res.text.splitlines()]
        self.assertIn("status", events[0])
        self.assertEqual(
            "".join(x.get("text", "") for x in events), events[-1]["result"]["answer"]
        )

    def test_stream_error(self):
        self.assertIn(
            "error", self.c.post("/api/chat/stream", json={"question": "Where?"}).json()
        )

    def test_cache_hit(self):
        self.sample()
        self.assertEqual(self.chat().json()["cache"], "miss")
        self.assertEqual(self.chat().json()["cache"], "exact")

    def test_cache_number_change(self):
        self.sample()
        self.chat()
        self.assertEqual(
            self.chat("What is the stipend for CS-471?").json()["cache"], "miss"
        )

    def test_cache_equivalent(self):
        self.sample()
        self.chat("CS-417 stipend?")
        self.assertEqual(self.chat("CS-417 stipend!").json()["cache"], "semantic")

    def test_cache_invalidate(self):
        self.sample()
        self.chat()
        self.c.post("/api/documents", files={"file": ("new.txt", b"Other content.")})
        self.assertEqual(self.chat().json()["cache"], "miss")

    def test_rate_limit(self):
        with patch.dict(os.environ, SIFT_RATE_LIMIT="1"):
            self.sample()
            self.assertEqual(self.chat().status_code, 429)

    def test_timings(self):
        self.sample()
        self.assertEqual(
            set(self.chat().json()["timings"]), {"scope", "retrieval", "answer"}
        )

    def test_readonly(self):
        with patch.object(main, "PUBLIC", True):
            self.assertEqual(self.c.post("/api/jobs").status_code, 403)
            self.assertEqual(
                self.c.post("/api/auth/signup", json=self.login).status_code, 403
            )

    def test_table_headers(self):
        self.assertIn(
            "Year = 2027 | Seats = 12", table_lines([["Year", "Seats"], ["2027", "12"]])
        )

    def test_cross_document_bridge(self):
        rows = [
            dict(id=str(i), doc_id=str(i), text=t)
            for i, t in enumerate(
                [
                    "Marie worked in Lyon France.",
                    "Lyon France has a river.",
                    "Marie visited Spain.",
                ]
            )
        ]
        self.assertEqual(
            bridge(SearchScope(rows), "Where did Marie work?", [rows[0]])[1]["id"], "1"
        )

    def test_persisted_key(self):
        with tempfile.TemporaryDirectory() as d:
            state = Workspace(Path(d))
            token = state.login("localuser", "local-example", True)
            state.close()
            state = Workspace(Path(d))
            try:
                self.assertEqual(state.identify(token)[1], "localuser")
            finally:
                state.close()

    def test_history_after_failed_request(self):
        self.assertEqual(self.chat().status_code, 422)
        self.assertEqual(self.c.get("/api/threads").json(), [])
