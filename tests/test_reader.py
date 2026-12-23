"""Reader, cache and citation invariants. No external model download needed."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from backend.reader import MAX_SPAN, Reader, Span, decode
from backend.search import Model, SearchScope, bm25, local_answer, ranking
from backend.store import Store
from scripts.benchmark_squad import extract_result
from scripts.squad_scores import scored_row


def passage(text, key="1"):
    return {
        "id": key,
        "doc_id": key,
        "page": 1,
        "name": f"{key}.txt",
        "method": "text",
        "label": "Section",
        "text": text,
        "cosine": 0.9,
        "rerank": 8,
    }


class TestReader(unittest.TestCase):
    def setUp(self):
        self.context = "Sold out. Tickets cost ₹500. Book online."
        self.enc = SimpleNamespace(
            sequence_ids=[None, 0, None, 1, 1, 1, 1, None],
            offsets=[
                (0, 0),
                (0, 5),
                (0, 0),
                (10, 17),
                (18, 22),
                (23, 24),
                (24, 27),
                (0, 0),
            ],
        )

    def decode(self, a, b):
        return decode(
            self.context, self.enc, np.array(a, dtype=float), np.array(b, dtype=float)
        )

    def test_question_and_special_tokens_cannot_win(self):
        span = self.decode([1, 90, 70, 0, 0, 6, 1, 80], [1, 90, 70, 2, 0, 1, 7, 80])
        self.assertEqual(span, Span("₹500", "Tickets cost ₹500.", 11))

    def test_null_wins_ties_and_invalid_pairs(self):
        self.assertIsNone(
            self.decode([4, 0, 0, 0, 0, 0, 8, 0], [4, 0, 0, 8, 0, 0, 0, 0])
        )
        self.assertIsNone(self.decode([2] * 8, [2] * 8))
        self.assertIsNone(self.decode([0] * 8, [np.nan] * 8))

    def test_span_length_is_bounded(self):
        count = MAX_SPAN + 1
        enc = SimpleNamespace(
            sequence_ids=[None] + [1] * count,
            offsets=[(0, 0)] + [(i, i + 1) for i in range(count)],
        )
        start, end = np.zeros(count + 1), np.zeros(count + 1)
        start[0] = end[0] = 4
        start[1] = end[-1] = 7
        self.assertIsNone(decode("a" * count, enc, start, end))

    def test_neural_rejection_does_not_fall_through(self):
        reader = Mock()
        reader.extract.return_value = None
        self.assertEqual(
            local_answer(
                "What is the ticket price?", [passage(self.context)], reader=reader
            ),
            [],
        )
        reader.extract.assert_called_once()

    def test_skip_long_questions_without_losing_qualifiers(self):
        reader = Reader.__new__(Reader)
        reader.tokenizer = Mock()
        reader.tokenizer.encode.return_value.ids = list(range(193))
        reader.session = Mock()
        self.assertIsNone(reader.extract("a long question", [passage(self.context)]))
        reader.session.run.assert_not_called()

    def test_exact_identifier_and_missing_side_of_comparison(self):
        hit = passage("The CS-4170 internship pays INR 28,000 per month.")
        for query in [
            "How much does CS-417 pay?",
            "Compare CS-417 and CS-4170 stipends",
        ]:
            self.assertFalse(local_answer(query, [hit]))

    def test_prefix_cannot_earn_an_identifier_boost(self):
        rows = [
            passage("CS-4170 internship deadline today", "long"),
            passage("For CS-417, check tomorrow.", "right"),
        ]
        model = Mock(mode="neural")
        model.score.side_effect = lambda q, rows: [
            2.0 if r["id"] == "long" else 1.0 for r in rows
        ]
        result = ranking("CS-417 deadline?", rows, {}, model)
        self.assertEqual(result["rerank"][0]["id"], "right")
        self.assertEqual(result["rerank"][1]["rerank"], 2.0)

    def test_wrong_field_is_rejected_even_for_a_high_rerank_score(self):
        hits = [
            passage(
                "The CS-471 internship requires a minimum CGPA of 8.0. Applications close on March 9."
            )
        ]
        for field in ("maximum age", "joining date", "stipend"):
            self.assertFalse(local_answer(f"What is the {field} for CS-471?", hits))

    def test_pay_disagreement_retains_both_sources(self):
        hits = [
            passage(f"The CS-417 internship pays INR {pay} per month.", str(i))
            for i, pay in enumerate(["24,000", "30,000", "24,000"])
        ]
        claims = local_answer("What is the CS-417 stipend?", hits)
        self.assertEqual([c["source"]["id"] for c in claims], ["0", "1"])
        self.assertIn("24,000", claims[0]["text"])
        self.assertIn("30,000", claims[1]["text"])

    def test_benchmark_checks_claims_against_actual_passage(self):
        row, reader = passage(self.context), Mock()
        reader.extract.return_value = (row, Span("₹600", "Tickets cost ₹600.", 5))
        with self.assertRaisesRegex(ValueError, "outside"):
            extract_result("What do tickets cost?", [row], reader)

    def test_quote_and_source_must_match_together(self):
        case = {
            "id": "q",
            "doc": "1",
            "section": 1,
            "is_impossible": False,
            "answers": [{"text": "Paris"}],
        }
        result = {
            "rankings": {k: [] for k in ["bm25", "vector", "hybrid", "rerank"]},
            "prediction": "France",
            "citations": ["1/1", "2/1"],
            "retrieval_ms": 1,
            "extract_ms": 2,
            "quotes": ["The country is France.", "The city is Paris."],
        }
        self.assertEqual(scored_row(case, result, {})["gold_quote_span"], 0)
        result["quotes"].reverse()
        self.assertEqual(scored_row(case, result, {})["gold_quote_span"], 1)


class TestSearchScope(unittest.TestCase):
    def test_sparse_scores_keep_document_tie_order(self):
        scope = SearchScope(
            [passage("zebra", "1"), passage("apple", "2"), passage("pear", "3")]
        )
        scores = bm25("apple apple zebra", scope)
        self.assertEqual(list(scores), ["1", "2"])
        self.assertAlmostEqual(scores["1"], math.log1p(2.5 / 1.5))
        self.assertEqual(scores["1"], scores["2"])
        self.assertEqual(bm25("zebra", []), {})
        self.assertEqual(bm25("pear", scope), bm25("pear", list(scope)))

    def test_snapshot_reuses_only_a_valid_unchanged_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder), Model("lite", folder))
            try:
                first = store.add("one", "one.txt", b"Apple pear.")
                before, filt = store.scope("one", [first])
                # The caller may further constrain the vector filter.
                filt.must.clear()
                again, fresh = store.scope("one", None)
                self.assertIs(before, again)
                self.assertEqual(len(fresh.must), 2)
                second = store.add("one", "two.txt", b"Orange mango.")
                both, _ = store.scope("one", None)
                self.assertEqual(len(both), 2)
                self.assertIs(both, store.scope("one", [second, first])[0])
                self.assertFalse(bm25("orange", store.scope("one", [first])[0]))
                other = store.add("two", "third.txt", b"A secret answer.")
                private, _ = store.scope("two", [other])
                self.assertFalse(bm25("apple", private))
                with self.assertRaises(ValueError):
                    store.scope("one", [other])
                store.scope("one", None)
                store.delete("one", first)
                self.assertFalse(bm25("apple", store.scope("one", None)[0]))
                with self.assertRaises(ValueError):
                    store.scope("one", [first])
            finally:
                store.close()
