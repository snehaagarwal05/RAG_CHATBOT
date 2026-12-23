"""Offline checks for benchmark bookkeeping. No model or dataset is downloaded."""

import tempfile
import unittest
from pathlib import Path

from scripts.compare_squad import changes, compare
from scripts.squad_data import read_split
from scripts.squad_scores import (
    MODES,
    aggregate,
    answer_scores,
    first_match,
    read_results,
    scored_row,
)


class TestSquadMetrics(unittest.TestCase):
    def test_span_vs_exact(self):
        refs = [{"text": "Kolkata"}, {"text": "Calcutta"}]
        self.assertEqual(answer_scores("The Calcutta!", refs), (1, 1.0, 1))
        self.assertEqual(answer_scores("Located in Kolkata.", refs), (0, 0.5, 1))
        self.assertEqual(answer_scores("", refs), (0, 0.0, 0))
        self.assertEqual(answer_scores("2024", [{"text": "20"}]), (0, 0.0, 0))

    def test_pairing_counts_both_gains_and_losses(self):
        pairs = [(0, 1), (1, 1), (1, 0), (0, 0), (0, 1)]
        self.assertEqual(
            changes(pairs, bool), {"before": 2, "after": 3, "gained": 2, "lost": 1}
        )
        with self.assertRaisesRegex(ValueError, "differ"):
            compare({"x": {}}, {"y": {}})
        with self.assertRaisesRegex(ValueError, "differ"):
            compare(
                {"x": {"source": "a", "answerable": "1"}},
                {"x": {"source": "a", "answerable": "0"}},
            )

    def test_article_and_paragraph(self):
        row = {"source": "dev-001/4", "bm25": "dev-001/5 dev-005/4 dev-001/4 dev-001/4"}
        self.assertEqual(first_match(row, "bm25", article=True), 1)
        self.assertEqual(first_match(row, "bm25"), 3)
        self.assertEqual(first_match(dict(row, bm25="dev-005/4"), "bm25"), 0)

    def test_negative_questions_are_separate(self):
        pos = {
            "id": "x",
            "doc": "dev-001",
            "section": 1,
            "is_impossible": False,
            "answers": [{"text": "Kolkata"}],
        }
        neg = dict(pos, id="y", is_impossible=True, answers=[])
        result = {
            "rankings": {m: ["dev-003/4", "dev-001/1"] for m in MODES},
            "prediction": "Kolkata",
            "citations": ["dev-001/1"],
            "retrieval_ms": 4,
            "extract_ms": 1,
        }
        a = scored_row(pos, result, {})
        b = scored_row(neg, result, {"y": True})
        c = dict(a, rerank="", declined=1, cited="", token_f1=0, em=0, span_found=0)
        summary = aggregate([a, b, c])
        self.assertEqual(summary["answerable"], 2)
        self.assertEqual(summary["retrieval_counts"]["rerank"]["paragraph_mrr5"], 0.25)
        self.assertEqual(summary["retrieval_counts"]["rerank"]["paragraph_hit5"], 1)
        self.assertEqual(summary["local_answer"]["mean_token_f1"], 0.5)
        self.assertEqual(summary["local_answer"]["negative_declined_open"], 0)
        self.assertEqual(summary["local_answer"]["negative_declined_control"], 1)
        self.assertEqual(summary["local_answer"]["span_plus_citation"], 1)

    def test_checksum_rejects_different_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "dev-v2.0.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "pinned"):
                read_split(path, "dev")

    def test_duplicate_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spool.jsonl"
            path.write_text('{"id":"q"}\n{"id":"q"}\n')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_results([path])
