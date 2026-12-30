"""Exercise the comparison helper independently of retrieval and model downloads."""
import unittest

from backend.reasoning import compare, validate


def row(code, amount, months):
    return f"QA-{code} pays INR {amount:,} per month for {months} months."


def hit(text, number=1):
    return dict(text=text, id=number, doc_id=number, name=f"{number}.txt",
                page=1, label="Page 1", method="text")


A = row(812, 30000, 3)
B = row(821, 24000, 5)
C = row(823, 18000, 4)
PAIR = "Compare total compensation for QA-812 and QA-821"
ALL = PAIR + " and QA-823"


class OfferRows(unittest.TestCase):
    def test_original_pair(self):
        message, _, steps = compare(PAIR, [hit(A), hit(B, 2)])
        self.assertIn("QA-821 pays INR 30,000 more", message)
        self.assertIn("percentage", steps)

    def test_shared_passage(self):
        hits = [hit(B + " " + A)]
        message, claims, _ = compare(PAIR, hits)
        self.assertIn("QA-821 is INR 120,000", message)
        self.assertEqual([c["source"]["quote"] for c in claims], [A, B])
        self.assertEqual(validate(claims, hits), claims)

    def test_rank_totals(self):
        hits = [hit(A + "\n" + B), hit(C, 2)]
        message, claims, steps = compare(ALL, hits)
        self.assertIn("QA-821 INR 120,000, QA-812 INR 90,000, QA-823 INR 72,000", message)
        self.assertEqual(steps, ["multiply", "rank"])
        self.assertEqual(len(validate(claims, hits)), 3)

    def test_monthly_and_total_orders_differ(self):
        message, _, steps = compare(ALL.replace("total", "monthly"), [hit(A+" "+B+" "+C)])
        self.assertLess(message.index("QA-812"), message.index("QA-821"))
        self.assertEqual(steps, ["rank"])

    def test_missing_or_ambiguous(self):
        self.assertIsNone(compare(ALL, [hit(A), hit(B, 2)]))
        self.assertIsNone(compare(PAIR, [hit("QA-812 and "+B), hit(A, 2)]))
        self.assertIsNone(compare(PAIR, [hit(A+" QA-821 pays up to INR 9 per month for 3 months.")]))

    def test_conflicting_rows(self):
        _, _, steps = compare(PAIR, [hit(A+" "+B+" "+row(821, 10000, 5))])
        self.assertEqual(steps, ["conflict"])

    def test_unrequested_roles_excluded(self):
        _, claims, _ = compare(PAIR, [hit(C+" "+A+" "+B)])
        self.assertEqual([c["text"] for c in claims], [A, B])
