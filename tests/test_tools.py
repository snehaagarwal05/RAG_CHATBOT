"""Table-driven cases for independent arithmetic, date parsing and evidence constraints."""

import unittest
from decimal import Decimal
from backend.reasoning import calculator, compare, date_value, pct, validate
from backend.languages import expand
from backend.search import source


def hit(code, text):
    return dict(
        id=code,
        doc_id=code,
        page=1,
        name=code + ".txt",
        text=text,
        method="text",
        label="Section",
    )


class TestEvidenceTools(unittest.TestCase):
    def test_zero_division(self):
        with self.assertRaises(ValueError):
            calculator("calc 1/0")

    def test_zero_base(self):
        self.assertIsNone(pct(Decimal(12), Decimal(0)))

    def test_mixed_zones(self):
        data = [
            hit("IN-11", "IN-11 closes on 12 May 2027 at noon IST."),
            hit("IN-12", "IN-12 closes on 12 May 2027 at noon UTC."),
        ]
        self.assertIsNone(compare("Compare deadlines IN-11 IN-12", data))

    def test_unavailable_operand(self):
        self.assertIsNone(
            compare(
                "Compare stipends for ID-11 and ID-12",
                [hit("ID-11", "ID-11 pays INR 500 per month.")],
            )
        )

    def test_pay_conflict(self):
        data = [
            hit(str(i), f"IN-11 pays INR {n} per month.")
            for i, n in enumerate([150, 300])
        ]
        self.assertIn("conflict", compare("IN-11 stipend", data)[2])

    def test_monthly_tie(self):
        docs = [
            hit(code, f"{code} pays INR 5,000 per month.")
            for code in ("AA-10", "AB-11")
        ]
        self.assertIn("equal", compare("Compare stipends", docs)[0])

    def test_exclude_capped_salary(self):
        docs = [
            hit(code, f"{code} pays up to INR 1,000 per month.")
            for code in ("AA-10", "AB-11")
        ]
        self.assertIsNone(compare("Compare salary", docs))

    def test_no_duration(self):
        docs = [
            hit(code, f"{code} pays INR 5,000 per month.")
            for code in ("AA-10", "AB-11")
        ]
        self.assertIsNone(compare("Compare total compensation", docs))

    def test_altered_quote(self):
        doc = hit("A", "We work from Kolkata.")
        self.assertFalse(
            validate([dict(text="Delhi", source=source(doc, "Delhi"))], [doc])
        )

    def test_changed_source(self):
        doc = hit("A", "A phrase.")
        self.assertFalse(
            validate(
                [dict(text="phrase", source=dict(source(doc, "phrase"), page=2))], [doc]
            )
        )

    def test_parent_evidence(self):
        doc = dict(hit("A", "The city is large."), parent="Paris. The city is large.")
        self.assertTrue(
            validate([dict(text="Paris", source=source(doc, "Paris."))], [doc])
        )


def check(fn, arg, expected):
    def test(self):
        self.assertEqual(fn(arg), expected, arg)

    return test


for name, question, answer in [
    ("add", "calc 42 + 5", "42 + 5 = 47"),
    ("subtract", "compute 0-14", "0 - 14 = -14"),
    ("decimal", "calculate 0.1+0.2", "0.1 + 0.2 = 0.3"),
    ("multiply", "calc -4*3", "-4 * 3 = -12"),
    ("times", "compute 11×2", "11 × 2 = 22"),
    ("divide", "calc 50/4", "50 / 4 = 12.5"),
    ("division_symbol", "compute 25÷2", "25 ÷ 2 = 12.5"),
    ("percent", "calc 12% of 250", "12 % of 250 = 30"),
    ("compound", "calc 1+2*3", None),
    ("unbounded", "calc 1234567890123+1", None),
    ("non_numeric", "calculate seven plus nine", None),
    ("implicit", "2027-01", None),
    ("power", "calc 2**32", None),
]:
    setattr(TestEvidenceTools, "test_calc_" + name, check(calculator, question, answer))


def parsed(s):
    value = date_value(s)
    return value[0].isoformat(timespec="minutes") if value else None


for name, text, answer in [
    ("noon", "14 March 2027 at noon IST", "2027-03-14T12:00"),
    ("midnight", "3 Apr 2025 at midnight", "2025-04-03T00:00"),
    ("pm", "1 May 2025 at 4:35 PM IST", "2025-05-01T16:35"),
    ("date", "29 Feb 2024", "2024-02-29T00:00"),
    ("invalid", "29 Feb 2027", None),
    ("badclock", "1 May 2025 at 18pm", None),
    ("none", "no deadline", None),
]:
    setattr(TestEvidenceTools, "test_date_" + name, check(parsed, text, answer))

for name, q, target in [
    ("money", "वेतन", "वेतन stipend"),
    ("home", "ghar se", "ghar se remote"),
    ("age", "उम्र", "उम्र age"),
    ("deadline", "last date", "last date deadline"),
    ("eligibility", "पात्रता", "पात्रता eligibility"),
    ("existing", "stipend salary", "stipend salary"),
    ("unchanged", "capital of France", "capital of France"),
]:
    setattr(TestEvidenceTools, "test_expand_" + name, check(expand, q, target))
