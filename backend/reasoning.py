"""Deterministic, evidence-linked tools for the local workspace."""

from datetime import datetime
from decimal import Decimal
import re

from .documents import tidy
from .search import CODE, identifiers, source

PAY = re.compile(r"(?:INR\b|₹|Rs\.?)(?:\s*)(\d[\d,]{0,15}(?:\.\d{1,4})?)\b", re.I)
MONTHS = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*[- ]?months?\b",
    re.I,
)
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
DATE = re.compile(
    r"\b(\d{1,2} [A-Z][a-z]{2,8} \d{4})(?: (?:at )?(noon|midnight|\d{1,2}(?::\d{2})? ?(?:am|pm))(?: (IST|UTC|GMT))?)?",
    re.I,
)
COMPARE = re.compile(
    r"\b(compare|both|higher|more|larger|highest|total|earlier|later|longer|less|difference|versus|vs|percentage|zyada|dono)\b|%",
    re.I,
)
MONEY = re.compile(
    r"\b(stipends?|pay|salary|salaries|remuneration|compensation|earnings?)\b", re.I
)
DUE = re.compile(r"\b(deadlines?|close[sd]?|closing|last date|due date)\b", re.I)


def pct(higher, lower):
    if lower <= 0:
        return None
    return ((higher - lower) * Decimal(100) / lower).quantize(Decimal("0.01"))


def date_value(text):
    m = DATE.search(text)
    if not m:
        return None
    day, clock, zone = m.groups()
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            d = datetime.strptime(day, fmt)
            break
        except ValueError:
            continue
    else:
        return None
    if not clock:
        return d, "date"
    clock = (
        clock.lower()
        .replace(" ", "")
        .replace("noon", "12pm")
        .replace("midnight", "12am")
    )
    try:
        t = datetime.strptime(clock, "%I:%M%p" if ":" in clock else "%I%p")
    except ValueError:
        return None
    return d.replace(hour=t.hour, minute=t.minute), (zone or "unspecified").upper()


def facts(hit, kind):
    """Keep the complete sentence and refuse ambiguous numerical operands."""
    for sentence in re.split(r"\n+|(?<=[.!?])\s+", hit["text"]):
        quote = tidy(sentence)
        if not quote:
            continue
        if kind == "dates":
            if DUE.search(quote) and len(DATE.findall(quote)) == 1:
                value = date_value(quote)
                if value:
                    yield value, quote
            continue
        numbers = PAY.findall(quote)
        if len(numbers) != 1 or not re.search(
            r"\b(per month|monthly|a month)\b|/month", quote, re.I
        ):
            continue
        if re.search(
            r"\b(up to|approx|range|bonus|expenses?|annual|not)\b", quote, re.I
        ):
            continue
        amount = Decimal(numbers[0].replace(",", ""))
        if kind == "total":
            length = MONTHS.findall(quote.lower())
            if len(length) != 1:
                continue
            months = int(length[0]) if length[0].isdigit() else WORDS.index(length[0])
            if not months:
                continue
            amount *= months
        yield amount, quote


def comparison_rows(hit, kind):
    """In a shared passage, accept only self-contained rows led by one code."""
    if len(identifiers(hit["text"])) <= 1:
        return
    for value, quote in facts(hit, kind):
        code = CODE.match(quote)
        if code and len(CODE.findall(quote)) == 1:
            yield code.group().casefold(), value, quote


def compare(question, hits):
    """Return a calculation and its source operands, or defer to ordinary search."""
    codes = list(dict.fromkeys(x.casefold() for x in CODE.findall(question)))
    if (
        not COMPARE.search(question)
        and len(codes) != 2
        and not (codes and MONEY.search(question))
    ):
        return None
    if MONEY.search(question):
        kind = (
            "total"
            if re.search(r"\b(total|overall|entire|full duration)\b", question, re.I)
            else "monthly"
        )
    elif DUE.search(question):
        kind = "dates"
    else:
        return None
    if len(codes) > 2 and (kind == "dates" or not COMPARE.search(question)):
        return None
    hits = list(hits)
    found = {}
    for hit in hits:
        ids = identifiers(hit["text"])
        if len(ids) > 1:
            continue
        label = next(iter(ids), hit["name"])
        if codes and label not in codes:
            continue
        for value, quote in facts(hit, kind):
            found.setdefault(label, {}).setdefault(value, (hit, quote))
    # Keep the original single-role path when it covers the full request.
    if len(codes) >= 2 and set(found) != set(codes):
        for hit in hits:
            for label, value, quote in comparison_rows(hit, kind):
                if label in codes:
                    found.setdefault(label, {}).setdefault(value, (hit, quote))
    if any(len(v) > 1 for v in found.values()):
        items = [
            {"text": q, "source": source(h, q)}
            for v in found.values()
            for h, q in v.values()
        ]
        return (
            "Conflicting figures found. Check the source versions before comparing.",
            items,
            ["conflict"],
        )
    expected = max(2, len(codes))
    if len(found) != expected or (codes and set(codes) != set(found)):
        return None
    items = []
    values = {}
    for label in codes or list(found):
        value, (h, q) = next(iter(found[label].items()))
        items.append({"text": q, "source": source(h, q)})
        values[label.upper() if CODE.fullmatch(label) else label] = value
    if len(values) != expected:
        return None
    if expected > 2:
        ordered = sorted(values, key=values.get, reverse=True)
        amounts = ", ".join(
            f"{key} INR {values[key]:,.2f}".removesuffix(".00") for key in ordered
        )
        steps = ["multiply", "rank"] if kind == "total" else ["rank"]
        return f"{kind.title()} pay, highest first — {amounts}.", items, steps
    if kind == "dates":
        a, b = sorted(values, key=lambda k: values[k][0])
        if values[a][1] != values[b][1]:
            return None
        mins = int((values[b][0] - values[a][0]).total_seconds() // 60)
        days, rem = divmod(mins, 1440)
        hours, minutes = divmod(rem, 60)
        delta = " ".join(
            f"{n} {unit}{'s' if n != 1 else ''}"
            for n, unit in [(days, "day"), (hours, "hour"), (minutes, "minute")]
            if n
        )
        msg = (
            f"{a} closes {delta} before {b}."
            if delta
            else "Both deadlines are the same."
        )
        return msg, items, ["date difference"]
    a, b = sorted(values, key=values.get, reverse=True)
    hi, lo = values[a], values[b]
    diff = hi - lo
    fmt = lambda n: f"INR {n:,.2f}".removesuffix(".00")
    msg = f"{kind.title()} pay for {a} is {fmt(hi)} and for {b} is {fmt(lo)}."
    tools = ["multiply", "subtract"] if kind == "total" else ["subtract"]
    if not diff:
        msg += " Both amounts are equal."
    else:
        msg += f" {a} pays {fmt(diff)} more"
        percent = pct(hi, lo)
        if percent is not None:
            msg += f" ({percent}% above {b})"
            tools.append("percentage")
        msg += "."
    return msg, items, tools


def validate(items, hits, local=True):
    """Check all claims against the exact returned source, including parent text."""
    by_id = {hit["id"]: hit for hit in hits}
    for item in items:
        src = item["source"]
        hit = by_id.get(src["id"])
        if not hit or any(src[k] != hit[k] for k in ("doc_id", "page", "name")):
            return []
        quote = tidy(src["quote"])
        if not quote or quote not in tidy(hit.get("parent") or hit["text"]):
            return []
        if local and tidy(item["text"]) not in quote:
            return []
    return items


def calculator(question):
    """An explicit, bounded one-operation calculator. Never evaluate expressions."""
    m = re.fullmatch(
        r"\s*(?:calc(?:ulate)?|compute)\s+(-?\d{1,12}(?:\.\d{1,6})?)\s*([+*/×÷-]|% of)\s*(-?\d{1,12}(?:\.\d{1,6})?)\s*\??\s*",
        question,
        re.I,
    )
    if not m:
        return None
    left, op, right = m.groups()
    x, y = Decimal(left), Decimal(right)
    op = op.lower()
    if op in ("/", "÷") and not y:
        raise ValueError("Division by zero is undefined.")
    operations = {
        "+": lambda: x + y,
        "-": lambda: x - y,
        "*": lambda: x * y,
        "×": lambda: x * y,
        "/": lambda: x / y,
        "÷": lambda: x / y,
        "% of": lambda: x * y / 100,
    }
    value = operations[op]()
    return f"{left} {op} {right} = {value.normalize():f}"


def common_languages(question, hits):
    if not re.search(
        r"\b(both|common|intersection)\b", question, re.I
    ) or not re.search(r"\b(languages?|programming)\b", question, re.I):
        return None
    codes = identifiers(question)
    docs = {}
    for hit in hits:
        ids = identifiers(hit["text"])
        if codes and not ids.intersection(codes):
            continue
        for line in re.split(r"\n+|(?<=[.!?])\s+", hit["text"]):
            if not re.search(
                r"\b(may use|allowed|accepted|permitted)\b", line, re.I
            ) or re.search(r"\b(not|except)\b", line, re.I):
                continue
            langs = {
                v.casefold(): v
                for v in re.findall(
                    r"(?<!\w)(?:C\+\+|JavaScript|Java|Python|C#|Go|Rust|Kotlin|TypeScript)(?!\w)",
                    line,
                    re.I,
                )
            }
            if langs:
                docs[hit["doc_id"]] = (langs, hit, tidy(line))
    if len(docs) != 2:
        return None
    a, b = docs.values()
    if codes and codes != identifiers(a[1]["text"]) | identifiers(b[1]["text"]):
        return None
    same = sorted(a[0].keys() & b[0].keys())
    if not same:
        return None
    return (
        "Both notices allow " + ", ".join(a[0][k] for k in same) + ".",
        [{"text": q, "source": source(h, q)} for _, h, q in docs.values()],
        ["language intersection"],
    )
