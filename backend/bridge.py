"""A bounded second retrieval using entities from a first passage."""

import re
from .search import tokens

ENTITY = re.compile(r"\b[A-Z][\w'-]+(?:\s+(?:of |the |de )?[A-Z][\w'-]+){0,4}")


def bridge(scope, question, initial, limit=5):
    """Use the first hit as a bridge. Never use a reference or gold title."""
    if not initial:
        return []
    first = initial[0]
    known = set(tokens(question))
    terms = []
    for name in ENTITY.findall(first["text"]):
        if set(tokens(name)) - known and len(name) > 3:
            terms.append(name)
    if not terms:
        return initial[:limit]
    bonus = scope.score(" ".join(terms[:6]))
    base = scope.score(question)
    # Prefer evidence in a different document, preserving the first hit.
    pool = [k for k in bonus if scope.by_id[k]["doc_id"] != first["doc_id"]]
    if not pool:
        return initial[:limit]
    nxt = max(pool, key=lambda k: base.get(k, 0) + 0.65 * bonus[k])
    row = dict(
        scope.by_id[nxt], bm25=round(base.get(nxt, 0), 3), cosine=0.0, rerank=None
    )
    return [first, row, *(r for r in initial[1:] if r["id"] != nxt)][:limit]
