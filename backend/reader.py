"""CPU-only extractive QA. The reader can select text or prefer no answer."""

import os
import re
from dataclasses import dataclass

import numpy as np

from .documents import tidy

REPO = "onnx-community/roberta-base-squad2-ONNX"
REVISION = "6d1aeed784b6386659454d3be72de76fad8b73db"
MAX_SPAN = 32
MAX_PASSAGES = 3


@dataclass(frozen=True)
class Span:
    text: str
    quote: str
    margin: float


def decode(context, encoding, start, end, encoding_question=""):
    """Compare legal context spans to the model's no-answer position at <s>."""
    offsets = encoding.offsets
    tokens = [
        i
        for i, seq in enumerate(encoding.sequence_ids)
        if seq == 1 and offsets[i][0] < offsets[i][1]
    ]
    if not tokens:
        return None
    # Only consider pairs in reading order with a bounded answer length.
    ids = np.asarray(tokens)
    lengths = ids[None, :] - ids[:, None] + 1
    scores = start[ids, None] + end[None, ids]
    scores[(lengths < 1) | (lengths > MAX_SPAN)] = -np.inf
    a, b = np.unravel_index(scores.argmax(), scores.shape)
    margin = float(scores[a, b] - (start[0] + end[0]))
    if not np.isfinite(margin) or margin <= 0:
        return None
    left, right = offsets[ids[a]][0], offsets[ids[b]][1]
    # Keep a time and zone attached to dates for deadline questions.
    if re.search(r"\b(?:deadline|due|close[sd]?|cutoff)\b", encoding_question, re.I):
        tail = re.match(
            r" (?:at )?\d{1,2}(?::\d\d)? ?(?:am|pm)(?: [A-Z]{2,5})?\b",
            context[right:],
            re.I,
        )
        if tail:
            right += tail.end()
    answer = context[left:right].strip()
    if not answer or not any(c.isalnum() for c in answer):
        return None
    # Preserve the surrounding sentence for audit, including any units or qualifiers.
    lo, hi = 0, len(context)
    for sep in re.finditer(r"(?<=[.!?])\s+", context):
        if sep.end() <= left:
            lo = sep.end()
        if sep.start() >= right:
            hi = sep.start()
            break
    quote = context[max(lo, left - 260) : min(hi, right + 260)].strip()
    return Span(answer, quote, margin)


class Reader:
    def __init__(self, cache):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def download(name):
            return hf_hub_download(REPO, name, revision=REVISION, cache_dir=str(cache))

        self.tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        self.tokenizer.enable_truncation(
            max_length=512, strategy="only_second", stride=32
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            download("onnx/model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def extract(self, question, docs):
        # Never drop part of a long question to make a different one fit.
        # In only_second mode the length probe also needs a second sequence.
        if len(self.tokenizer.encode("", question, add_special_tokens=False).ids) > 192:
            return None
        best = None
        for row in docs[:MAX_PASSAGES]:
            context = tidy(row.get("parent") or row["text"])
            if not context:
                continue
            enc = self.tokenizer.encode(question, context)
            for window in [enc, *enc.overflowing[:1]]:
                inputs = {
                    "input_ids": np.asarray([window.ids], dtype=np.int64),
                    "attention_mask": np.asarray(
                        [window.attention_mask], dtype=np.int64
                    ),
                }
                start, end = self.session.run(["start_logits", "end_logits"], inputs)
                span = decode(context, window, start[0], end[0], question)
                if span and (best is None or span.margin > best[1].margin):
                    best = row, span
            # A clear result on a higher-ranked passage avoids extra CPU work.
            if best and best[1].margin >= 3:
                break
        return best
