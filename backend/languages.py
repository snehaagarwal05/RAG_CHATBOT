"""Optional multilingual indexing and conservative placement-query expansion."""

import os
import re
import numpy as np

MULTI_REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
MULTI_SHA = "2c4055b12046f11709e9df2c122e59ffbdc2f900"


class Multilingual:
    """Mean-pool non-padding hidden states in bounded, length-sorted batches."""

    def __init__(self, cache):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        def file(name):
            return hf_hub_download(
                MULTI_REPO, name, revision=MULTI_SHA, cache_dir=str(cache)
            )

        self.tokenizer = Tokenizer.from_file(file("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(3, os.cpu_count() or 1)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            file("onnx/model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = np.empty((len(texts), 384), dtype=np.float32)
        for offset in range(0, len(order), 12):
            ids = order[offset : offset + 12]
            rows = self.tokenizer.encode_batch([texts[i] for i in ids])
            mask = np.array([r.attention_mask for r in rows], dtype=np.int64)
            hidden = self.session.run(
                None,
                {
                    "input_ids": np.array([r.ids for r in rows], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask),
                },
            )[0]
            result[ids] = (hidden * mask[:, :, None]).sum(1) / np.maximum(
                mask.sum(1, keepdims=True), 1
            )
        return result


SYNONYMS = {
    "stipend": ("वेतन", "वजीफा", "स्टाइपेंड", "paisa", "paise", "tankhwa", "salary"),
    "deadline": ("अंतिम तिथि", "आखिरी तारीख", "last date", "aakhri tarikh", "last day"),
    "remote": ("वर्क फ्रॉम होम", "घर से", "ghar se", "wfh"),
    "expenses": ("खर्च", "kharcha", "relocation cost"),
    "duration": ("अवधि", "kitne mahine", "कितने महीने"),
    "eligibility": ("पात्रता", "kaun apply", "योग्यता"),
    "backlogs": ("बैकलॉग",),
    "age": ("उम्र", "umar"),
    "joining date": ("जॉइनिंग", "joining kab"),
}


def expand(question):
    lower = question.casefold()
    add = [
        en
        for en, variants in SYNONYMS.items()
        if en not in lower
        and any(
            re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", lower)
            for term in variants
        )
    ]
    return " ".join([question, *add])
