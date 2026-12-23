"""Optional RAGAS checks for sample answers. Never accepts user documents."""

import asyncio
import math
import os

from .search import google_client

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")


def scorers(model, gguf=None):
    from google.genai.types import GenerateContentConfig
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import (
        AnswerRelevancy,
        Faithfulness,
        ContextPrecision,
        ContextRecall,
    )

    class GoogleJudge(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model):
            r = google_client().models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                contents=prompt,
                config=GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_json_schema=response_model.model_json_schema(),
                ),
            )
            return response_model.model_validate_json(r.text)

        async def agenerate(self, prompt, response_model):
            return await asyncio.to_thread(self.generate, prompt, response_model)

    class Encoder(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return model.embed([text], query=True)[0].tolist()

        async def aembed_text(self, text, **kwargs):
            return await asyncio.to_thread(self.embed_text, text)

    class LocalJudge(GoogleJudge):
        def __init__(self, path):
            from llama_cpp import Llama

            self.engine = Llama(
                model_path=str(path),
                chat_format="chatml",
                n_ctx=4096,
                n_threads=3,
                n_threads_batch=3,
                seed=42,
                verbose=False,
            )

        def generate(self, prompt, response_model):
            schema = response_model.model_json_schema()
            raw = self.engine.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object", "schema": schema},
                temperature=0,
                max_tokens=512,
            )
            return response_model.model_validate_json(
                raw["choices"][0]["message"]["content"]
            )

    judge = LocalJudge(gguf) if gguf else GoogleJudge()
    return (
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=Encoder()),
        ContextPrecision(llm=judge),
        ContextRecall(llm=judge),
    )


async def audit(report, model, limit=3, gguf=None):
    f, a, p, r = scorers(model, gguf)
    results = []
    for item in report["results"]:
        if item["abstained"] or not item["pages"]:
            continue
        params = {"user_input": item["question"], "response": item["response"]}
        reference = dict(
            user_input=item["question"],
            reference=item["expected"],
            retrieved_contexts=item["contexts"],
        )
        result = {"id": item["id"]}
        for key, metric, args in [
            ("faithfulness", f, dict(**params, retrieved_contexts=item["contexts"])),
            ("relevance", a, params),
            ("context_precision", p, reference),
            ("context_recall", r, reference),
        ]:
            value = float((await metric.ascore(**args)).value)
            if not math.isfinite(value):
                raise ValueError(f"Unscorable {key} for {item['id']}")
            result[key] = value
        results.append(result)
        if len(results) >= limit:
            break
    return results
