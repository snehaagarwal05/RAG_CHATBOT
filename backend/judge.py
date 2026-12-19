"""Optional RAGAS checks for sample answers. Never accepts user documents."""

import asyncio
import math
import os

from .search import google_client

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")


def scorers(model):
    from google.genai.types import GenerateContentConfig
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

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

    judge = GoogleJudge()
    return Faithfulness(llm=judge), AnswerRelevancy(llm=judge, embeddings=Encoder())


async def audit(report, model, limit=3):
    f, a = scorers(model)
    results = []
    for item in report["results"]:
        if item["abstained"] or not item["pages"]:
            continue
        params = {"user_input": item["question"], "response": item["response"]}
        fv = (await f.ascore(**params, retrieved_contexts=item["contexts"])).value
        av = (await a.ascore(**params)).value
        if not math.isfinite(fv) or not math.isfinite(av):
            raise ValueError("Unscorable response.")
        results.append(dict(id=item["id"], faithfulness=float(fv), relevance=float(av)))
        if len(results) >= limit:
            break
    return results
