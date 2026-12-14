"""Part B: Permission-aware Cited QA Engine with Cohere, Pydantic, Local Traces & LangSmith."""

import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path

import cohere
from dotenv import load_dotenv
from langsmith import traceable
from pydantic import BaseModel, Field, ValidationError

from rag_pipeline import RAGPipeline

load_dotenv()

ROOT = Path(__file__).resolve().parent
TRACES_DIR = ROOT / "traces"
REFUSAL_TEXT = "I don't have enough information to answer that."
DEFAULT_MODEL = os.getenv("COHERE_MODEL", "command-a-03-2025")


class LLMGroundedResponse(BaseModel):
    """Strict Pydantic contract for Cohere's JSON output."""

    grounded: bool = Field(description="True ONLY if the context directly supports the answer.")
    answer: str = Field(description="Concise answer with inline citations like [1], or exact refusal.")
    cited_refs: list[int] = Field(default_factory=list, description="1-based source numbers cited.")


def _extract_json_text(raw: str) -> str:
    """Strip accidental markdown code fences if present."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_cohere_with_retry(client: cohere.ClientV2, model: str, messages: list[dict], max_retries: int = 3) -> str:
    """Call Cohere Chat V2 API in JSON mode with simple backoff for free-trial 429 rate limits."""
    for attempt in range(max_retries):
        try:
            response = client.chat(
                model=model,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return response.message.content[0].text
        except Exception as exc:
            err_msg = str(exc).lower()
            if ("429" in err_msg or "rate" in err_msg or "too many" in err_msg) and attempt < max_retries - 1:
                wait_sec = 10 * (attempt + 1)
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError("Cohere API failed after retries.")


class QAEngine:
    """End-to-end grounded Q&A engine with RBAC retrieval, citations, and full tracing."""

    def __init__(self, pipeline: RAGPipeline | None = None, model: str = DEFAULT_MODEL):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY is missing. Add it to your .env file or GitHub Secrets.")
        self.cohere = cohere.ClientV2(api_key=api_key)
        self.model = model
        self.pipeline = pipeline or RAGPipeline()
        TRACES_DIR.mkdir(parents=True, exist_ok=True)

    @traceable(name="hybrid_retrieve", run_type="retriever")
    def _retrieve_step(self, question: str, user_role: str, top_k: int, use_reranker: bool) -> dict:
        return self.pipeline.retrieve(
            question=question,
            user_role=user_role,
            top_k=top_k,
            mode="hybrid",
            use_reranker=use_reranker,
        )

    @traceable(name="cohere_generate", run_type="llm")
    def _generate_step(self, messages: list[dict]) -> str:
        return call_cohere_with_retry(self.cohere, self.model, messages)

    def _build_messages(self, question: str, chunks: list[dict]) -> list[dict]:
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            context_blocks.append(
                f"[{idx}] (doc_id={ch['doc_id']}, chunk_id={ch['chunk_id']}, title={ch['title']})\n{ch['text']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are a strict company Q&A assistant. Follow these rules without exception:\n"
            "1. Answer ONLY using facts explicitly stated in the numbered CONTEXT sources.\n"
            "2. Cite every factual claim inline with its source number like [1] or [2].\n"
            "3. If the CONTEXT does not contain enough information to directly answer the question, "
            f'set "grounded": false, "answer": "{REFUSAL_TEXT}", and "cited_refs": [].\n'
            "4. NEVER guess, NEVER use outside knowledge, and NEVER mention that a document might be restricted or missing.\n"
            '5. Generate a valid JSON object with exact keys: {"grounded": boolean, "answer": string, "cited_refs": [integers]}.'
        )
        user_prompt = f"CONTEXT:\n{context_str}\n\nQUESTION: {question}\n\nReturn JSON only:"

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @traceable(name="qa_engine_answer", run_type="chain")
    def answer(
        self,
        question: str,
        user_role: str,
        top_k: int = 5,
        use_reranker: bool = False,
        min_semantic_score: float = 0.25,
    ) -> dict:
        """Answer a question with strict RBAC retrieval, verified citations, and saved trace."""
        t_start = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:6]}"

        # 1. Permission-filtered hybrid retrieval (restricted chunks NEVER leave the DB)
        retrieval = self._retrieve_step(question, user_role, top_k=top_k, use_reranker=use_reranker)
        chunks = retrieval["chunks"]

        # Quick refusal if no relevant accessible chunks exist
        max_sem = max((c["semantic_score"] for c in chunks), default=0.0)
        max_bm25 = max((c["bm25_score"] for c in chunks), default=0.0)

        messages: list[dict] = []
        llm_ms = 0.0

        if not chunks or (max_sem < min_semantic_score and max_bm25 == 0.0):
            final_answer = REFUSAL_TEXT
            citations = []
            grounded = False
        else:
            messages = self._build_messages(question, chunks)
            t_llm = time.perf_counter()
            raw_json = self._generate_step(messages)
            llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)

            try:
                parsed = LLMGroundedResponse.model_validate_json(_extract_json_text(raw_json))
            except ValidationError:
                parsed = LLMGroundedResponse(grounded=False, answer=REFUSAL_TEXT, cited_refs=[])

            # Map valid 1-based cited_refs back to exact chunk metadata
            valid_refs = sorted({r for r in parsed.cited_refs if 1 <= r <= len(chunks)})
            if not valid_refs:
                # Also detect inline [1], [2] markers if the model forgot cited_refs
                inline = [int(n) for n in re.findall(r"\[(\d+)\]", parsed.answer)]
                valid_refs = sorted({r for r in inline if 1 <= r <= len(chunks)})

            if not parsed.grounded or not valid_refs:
                final_answer = REFUSAL_TEXT
                citations = []
                grounded = False
            else:
                final_answer = parsed.answer.strip()
                citations = [
                    {
                        "ref": ref,
                        "doc_id": chunks[ref - 1]["doc_id"],
                        "title": chunks[ref - 1]["title"],
                        "chunk_id": chunks[ref - 1]["chunk_id"],
                        "excerpt": chunks[ref - 1]["text"][:240].replace("\n", " ").strip(),
                    }
                    for ref in valid_refs
                ]
                grounded = True

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        output = {
            "question": question,
            "user_role": user_role.strip().lower(),
            "answer": final_answer,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
        }

        # Save complete local trace for debugging, auditability, and eval leak checks
        trace_record = {
            "trace_id": trace_id,
            "question": question,
            "user_role": user_role.strip().lower(),
            "access_filters_applied": retrieval["access_filter"],
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "sensitivity": c["sensitivity"],
                    "semantic_score": c["semantic_score"],
                    "bm25_score": c["bm25_score"],
                    "rrf_score": c["rrf_score"],
                    "rerank_score": c.get("rerank_score"),
                }
                for c in chunks
            ],
            "prompt_sent_to_model": messages,
            "final_answer": final_answer,
            "citations": citations,
            "grounded": grounded,
            "latency_ms": {
                "retrieval": retrieval["retrieval_ms"],
                "rerank": retrieval["rerank_ms"],
                "llm": llm_ms,
                "total": total_ms,
            },
        }
        (TRACES_DIR / f"{trace_id}.json").write_text(json.dumps(trace_record, indent=2), encoding="utf-8")

        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a permission-aware cited question")
    parser.add_argument("--question", required=True, type=str)
    parser.add_argument("--role", required=True, type=str, help="e.g., intern, employee, finance, hr, exec")
    parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranking")
    args = parser.parse_args()

    engine = QAEngine()
    result = engine.answer(args.question, args.role, use_reranker=args.rerank)
    print(json.dumps(result, indent=2))
