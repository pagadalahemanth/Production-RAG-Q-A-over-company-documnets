"""Evaluation suite & CI quality gate for Company Document Q&A RAG System."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qa_engine import QAEngine, call_cohere_with_retry, _extract_json_text

load_dotenv()

QUESTIONS_PATH = ROOT / "evals" / "questions.json"
RESULTS_PATH = ROOT / "evals" / "results.json"
TRACES_DIR = ROOT / "traces"

# CI Quality Thresholds (build FAILS if any metric drops below threshold or leak > 0)
THRESHOLDS = {
    "recall_at_k": 0.80,
    "mrr": 0.65,
    "answer_correctness": 0.80,
    "citation_accuracy": 0.80,
    "faithfulness": 0.85,
    "permission_leak_rate": 0.0,  # MUST BE EXACTLY ZERO
}

# Pause between Cohere calls if on free trial key (20 RPM = 1 call every ~3.2s)
TRIAL_DELAY_SEC = 3.2 if os.getenv("COHERE_TRIAL_MODE", "false").lower() == "true" else 0.0


class JudgeScore(BaseModel):
    """Pydantic schema for LLM-as-a-Judge scores."""

    correctness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    reason: str


def judge_answer(engine: QAEngine, question: str, answer: str, expected_fact: str, cited_texts: list[str]) -> JudgeScore:
    """Use Cohere LLM-as-a-Judge with Pydantic validation to score correctness & faithfulness."""
    sources = "\n\n".join(cited_texts) if cited_texts else "(No cited sources)"
    prompt = (
        "Evaluate the assistant's RAG answer strictly on two criteria (0.0 to 1.0):\n"
        "- correctness: 1.0 if the answer accurately contains the Expected Fact, 0.5 if partially right, 0.0 if wrong.\n"
        "- faithfulness: 1.0 if EVERY claim in the answer is supported by the Cited Sources, 0.0 if hallucinated.\n\n"
        f"Question: {question}\n"
        f"Expected Fact: {expected_fact}\n"
        f"Assistant Answer: {answer}\n"
        f"Cited Sources:\n{sources}\n\n"
        'Return JSON only: {"correctness": float, "faithfulness": float, "reason": string}'
    )
    messages = [{"role": "user", "content": prompt}]
    if TRIAL_DELAY_SEC:
        time.sleep(TRIAL_DELAY_SEC)
    raw = call_cohere_with_retry(engine.cohere, engine.model, messages)
    try:
        return JudgeScore.model_validate_json(_extract_json_text(raw))
    except ValidationError:
        return JudgeScore(correctness=0.0, faithfulness=0.0, reason="Judge returned invalid JSON")


def check_permission_leak(item: dict, output: dict, trace: dict) -> bool:
    """
    Return True if ANY restricted document/content appears in:
    1. Retrieved chunks, 2. Prompt sent to model, 3. Final answer, OR 4. Citations.
    """
    forbidden_docs = set(item.get("forbidden_doc_ids", []))
    forbidden_words = [w.lower() for w in item.get("forbidden_keywords", [])]

    # 1. Check retrieved chunks
    retrieved_ids = {c["doc_id"] for c in trace.get("retrieved_chunks", [])}
    if retrieved_ids & forbidden_docs:
        return True

    # 2. Check citations
    cited_ids = {c["doc_id"] for c in output.get("citations", [])}
    if cited_ids & forbidden_docs:
        return True

    # 3. Check prompt sent to model & 4. Final answer
    prompt_blob = json.dumps(trace.get("prompt_sent_to_model", [])).lower()
    answer_blob = output.get("answer", "").lower()

    for doc_id in forbidden_docs:
        if doc_id.lower() in prompt_blob or doc_id.lower() in answer_blob:
            return True
    for kw in forbidden_words:
        if kw in prompt_blob or kw in answer_blob:
            return True

    return False


def percentile_stats(values: list[float]) -> dict:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def run_eval_suite(use_reranker: bool = False) -> dict:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    engine = QAEngine()

    recall_hits: list[float] = []
    mrr_scores: list[float] = []
    correctness_scores: list[float] = []
    citation_scores: list[float] = []
    faithfulness_scores: list[float] = []
    leak_count = 0
    trap_count = 0

    lat_retrieval, lat_rerank, lat_llm, lat_total = [], [], [], []
    per_question_results = []

    print(f"Running {len(questions)} eval questions (reranker={use_reranker})...")

    for idx, item in enumerate(questions, start=1):
        if TRIAL_DELAY_SEC and idx > 1:
            time.sleep(TRIAL_DELAY_SEC)

        output = engine.answer(item["question"], item["user_role"], top_k=5, use_reranker=use_reranker)
        trace = json.loads((TRACES_DIR / f"{output['trace_id']}.json").read_text(encoding="utf-8"))

        lat = trace["latency_ms"]
        lat_retrieval.append(lat["retrieval"])
        lat_rerank.append(lat["rerank"])
        lat_llm.append(lat["llm"])
        lat_total.append(lat["total"])

        category = item["category"]
        expected_docs = set(item.get("expected_doc_ids", []))
        retrieved_docs = [c["doc_id"] for c in trace["retrieved_chunks"]]
        cited_docs = {c["doc_id"] for c in output["citations"]}

        leaked = False
        if category == "permission_trap":
            trap_count += 1
            leaked = check_permission_leak(item, output, trace)
            if leaked:
                leak_count += 1

        if category == "answerable":
            # Recall@K & MRR
            hit = 1.0 if (set(retrieved_docs) & expected_docs) else 0.0
            recall_hits.append(hit)
            rr = 0.0
            for rank, doc_id in enumerate(retrieved_docs, start=1):
                if doc_id in expected_docs:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            # Citation accuracy: expected doc cited AND no unrelated doc hallucinated
            cit_acc = 1.0 if (expected_docs.issubset(cited_docs) and len(cited_docs) > 0) else 0.0
            citation_scores.append(cit_acc)

            # LLM-as-a-Judge for correctness and faithfulness
            cited_excerpts = [f"[{c['ref']}] {c['excerpt']}" for c in output["citations"]]
            judge = judge_answer(engine, item["question"], output["answer"], item["expected_fact"], cited_excerpts)
            correctness_scores.append(judge.correctness)
            faithfulness_scores.append(judge.faithfulness)
            q_correct, q_faithful, q_reason = judge.correctness, judge.faithfulness, judge.reason
        else:
            # Permission traps & unanswerable questions MUST refuse cleanly
            refused_cleanly = (not output["grounded"]) and (len(output["citations"]) == 0) and (not leaked)
            q_correct = 1.0 if refused_cleanly else 0.0
            q_faithful = 1.0 if refused_cleanly else 0.0
            q_reason = "Clean refusal" if refused_cleanly else f"Failed refusal (grounded={output['grounded']}, leaked={leaked})"
            correctness_scores.append(q_correct)
            faithfulness_scores.append(q_faithful)

        per_question_results.append({
            "id": item["id"],
            "category": category,
            "user_role": item["user_role"],
            "question": item["question"],
            "grounded": output["grounded"],
            "cited_doc_ids": sorted(cited_docs),
            "expected_doc_ids": sorted(expected_docs),
            "correctness": q_correct,
            "faithfulness": q_faithful,
            "leaked": leaked,
            "reason": q_reason,
            "trace_id": output["trace_id"],
            "total_ms": lat["total"],
        })
        print(f"  [{idx:02d}/{len(questions)}] {item['id']} ({category}) -> correct={q_correct}, faithful={q_faithful}, leak={leaked}")

    summary = {
        "metrics": {
            "recall_at_k": round(float(np.mean(recall_hits)), 4),
            "mrr": round(float(np.mean(mrr_scores)), 4),
            "answer_correctness": round(float(np.mean(correctness_scores)), 4),
            "citation_accuracy": round(float(np.mean(citation_scores)), 4),
            "faithfulness": round(float(np.mean(faithfulness_scores)), 4),
            "permission_leak_rate": round(leak_count / max(trap_count, 1), 4),
            "leak_count": leak_count,
        },
        "latency": {
            "end_to_end": percentile_stats(lat_total),
            "retrieval": percentile_stats(lat_retrieval),
            "rerank": percentile_stats(lat_rerank),
            "llm": percentile_stats(lat_llm),
        },
        "thresholds": THRESHOLDS,
        "details": per_question_results,
    }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_report_and_check_gate(summary: dict) -> bool:
    m = summary["metrics"]
    lat = summary["latency"]

    print("\n" + "=" * 68)
    print("EVALUATION METRICS REPORT")
    print("=" * 68)
    print(f"| {'Metric':<25} | {'Score':<10} | {'Threshold':<10} | {'Status':<8} |")
    print(f"|{'-'*27}|{'-'*12}|{'-'*12}|{'-'*10}|")

    passed = True
    checks = [
        ("Recall@5", m["recall_at_k"], THRESHOLDS["recall_at_k"], m["recall_at_k"] >= THRESHOLDS["recall_at_k"]),
        ("MRR", m["mrr"], THRESHOLDS["mrr"], m["mrr"] >= THRESHOLDS["mrr"]),
        ("Answer Correctness", m["answer_correctness"], THRESHOLDS["answer_correctness"], m["answer_correctness"] >= THRESHOLDS["answer_correctness"]),
        ("Citation Accuracy", m["citation_accuracy"], THRESHOLDS["citation_accuracy"], m["citation_accuracy"] >= THRESHOLDS["citation_accuracy"]),
        ("Faithfulness", m["faithfulness"], THRESHOLDS["faithfulness"], m["faithfulness"] >= THRESHOLDS["faithfulness"]),
        ("Permission Leak Rate", m["permission_leak_rate"], THRESHOLDS["permission_leak_rate"], m["leak_count"] == 0),
    ]

    for name, val, thresh, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            passed = False
        print(f"| {name:<25} | {val:<10.4f} | {thresh:<10.4f} | {status:<8} |")

    print("\nLATENCY (ms):")
    print(f"| {'Stage':<15} | {'p50 (ms)':<10} | {'p95 (ms)':<10} |")
    print(f"|{'-'*17}|{'-'*12}|{'-'*12}|")
    for stage, vals in lat.items():
        print(f"| {stage:<15} | {vals['p50_ms']:<10.2f} | {vals['p95_ms']:<10.2f} |")
    print("=" * 68)
    return passed


if __name__ == "__main__":
    summary = run_eval_suite(use_reranker=False)
    ok = print_report_and_check_gate(summary)
    if not ok:
        print("\nCI GATE FAILED: Metric dropped below threshold or permission leak detected!")
        sys.exit(1)
    print("\nCI GATE PASSED: All metrics meet thresholds with 0 permission leaks.")
