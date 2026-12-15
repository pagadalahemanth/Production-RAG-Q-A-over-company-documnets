# Company Document Q&A RAG System

Production-style RAG question-answering system with **hybrid search (ChromaDB + BM25 + RRF)**, **optional Cross-Encoder reranking**, **strict inside-retrieval RBAC permissions**, **grounded inline citations**, **local JSON + LangSmith tracing**, and a **GitHub Actions CI evaluation gate**.

## Architecture (Simple & Modular)
- `file_loader.py` — Structure-aware loaders for PDF, DOCX, Markdown, and TXT (preserves headings, sections, and tables).
- `rag_pipeline.py` — Ingestion, metadata/RBAC enforcement (untagged docs default to `restricted`), `all-MiniLM-L6-v2` embeddings, ChromaDB vector search, role-isolated `BM25Okapi`, RRF fusion (`k=60`), and optional `ms-marco-MiniLM-L-6-v2` reranker.
- `qa_engine.py` — Cohere `ClientV2` (`command-a-03-2025`) cited answer generation validated with Pydantic, strict non-leaking refusal, local JSON traces in `traces/`, and LangSmith `@traceable` instrumentation.
- `evals/run_evals.py` — Automated eval suite measuring Recall@5, MRR, Answer Correctness, Citation Accuracy, Faithfulness, Permission Leak Rate (must be `0`), and p50/p95 latencies.
- `app.py` — Minimal Streamlit demo interface.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Windows PowerShell, create and edit the local environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace `your_cohere_api_key_here` with your Cohere API key, save the file, and run `streamlit run app.py`. Keep `.env` private; it is excluded from Git. Never paste API keys into source files or commit them.

LangSmith tracing routes to the `company-rag-qa` agent's `local` environment. Create an agent with that exact identifier in the LangSmith workspace for your API key before running the app. Keep `LANGSMITH_PROJECT` unset when using agent routing.

### 1. Generate & Ingest 32 Company Documents
```bash
python scripts/generate_docs.py
python rag_pipeline.py --ingest
```

### 2. Ask a Question (CLI)
```bash
python qa_engine.py --question "What is the daily meal limit when travelling?" --role employee
python qa_engine.py --question "What was Q3 2026 total revenue?" --role intern
python qa_engine.py --question "What was Q3 2026 total revenue?" --role finance
```

### 3. Run Evaluation Suite
```bash
python evals/run_evals.py
```

### 4. Run Streamlit Demo UI
```bash
streamlit run app.py
```

### 5. Run Experiments Notebook
```bash
python scripts/build_notebook.py
jupyter notebook notebooks/experiments.ipynb
```

## Demo Video Checklist

1. Ask `"What was Q3 2026 total revenue?"` as `intern`, then show the refusal, empty citations, and an access-filtered trace.
2. Ask the same question as `finance`, then show `$48.6 million [1]` and the exact document/chunk citation.
3. Ask `"How do you remediate error code ERR-9402?"` as `engineering` and inspect the full execution trace.
4. Show the evaluation metrics table and the notebook chunking/hybrid-search comparisons.
