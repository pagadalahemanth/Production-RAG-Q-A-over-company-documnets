"""Generate notebooks/experiments.ipynb covering all required RAG experiments."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "experiments.ipynb"


def main():
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Company Document Q&A RAG — Experiments & Analysis\n\n"
            "This notebook evaluates:\n"
            "1. **Structure-aware chunking vs Fixed-size chunking**\n"
            "2. **Semantic-only vs Keyword-only (BM25) vs Hybrid (RRF) vs Hybrid + Cross-Encoder Reranking**\n"
            "3. **Real failure case discovered in evals and how we fixed it**\n"
            "4. **Full End-to-End Performance Metrics Table**"
        ),
        nbf.v4.new_code_cell(
            "import json, sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from sentence_transformers import SentenceTransformer\n\n"
            "ROOT = Path.cwd().parent\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "from file_loader import load_document\n"
            "from rag_pipeline import RAGPipeline, structure_aware_chunk, resolve_metadata, DOCS_DIR, META_PATH\n\n"
            "questions = json.loads((ROOT / 'evals' / 'questions.json').read_text())\n"
            "answerable = [q for q in questions if q['category'] == 'answerable']\n"
            "print(f'Loaded {len(answerable)} answerable eval questions.')"
        ),
        nbf.v4.new_markdown_cell("## Experiment 1: Structure-Aware Chunking vs Fixed-Size Chunking"),
        nbf.v4.new_code_cell(
            "manifest = json.loads(META_PATH.read_text())\n"
            "embedder = SentenceTransformer('all-MiniLM-L6-v2')\n\n"
            "def fixed_size_chunks(text: str, size: int = 300, overlap: int = 50):\n"
            "    out, start = [], 0\n"
            "    while start < len(text):\n"
            "        out.append(text[start:start+size])\n"
            "        start += (size - overlap)\n"
            "    return out\n\n"
            "struct_chunks, fixed_chunks = [], []\n"
            "broken_tables_struct, broken_tables_fixed = 0, 0\n\n"
            "for fp in sorted(DOCS_DIR.iterdir()):\n"
            "    if fp.suffix.lower() not in {'.md', '.txt', '.docx', '.pdf'}:\n"
            "        continue\n"
            "    meta = resolve_metadata(fp.name, manifest)\n"
            "    secs = load_document(fp, meta['title'])\n"
            "    for ch in structure_aware_chunk(secs):\n"
            "        struct_chunks.append({'doc_id': meta['doc_id'], 'allowed_roles': meta['allowed_roles'], 'text': ch['text']})\n"
            "        if '|---' in ch['text'] and ch['text'].count('|') < 6:\n"
            "            broken_tables_struct += 1\n"
            "    full_text = '\\n'.join(s['text'] for s in secs)\n"
            "    for txt in fixed_size_chunks(full_text):\n"
            "        fixed_chunks.append({'doc_id': meta['doc_id'], 'allowed_roles': meta['allowed_roles'], 'text': txt})\n"
            "        if '|---' in txt and txt.count('\\n') < 3:\n"
            "            broken_tables_fixed += 1\n\n"
            "def eval_chunk_set(chunks, k=5):\n"
            "    embs = embedder.encode([c['text'] for c in chunks], normalize_embeddings=True)\n"
            "    hits, mrrs = [], []\n"
            "    for q in answerable:\n"
            "        q_emb = embedder.encode([q['question']], normalize_embeddings=True)[0]\n"
            "        allowed_idx = [i for i, c in enumerate(chunks) if q['user_role'] in c['allowed_roles']]\n"
            "        sims = embs[allowed_idx] @ q_emb\n"
            "        top_idx = [allowed_idx[i] for i in np.argsort(sims)[::-1][:k]]\n"
            "        top_docs = [chunks[i]['doc_id'] for i in top_idx]\n"
            "        exp = set(q['expected_doc_ids'])\n"
            "        hits.append(1.0 if set(top_docs) & exp else 0.0)\n"
            "        rr = next((1.0 / (r + 1) for r, d in enumerate(top_docs) if d in exp), 0.0)\n"
            "        mrrs.append(rr)\n"
            "    return round(float(np.mean(hits)), 4), round(float(np.mean(mrrs)), 4)\n\n"
            "s_rec, s_mrr = eval_chunk_set(struct_chunks)\n"
            "f_rec, f_mrr = eval_chunk_set(fixed_chunks)\n\n"
            "pd.DataFrame([\n"
            "    {'Strategy': 'Fixed-size (300 chars, 50 overlap)', 'Total Chunks': len(fixed_chunks), 'Recall@5': f_rec, 'MRR': f_mrr, 'Broken Tables': broken_tables_fixed},\n"
            "    {'Strategy': 'Structure-aware (Headings + Tables)', 'Total Chunks': len(struct_chunks), 'Recall@5': s_rec, 'MRR': s_mrr, 'Broken Tables': broken_tables_struct},\n"
            "])"
        ),
        nbf.v4.new_markdown_cell("## Experiment 2: Semantic-Only vs Keyword-Only (BM25) vs Hybrid (RRF) vs Hybrid + Cross-Encoder Reranking"),
        nbf.v4.new_code_cell(
            "pipeline = RAGPipeline(load_reranker=True)\n\n"
            "def eval_retrieval_mode(mode, use_reranker=False, k=5):\n"
            "    hits, mrrs, lats = [], [], []\n"
            "    for q in answerable:\n"
            "        res = pipeline.retrieve(q['question'], q['user_role'], top_k=k, mode=mode, use_reranker=use_reranker)\n"
            "        top_docs = [c['doc_id'] for c in res['chunks']]\n"
            "        exp = set(q['expected_doc_ids'])\n"
            "        hits.append(1.0 if set(top_docs) & exp else 0.0)\n"
            "        rr = next((1.0 / (r + 1) for r, d in enumerate(top_docs) if d in exp), 0.0)\n"
            "        mrrs.append(rr)\n"
            "        lats.append(res['retrieval_ms'] + res['rerank_ms'])\n"
            "    return {\n"
            "        'Mode': f'{mode} + reranker' if use_reranker else mode,\n"
            "        'Recall@5': round(float(np.mean(hits)), 4),\n"
            "        'MRR': round(float(np.mean(mrrs)), 4),\n"
            "        'Avg Retrieval Latency (ms)': round(float(np.mean(lats)), 2),\n"
            "    }\n\n"
            "rows = [\n"
            "    eval_retrieval_mode('semantic', False),\n"
            "    eval_retrieval_mode('keyword', False),\n"
            "    eval_retrieval_mode('hybrid', False),\n"
            "    eval_retrieval_mode('hybrid', True),\n"
            "]\n"
            "pd.DataFrame(rows)"
        ),
        nbf.v4.new_markdown_cell(
            "## Experiment 3: Failure Found in Evals & How We Fixed It\n\n"
            "**Failure observed:** On exact-code queries like `How do you remediate error code ERR-9402?`, "
            "semantic-only embeddings sometimes ranked generic engineering runbooks above `eng_error_codes` "
            "because `ERR-9402` is an arbitrary identifier not learned during bi-encoder pretraining.\n\n"
            "**Fix applied:** Added `BM25Okapi` with a hyphen-preserving tokenizer (`[a-z0-9]+(?:-[a-z0-9]+)*`) "
            "and fused lexical + semantic rankings via Reciprocal Rank Fusion (`k=60`). Below we verify the exact rank improvement:"
        ),
        nbf.v4.new_code_cell(
            "q_err = 'How do you remediate error code ERR-9402?'\n"
            "for mode in ['semantic', 'keyword', 'hybrid']:\n"
            "    res = pipeline.retrieve(q_err, 'engineering', top_k=3, mode=mode)\n"
            "    ranked = [(c['chunk_id'], c['semantic_score'], c['bm25_score']) for c in res['chunks']]\n"
            "    print(f'{mode.upper():<9} -> {ranked}')"
        ),
        nbf.v4.new_markdown_cell("## Full Eval Metrics Summary Table (from `evals/results.json`)"),
        nbf.v4.new_code_cell(
            "results_file = ROOT / 'evals' / 'results.json'\n"
            "if results_file.exists():\n"
            "    data = json.loads(results_file.read_text())\n"
            "    display(pd.DataFrame([data['metrics']]))\n"
            "    display(pd.DataFrame(data['latency']).T)\n"
            "else:\n"
            "    print('Run `python evals/run_evals.py` first to generate evals/results.json.')"
        ),
    ]
    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {NB_PATH}")


if __name__ == "__main__":
    main()
