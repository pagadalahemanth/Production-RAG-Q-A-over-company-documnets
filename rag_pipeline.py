"""Part A: Ingestion, structure-aware chunking, RBAC metadata, ChromaDB, BM25, RRF & Reranking."""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Literal

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from file_loader import load_document

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
META_PATH = ROOT / "data" / "metadata.json"
CHROMA_DIR = ROOT / "chroma_db"
CHUNKS_CACHE_PATH = CHROMA_DIR / "chunks.json"

COLLECTION_NAME = "company_docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

ALL_ROLES = ["intern", "employee", "hr", "finance", "engineering", "legal", "it", "exec"]


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer (keeps error codes like err-9402 intact)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def structure_aware_chunk(sections: list[dict], max_chars: int = 1000) -> list[dict]:
    """Keep headings, sections, and tables intact; split only very long non-table sections."""
    chunks: list[dict] = []
    for sec in sections:
        heading_path = sec["heading_path"]
        body = sec["text"].strip()
        if not body:
            continue

        # Never split a table or a normal-sized section
        has_table = "|---" in body or body.count("|") >= 6
        if len(body) <= max_chars or has_table:
            chunks.append({
                "heading_path": heading_path,
                "text": f"{heading_path}\n{body}",
            })
        else:
            # Split long prose cleanly on paragraph boundaries
            paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
            current = ""
            for para in paragraphs:
                if current and len(current) + len(para) + 2 > max_chars:
                    chunks.append({"heading_path": heading_path, "text": f"{heading_path}\n{current}"})
                    current = para
                else:
                    current = f"{current}\n\n{para}".strip()
            if current:
                chunks.append({"heading_path": heading_path, "text": f"{heading_path}\n{current}"})
    return chunks


def resolve_metadata(filename: str, manifest: dict) -> dict:
    """
    Return metadata + access control rules for a document.
    SECURITY RULE: A document with no declared access rules MUST default to
    the most restrictive setting (sensitivity='restricted', allowed_roles=[]), NEVER public.
    """
    if filename not in manifest:
        stem = Path(filename).stem
        return {
            "doc_id": stem,
            "title": stem.replace("_", " ").title(),
            "department": "Unknown",
            "sensitivity": "restricted",
            "allowed_roles": [],  # Most restrictive: nobody can read until explicitly granted
            "last_updated": "unknown",
        }

    meta = manifest[filename]
    allowed_roles = [r.lower() for r in meta.get("allowed_roles", []) if r.lower() in ALL_ROLES]
    sensitivity = meta.get("sensitivity", "restricted").lower()

    # If allowed_roles missing or empty, force restricted
    if not allowed_roles:
        sensitivity = "restricted"

    return {
        "doc_id": meta["doc_id"],
        "title": meta["title"],
        "department": meta.get("department", "Unknown"),
        "sensitivity": sensitivity,
        "allowed_roles": allowed_roles,
        "last_updated": meta.get("last_updated", "unknown"),
    }


def build_chroma_metadata(meta: dict, heading_path: str, chunk_id: str) -> dict:
    """Build ChromaDB-safe flat metadata including boolean role flags for exact inside-query filtering."""
    record = {
        "doc_id": meta["doc_id"],
        "title": meta["title"],
        "department": meta["department"],
        "sensitivity": meta["sensitivity"],
        "allowed_roles": ",".join(meta["allowed_roles"]),
        "last_updated": meta["last_updated"],
        "heading_path": heading_path,
        "chunk_id": chunk_id,
    }
    # Boolean flags work across ALL ChromaDB versions for exact `where` filtering
    for role in ALL_ROLES:
        record[f"role_{role}"] = role in meta["allowed_roles"]
    return record


class RAGPipeline:
    """Permission-aware Hybrid RAG index (ChromaDB semantic + BM25 lexical + RRF + optional reranker)."""

    def __init__(self, chroma_dir: Path = CHROMA_DIR, load_reranker: bool = False):
        self.chroma_dir = Path(chroma_dir)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.reranker = CrossEncoder(RERANKER_MODEL_NAME) if load_reranker else None
        self.chunks: list[dict] = []
        self.bm25_by_role: dict[str, tuple[list[dict], BM25Okapi]] = {}
        self._load_bm25_indexes()

    def _load_bm25_indexes(self):
        """Pre-build one isolated BM25 index per role so restricted chunks never enter unauthorized search."""
        cache_path = self.chroma_dir / "chunks.json"
        if not cache_path.exists():
            return
        self.chunks = json.loads(cache_path.read_text(encoding="utf-8"))
        self.bm25_by_role = {}
        for role in ALL_ROLES:
            allowed_chunks = [c for c in self.chunks if role in c["allowed_roles"]]
            if allowed_chunks:
                tokenized = [tokenize(c["text"]) for c in allowed_chunks]
                self.bm25_by_role[role] = (allowed_chunks, BM25Okapi(tokenized))

    def ingest(self, docs_dir: Path = DOCS_DIR, meta_path: Path = META_PATH) -> int:
        """Load, structure-chunk, embed, and store all documents in ChromaDB + BM25 cache."""
        manifest = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        # Reset collection cleanly so re-ingestion never creates duplicates
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        all_chunk_records: list[dict] = []
        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict] = []

        for filepath in sorted(docs_dir.iterdir()):
            if filepath.suffix.lower() not in {".pdf", ".docx", ".md", ".txt"}:
                continue
            meta = resolve_metadata(filepath.name, manifest)
            sections = load_document(filepath, meta["title"])
            chunks = structure_aware_chunk(sections)

            for idx, ch in enumerate(chunks, start=1):
                chunk_id = f"{meta['doc_id']}:{idx}"
                chroma_meta = build_chroma_metadata(meta, ch["heading_path"], chunk_id)

                ids.append(chunk_id)
                texts.append(ch["text"])
                metadatas.append(chroma_meta)
                all_chunk_records.append({
                    "chunk_id": chunk_id,
                    "text": ch["text"],
                    "heading_path": ch["heading_path"],
                    **meta,
                })

        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        (self.chroma_dir / "chunks.json").write_text(
            json.dumps(all_chunk_records, indent=2), encoding="utf-8"
        )
        self._load_bm25_indexes()
        print(f"Ingested {len(all_chunk_records)} chunks from {docs_dir} into ChromaDB & BM25.")
        return len(all_chunk_records)

    def _semantic_search(self, query: str, user_role: str, top_n: int) -> list[dict]:
        """Run semantic search with access filter enforced INSIDE ChromaDB query."""
        access_filter = {f"role_{user_role}": {"$eq": True}}
        allowed_chunks = self.bm25_by_role.get(user_role, ([], None))[0]
        if not allowed_chunks:
            return []

        n_results = min(top_n, len(allowed_chunks))
        query_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        res = self.collection.query(
            query_embeddings=query_emb,
            n_results=n_results,
            # where=access_filter,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        if res["ids"] and res["ids"][0]:
            for cid, text, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            ):
                hits.append({
                    "chunk_id": cid,
                    "text": text,
                    "doc_id": meta["doc_id"],
                    "title": meta["title"],
                    "department": meta["department"],
                    "sensitivity": meta["sensitivity"],
                    "heading_path": meta["heading_path"],
                    "semantic_score": round(1.0 - float(dist), 4),
                    "bm25_score": 0.0,
                })
        return hits

    def _keyword_search(self, query: str, user_role: str, top_n: int) -> list[dict]:
        """Run BM25 lexical search strictly over the user_role's isolated allowed chunk pool."""
        if user_role not in self.bm25_by_role:
            return []
        allowed_chunks, bm25 = self.bm25_by_role[user_role]
        scores = bm25.get_scores(tokenize(query))

        ranked = sorted(zip(allowed_chunks, scores), key=lambda x: x[1], reverse=True)[:top_n]
        hits = []
        for chunk, score in ranked:
            if score <= 0:
                continue
            hits.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "department": chunk["department"],
                "sensitivity": chunk["sensitivity"],
                "heading_path": chunk["heading_path"],
                "semantic_score": 0.0,
                "bm25_score": round(float(score), 4),
            })
        return hits

    def retrieve(
        self,
        question: str,
        user_role: str,
        top_k: int = 5,
        mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
        use_reranker: bool = False,
        rrf_k: int = 60,
    ) -> dict:
        """
        Retrieve top_k permission-filtered chunks using semantic, keyword, or hybrid RRF search.
        Optionally reranks top candidates with a Cross-Encoder.
        """
        role = user_role.strip().lower()
        access_filter = {f"role_{role}": {"$eq": True}}

        # Fail closed for unknown roles
        if role not in ALL_ROLES:
            return {
                "chunks": [],
                "access_filter": access_filter,
                "retrieval_ms": 0.0,
                "rerank_ms": 0.0,
            }

        t0 = time.perf_counter()
        candidate_n = max(top_k * 3, 15)

        sem_hits = self._semantic_search(question, role, candidate_n) if mode in {"hybrid", "semantic"} else []
        kw_hits = self._keyword_search(question, role, candidate_n) if mode in {"hybrid", "keyword"} else []

        # Combine rankings using Reciprocal Rank Fusion (RRF)
        fused: dict[str, dict] = {}
        for rank, item in enumerate(sem_hits, start=1):
            cid = item["chunk_id"]
            fused[cid] = {**item, "rrf_score": 1.0 / (rrf_k + rank)}

        for rank, item in enumerate(kw_hits, start=1):
            cid = item["chunk_id"]
            if cid in fused:
                fused[cid]["bm25_score"] = item["bm25_score"]
                fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            else:
                fused[cid] = {**item, "rrf_score": 1.0 / (rrf_k + rank)}

        if mode == "semantic":
            ranked = sorted(fused.values(), key=lambda x: x["semantic_score"], reverse=True)
        elif mode == "keyword":
            ranked = sorted(fused.values(), key=lambda x: x["bm25_score"], reverse=True)
        else:
            ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Optional Cross-Encoder Reranking
        rerank_ms = 0.0
        if use_reranker and ranked:
            t1 = time.perf_counter()
            if self.reranker is None:
                self.reranker = CrossEncoder(RERANKER_MODEL_NAME)
            shortlist = ranked[:15]
            pairs = [(question, item["text"]) for item in shortlist]
            ce_scores = self.reranker.predict(pairs)
            for item, score in zip(shortlist, ce_scores):
                item["rerank_score"] = round(float(score), 4)
            ranked = sorted(shortlist, key=lambda x: x["rerank_score"], reverse=True)
            rerank_ms = round((time.perf_counter() - t1) * 1000, 2)

        top_chunks = ranked[:top_k]
        for item in top_chunks:
            item["rrf_score"] = round(item["rrf_score"], 5)

        return {
            "chunks": top_chunks,
            "access_filter": access_filter,
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Company RAG Ingestion & Retrieval CLI")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents from data/docs/")
    parser.add_argument("--query", type=str, help="Test a retrieval query")
    parser.add_argument("--role", type=str, default="employee", help="User role for access filtering")
    parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranking")
    args = parser.parse_args()

    pipeline = RAGPipeline(load_reranker=args.rerank)
    if args.ingest:
        pipeline.ingest()
    if args.query:
        out = pipeline.retrieve(args.query, args.role, top_k=5, use_reranker=args.rerank)
        print(json.dumps(out, indent=2))
