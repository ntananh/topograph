"""Query pipelines: Advanced RAG (hybrid + rerank + gap) and Classic RAG (flat top-k)."""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from retrieval import RRF_K, cosine_top_k, rrf_merge

CACHE_DIR = Path(__file__).parent / "cache"
EMBED_MODEL = "Snowflake/snowflake-arctic-embed-s"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_MODEL = "qwen2.5:0.5b"

# Tunable parameters (see iterations.md for tuning history)
TOP_K_RETRIEVAL = 30    # candidates before reranking (tuned from 20, +3pp NDCG@5)
TOP_K_FINAL = 5         # results after reranking
RELEVANCE_THRESHOLD = 0.1   # sigmoid-normalized cross-encoder threshold for gap detection
CLASSIC_TOP_K = 5


@dataclass
class SearchResult:
    note_id: str
    title: str
    score: float
    text_snippet: str   # first 200 chars


@dataclass
class CacheData:
    """Pre-loaded index data shared across multiple queries."""
    embeddings: np.ndarray
    note_ids: list[str]
    meta: dict
    bm25_retriever: Any
    note_texts: list[str]           # full text of each note (same order as note_ids)
    chunk_embeddings: np.ndarray
    chunk_note_ids: list[str]
    # Derived lookup — avoids O(n) list.index() calls at query time
    note_id_to_index: dict[str, int] = field(default_factory=dict)


def load_cache() -> CacheData:
    """Load all cached artefacts from disk. Call once and reuse across queries."""
    embeddings = np.load(CACHE_DIR / "embeddings.npy")
    with open(CACHE_DIR / "note_ids.json") as f:
        note_ids = json.load(f)
    with open(CACHE_DIR / "notes_meta.json") as f:
        meta = json.load(f)
    with open(CACHE_DIR / "bm25.pkl", "rb") as f:
        bm25_retriever = pickle.load(f)
    chunk_embeddings = np.load(CACHE_DIR / "chunk_embeddings.npy")
    with open(CACHE_DIR / "chunk_note_ids.json") as f:
        chunk_note_ids = json.load(f)

    # Pre-load all note texts once
    note_texts = [
        Path(meta[nid]["path"]).read_text(encoding="utf-8", errors="ignore")
        for nid in note_ids
    ]

    return CacheData(
        embeddings=embeddings,
        note_ids=note_ids,
        meta=meta,
        bm25_retriever=bm25_retriever,
        note_texts=note_texts,
        chunk_embeddings=chunk_embeddings,
        chunk_note_ids=chunk_note_ids,
        note_id_to_index={nid: i for i, nid in enumerate(note_ids)},
    )


def build_context(note_ids_and_texts: list[tuple[str, str]], meta: dict, max_chars: int = 800) -> str:
    """Assemble a context string from (note_id, full_text) pairs for LLM prompting."""
    parts = [
        f"[{meta[nid]['title']}]\n{text[:max_chars]}"
        for nid, text in note_ids_and_texts
        if nid in meta
    ]
    return "\n\n---\n\n".join(parts)


def _call_ollama(question: str, context: str, model: str = OLLAMA_MODEL) -> str:
    try:
        import ollama
        prompt = (
            "You are a helpful assistant. Answer the question using ONLY the context below.\n"
            "Include inline citations like [note title] when using information from a note.\n"
            "If the context does not contain enough information, say so explicitly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
        response = ollama.generate(model=model, prompt=prompt)
        return response["response"].strip()
    except Exception as e:
        return f"[Ollama unavailable: {e}]"


def query_advanced(
    question: str,
    top_k_final: int = TOP_K_FINAL,
    threshold: float = RELEVANCE_THRESHOLD,
    cache: CacheData | None = None,
    embed_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
) -> tuple[list[SearchResult], str, bool]:
    """
    Advanced RAG pipeline.
    Returns (results, answer, gap_detected).
    Pass pre-loaded cache/models for batch evaluation to avoid repeated model loading.
    """
    if cache is None:
        cache = load_cache()
    if embed_model is None:
        embed_model = SentenceTransformer(EMBED_MODEL)
    if reranker is None:
        reranker = CrossEncoder(RERANK_MODEL)

    query_vec = embed_model.encode(question, normalize_embeddings=True)

    # Dense retrieval
    dense_hits = cosine_top_k(query_vec, cache.embeddings, TOP_K_RETRIEVAL)
    dense_ranked = [idx for idx, _ in dense_hits]

    # Sparse (BM25) retrieval
    tokenized_query = bm25s.tokenize(question, stopwords="en")
    bm25_raw_scores = cache.bm25_retriever.get_scores(tokenized_query.ids[0])
    sparse_ranked = list(np.argsort(bm25_raw_scores)[::-1][:TOP_K_RETRIEVAL].astype(int))

    # RRF merge
    merged = rrf_merge(dense_ranked, sparse_ranked)
    candidate_indices = [idx for idx, _ in merged[:TOP_K_RETRIEVAL]]

    # Cross-encoder reranking
    pairs = [(question, cache.note_texts[idx][:512]) for idx in candidate_indices]
    raw_scores = reranker.predict(pairs)
    # ms-marco cross-encoder outputs raw logits; sigmoid maps to [0, 1]
    ce_scores = 1.0 / (1.0 + np.exp(-raw_scores))

    scored = sorted(zip(candidate_indices, ce_scores.tolist()), key=lambda x: x[1], reverse=True)
    above_threshold = [(idx, score) for idx, score in scored if score >= threshold]

    gap_detected = len(above_threshold) == 0
    # Always return top_k_final for evaluation; gap flag signals low confidence
    final_hits = scored[:top_k_final]

    results = [
        SearchResult(
            note_id=cache.note_ids[idx],
            title=cache.meta[cache.note_ids[idx]]["title"],
            score=score,
            text_snippet=cache.note_texts[idx][:200],
        )
        for idx, score in final_hits
    ]

    if gap_detected:
        answer = (
            f"[GAP DETECTED] No notes scored above threshold ({threshold}). "
            f"Top candidate: '{results[0].title}' (score={results[0].score:.3f})"
        )
    else:
        context = build_context(
            [(cache.note_ids[idx], cache.note_texts[idx]) for idx, _ in final_hits],
            cache.meta,
        )
        answer = _call_ollama(question, context)

    return results, answer, gap_detected


def query_classic(
    question: str,
    top_k: int = CLASSIC_TOP_K,
    cache: CacheData | None = None,
    embed_model: SentenceTransformer | None = None,
) -> tuple[list[SearchResult], str]:
    """Classic RAG: flat chunk-level cosine similarity, no reranking."""
    if cache is None:
        cache = load_cache()
    if embed_model is None:
        embed_model = SentenceTransformer(EMBED_MODEL)

    query_vec = embed_model.encode(question, normalize_embeddings=True)
    hits = cosine_top_k(query_vec, cache.chunk_embeddings, top_k * 3)

    # Deduplicate: best chunk per note
    seen: dict[str, float] = {}
    ordered: list[tuple[str, float]] = []
    for chunk_idx, score in hits:
        nid = cache.chunk_note_ids[chunk_idx]
        if nid not in seen:
            seen[nid] = score
            ordered.append((nid, score))
        if len(ordered) >= top_k:
            break

    results = []
    note_id_text_pairs: list[tuple[str, str]] = []
    for nid, score in ordered:
        if nid not in cache.meta:
            continue
        idx = cache.note_id_to_index[nid]
        text = cache.note_texts[idx]
        results.append(SearchResult(
            note_id=nid,
            title=cache.meta[nid]["title"],
            score=score,
            text_snippet=text[:200],
        ))
        note_id_text_pairs.append((nid, text))

    context = build_context(note_id_text_pairs, cache.meta)
    answer = _call_ollama(question, context)
    return results, answer


def _print_results(results: list[SearchResult], answer: str, gap: bool = False) -> None:
    print("\n--- Retrieved Notes ---")
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r.score:.4f}] {r.title}")
        print(f"       {r.note_id}")
    if gap:
        print("\n[!] Gap detected — no sufficiently relevant notes found.")
    print("\n--- Answer ---")
    print(answer)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", "-q", required=True)
    parser.add_argument("--pipeline", choices=["advanced", "classic"], default="advanced")
    parser.add_argument("--top", type=int, default=TOP_K_FINAL)
    parser.add_argument("--threshold", type=float, default=RELEVANCE_THRESHOLD)
    args = parser.parse_args()

    if args.pipeline == "advanced":
        results, answer, gap = query_advanced(args.question, args.top, args.threshold)
        _print_results(results, answer, gap)
    else:
        results, answer = query_classic(args.question, args.top)
        _print_results(results, answer)
