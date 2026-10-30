"""Evaluation harness: Precision@5, NDCG@5 for both pipelines vs random baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import bm25s
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ndcg_score
from sentence_transformers import CrossEncoder, SentenceTransformer

from query import (
    CACHE_DIR, EMBED_MODEL, RERANK_MODEL, TOP_K_FINAL, TOP_K_RETRIEVAL,
    RELEVANCE_THRESHOLD, load_cache,
)
from retrieval import RRF_K, cosine_top_k, rrf_merge

SCREENSHOTS_DIR = Path(__file__).parent / "screenshots"


def _precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    hits = sum(1 for r in retrieved[:k] if r in relevant)
    return hits / k


def _ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    y_true = np.zeros((1, k))
    y_score = np.zeros((1, k))
    for i, nid in enumerate(retrieved[:k]):
        y_score[0, i] = k - i
        if nid in relevant:
            y_true[0, i] = 1.0
    return float(ndcg_score(y_true, y_score))


def _reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, nid in enumerate(retrieved, 1):
        if nid in relevant:
            return 1.0 / i
    return 0.0


def _random_baseline(all_note_ids: list[str], eval_set: list[dict], k: int, seed: int = 0) -> tuple[float, float, float, float]:
    rng = random.Random(seed)
    p1, p_k, ndcg, mrr = [], [], [], []
    for item in eval_set:
        shuffled = all_note_ids.copy()
        rng.shuffle(shuffled)
        relevant = set(item["relevant_note_ids"])
        p1.append(_precision_at_k(shuffled, relevant, 1))
        p_k.append(_precision_at_k(shuffled, relevant, k))
        ndcg.append(_ndcg_at_k(shuffled, relevant, k))
        mrr.append(_reciprocal_rank(shuffled, relevant))
    return float(np.mean(p1)), float(np.mean(p_k)), float(np.mean(ndcg)), float(np.mean(mrr))


def run_evaluation(
    eval_path: str,
    k: int = TOP_K_FINAL,
    top_k_retrieval: int = TOP_K_RETRIEVAL,
    rrf_k: int = RRF_K,
) -> dict:
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    with open(eval_path) as f:
        eval_set = json.load(f)

    n = len(eval_set)
    queries = [item["query"] for item in eval_set]
    print(f"Evaluating {n} queries at k={k}")

    print("Loading cache and models...")
    cache = load_cache()
    embed_model = SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL)
    print("Ready.\n")

    # --- Batch encode all queries at once ---
    print("Encoding all queries...")
    query_vecs = embed_model.encode(queries, normalize_embeddings=True, show_progress_bar=False)

    # --- Dense retrieval for all queries (pure numpy, instant) ---
    print("Dense + BM25 retrieval for all queries...")
    adv_candidates: list[list[int]] = []   # per query: TOP_K_RETRIEVAL candidate indices
    cls_retrieved: list[list[str]] = []    # per query: top-k note_ids (Classic RAG, chunk-level)

    for i, qvec in enumerate(query_vecs):
        # Dense top-k at note level (Advanced RAG)
        dense_hits = cosine_top_k(qvec, cache.embeddings, top_k_retrieval)
        dense_ranked = [idx for idx, _ in dense_hits]

        # BM25 retrieval
        tok = bm25s.tokenize(queries[i], stopwords="en")
        bm25_scores = cache.bm25_retriever.get_scores(tok.ids[0])
        sparse_ranked = list(np.argsort(bm25_scores)[::-1][:top_k_retrieval].astype(int))

        # RRF merge
        merged = rrf_merge(dense_ranked, sparse_ranked, k=rrf_k)
        adv_candidates.append([idx for idx, _ in merged[:top_k_retrieval]])

        # Classic RAG: chunk-level cosine, deduplicate to note level
        chunk_hits = cosine_top_k(qvec, cache.chunk_embeddings, k * 3)
        seen: dict[str, float] = {}
        ordered: list[str] = []
        for chunk_idx, score in chunk_hits:
            nid = cache.chunk_note_ids[chunk_idx]
            if nid not in seen:
                seen[nid] = score
                ordered.append(nid)
            if len(ordered) >= k:
                break
        cls_retrieved.append(ordered)

    # --- Batch cross-encoder reranking for Advanced RAG ---
    # Build one flat list of (query, note_text) pairs across all queries
    print(f"Cross-encoder reranking ({n * top_k_retrieval} pairs in one batch)...")
    all_pairs: list[tuple[str, str]] = []
    pair_map: list[tuple[int, int]] = []   # (query_idx, position_in_candidates)

    for qi, candidates in enumerate(adv_candidates):
        for pos, note_idx in enumerate(candidates):
            all_pairs.append((queries[qi], cache.note_texts[note_idx][:512]))
            pair_map.append((qi, pos))

    raw_scores = reranker.predict(all_pairs, show_progress_bar=False)
    ce_scores = 1.0 / (1.0 + np.exp(-raw_scores))   # sigmoid to [0, 1]

    # Distribute scores back and rank per query
    per_query_scores: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for flat_idx, (qi, pos) in enumerate(pair_map):
        note_idx = adv_candidates[qi][pos]
        per_query_scores[qi].append((note_idx, float(ce_scores[flat_idx])))

    adv_retrieved: list[list[str]] = []
    for qi in range(n):
        ranked = sorted(per_query_scores[qi], key=lambda x: x[1], reverse=True)
        adv_retrieved.append([cache.note_ids[idx] for idx, _ in ranked[:k]])

    # --- Compute metrics ---
    print("Computing metrics...\n")
    adv_p1, adv_pk, adv_ndcg_scores, adv_mrr = [], [], [], []
    cls_p1, cls_pk, cls_ndcg_scores, cls_mrr = [], [], [], []

    for i, item in enumerate(eval_set):
        relevant = set(item["relevant_note_ids"])
        adv_p1.append(_precision_at_k(adv_retrieved[i], relevant, 1))
        adv_pk.append(_precision_at_k(adv_retrieved[i], relevant, k))
        adv_ndcg_scores.append(_ndcg_at_k(adv_retrieved[i], relevant, k))
        adv_mrr.append(_reciprocal_rank(adv_retrieved[i], relevant))
        cls_p1.append(_precision_at_k(cls_retrieved[i], relevant, 1))
        cls_pk.append(_precision_at_k(cls_retrieved[i], relevant, k))
        cls_ndcg_scores.append(_ndcg_at_k(cls_retrieved[i], relevant, k))
        cls_mrr.append(_reciprocal_rank(cls_retrieved[i], relevant))

        adv_rank = next((j + 1 for j, r in enumerate(adv_retrieved[i]) if r in relevant), None)
        cls_rank = next((j + 1 for j, r in enumerate(cls_retrieved[i]) if r in relevant), None)
        print(f"[{i+1:2d}/{n}] Advanced rank={adv_rank}  Classic rank={cls_rank}")

    rand_p1, rand_pk, rand_ndcg, rand_mrr = _random_baseline(cache.note_ids, eval_set, k)

    mean_adv_p1   = float(np.mean(adv_p1))
    mean_adv_pk   = float(np.mean(adv_pk))
    mean_adv_ndcg = float(np.mean(adv_ndcg_scores))
    mean_adv_mrr  = float(np.mean(adv_mrr))
    mean_cls_p1   = float(np.mean(cls_p1))
    mean_cls_pk   = float(np.mean(cls_pk))
    mean_cls_ndcg = float(np.mean(cls_ndcg_scores))
    mean_cls_mrr  = float(np.mean(cls_mrr))

    print(f"\n{'Pipeline':<18} {'P@1':>7} {'P@5':>7} {'NDCG@5':>8} {'MRR':>7}")
    print("-" * 52)
    print(f"{'Advanced RAG':<18} {mean_adv_p1:>7.4f} {mean_adv_pk:>7.4f} {mean_adv_ndcg:>8.4f} {mean_adv_mrr:>7.4f}")
    print(f"{'Classic RAG':<18} {mean_cls_p1:>7.4f} {mean_cls_pk:>7.4f} {mean_cls_ndcg:>8.4f} {mean_cls_mrr:>7.4f}")
    print(f"{'Random':<18} {rand_p1:>7.4f} {rand_pk:>7.4f} {rand_ndcg:>8.4f} {rand_mrr:>7.4f}")

    results = {
        "k": k,
        "n_queries": n,
        "advanced_rag": {"p1": mean_adv_p1, "precision_at_k": mean_adv_pk, "ndcg_at_k": mean_adv_ndcg, "mrr": mean_adv_mrr},
        "classic_rag":  {"p1": mean_cls_p1, "precision_at_k": mean_cls_pk, "ndcg_at_k": mean_cls_ndcg, "mrr": mean_cls_mrr},
        "random_baseline": {"p1": rand_p1, "precision_at_k": rand_pk, "ndcg_at_k": rand_ndcg, "mrr": rand_mrr},
    }
    with open(SCREENSHOTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Discriminating metrics only. P@k is omitted from the chart because each
    # query has exactly one relevant note, capping P@k at 1/k (= 0.20 for k=5),
    # which makes the bars look like a tie regardless of ranking quality.
    labels = ["Advanced RAG", "Classic RAG", "Random"]
    metrics = {
        "P@1":           [mean_adv_p1,   mean_cls_p1,   rand_p1],
        f"NDCG@{k}":     [mean_adv_ndcg, mean_cls_ndcg, rand_ndcg],
        "MRR":           [mean_adv_mrr,  mean_cls_mrr,  rand_mrr],
    }
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    x = np.arange(len(labels))
    n_metrics = len(metrics)
    width = 0.22
    offsets = np.linspace(-(n_metrics - 1) / 2, (n_metrics - 1) / 2, n_metrics) * width

    fig, ax = plt.subplots(figsize=(10, 5))
    for (label, vals), offset, color in zip(metrics.items(), offsets, colors):
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_ylabel("Score")
    ax.set_title(f"Retrieval Quality on {n}-query Labelled Set (k={k})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    fig.text(
        0.5, 0.01,
        f"P@{k} is omitted: with one relevant note per query, P@{k} is bounded at "
        f"{1/k:.2f} and cannot discriminate ranking quality. See iterations.md.",
        ha="center", fontsize=8, style="italic", color="#555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    chart_path = SCREENSHOTS_DIR / "metrics_chart.png"
    plt.savefig(chart_path, dpi=150)
    print(f"\nChart saved to {chart_path}")
    plt.close()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="eval_set.json")
    parser.add_argument("--k", type=int, default=TOP_K_FINAL)
    args = parser.parse_args()
    run_evaluation(args.eval, args.k)
