# topograph

Local semantic search and question answering over an Obsidian vault. Runs entirely offline — no data leaves your machine.

## How it works

Two retrieval pipelines are implemented side by side:

**Advanced RAG** (primary)
1. Hybrid retrieval — dense embeddings (snowflake-arctic-embed-s) + BM25 sparse retrieval run in parallel
2. Reciprocal rank fusion merges both ranked lists into a single candidate set
3. Cross-encoder reranker (ms-marco-MiniLM-L-6-v2) rescores each candidate against the query
4. Relevance filtering — if all candidates fall below a confidence threshold, a knowledge gap is reported instead of generating a weak answer
5. Ollama synthesises the answer with inline citations from the surviving candidates

**Classic RAG** (baseline)
Fixed-size chunk embedding (256 tokens, 50-token overlap) + flat cosine similarity top-k, no reranking.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) running locally with at least one model pulled

```bash
ollama pull qwen2.5:0.5b   # or any model you prefer
```

## Setup

```bash
cd topograph
uv sync
```

## Usage

### 1. Build the index

Point it at your vault once. Takes ~25 seconds for 200 notes.

```bash
uv run python index.py --vault /path/to/your/vault
# or with $OBSIDIAN_VAULT set:
uv run python index.py --vault $OBSIDIAN_VAULT
```

Writes to `cache/` (git-ignored):
- `embeddings.npy` — note-level dense embeddings (187 × 384)
- `bm25.pkl` — serialised BM25 index
- `chunk_embeddings.npy` — chunk-level embeddings for Classic RAG
- `notes_meta.json` — note metadata

### 2. Query from the CLI

```bash
# Advanced RAG (default)
uv run python query.py --question "What did I write about JWT authentication?"

# Classic RAG
uv run python query.py --pipeline classic --question "What did I write about JWT authentication?"

# Adjust result count or gap threshold
uv run python query.py --question "..." --top 3 --threshold 0.15
```

Output shows retrieved notes with relevance scores, a gap warning if confidence is low, and a synthesised answer from Ollama.

### 3. Web UI

```bash
uv run python app.py
```

Opens at `http://localhost:7860`. Includes a pipeline selector, threshold slider, and side-by-side answer and source panels.

## Evaluation

Run retrieval quality metrics against the 28-query labelled set:

```bash
uv run python evaluate.py --eval eval_set.json
```

Prints Precision@5 and NDCG@5 for both pipelines and a random baseline, and saves `screenshots/metrics_chart.png`.

Current results:

| Pipeline     | P@1    | P@5    | NDCG@5 | MRR    |
|--------------|--------|--------|--------|--------|
| Advanced RAG | 0.857  | 0.193  | 0.920  | 0.905  |
| Classic RAG  | 0.571  | 0.186  | 0.774  | 0.721  |
| Random       | 0.036  | 0.007  | 0.036  | 0.055  |

P@5 appears low because each query has exactly 1 relevant note, capping the theoretical maximum at 0.20. P@1 and MRR are the meaningful discriminators: the reranker places the correct note at rank 1 for 86% of queries vs 57% for Classic RAG.

See `iterations.md` for the tuning history.

## Project layout

```
index.py        build embeddings and BM25 index
preprocess.py   vault loader, markdown cleaner, note filter
retrieval.py    shared cosine top-k and reciprocal rank fusion primitives
query.py        Advanced RAG and Classic RAG pipelines
evaluate.py     Precision@5 / NDCG@5 evaluation harness
app.py          Gradio web UI
eval_set.json   28-query labelled evaluation set
iterations.md   tuning log (TOP_K_RETRIEVAL, RRF_K experiments)
cache/          generated artefacts (git-ignored)
screenshots/    evaluation charts
```

## Configuration

Key parameters in `query.py`:

| Parameter | Default | Effect |
|---|---|---|
| `EMBED_MODEL` | `Snowflake/snowflake-arctic-embed-s` | Dense embedding model |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker |
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | Local LLM for synthesis |
| `TOP_K_RETRIEVAL` | `30` | Candidates before reranking |
| `TOP_K_FINAL` | `5` | Results returned after reranking |
| `RELEVANCE_THRESHOLD` | `0.1` | Sigmoid score below which gap is detected |
| `RRF_K` | `60` | Reciprocal rank fusion constant |
