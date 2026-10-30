"""Build and cache the embedding index and BM25 index for both pipelines."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from preprocess import load_vault, Note

CACHE_DIR = Path(__file__).parent / "cache"
EMBED_MODEL = "Snowflake/snowflake-arctic-embed-s"

# Classic RAG chunk config
CHUNK_TOKENS = 256
CHUNK_OVERLAP = 50


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed-size token chunks with overlap (word-level approximation)."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_index(vault_path: str) -> None:
    CACHE_DIR.mkdir(exist_ok=True)

    print("Loading vault...")
    notes = load_vault(vault_path)
    print(f"  {len(notes)} notes after filtering")

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    # --- Advanced RAG: note-level embeddings ---
    print("Computing note-level embeddings (Advanced RAG)...")
    texts = [n.text for n in notes]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32, normalize_embeddings=True)
    np.save(CACHE_DIR / "embeddings.npy", embeddings.astype(np.float32))
    print(f"  Saved embeddings.npy  shape={embeddings.shape}")

    # --- Advanced RAG: BM25 index ---
    print("Building BM25 index...")
    tokenized = bm25s.tokenize([n.text for n in notes], stopwords="en")
    retriever = bm25s.BM25(corpus=texts)
    retriever.index(tokenized)
    with open(CACHE_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(retriever, f)
    print("  Saved bm25.pkl")

    # --- Classic RAG: chunk-level embeddings ---
    print("Building Classic RAG chunks...")
    chunks: list[str] = []
    chunk_note_ids: list[str] = []
    for n in notes:
        note_chunks = _chunk_text(n.text, CHUNK_TOKENS, CHUNK_OVERLAP)
        chunks.extend(note_chunks)
        chunk_note_ids.extend([n.note_id] * len(note_chunks))

    print(f"  {len(chunks)} chunks from {len(notes)} notes")
    chunk_embeddings = model.encode(chunks, show_progress_bar=True, batch_size=32, normalize_embeddings=True)
    np.save(CACHE_DIR / "chunk_embeddings.npy", chunk_embeddings.astype(np.float32))
    with open(CACHE_DIR / "chunk_note_ids.json", "w") as f:
        json.dump(chunk_note_ids, f)
    print(f"  Saved chunk_embeddings.npy  shape={chunk_embeddings.shape}")

    # --- Metadata ---
    meta = {
        n.note_id: {
            "path": str(n.path),
            "title": n.title,
            "word_count": n.word_count,
            "index": i,
        }
        for i, n in enumerate(notes)
    }
    with open(CACHE_DIR / "notes_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # note_ids list in index order for embedding lookups
    with open(CACHE_DIR / "note_ids.json", "w") as f:
        json.dump([n.note_id for n in notes], f)

    print(f"  Saved notes_meta.json  ({len(meta)} entries)")
    print("Index build complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the topograph index.")
    parser.add_argument("--vault", default=None, help="Path to Obsidian vault (default: $OBSIDIAN_VAULT)")
    args = parser.parse_args()

    import os
    vault = args.vault or os.environ.get("OBSIDIAN_VAULT")
    if not vault:
        raise SystemExit("Pass --vault or set $OBSIDIAN_VAULT")

    build_index(vault)
