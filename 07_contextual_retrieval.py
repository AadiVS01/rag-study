import os
import sys
import importlib
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

# Dynamic import of our previous modules
chunker_module = importlib.import_module("03_recursive_chunker")
recursive_split = chunker_module.recursive_split

hybrid_module = importlib.import_module("05_hybrid_bm25")
tokenize = hybrid_module.tokenize


# ==========================================================
# CONCEPT: Contextual Enrichment Function
# ==========================================================
# In TypeScript:
# type ContextualChunk = { id: number; rawText: string; context: string; fullText: string };
def build_contextual_chunks(
    doc_text: str,
    doc_title: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40
) -> list[dict]:
    """
    Slices document and enriches each chunk with global document metadata.
    This solves the 'Amnesia Chunk' problem identified by Anthropic.
    """
    raw_chunks = recursive_split(doc_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    enriched_chunks = []

    current_section = "General Overview"

    for i, chunk in enumerate(raw_chunks):
        # If the chunk contains a markdown header, update the active section!
        if chunk.startswith("#"):
            first_line = chunk.splitlines()[0]
            current_section = first_line.lstrip("#").strip()

        # Anthropic's Contextual Prefix:
        context_prefix = f"[Doc: {doc_title} | Section: {current_section}]"
        full_contextual_text = f"{context_prefix}\n{chunk}"

        enriched_chunks.append({
            "id": i,
            "raw_text": chunk,
            "context_prefix": context_prefix,
            "full_text": full_contextual_text
        })

    return enriched_chunks


# ==========================================================
# EXPERIMENT: Raw Chunks vs Contextual Chunks
# ==========================================================
DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    doc_text = f.read()

DOC_TITLE = "Autonomous AI Agents Overview"

# 1. Build Standard Chunks vs Contextual Chunks
contextual_data = build_contextual_chunks(doc_text, doc_title=DOC_TITLE)
raw_chunks = [item["raw_text"] for item in contextual_data]
context_chunks = [item["full_text"] for item in contextual_data]

embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Embed both sets
def get_normalized_matrix(texts: list[str]):
    vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1e-10, norms)

print("Embedding Raw Chunks and Contextual Chunks...")
raw_matrix = get_normalized_matrix(raw_chunks)
context_matrix = get_normalized_matrix(context_chunks)

# BM25 Indices
raw_bm25 = BM25Okapi([tokenize(c) for c in raw_chunks])
context_bm25 = BM25Okapi([tokenize(c) for c in context_chunks])

# ==========================================================
# THE STRESS TEST QUERY:
# Notice this query includes words from the document title ("Autonomous AI Agents")
# which are MISSING from the isolated memory chunk!
# ==========================================================
query = "In autonomous AI agent systems, how are infinite past experiences recalled?"

print("=" * 80)
print(f"STRESS QUERY: \"{query}\"")
print("=" * 80)

# 1. Embed query
q_vec = list(embedder.embed([query]))[0]
q_vec = q_vec / np.linalg.norm(q_vec)
q_tokens = tokenize(query)

# Target chunk we want to retrieve (the memory chunk)
target_idx = 4  # Chunk #5 ("2. Long-Term Memory: Relies on an external vector database...")

# Raw Scores
raw_dense_score = float(np.dot(raw_matrix[target_idx], q_vec))
raw_bm25_score = float(raw_bm25.get_scores(q_tokens)[target_idx])

# Contextual Scores
context_dense_score = float(np.dot(context_matrix[target_idx], q_vec))
context_bm25_score = float(context_bm25.get_scores(q_tokens)[target_idx])

# Visual Comparison with Pandas
comparison_df = pd.DataFrame([
    {
        "Method": "Standard Raw Chunk",
        "Dense Cosine Score": round(raw_dense_score, 4),
        "BM25 Lexical Score": round(raw_bm25_score, 4),
        "Snippet Preview": raw_chunks[target_idx][:65] + "..."
    },
    {
        "Method": "Anthropic Contextual Chunk",
        "Dense Cosine Score": round(context_dense_score, 4),
        "BM25 Lexical Score": round(context_bm25_score, 4),
        "Snippet Preview": context_chunks[target_idx][:65] + "..."
    }
])

print(comparison_df.to_string(index=False))
print("-" * 80)
print(f"Dense Similarity Boost: +{(context_dense_score - raw_dense_score):.4f}")
print(f"BM25 Keyword Boost:     +{(context_bm25_score - raw_bm25_score):.4f}")
print("=" * 80)
