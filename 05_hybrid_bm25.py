import os
import re
import sys
import importlib
from collections import defaultdict
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastembed import TextEmbedding

# Dynamic import of our recursive chunker
chunker_module = importlib.import_module("03_recursive_chunker")
recursive_split = chunker_module.recursive_split

# ==========================================================
# PYTHON CONCEPT: Tokenization with re.findall()
# ==========================================================
# In TypeScript: text.toLowerCase().match(/\b\w+\b/g) || []
def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


# ==========================================================
# PYTHON CONCEPT: collections.defaultdict (Like Map with default value)
# ==========================================================
# In TypeScript:
# const map = new Map<number, number>();
# map.set(id, (map.get(id) ?? 0) + score);
# In Python:
# rrf_scores = defaultdict(float)
# rrf_scores[id] += score  <-- If id doesn't exist, it starts at 0.0 automatically!

def hybrid_search(
    query: str,
    chunks: list[str],
    chunk_vecs: np.ndarray,
    bm25: BM25Okapi,
    embedder: TextEmbedding,
    top_k: int = 3,
    rrf_k: int = 60
) -> list[tuple[int, float, str]]:
    """
    Combines Dense Vector Search + Sparse BM25 Search using Reciprocal Rank Fusion (RRF).
    Formula: RRF_Score = 1 / (rrf_k + rank_dense) + 1 / (rrf_k + rank_bm25)
    """
    fetch_n = max(top_k * 2, 5)

    # --- 1. Dense Semantic Search ---
    q_vec = list(embedder.embed([query]))[0]
    q_vec = q_vec / np.linalg.norm(q_vec)
    dense_scores = np.dot(chunk_vecs, q_vec)
    dense_top = np.argsort(dense_scores)[::-1][:fetch_n]

    # --- 2. Sparse BM25 Keyword Search ---
    q_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_top = np.argsort(bm25_scores)[::-1][:fetch_n]

    # --- 3. Reciprocal Rank Fusion (RRF) ---
    rrf_scores = defaultdict(float)

    for rank, idx in enumerate(dense_top, 1):
        rrf_scores[idx] += 1.0 / (rrf_k + rank)

    for rank, idx in enumerate(bm25_top, 1):
        rrf_scores[idx] += 1.0 / (rrf_k + rank)

    # Sort candidates by combined RRF score descending
    # Python idiom: sorted(iterable, key=..., reverse=True)
    # TypeScript: array.sort((a, b) => rrf_scores[b] - rrf_scores[a])
    fused_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)[:top_k]

    return [(idx, rrf_scores[idx], chunks[idx]) for idx in fused_indices]


# ==========================================================
# BENCHMARK: Pure Dense vs Hybrid Search on the Golden Testset
# ==========================================================
GOLDEN_TESTSET = [
    {
        "id": "Q1",
        "question": "How does an agent recall memories over long periods?",
        "expected_fact": "external vector database"
    },
    {
        "id": "Q2",
        "question": "What is the core controller of an autonomous agent?",
        "expected_fact": "Large Language Models"
    },
    {
        "id": "Q3",
        "question": "What tools can an agent use for calculations or code?",
        "expected_fact": "Python code interpreters"
    }
]

DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    doc_text = f.read()

# Prepare chunks and indices
chunks = recursive_split(doc_text, chunk_size=200, chunk_overlap=40)
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Dense Matrix
chunk_vecs = np.array(list(embedder.embed(chunks)), dtype=np.float32)
norms = np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
chunk_vecs = chunk_vecs / np.where(norms == 0, 1e-10, norms)

# BM25 Corpus
tokenized_corpus = [tokenize(c) for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)

# Run Evaluation
scorecard = []

for item in GOLDEN_TESTSET:
    query = item["question"]
    expected = item["expected_fact"]

    # Hybrid Retrieval (Top 3)
    results = hybrid_search(query, chunks, chunk_vecs, bm25, embedder, top_k=3)
    retrieved_texts = [content for (_, _, content) in results]

    # Evaluate Precision & Recall
    relevant_ranks = [
        rank for rank, text in enumerate(retrieved_texts, 1)
        if expected.lower() in text.lower()
    ]
    recall = 1.0 if len(relevant_ranks) > 0 else 0.0
    precision = (1.0 / relevant_ranks[0]) if relevant_ranks else 0.0

    scorecard.append({
        "ID": item["id"],
        "Expected Fact": expected,
        "Hybrid Best Rank": f"#{relevant_ranks[0]}" if relevant_ranks else "Not Found",
        "Context Recall": recall,
        "Context Precision": round(precision, 3)
    })

df = pd.DataFrame(scorecard)

print("=" * 80)
print("KNOB 3: HYBRID SEARCH (DENSE + BM25 + RRF) SCORECARD")
print("=" * 80)
print(df[["ID", "Expected Fact", "Hybrid Best Rank", "Context Recall", "Context Precision"]].to_string(index=False))
print("-" * 80)

mean_recall = df["Context Recall"].mean()
mean_precision = df["Context Precision"].mean()

print(f"Hybrid Average Context Recall:    {mean_recall * 100:.1f}%  (Was 66.7% in Naive)")
print(f"Hybrid Average Context Precision: {mean_precision * 100:.1f}%  (Was 66.7% in Naive)")
print("=" * 80)
