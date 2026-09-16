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
from sentence_transformers import CrossEncoder

# Dynamic import of our previous modules
chunker_module = importlib.import_module("03_recursive_chunker")
recursive_split = chunker_module.recursive_split

hybrid_module = importlib.import_module("05_hybrid_bm25")
tokenize = hybrid_module.tokenize
hybrid_search = hybrid_module.hybrid_search

# ==========================================================
# STAGE 2: THE CROSS-ENCODER RE-RANKER
# ==========================================================
# Model: 'cross-encoder/ms-marco-MiniLM-L-6-v2'
# Input: Pairs of [Query, Chunk]
# Output: A single relevance score between -10.0 and +10.0 (logits)
print("Loading Cross-Encoder re-ranking model...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Cross-Encoder loaded successfully!\n")

def rerank(query: str, candidate_chunks: list[str], top_k: int = 3) -> list[tuple[int, float, str]]:
    """
    Pairs the query with each candidate chunk and computes full cross-attention.
    Returns the re-ranked candidates sorted by cross-encoder score descending.
    """
    # PYTHON CONCEPT: List Comprehension to create pairs
    # TypeScript: const pairs = candidateChunks.map(chunk => [query, chunk]);
    pairs = [[query, chunk] for chunk in candidate_chunks]

    # Cross-Encoder evaluates all pairs in parallel
    scores = reranker.predict(pairs)

    # Sort descending by cross-encoder score
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    return [(idx, float(scores[idx]), candidate_chunks[idx]) for idx in ranked_indices]


# ==========================================================
# BENCHMARK ON THE GOLDEN TESTSET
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

# Chunks & Retrieval Setup
chunks = recursive_split(doc_text, chunk_size=200, chunk_overlap=40)
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
chunk_vecs = np.array(list(embedder.embed(chunks)), dtype=np.float32)
norms = np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
chunk_vecs = chunk_vecs / np.where(norms == 0, 1e-10, norms)

tokenized_corpus = [tokenize(c) for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)

# Run Full Two-Stage Pipeline (Hybrid Retrieve -> Cross-Encoder Re-rank)
scorecard = []

for item in GOLDEN_TESTSET:
    query = item["question"]
    expected = item["expected_fact"]

    # --- STAGE 1: Fast Hybrid Retrieval (Grab top 5 candidates) ---
    stage1_candidates = hybrid_search(query, chunks, chunk_vecs, bm25, embedder, top_k=5)
    candidate_texts = [text for (_, _, text) in stage1_candidates]

    # Find where the expected fact ranked in Stage 1
    stage1_rank = "Not Found"
    for r, text in enumerate(candidate_texts, 1):
        if expected.lower() in text.lower():
            stage1_rank = f"#{r}"
            break

    # --- STAGE 2: Deep Cross-Encoder Re-ranking (Sort top 3) ---
    stage2_results = rerank(query, candidate_texts, top_k=3)
    final_texts = [text for (_, _, text) in stage2_results]

    # Find where the expected fact ranked after Stage 2
    final_ranks = [
        rank for rank, text in enumerate(final_texts, 1)
        if expected.lower() in text.lower()
    ]
    recall = 1.0 if len(final_ranks) > 0 else 0.0
    precision = (1.0 / final_ranks[0]) if final_ranks else 0.0

    scorecard.append({
        "ID": item["id"],
        "Expected Fact": expected,
        "Stage 1 (Hybrid)": stage1_rank,
        "Stage 2 (Re-ranked)": f"#{final_ranks[0]}" if final_ranks else "Not Found",
        "Context Recall": recall,
        "Context Precision": round(precision, 3)
    })

df = pd.DataFrame(scorecard)

print("=" * 85)
print("TWO-STAGE RAG SCORECARD (HYBRID RETRIEVAL + CROSS-ENCODER RE-RANKING)")
print("=" * 85)
print(df[["ID", "Expected Fact", "Stage 1 (Hybrid)", "Stage 2 (Re-ranked)", "Context Recall", "Context Precision"]].to_string(index=False))
print("-" * 85)

mean_recall = df["Context Recall"].mean()
mean_precision = df["Context Precision"].mean()

print(f"Final Context Recall:    {mean_recall * 100:.1f}%")
print(f"Final Context Precision: {mean_precision * 100:.1f}%  (Was 66.7% in Naive, 77.8% in Hybrid!)")
print("=" * 85)
