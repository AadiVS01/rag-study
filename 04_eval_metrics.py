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

# ==========================================================
# PYTHON CONCEPT: Dynamic Import (importlib)
# ==========================================================
# In TypeScript: const { recursiveSplit } = await import("./03_recursive_chunker");
# In Python, standard import 03_... fails because variable names cannot start with numbers.
# We use importlib for dynamic imports!
chunker_module = importlib.import_module("03_recursive_chunker")
recursive_split = chunker_module.recursive_split

# ==========================================================
# CONCEPT 1: The Golden Evaluation Testset
# ==========================================================
# In TypeScript:
# type TestCase = { id: string; question: string; expected_fact: string };
GOLDEN_TESTSET = [
    {
        "id": "Q1",
        "question": "How does an agent recall memories over long periods?",
        # The ground-truth fact that MUST be present in the retrieved chunk:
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

# ==========================================================
# CONCEPT 2: The Ragas Evaluation Formulas
# ==========================================================
def evaluate_retrieval(retrieved_chunks: list[str], expected_fact: str):
    """
    Calculates two foundational RAG metrics:
    1. Context Recall: 1.0 if the expected fact is in the retrieved chunks, else 0.0
    2. Context Precision (Reciprocal Rank): 1 / rank of the first relevant chunk
       - If relevant chunk is at Rank #1 -> Precision = 1.0 (1/1)
       - If relevant chunk is at Rank #2 -> Precision = 0.5 (1/2)
       - If relevant chunk is at Rank #3 -> Precision = 0.33 (1/3)
       - If not found in top-k           -> Precision = 0.0
    """
    relevant_ranks = []
    for rank, chunk in enumerate(retrieved_chunks, 1):
        if expected_fact.lower() in chunk.lower():
            relevant_ranks.append(rank)

    # 1. Recall (Did we find it at all in top-k?)
    context_recall = 1.0 if len(relevant_ranks) > 0 else 0.0

    # 2. Precision (How high up was it ranked?)
    context_precision = (1.0 / relevant_ranks[0]) if relevant_ranks else 0.0

    return context_recall, context_precision, relevant_ranks


# ==========================================================
# RUN RETRIEVAL & BENCHMARK
# ==========================================================
DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    doc_text = f.read()

# 1. Chunk using our Recursive Chunker
chunks = recursive_split(doc_text, chunk_size=200, chunk_overlap=40)
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 2. Embed all chunks
chunk_vecs = np.array(list(embedder.embed(chunks)), dtype=np.float32)
norms = np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
chunk_vecs = chunk_vecs / np.where(norms == 0, 1e-10, norms)

# 3. Evaluate each test case
eval_results = []

for item in GOLDEN_TESTSET:
    query = item["question"]
    expected = item["expected_fact"]

    # Embed query and search top_k=3
    q_vec = list(embedder.embed([query]))[0]
    q_vec = q_vec / np.linalg.norm(q_vec)
    scores = np.dot(chunk_vecs, q_vec)
    top_indices = np.argsort(scores)[::-1][:3]
    retrieved = [chunks[idx] for idx in top_indices]

    # Calculate metrics
    recall, precision, rel_ranks = evaluate_retrieval(retrieved, expected)

    eval_results.append({
        "ID": item["id"],
        "Question": query,
        "Expected Fact": expected,
        "Best Rank": f"#{rel_ranks[0]}" if rel_ranks else "Not Found",
        "Context Recall": recall,
        "Context Precision": round(precision, 3)
    })

# ==========================================================
# PYTHON / PANDAS CONCEPT: DataFrame (Like an SQL table / Table Component)
# ==========================================================
# In TypeScript: console.table(evalResults);
# In Python: df = pd.DataFrame(eval_results)
df = pd.DataFrame(eval_results)

print("=" * 80)
print("RAG RETRIEVAL EVALUATION SCORECARD (Powered by Pandas)")
print("=" * 80)
print(df[["ID", "Expected Fact", "Best Rank", "Context Recall", "Context Precision"]].to_string(index=False))
print("-" * 80)

# Summary Averages (Notice how Pandas calculates column means instantly!)
mean_recall = df["Context Recall"].mean()
mean_precision = df["Context Precision"].mean()

print(f"Overall Average Context Recall:    {mean_recall * 100:.1f}%")
print(f"Overall Average Context Precision: {mean_precision * 100:.1f}%")
print("=" * 80)
