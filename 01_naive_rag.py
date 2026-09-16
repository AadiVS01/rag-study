import os
import sys
import numpy as np

# Ensure Windows terminal prints UTF-8 cleanly
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastembed import TextEmbedding

# ==========================================
# STEP 1: Load Document
# ==========================================
DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    text = f.read()

print("--- Step 1: Document Loaded ---")
print(f"Total characters: {len(text)}\n")

# ==========================================
# STEP 2: Basic Chunking (Split by Paragraph)
# ==========================================
# In Naive RAG, we break the raw text into manageable snippets (chunks).
# TypeScript equivalent:
# const rawChunks = text.split("\n\n").map(p => p.trim()).filter(p => p.length > 0);
raw_chunks = [p.strip() for p in text.split("\n\n") if p.strip()]

print(f"--- Step 2: Chunking ---")
print(f"Created {len(raw_chunks)} chunks:\n")
for i, chunk in enumerate(raw_chunks):
    first_line = chunk.splitlines()[0]
    print(f"Chunk [{i}]: {first_line}...")
print()

# ==========================================
# 🛑 PYTHON DEBUGGER PRACTICE (Like debugger; in TS)
# ==========================================
# When Python hits breakpoint(), it pauses execution and opens an interactive shell!
print("Pausing execution at breakpoint(). Inspect variables below...")
breakpoint()

# ==========================================
# STEP 3: Embed Chunks into Vectors
# ==========================================
# An embedding model converts each text chunk into a list of numbers (a vector).
# Chunks with similar meaning will have vectors pointing in similar directions.
print("--- Step 3: Generating Embeddings ---")
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
chunk_vectors = list(embedder.embed(raw_chunks))

# Normalize vectors so dot-product equals Cosine Similarity
chunk_matrix = np.array(chunk_vectors, dtype=np.float32)
norms = np.linalg.norm(chunk_matrix, axis=1, keepdims=True)
chunk_matrix = chunk_matrix / np.where(norms == 0, 1e-10, norms)
print(f"Matrix shape: {chunk_matrix.shape} (Chunks x Vector Dimensions)\n")

# ==========================================
# STEP 4: Query & Retrieval (Cosine Similarity)
# ==========================================
query = "How does an agent store long-term memories?"
print(f"--- Step 4: Search Query ---")
print(f"Query: \"{query}\"\n")

# Embed the query
query_vec = list(embedder.embed([query]))[0]
query_vec = query_vec / np.linalg.norm(query_vec)

# Calculate similarity scores (dot product between query and each chunk)
scores = np.dot(chunk_matrix, query_vec)

# Rank chunks by score descending
top_indices = np.argsort(scores)[::-1]

print("--- Retrieval Results (Ranked by Relevance) ---")
for rank, idx in enumerate(top_indices, 1):
    print(f"Rank #{rank} | Similarity Score: {scores[idx]:.4f}")
    print(f"Content:\n{raw_chunks[idx]}")
    print("-" * 50)
