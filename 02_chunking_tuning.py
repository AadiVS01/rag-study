import os
import sys
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastembed import TextEmbedding

# ==========================================================
# UPGRADED CHUNKER: Word-Aware Boundary Snapping
# ==========================================================
# In TypeScript:
# let cut = text.lastIndexOf(" ", end);
# In Python:
# cut = text.rfind(" ", start, end)
def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
    """
    Slices text into chunks, snapping to whole words so no word is cut in half!
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk_size!")

    chunks = []
    step = chunk_size - overlap
    i = 0
    text_len = len(text)

    while i < text_len:
        # Proposed end index
        end = min(i + chunk_size, text_len)

        # If we're not at the very end of the text, find the nearest space
        # to snap the cut cleanly between words:
        if end < text_len and text[end] != " ":
            last_space = text.rfind(" ", i, end)
            # If a space was found in this window, snap to it!
            if last_space > i:
                end = last_space

        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward by step (or advance to end if step is too small)
        i = max(i + step, end) if (end - i) < step else i + step

    return chunks


# ==========================================================
# HELPER: Reusable Vector Search Function
# ==========================================================
def retrieve(chunks: list[str], query: str, embedder: TextEmbedding, top_k: int = 2):
    """
    Embeds chunks, computes cosine similarity against query, and returns top_k results.
    """
    # 1. Embed chunks into matrix (N x 384)
    chunk_vecs = np.array(list(embedder.embed(chunks)), dtype=np.float32)
    # L2-normalize chunk vectors
    norms = np.linalg.norm(chunk_vecs, axis=1, keepdims=True)
    chunk_vecs = chunk_vecs / np.where(norms == 0, 1e-10, norms)

    # 2. Embed query into vector (1 x 384)
    q_vec = list(embedder.embed([query]))[0]
    q_vec = q_vec / np.linalg.norm(q_vec)

    # 3. Dot product = Cosine Similarity
    scores = np.dot(chunk_vecs, q_vec)

    # 4. Top-k sorting (argsort()[::-1] sorts descending)
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [(idx, scores[idx], chunks[idx]) for idx in top_indices]


# ==========================================================
# EXPERIMENT: Small Chunks vs Medium Chunks
# ==========================================================
DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    doc_text = f.read()

embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
query = "How does an agent store long-term memories?"

print(f"Query: \"{query}\"\n")
print("=" * 60)

# --- Config A: Small Chunks (100 chars, 20 overlap) ---
chunks_small = chunk_text(doc_text, chunk_size=100, overlap=20)
print(f"Config A (Small, Word-Aware): chunk_size=100, overlap=20 -> Total: {len(chunks_small)} chunks")

results_small = retrieve(chunks_small, query, embedder, top_k=2)
for rank, (idx, score, content) in enumerate(results_small, 1):
    print(f"  Rank #{rank} (Score: {score:.4f}): \"{content}\"")
print("=" * 60)

# --- Config B: Medium Chunks (300 chars, 50 overlap) ---
chunks_med = chunk_text(doc_text, chunk_size=300, overlap=50)
print(f"Config B (Medium, Word-Aware): chunk_size=300, overlap=50 -> Total: {len(chunks_med)} chunks")

results_med = retrieve(chunks_med, query, embedder, top_k=2)
for rank, (idx, score, content) in enumerate(results_med, 1):
    print(f"  Rank #{rank} (Score: {score:.4f}): \"{content}\"")
print("=" * 60)
