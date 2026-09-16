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
# DATA STRUCTURE: Hierarchical Section Tree
# ==========================================================
# In TypeScript:
# interface SectionNode {
#   id: string;
#   title: string;
#   summary: string;
#   children: string[];
# }

SECTIONS = [
    {
        "id": "SEC_1",
        "title": "Autonomous AI Agents Overview",
        # Level 1 embedding uses this summary representation:
        "summary": "High-level overview of autonomous agents using Large Language Models as brains to plan actions, maintain memory, and execute tools.",
        # Level 2 stores the detailed child chunks:
        "children": [
            "Autonomous agents use Large Language Models as their core controller to solve complex tasks.",
            "Instead of just generating text, the agent plans actions, maintains memory, and executes tools in an environment."
        ]
    },
    {
        "id": "SEC_2",
        "title": "Memory Architecture",
        "summary": "Division of memory into short-term in-context learning and long-term external vector databases for infinite recall.",
        "children": [
            "An agent system typically divides memory into two categories: Short-Term and Long-Term Memory.",
            "1. Short-Term Memory: Utilizes in-context learning within the LLM's finite context window. It tracks immediate dialogue and recent actions.",
            "2. Long-Term Memory: Relies on an external vector database. It allows the agent to recall infinite past experiences over long periods using fast similarity search."
        ]
    },
    {
        "id": "SEC_3",
        "title": "Tool Use and External Execution",
        "summary": "External tool execution for when the model lacks knowledge or needs exact calculations, including search APIs, Python, and calculators.",
        "children": [
            "When an agent lacks knowledge in its model weights or needs to perform exact calculations, it calls external tools.",
            "Common tools include web search APIs, Python code interpreters, calculators, and database connectors."
        ]
    }
]

# ==========================================================
# BUILDING THE TWO-LEVEL VECTOR INDICES
# ==========================================================
embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1e-10, norms)

print("Building Level 1 (Section Summaries) Index...")
section_summaries = [sec["summary"] for sec in SECTIONS]
level1_matrix = normalize(np.array(list(embedder.embed(section_summaries)), dtype=np.float32))

print("Building Level 2 (Child Chunks) Indices...")
for sec in SECTIONS:
    sec["child_matrix"] = normalize(np.array(list(embedder.embed(sec["children"])), dtype=np.float32))

print("Hierarchical tree indices built successfully!\n")


# ==========================================================
# HIERARCHICAL RETRIEVAL FUNCTION
# ==========================================================
def hierarchical_search(query: str, top_k_sections: int = 1, top_k_chunks: int = 2):
    """
    Step 1: Search Level 1 (Section Summaries) to find the right section.
    Step 2: Zoom in and search only the child chunks of that winning section!
    """
    # Embed query
    q_vec = list(embedder.embed([query]))[0]
    q_vec = q_vec / np.linalg.norm(q_vec)

    # --- STEP 1: Search Level 1 ---
    l1_scores = np.dot(level1_matrix, q_vec)
    best_section_idx = int(np.argmax(l1_scores))
    selected_sec = SECTIONS[best_section_idx]
    l1_confidence = float(l1_scores[best_section_idx])

    # --- STEP 2: Search Level 2 (Only inside selected section) ---
    l2_matrix = selected_sec["child_matrix"]
    l2_scores = np.dot(l2_matrix, q_vec)
    top_chunk_indices = np.argsort(l2_scores)[::-1][:top_k_chunks]

    retrieved_chunks = [
        (selected_sec["children"][idx], float(l2_scores[idx]))
        for idx in top_chunk_indices
    ]

    return {
        "chosen_section": selected_sec["title"],
        "section_score": l1_confidence,
        "retrieved_chunks": retrieved_chunks
    }


# ==========================================================
# EVALUATE ON OUR GOLDEN TESTSET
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

scorecard = []

for item in GOLDEN_TESTSET:
    query = item["question"]
    expected = item["expected_fact"]

    result = hierarchical_search(query, top_k_sections=1, top_k_chunks=2)
    chunk_texts = [text for (text, _) in result["retrieved_chunks"]]

    # Check rank of expected fact
    rank = "Not Found"
    for r, text in enumerate(chunk_texts, 1):
        if expected.lower() in text.lower():
            rank = f"#{r}"
            break

    recall = 1.0 if rank != "Not Found" else 0.0
    precision = (1.0 / int(rank[1])) if rank != "Not Found" else 0.0

    scorecard.append({
        "ID": item["id"],
        "Question": query[:40] + "...",
        "Routed Section (L1)": result["chosen_section"],
        "Best Chunk Rank (L2)": rank,
        "Context Recall": recall,
        "Context Precision": precision
    })

df = pd.DataFrame(scorecard)

print("=" * 85)
print("YOUR HIERARCHICAL RAG EVALUATION SCORECARD")
print("=" * 85)
print(df[["ID", "Routed Section (L1)", "Best Chunk Rank (L2)", "Context Recall", "Context Precision"]].to_string(index=False))
print("-" * 85)

mean_recall = df["Context Recall"].mean()
mean_precision = df["Context Precision"].mean()

print(f"Hierarchical Context Recall:    {mean_recall * 100:.1f}%")
print(f"Hierarchical Context Precision: {mean_precision * 100:.1f}%")
print("=" * 85)
