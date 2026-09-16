import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ==========================================================
# PYTHON QUIRK ALERT: str.join() vs Array.join()
# ==========================================================
# In TypeScript:   ["a", "b"].join("\n\n")
# In Python:       "\n\n".join(["a", "b"])  <-- The separator owns the join method!

def recursive_split(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    separators: list[str] = None
) -> list[str]:
    """
    Recursively splits text by natural boundaries:
    1. Paragraphs ("\n\n")
    2. Lines ("\n")
    3. Sentences (". ")
    4. Words (" ")
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    final_chunks = []
    
    # 1. Find the highest-priority separator that actually exists in this text
    chosen_sep = None
    next_separators = []
    for i, sep in enumerate(separators):
        if sep in text:
            chosen_sep = sep
            # Slicing the rest of the list (like separators.slice(i + 1) in TS)
            next_separators = separators[i + 1 :]
            break

    # Base case: If no separators found, return text as is
    if chosen_sep is None:
        return [text]

    # 2. Split on the chosen separator
    splits = text.split(chosen_sep)

    # 3. Merge splits up to chunk_size
    current_doc = []
    current_len = 0

    for piece in splits:
        piece = piece.strip()
        if not piece:
            continue

        # If a single piece is ALREADY larger than chunk_size, recurse on it!
        if len(piece) > chunk_size and next_separators:
            # Recurse with deeper separators (e.g. split sentences instead of paragraphs)
            sub_chunks = recursive_split(piece, chunk_size, chunk_overlap, next_separators)
            final_chunks.extend(sub_chunks)
            continue

        # Check if adding this piece exceeds chunk_size
        sep_len = len(chosen_sep) if current_doc else 0
        if current_len + sep_len + len(piece) > chunk_size and current_doc:
            # Emit the current chunk!
            chunk_str = chosen_sep.join(current_doc)
            final_chunks.append(chunk_str)

            # Handle overlap: keep last piece if it fits within overlap
            current_doc = [current_doc[-1], piece] if (len(current_doc[-1]) <= chunk_overlap) else [piece]
            current_len = sum(len(p) for p in current_doc) + (len(chosen_sep) if len(current_doc) > 1 else 0)
        else:
            current_doc.append(piece)
            current_len += sep_len + len(piece)

    if current_doc:
        final_chunks.append(chosen_sep.join(current_doc))

    return final_chunks


# ==========================================================
# TEST: Inspecting Recursive Chunks on sample_doc.txt
# ==========================================================
DOC_PATH = "sample_doc.txt"
with open(DOC_PATH, "r", encoding="utf-8-sig") as f:
    doc_text = f.read()

print("=" * 60)
print("TESTING RECURSIVE CHUNKER (chunk_size=200, overlap=40)")
print("=" * 60)

chunks = recursive_split(doc_text, chunk_size=200, chunk_overlap=40)

print(f"Total Chunks Generated: {len(chunks)}\n")

for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk #{i} (Length: {len(chunk)} chars) ---")
    print(chunk)
    print()
