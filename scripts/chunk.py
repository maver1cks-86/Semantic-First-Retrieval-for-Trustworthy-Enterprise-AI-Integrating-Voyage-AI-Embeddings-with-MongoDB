import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import os
import json

# --- AUTO DOWNLOAD (WINDOWS SAFE) ---
for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg)
# ----------------------------------

CHUNK_SIZE = 120        # ↓ reduced for synthetic data
OVERLAP = 30            # token overlap

def chunk_text(text):
    sentences = sent_tokenize(text)

    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent_tokens = word_tokenize(sent)
        sent_len = len(sent_tokens)

        if current_len + sent_len > CHUNK_SIZE:
            chunks.append(" ".join(current_chunk))

            # overlap (token-based)
            overlap_tokens = word_tokenize(" ".join(current_chunk))[-OVERLAP:]
            current_chunk = [" ".join(overlap_tokens)]
            current_len = len(overlap_tokens)

        current_chunk.append(sent)
        current_len += sent_len

    # 🔑 VERY IMPORTANT: append remainder
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def process_folder(input_dir, output_file, domain):
    all_chunks = []

    for file in os.listdir(input_dir):
        if not file.endswith(".txt"):
            continue

        with open(os.path.join(input_dir, file), "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{file}_{i}",
                "domain": domain,
                "text": chunk
            })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)


process_folder("data/legal", "data/legal_chunks.json", "legal")
process_folder("data/finance", "data/finance_chunks.json", "finance")
process_folder("data/medical", "data/medical_chunks.json", "medical")
