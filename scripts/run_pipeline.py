import os
from dotenv import load_dotenv
import voyageai

from retrieve import retrieve
from rerank import rerank
from answer import answer
from evaluate import hallucination_label

# ----------------------------
# Setup
# ----------------------------
load_dotenv()
voyage = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))

# ----------------------------
# Query to test
# ----------------------------
query = "Can termination occur without notice?"

# ----------------------------
# STEP 1: Embed query
# ----------------------------
query_embedding = voyage.embed(
    texts=[query],
    model="voyage-2"
).embeddings[0]

print("\n[1] Query embedded")

# ----------------------------
# STEP 2: Retrieve top-50
# ----------------------------
top50 = retrieve(query_embedding, k=50)

print(f"[2] Retrieved {len(top50)} chunks")

# ----------------------------
# STEP 3: Rerank to top-5
# ----------------------------
reranked = rerank(query, top50)

top_chunks = [doc["text"] for _, (_, doc) in reranked]

print("[3] Reranked to top 5 chunks")

# ----------------------------
# STEP 4: Generate answer
# ----------------------------
response = answer(query, top_chunks)

print("\n[4] Model Answer:\n")
print(response)

# ----------------------------
# STEP 5: Hallucination check
# ----------------------------
context = "\n".join(top_chunks)
label = hallucination_label(response, context)

print("\n[5] Hallucination Label:", label)
