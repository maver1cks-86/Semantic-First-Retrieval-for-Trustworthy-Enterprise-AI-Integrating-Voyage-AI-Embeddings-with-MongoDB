import json, csv, os
from dotenv import load_dotenv
import voyageai

from retrieve import retrieve
from rerank import rerank
from answer import answer
from evaluate import hallucination_label
from experiments import EXPERIMENTS 

load_dotenv()

voyage = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))

# --------------------
# Load queries
# --------------------
with open("../data/queries.json") as f:
    queries = json.load(f)

# --------------------
# Output files
# --------------------
contexts_f = open("../results/contexts.csv", "w", newline="", encoding="utf-8")
answers_f = open("../results/answers.csv", "w", newline="", encoding="utf-8")
halluc_f = open("../results/hallucinations.csv", "w", newline="", encoding="utf-8")

contexts_writer = csv.writer(contexts_f)
answers_writer = csv.writer(answers_f)
halluc_writer = csv.writer(halluc_f)

contexts_writer.writerow(["query_id", "domain", "experiment", "rank", "text"])
answers_writer.writerow(["query_id", "domain", "experiment", "answer"])
halluc_writer.writerow(["query_id", "domain", "experiment", "label"])

qid = 0

# --------------------
# Main experiment loop
# --------------------
for domain, domain_queries in queries.items():
    for query in domain_queries:
        qid += 1
        print(f"\nRunning Q{qid}: {query}")

        # Embed query (Voyage used for all query embeddings)
        q_emb = voyage.embed([query], model="voyage-2").embeddings[0]
        import time
        time.sleep(20)

        # Retrieve once (same candidates for all experiments)
        retrieved = retrieve(q_emb, k=30)

        for exp_id, cfg in EXPERIMENTS.items():
            docs = retrieved

            # Optional reranking
            if cfg["rerank"]:
                reranked = rerank(query, docs)
                top_docs = [doc["text"] for _, (_, doc) in reranked]
            else:
                top_docs = [doc["text"] for _, doc in docs[:5]]

            # Log contexts
            for i, txt in enumerate(top_docs):
                contexts_writer.writerow([qid, domain, exp_id, i+1, txt])

            # Generate answer
            resp = answer(query, top_docs)
            answers_writer.writerow([qid, domain, exp_id, resp])

            # Auto hallucination heuristic (you will review later)
            label = hallucination_label(resp, "\n".join(top_docs))
            halluc_writer.writerow([qid, domain, exp_id, label])

# --------------------
# Cleanup
# --------------------
contexts_f.close()
answers_f.close()
halluc_f.close()

print("\n✅ ALL EXPERIMENTS COMPLETED")
