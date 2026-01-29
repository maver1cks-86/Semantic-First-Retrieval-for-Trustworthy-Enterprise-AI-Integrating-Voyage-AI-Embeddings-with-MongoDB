import voyageai
import os
import time
from dotenv import load_dotenv

load_dotenv()
client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))

def rerank(query, docs):
    texts = [d["text"] for _, d in docs]

    response = client.rerank(
        query=query,
        documents=texts,
        model="rerank-2"
    )

    # ⏱️ RATE LIMIT SAFETY (3 RPM)
    time.sleep(20)

    reranked = sorted(
        zip(response.results, docs),
        key=lambda x: x[0].relevance_score,
        reverse=True
    )

    return reranked[:5]
