from pymongo import MongoClient
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()
client = MongoClient(os.getenv("MONGODB_URI"))
collection = client["rag_db"]["documents"]

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query_embedding, k=50):
    results = []
    for doc in collection.find():
        score = cosine(query_embedding, doc["embedding"])
        results.append((score, doc))

    results.sort(reverse=True, key=lambda x: x[0])
    return results[:k]
