from pymongo import MongoClient
import json
import os
from dotenv import load_dotenv

load_dotenv()
client = MongoClient(os.getenv("MONGODB_URI"))
db = client["rag_db"]
collection = db["documents"]

def index_file(path):
    with open(path) as f:
        data = json.load(f)
        collection.insert_many(data)

index_file("data/legal_embedded.json")
index_file("data/finance_embedded.json")
index_file("data/medical_embedded.json")
