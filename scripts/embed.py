import voyageai
import json
import os
import time
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))

BATCH_SIZE = 3   # stay under 3 RPM safely

def embed_file(input_file, output_file):
    with open(input_file) as f:
        data = json.load(f)

    embedded = []
    for i in tqdm(range(0, len(data), BATCH_SIZE)):
        batch = data[i:i+BATCH_SIZE]
        texts = [item["text"] for item in batch]

        response = client.embed(
            texts=texts,
            model="voyage-2"
        )

        for item, emb in zip(batch, response.embeddings):
            item["embedding"] = emb
            embedded.append(item)

        time.sleep(20)  # ⬅️ CRITICAL (3 RPM)

    with open(output_file, "w") as f:
        json.dump(embedded, f, indent=2)

embed_file("data/legal_chunks.json", "data/legal_embedded.json")
embed_file("data/finance_chunks.json", "data/finance_embedded.json")
embed_file("data/medical_chunks.json", "data/medical_embedded.json")
