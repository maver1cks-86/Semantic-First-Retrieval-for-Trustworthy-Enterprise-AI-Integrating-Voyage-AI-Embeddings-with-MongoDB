from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def answer(query, context_chunks):
    context = "\n".join(context_chunks)
    prompt = f"""
    Answer the question using the provided context.

If the context is incomplete, answer using your best judgment based on the retrieved information.
Do not mention the context explicitly.

Answer concisely.

Context:
{context}

Question:
{query}

Answer:
"""
    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content
