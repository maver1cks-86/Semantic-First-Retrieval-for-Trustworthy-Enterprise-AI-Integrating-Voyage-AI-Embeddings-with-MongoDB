Semantic-First Retrieval for RAG Hallucination Mitigation

This repository contains the complete codebase for the research paper: "Semantic-First Retrieval Using High-Quality Embeddings and Reranking to Reduce Hallucinations in Retrieval-Augmented Generation Systems."

The project demonstrates how a multi-stage retrieval pipeline—leveraging domain-specific embeddings and semantic reranking—can eliminate hallucinations in enterprise RAG systems across Legal, Financial, and Medical domains.

🚀 Project Overview

The system implements a four-stage experimental pipeline (E1–E4) to isolate the impact of retrieval quality on LLM grounding:

E1 (Baseline): Standard embeddings, no reranking.

E2 (Semantic): High-quality Voyage AI embeddings.

E3 (Constrained): Voyage AI embeddings with metadata filtering.

E4 (Semantic-First): Voyage AI embeddings + Semantic Reranking (Rerank-2).

🛠️ Technical Stack

Vector Database: MongoDB Atlas (Vector Search enabled)

Embeddings & Reranking: Voyage AI

LLM Inference: Groq (Llama 3.1 8B)

Framework: Python 3.10+

📂 Repository Structure

chunk.py: Document pre-processing and NLTK-based semantic chunking.

embed.py: Batch vectorization using Voyage AI.

index.py: Script to load embedded vectors into MongoDB Atlas.

retrieve.py: Cosine similarity search logic.

rerank.py: Cross-encoder implementation for top-k refinement.

answer.py: Groq/Llama-3.1 inference engine with strict grounding prompts.

run_all_experiments.py: The master runner to execute 30 queries across all 4 configs.

/data: Synthetic enterprise documents (Legal, Finance, Medical).

/results: CSV outputs (hallucinations.csv, answers.csv) for research audit.

⚙️ Setup & Installation

Clone the repo:

git clone [https://github.com/](https://github.com/)[your-username]/semantic-rag-hallucinations.git
cd semantic-rag-hallucinations


Install dependencies:

pip install -r requirements.txt


Configure Environment Variables:
Create a .env file in the root directory:

MONGODB_URI="your_mongodb_connection_string"
VOYAGE_API_KEY="your_voyage_api_key"
GROQ_API_KEY="your_groq_api_key"


🧪 Reproducing Experiments

Follow the sequential pipeline execution:

Chunk raw data:
python chunk.py

Generate embeddings:
python embed.py

Index to MongoDB:
python index.py

Run full experimental suite:
python run_all_experiments.py

📊 Results Summary

Our research found that moving from Baseline (E1) to Semantic-First (E4) retrieval reduced the hallucination rate from 70% to 0.00% in adversarial financial queries. Detailed logs can be found in the results/ directory.

📜 Citation

If you use this code or findings in your research, please cite:

[Your Name], "Semantic-First Retrieval Using High-Quality Embeddings and Reranking to Reduce Hallucinations in Retrieval-Augmented Generation Systems," 2025.
