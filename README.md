Rag-Based News Summarization Pipeline:

Project Context

This project was developed independently during personal study time to gain 
hands-on experience with Retrieval-Augmented Generation (RAG) systems.

It is intentionally lightweight and runs fully locally:
	•	No paid APIs
	•	No external LLM service calls
	•	No proprietary model dependencies
	•	No cloud infrastructure

The objective was to understand and implement the full RAG pipeline from scratch:
	•	RSS ingestion
	•	Text cleaning and chunking
	•	Embedding generation
	•	Similarity-based retrieval
	•	Two-stage summarization

The system uses open-source models and is designed to be resource-conscious
so it can run on a standard laptop.

Future iterations may integrate stronger models, persistent vector databases,
evaluation metrics, and production-level infrastructure.
This version focuses on architectural clarity and foundational RAG mechanics.

Problem statement:
Modern news feeds contain high-volume, noisy, redundant information.
Traditional summarization models hallucinate or lose factual grounding.

This project implements a Retrieval-Augmented Generation (RAG) pipeline to:
	•	Ground generation in real-time RSS content
	•	Filter irrelevant or low-signal articles
	•	Retrieve semantically relevant chunks
	•	Generate focused summaries using constrained prompting

Structure:

main/
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── embeddings/
│   ├── retrieval/
│   └── generation/
│
├── run_summarizer.py
├── requirements.txt
└── README.md

Design Decisions:
	•	Deterministic text cleaning to reduce hallucination triggers
	•	Length-based chunk filtering (>400 chars) to reduce RSS noise
	•	Similarity threshold + fallback retrieval logic
	•	Two-stage summarization (chunk-level → synthesis-level)
	•	Controlled output length (~1-minute read)

Installation:

python -m venv .venv
source .venv/bin/activate

Install Dependencies:

pip install -r requirements.txt

Usage:

topic = "Recent developments in AI chip manufacturing and semiconductor competition"

Run:

python run_summarizer.py

Current Model Stack:
	Embeddings: sentence-transformers/all-mpnet-base-v2
	Generation: google/flan-t5-base
	Retrieval: FAISS (IndexFlatIP with L2 normalization for cosine similarity)

Example Output:

Topic : "Recent developments in enterprise AI adoption and its impact on the Gaming 
	 industry"
Output :

=== FINAL SUMMARY ===

AI has a big impact on the gaming industry, but video games aren't ready to embrace it.
Video game makers are reshaping the industry to make a positive impact on a growing 
number of industries. AI is already a major part of the world’s economy, 
but it's not yet a large player in the entertainment industry.
AI video games represent a huge step forward in the development of artificial 
intelligence, but the video game industry isn'i.e.s.a. not yet ready to accept AI.
AI games are a new generation of games, but many video game makers remain unsure 
if they're ready to take the next step. Artificial intelligence isn’t yet largely
a game changer. However, the video games industry has embraced artificial intelligence
and the industry is growing. There are still many challenges for the industry.

Summary length (characters): 797
