Hybrid RAG News Summarization Pipeline

A lightweight, fully local Retrieval-Augmented Generation (RAG) pipeline for topic-driven news summarization.

Built as a hands-on exploration of RAG systems — focusing on retrieval design, hybrid search, and structured summarization without paid APIs or hosted LLM services.

All models run locally.

--------------------------------------------------
Overview
--------------------------------------------------

This pipeline:

  1. Selects relevant RSS sources based on topic keywords
  2. Fetches full article content concurrently (not just RSS summaries)
  3. Deduplicates articles across runs using a local SQLite store
  4. Cleans and chunks text using sentence-aware segmentation
  5. Applies multi-stage hybrid retrieval:
       - Keyword pre-filter
       - BM25 lexical ranking (with stopword removal)
       - FAISS dense similarity ranking
       - Cross-encoder re-ranking
  6. Generates:
       - Chunk-level summaries (concurrent Ollama calls)
       - A final structured industry briefing (~1-minute read)
  7. Evaluates output with lightweight RAG metrics (context relevance, answer faithfulness)

--------------------------------------------------
Architecture
--------------------------------------------------

Topic
  -> Source Routing         (keyword-based RSS feed selection)
  -> Article Fetching       (concurrent full-text extraction, SQLite deduplication)
  -> Text Cleaning          (HTML stripping, whitespace normalization)
  -> Sentence-Aware Chunking
  -> Keyword Pre-filter
  -> BM25 Shortlisting      (stopword-filtered lexical ranking)
  -> FAISS Dense Retrieval  (cosine similarity via IndexFlatIP)
  -> Cross-Encoder Re-ranking
  -> Chunk Summaries        (parallel Ollama inference)
  -> Final Synthesis        (Ollama industry briefing)
  -> Evaluation Metrics

--------------------------------------------------
Model Stack
--------------------------------------------------

Embeddings:
  nomic-ai/nomic-embed-text-v1.5
  (replaces all-mpnet-base-v2 — stronger on retrieval benchmarks, RAG-optimized)

Dense Retrieval:
  FAISS IndexFlatIP (vectors pre-normalized by sentence-transformers)

Lexical Retrieval:
  BM25Okapi via rank-bm25 (with English stopword removal)

Re-ranking:
  cross-encoder/ms-marco-MiniLM-L-6-v2
  (joint query-chunk scoring, more accurate than cosine similarity alone)

Generation:
  llama3.2:3b via Ollama (local inference)
  (replaces google/flan-t5-large)

Deduplication:
  SQLite (thread-local connection reuse, INSERT OR IGNORE)

--------------------------------------------------
Project Structure
--------------------------------------------------

src/
│
├── ingestion/
│   ├── fetch_news.py         # feedparser + newspaper4k, single concurrent ThreadPoolExecutor
│   ├── source_selector.py    # keyword-based RSS routing (ai / hardware / business / government)
│   ├── article_store.py      # SQLite deduplication across pipeline runs
│   └── rss_sources.yaml      # RSS feed URLs by category
│
├── preprocessing/
│   ├── clean_text.py         # lxml HTML stripping, whitespace normalization
│   └── chunk_text.py         # sentence-aware overlapping chunks (350 chars, 1-sentence overlap)
│
├── embeddings/
│   └── embed_chunks.py       # nomic-embed-text-v1.5, shelve embedding cache, lazy model load
│
├── retrieval/
│   ├── vector_store.py       # FAISS IndexFlatIP (cosine similarity)
│   ├── bm25_store.py         # BM25Okapi with stopword removal
│   ├── keyword_filter.py     # topic keyword pre-filter (>=2 matches required)
│   └── reranker.py           # cross-encoder re-ranking, lazy model load
│
├── generation/
│   ├── summarize_news.py     # two-stage: concurrent chunk summaries + final synthesis
│   └── generate_answer.py    # single Q&A answer generation
│
├── evaluation/
│   └── evaluate.py           # context_relevance + answer_faithfulness metrics
│
├── app.py                    # Streamlit UI
├── run_summarizer.py         # CLI entry point
└── requirements.txt

--------------------------------------------------
Hybrid Retrieval Strategy
--------------------------------------------------

The retrieval pipeline uses four layers:

  1. Keyword Pre-filter
     Removes chunks with fewer than 2 topic keyword matches.

  2. BM25 Shortlisting
     Lexical ranking with stopword-filtered tokenization.
     Narrows the candidate set before expensive embedding.

  3. FAISS Dense Retrieval
     Semantic similarity via cosine distance on normalized embeddings.
     Similarity threshold (0.30) prevents weak matches from polluting context.

  4. Cross-Encoder Re-ranking
     Scores each (query, chunk) pair jointly for more accurate relevance ordering.
     Falls back to top FAISS results if dense similarity is weak.

--------------------------------------------------
Source Routing
--------------------------------------------------

The pipeline dynamically selects RSS feeds based on topic classification:

  AI / ML topics          -> tech AI feeds (The Verge, TechCrunch, MIT Tech Review, Ars Technica)
  Hardware topics         -> semiconductor feeds (TechPowerUp, Ars Technica, The Verge)
  Business topics         -> business feeds (TechCrunch, BBC Business, Reuters, Ars Technica)
  Government / regulation -> policy feeds (Euractiv, Politico, BBC Politics, EDPB, EC)
  General / fallback      -> BBC + TechCrunch

This reduces cross-domain noise (e.g., gaming articles appearing in regulatory summaries).

--------------------------------------------------
Optimizations Applied
--------------------------------------------------

  - Fixed double L2 normalization bug in FAISS vector store
    (embed_chunks already normalizes; second normalize_L2 was distorting similarity scores)

  - Thread-local SQLite connections in article_store
    (was opening a new connection per has_article / mark_seen call during concurrent fetch)

  - Single ThreadPoolExecutor across all feeds in fetch_news
    (was creating and destroying one executor per feed; now max_workers=8)

  - Concurrent Ollama chunk summarization in summarize_news
    (was sequential; now ThreadPoolExecutor(max_workers=3) across retrieved chunks)

  - Lazy embedding model loading in embed_chunks
    (model now loads on first call, not at import time)

  - BM25 stopword removal in bm25_store
    (common English words no longer dilute lexical match scores)

  - Embedding cache via shelve
    (previously computed embeddings are reused across runs)

--------------------------------------------------
Installation
--------------------------------------------------

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Requires Ollama running locally with llama3.2:3b pulled:

  ollama pull llama3.2:3b

--------------------------------------------------
Usage
--------------------------------------------------

CLI:

  python run_summarizer.py

Streamlit UI:

  streamlit run app.py

To change the topic, edit the topic variable in run_summarizer.py or use the text input in the UI.

--------------------------------------------------
Evaluation Metrics
--------------------------------------------------

The pipeline computes two lightweight metrics after each run (no external dependencies):

  context_relevance    : fraction of query terms found in the retrieved chunks
  answer_faithfulness  : fraction of answer words grounded in the retrieved context

These are displayed in the Streamlit UI sidebar after each run.

--------------------------------------------------
Example Output
--------------------------------------------------

Topic: "Stock market earnings reports and revenue growth in major tech companies"
### Summary

The AIB (Application-Specific Integrated Circuit) market is experiencing increased competition
and supply chain pressure, particularly in the notebook laptop sector, where integrated graphics
and high-end competition are rising. Nvidia maintained its dominant position in the market,
gaining 1.6% market share in the fourth quarter to end 2025 with a 94% share.

A shortage of RAM, driven by a shift in production capacity from traditional DRAM to
high-bandwidth memory (HBM) for data center AI accelerators, has resulted in price hikes
and delayed product launches. This shortage is also affecting the supply of traditional DRAM,
leaving companies and consumers competing for a limited supply.

In response to this shortage, Micron Technology has introduced a new 256GB SOCAMM2 LPDRAM
module, considered the industry's highest capacity for AI data center infrastructure. This new
module is part of Micron's SOCAMM module series, which was co-designed with Nvidia 12 months prior.

Nvidia's CEO Jensen Huang recently highlighted bottlenecks in data center buildouts, suggesting
that the company's capabilities extend beyond just GPUs. Nvidia can provide the infrastructure
for an entire data center, allowing it to stand up an entire "AI factory" for customers. This
unique offering positions Nvidia as a key player in the growing demand for AI data center
infrastructure.

**Key market trends:**
- Increasing competition in the AIB market, driven by new notebook laptops and high-end graphics
- Supply chain pressure and shortage of RAM, particularly in the data center AI accelerator sector
- Growing demand for AI data center infrastructure, driven by the increasing adoption of AI technologies
- Nvidia's dominant position in the AIB market, with a strong pipeline of new products and services

---

### Pipeline Metrics

| Metric               | Value |
|----------------------|-------|
| Context Relevance    | 0.7   |
| Answer Faithfulness  | 0.548 |
| Chunks Retrieved     | 6     |
| Articles Fetched     | 49    |
--------------------------------------------------
Limitations
--------------------------------------------------

  - No persistent vector index (FAISS runs in-memory per session)
  - Embedding cache uses shelve (not safe for concurrent multi-process access)
  - RSS scraping quality depends on source formatting and paywalls
  - Hallucination control relies on similarity thresholding only
  - No ROUGE / BERTScore evaluation
  - Not designed for production scale

--------------------------------------------------
Why This Project Exists
--------------------------------------------------

Built to:
  - Understand RAG architecture deeply
  - Experiment with hybrid retrieval (BM25 + dense + cross-encoder)
  - Learn vector indexing, ranking, and normalization
  - Explore structured summarization design
  - Build a foundation for future scalable systems

No OpenAI API. No hosted LLMs. No external vector databases.

Fully local.
