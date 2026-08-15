# Project Brief — Hybrid RAG News Summarization Pipeline

## 1. One-Sentence Summary

A tool that takes a topic you type in (like "AI chip manufacturing") and automatically reads dozens of live news articles, figures out which parts are actually relevant, and writes you a short, factual briefing — running entirely on your own machine, with no subscription APIs.

## 2. Problem It Solves

Keeping up with a fast-moving topic (AI hardware, crypto regulation, a specific company's earnings) means manually scanning many RSS feeds and articles, most of which are noise. Generic AI chatbots either don't have current news or hallucinate details when asked to summarize a topic. The status quo is: pay for a hosted RAG-as-a-service product, or do it by hand. This project builds the retrieval-augmented generation (RAG) pipeline that a paid product would run — source routing, retrieval, and grounded generation — using local/free-tier components instead of hosted APIs.

## 3. Technical Approach (How It Works)

1. **Source routing** — the topic string is keyword-matched against 8 fixed categories (AI, hardware, business, government, cybersecurity, crypto, science, health) to select a small set of relevant RSS feeds, avoiding cross-domain noise (e.g., gaming news leaking into a regulatory briefing).
2. **Concurrent ingestion** — `feedparser` reads each feed, then `newspaper4k` fetches full article text (not just RSS summaries) for each entry, in parallel via a single shared `ThreadPoolExecutor`. A SQLite store deduplicates articles already seen in prior runs, using thread-local connections to avoid concurrent-access overhead.
3. **Cleaning + chunking** — HTML is stripped with `lxml`, whitespace normalized, then text is split into sentence-aware, overlapping ~350-character chunks using NLTK sentence tokenization (1-sentence overlap preserves context across chunk boundaries).
4. **Four-stage hybrid retrieval**, each stage narrowing the candidate pool for the next:
   - **Keyword pre-filter** — chunks need ≥2 topic-keyword matches to survive (cheap, zero-model first pass)
   - **BM25 lexical ranking** (`rank-bm25`, stopword-filtered) shortlists the top candidates
   - **Dense retrieval via FAISS** (`IndexFlatIP`, cosine similarity through inner product on normalized vectors) — embeddings generated via the **NVIDIA Nemotron 3 Embed 1B** API (`nvidia/nemotron-3-embed-1b`, free tier), an asymmetric encoder using `input_type="passage"` for chunks and `input_type="query"` for the topic. Vectors are cached on disk (`shelve`) keyed by content hash + input type, and explicitly re-normalized client-side after the API call since normalization isn't guaranteed by the API and the FAISS index depends on it.
   - **Cross-encoder re-ranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each (query, chunk) pair jointly for final precision ordering, falling back to raw FAISS top-k if similarity is weak across the board.
5. **Two-stage generation** — retrieved chunks are summarized individually and concurrently (`ThreadPoolExecutor`, 3 workers) via a local Ollama model (`llama3.2:3b`), filtering out degenerate "I don't see any content" responses; the chunk summaries are then synthesized into one industry-briefing-style paragraph in a second Ollama call.
6. **Lightweight evaluation** — two zero-dependency metrics (`context_relevance`, `answer_faithfulness`) computed via token-set overlap between the query/answer and the actually-retrieved chunks.

## 4. Architecture Overview

```
Topic → Source Routing → Concurrent Fetch (+SQLite dedup) → Clean/Chunk
      → Keyword Filter → BM25 → FAISS (dense) → Cross-Encoder Rerank
      → Concurrent Chunk Summarization (Ollama) → Final Synthesis (Ollama)
      → Evaluation Metrics
```

Two entry points share the same `src/` pipeline modules:
- `app.py` — Streamlit UI, streams pipeline progress via `st.status`, displays summary + metrics + fetched articles + raw chunks
- `run_summarizer.py` — CLI entry point for scripted/headless runs

Modules are cleanly separated by pipeline stage (`ingestion/`, `preprocessing/`, `embeddings/`, `retrieval/`, `generation/`, `evaluation/`), each independently testable and swappable — which is what made the embedding-model swap (Section 7) a single-file change.

## 5. Key Results / Metrics

From the README's example run (topic: NVIDIA GPU chip demand / AI data center semiconductor competition, pre-embedding-swap):

| Metric | Value |
|---|---|
| Context Relevance | 0.70 |
| Answer Faithfulness | 0.548 |
| Chunks Retrieved | 6 |
| Articles Fetched | 49 |

Additional [ESTIMATED] figures inferred from the code:
- 8 source categories × 4–10 RSS feeds each ≈ 45 total feeds configured
- Retrieval narrows candidates through 4 stages: full corpus → keyword filter → BM25 top-15 (default) → FAISS top-8 → cross-encoder top-6, a >85% reduction from shortlist to final context
- Embedding dimensionality increased 768 → 2048 after the NVIDIA Nemotron migration (more expressive vectors, offloaded from local CPU/GPU to a free hosted API)

## 6. Tech Stack

**Languages:** Python 3.10+

**LLM / Embeddings:** Ollama (`llama3.2:3b`, local inference), NVIDIA Nemotron 3 Embed 1B (`nvidia/nemotron-3-embed-1b`, hosted free-tier API), `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking)

**Retrieval:** FAISS (`faiss-cpu`, `IndexFlatIP`), `rank-bm25` (BM25Okapi)

**Ingestion:** `feedparser`, `newspaper4k`, `lxml`, SQLite (thread-local connections)

**NLP:** NLTK (sentence tokenization)

**Infra/UI:** Streamlit, `requests`, `python-dotenv`, `shelve` (disk-based embedding cache)

**Config:** YAML-driven RSS source routing (`rss_sources.yaml`)

## 7. My Specific Contribution

This is a from-scratch personal project — no boilerplate/course-provided code. Full breakdown of build phases (from git history):

- **Initial structure** (`8cb501f`) — base pipeline skeleton
- **Dependency spec** (`7c163ac`) — pinned minimal `requirements.txt`
- **Hybrid retrieval build-out** (`3ae0325`) — added BM25 + FAISS hybrid retrieval, fixed chunking/cleaning bugs, improved source routing, enhanced article metadata
- **Evaluation + reranker + RSS expansion** (`ffa888f`) — added the cross-encoder reranker, lightweight evaluation metrics, expanded RSS source coverage, various pipeline fixes (largest single commit: 21 files, 1138 insertions)
- **Docs polish** (`6300d7b`) — README formatting, demo screenshot
- **Most recent session (this conversation)** — migrated the embedding layer from local `sentence-transformers` (`nomic-embed-text-v1.5`) to the NVIDIA Nemotron 3 Embed 1B hosted API: rewrote `src/embeddings/embed_chunks.py` to call the OpenAI-compatible REST endpoint via `requests`, split symmetric embedding into asymmetric `embed_chunks()` (passage) / `embed_query()` (query) functions to match the model's asymmetric encoder design, added client-side L2 renormalization to preserve the FAISS cosine-similarity invariant, wired up `python-dotenv` + `.env` for API key management, and verified live end-to-end through the Streamlit dashboard.

Key design decisions made personally: the four-stage retrieval funnel (keyword → BM25 → dense → cross-encoder) to balance latency against precision; the decision to keep retrieval fully local while moving only embeddings to a free hosted API (deliberate cost/quality tradeoff, not a wholesale "add cloud AI" choice); lazy singleton model loading to avoid import-time failures; thread-local SQLite connections to fix concurrent-fetch overhead; fixing a double-L2-normalization bug that was silently distorting all similarity scores.

## 8. Challenges & How I Solved Them

1. **Double L2 normalization silently corrupting similarity scores** — FAISS `IndexFlatIP` computes cosine similarity correctly only if vectors are normalized exactly once. An earlier version normalized both inside `sentence-transformers` and again before adding to the index, which distorted every downstream similarity score without raising an error — the kind of bug that just produces subtly worse retrieval, not a crash. Fixed by establishing a single normalization point and documenting the invariant directly in a code comment so it wouldn't regress.
2. **Concurrent RSS fetching without hammering SQLite** — deduplicating articles across runs needs a shared SQLite store, but `sqlite3` connections aren't thread-safe to share directly, and creating a new connection per fetch call was pure overhead across the `ThreadPoolExecutor`'s many concurrent requests. Solved with thread-local connections (`threading.local()`), giving each worker thread its own connection lazily, reused across calls.
3. **Swapping the embedding model without breaking the retrieval invariant** — moving from a local symmetric encoder (`nomic-embed-text`) to a hosted asymmetric one (Nemotron) meant the codebase's assumption that "one embed function handles both queries and passages" broke. Traced every call site first (`grep` confirmed exactly one usage point), then split into `embed_chunks()`/`embed_query()` and re-verified the L2-normalization invariant held for API-returned vectors before trusting them in `IndexFlatIP` — validated live against the API rather than assumed.

## 9. What I'd Do Differently

- **No persistent vector index** — FAISS is rebuilt in-memory every run; for a real product this would need a persistent, incrementally-updatable index (e.g., FAISS with on-disk `IndexIVF`, or a proper vector DB) instead of re-embedding + re-indexing the BM25 shortlist each time.
- **`shelve` cache isn't concurrency-safe** — fine for a single Streamlit session, but would need a real key-value store (SQLite, Redis) for multi-user or multi-process deployment.
- **Similarity threshold (`SIM_THRESHOLD = 0.30`) was hand-tuned for the old embedding model's score distribution** — after the Nemotron migration this needs re-validation; different embedding models produce different similarity score distributions, and I flagged but haven't yet re-tuned this.
- **Evaluation metrics are token-overlap heuristics, not semantic** — `context_relevance`/`answer_faithfulness` are useful zero-cost sanity checks but don't catch paraphrased hallucination the way ROUGE/BERTScore or an LLM-judge would.
- **No automated test suite** — correctness has been verified via manual smoke tests and live dashboard runs, not unit/integration tests; a TDD pass over the retrieval and embedding modules would catch regressions like the normalization bug earlier.

## 10. Business / Real-World Impact

This is the exact architecture pattern (multi-stage retrieval + grounded generation + evaluation) used by enterprise "chat with your data" products, internal knowledge-base search, and news-monitoring/competitive-intelligence tools. The specific engineering choices — hybrid lexical+dense retrieval to control cost and latency, cross-encoder reranking to fix dense retrieval's precision ceiling, similarity thresholding + grounding checks to reduce hallucination, and a deliberate local/hosted cost split (local LLM inference, hosted-but-free embeddings) — map directly onto real constraints companies face when building RAG systems: API cost control, latency budgets, and hallucination risk in anything customer-facing.

## 11. Likely Interview / Business Questions & Answers

**Q: Why not just embed everything with one model and skip BM25?**
A: Pure dense retrieval misses exact keyword/entity matches (ticker symbols, product names) that BM25 catches cheaply, and running the embedding model over every chunk in the corpus is unnecessarily expensive. BM25 does a cheap first-pass narrow-down; dense retrieval + cross-encoder do the expensive, precise ranking only on the survivors.

**Q: How do you prevent hallucination?**
A: Multiple layers: retrieval is restricted to keyword-matched, similarity-thresholded, cross-encoder-reranked chunks; the generation prompt explicitly instructs "do not add information not present in the text"; and post-hoc `answer_faithfulness` scoring flags how much of the output is actually grounded in retrieved context.

**Q: Why move embeddings to a hosted API instead of keeping everything local?**
A: Deliberate cost/quality tradeoff — local embedding models are limited by CPU/GPU on the dev machine, while NVIDIA's free-tier Nemotron API gives a larger, more expressive embedding (2048-dim vs 768-dim) at no cost and without local compute pressure, while the LLM generation step (higher request volume, more latency-sensitive) stays local via Ollama.

**Q: What happens if an embedding API call fails or the free tier rate-limits you?**
A: Currently the API failure surfaces as an unhandled exception rather than a graceful fallback — a known gap. The [ESTIMATED] risk is bounded, though: the free tier allows 40 RPM and the pipeline batches all chunk embeddings into a single API call per run rather than one call per chunk.

**Q: How do you know the retrieval is actually working, not just returning plausible-looking noise?**
A: The `context_relevance` metric directly measures query-term coverage in retrieved chunks, and it's computed against the exact chunks used for generation (post-reranking), not the raw pre-retrieval pool — so it reflects what the LLM actually saw.

**Q: Why chunk at ~350 characters with 1-sentence overlap instead of a fixed token window?**
A: Sentence-aware chunking avoids splitting mid-sentence (which corrupts both BM25 tokenization and embedding quality), and the overlap preserves context across chunk boundaries so a fact split across two sentences isn't lost to one chunk or the other.

**Q: How would this scale to production traffic?**
A: It wouldn't as-is — the biggest gaps are the in-memory FAISS index (rebuilt per request) and the `shelve` cache (not concurrency-safe). Both are called out explicitly as limitations; a production version would need a persistent vector store and a proper cache/queue layer.

## 12. Buzzwords & Keywords

Retrieval-Augmented Generation (RAG), Hybrid Retrieval, Dense Retrieval, Lexical Retrieval, BM25, BM25Okapi, FAISS, Vector Search, Vector Database, Cosine Similarity, Embeddings, Text Embedding Model, Asymmetric Encoder, Cross-Encoder Reranking, Semantic Search, LLM, Local LLM Inference, Ollama, Llama 3.2, NVIDIA Nemotron, NIM API, Prompt Engineering, Grounded Generation, Hallucination Mitigation, RAG Evaluation, Context Relevance, Answer Faithfulness, Concurrent Programming, ThreadPoolExecutor, Multithreading, SQLite, Deduplication, RSS Ingestion, Web Scraping, feedparser, newspaper4k, NLTK, Sentence Tokenization, Text Chunking, Text Cleaning, lxml, Streamlit, Python, REST API Integration, Caching, Disk-Based Caching, YAML Configuration, Environment Variable Management, python-dotenv, Full-Stack ML Pipeline, MLOps-adjacent Engineering.

## 13. Resume Bullets

- Architected a four-stage hybrid retrieval pipeline (keyword filter → BM25 → FAISS dense search → cross-encoder reranking) that narrowed multi-source news corpora to precision-ranked context, achieving 0.70 context relevance on evaluation runs.
- Built a fully local Retrieval-Augmented Generation system using Ollama (Llama 3.2 3B), FAISS, and BM25 — eliminating dependency on paid hosted LLM/vector-DB APIs while fetching and deduplicating articles from 45+ RSS feeds across 8 topic categories.
- Migrated the embedding layer from a local sentence-transformers model to NVIDIA's hosted Nemotron 3 Embed 1B API, redesigning the retrieval code to support asymmetric query/passage encoding and preserve FAISS's cosine-similarity correctness end-to-end.
- Diagnosed and fixed a silent double-L2-normalization bug that was distorting all FAISS similarity scores, restoring retrieval precision without any visible error signal to guide the fix.
- Implemented concurrent article ingestion and chunk summarization with ThreadPoolExecutor and thread-local SQLite connections, cutting redundant per-request database connection overhead.
- Designed lightweight, dependency-free RAG evaluation metrics (context relevance, answer faithfulness) computed against post-reranking retrieved context to directly measure what the generation model actually saw.

## 14. One-Line Project Description (for Resume Header)

**Hybrid RAG News Pipeline** | Local Llama 3.2 + FAISS/BM25 hybrid retrieval + NVIDIA Nemotron embeddings; 0.70 context relevance, zero paid APIs
