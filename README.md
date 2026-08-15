# Hybrid RAG News Summarization Pipeline

> A local-first Retrieval-Augmented Generation pipeline for topic-driven news summarization —
> local LLM inference, no external vector databases, embeddings via a free hosted API.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20llama3.2%3A3b-black?logo=ollama)
![NVIDIA](https://img.shields.io/badge/Embeddings-NVIDIA%20Nemotron%203-76B900?logo=nvidia&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Demo

![RAG News Pipeline Demo](assets/demo.png)

---

## Overview

This pipeline takes a topic string and produces a structured industry briefing by:

1. Routing to relevant RSS feeds based on topic keywords
2. Fetching full article content concurrently (not just RSS summaries)
3. Deduplicating articles across runs via a local SQLite store
4. Cleaning and chunking text with sentence-aware segmentation
5. Applying four-stage hybrid retrieval (keyword → BM25 → FAISS → cross-encoder)
6. Generating chunk-level summaries concurrently, then a final synthesis via Ollama
7. Evaluating output with lightweight RAG metrics

---

## Architecture

```
Topic Input
    │
    ▼
┌─────────────────────┐
│   Source Routing    │  keyword-based RSS feed selection (8 categories)
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│   Article Fetching  │  concurrent ThreadPoolExecutor · newspaper4k · SQLite dedup
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│   Text Cleaning     │  lxml HTML stripping · whitespace normalization
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  Sentence Chunking  │  350 chars · 1-sentence overlap
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  Keyword Pre-filter │  ≥ 2 topic keyword matches required
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│   BM25 Shortlist    │  stopword-filtered lexical ranking
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  FAISS Dense Search │  cosine similarity · IndexFlatIP · threshold 0.30
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  Cross-Encoder Rerank│  joint query-chunk scoring · top 6 chunks
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│   Chunk Summaries   │  parallel Ollama inference (max_workers=3)
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  Final Synthesis    │  Ollama industry briefing (~1 min read)
└────────┬────────────┘
         │
    ▼
┌─────────────────────┐
│  Evaluation Metrics │  context relevance · answer faithfulness
└─────────────────────┘
```

---

## Model Stack

| Role | Model | Notes |
|------|-------|-------|
| Embeddings | `nvidia/nemotron-3-embed-1b` | Hosted via NVIDIA's free-tier API, 2048-dim, asymmetric query/passage encoding |
| Dense Retrieval | FAISS `IndexFlatIP` | Vectors re-normalized client-side after the API call |
| Lexical Retrieval | `BM25Okapi` via rank-bm25 | English stopword removal applied |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Joint query-chunk scoring, lazy-loaded |
| Generation | `llama3.2:3b` via Ollama | Fully local inference |
| Deduplication | SQLite | Thread-local connections, `INSERT OR IGNORE` |

---

## Source Routing

The pipeline selects RSS feeds automatically based on topic classification:

| Topic Category | Example Keywords | Sources |
|----------------|-----------------|---------|
| 🤖 AI / ML | `llm`, `openai`, `neural network` | The Verge, TechCrunch, MIT Tech Review, Ars Technica, VentureBeat, Wired |
| 🔧 Hardware | `gpu`, `chip`, `nvidia`, `semiconductor` | TechPowerUp, Tom's Hardware, Ars Technica, EE Times |
| 💼 Business | `earnings`, `ipo`, `revenue`, `funding` | TechCrunch, Reuters, BBC Business, Bloomberg, CNBC |
| 🏛️ Government | `gdpr`, `eu`, `regulation`, `congress` | Euractiv, Politico, BBC Politics, EDPB, EC, FTC, NIST |
| 🔒 Cybersecurity | `hack`, `breach`, `ransomware`, `cve` | Krebs on Security, The Hacker News, Bleeping Computer, CISA, Dark Reading |
| 🔬 Science | `quantum`, `nasa`, `climate`, `genetics` | NASA, Nature, New Scientist, Phys.org, Science Daily |
| ₿ Crypto | `bitcoin`, `blockchain`, `defi`, `nft` | CoinDesk, CoinTelegraph, The Block, Decrypt |
| 🏥 Health | `pharma`, `fda`, `vaccine`, `clinical trial` | STAT News, Fierce Healthcare, MedCity News, Reuters Health |
| 🌐 General | *(fallback)* | BBC News, TechCrunch, Reuters, AP News |

Controlled routing prevents cross-domain noise (e.g. gaming articles appearing in regulatory summaries).

---

## Project Structure

```
RAG Pipeline/
│
├── app.py                         # Streamlit UI
├── run_summarizer.py              # CLI entry point
├── requirements.txt
│
└── src/
    │
    ├── ingestion/
    │   ├── fetch_news.py          # feedparser + newspaper4k · concurrent ThreadPoolExecutor
    │   ├── source_selector.py     # keyword-based RSS routing
    │   ├── article_store.py       # SQLite deduplication across pipeline runs
    │   └── rss_sources.yaml       # RSS feed URLs by category
    │
    ├── preprocessing/
    │   ├── clean_text.py          # lxml HTML stripping · whitespace normalization
    │   └── chunk_text.py          # sentence-aware overlapping chunks (350 chars, 1 overlap)
    │
    ├── embeddings/
    │   └── embed_chunks.py        # NVIDIA Nemotron 3 Embed 1B API · shelve cache · asymmetric query/passage encoding
    │
    ├── retrieval/
    │   ├── keyword_filter.py      # topic keyword pre-filter (≥ 2 matches)
    │   ├── bm25_store.py          # BM25Okapi with stopword removal
    │   ├── vector_store.py        # FAISS IndexFlatIP (cosine similarity)
    │   └── reranker.py            # cross-encoder re-ranking · lazy model load
    │
    ├── generation/
    │   ├── summarize_news.py      # two-stage: concurrent chunk summaries + synthesis
    │   └── generate_answer.py     # single Q&A answer generation
    │
    └── evaluation/
        └── evaluate.py            # context_relevance + answer_faithfulness metrics
```

---

## Hybrid Retrieval Strategy

The pipeline uses four ranked layers to maximize precision while keeping latency low:

1. **Keyword Pre-filter** — Discards chunks with fewer than 2 topic keyword matches. Fast, zero-cost first pass.

2. **BM25 Shortlisting** — Lexical ranking with stopword-filtered tokenization. Narrows the candidate pool before expensive embedding.

3. **FAISS Dense Retrieval** — Semantic similarity via cosine distance on normalized embeddings, generated by NVIDIA's Nemotron 3 Embed 1B API (asymmetric: `input_type="passage"` for chunks, `input_type="query"` for the topic). A similarity threshold of `0.30` prevents weak matches from polluting the context window.

4. **Cross-Encoder Re-ranking** — Scores each `(query, chunk)` pair jointly for precise relevance ordering. Falls back to top FAISS results if dense similarity is weak across the board.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Ollama running locally with `llama3.2:3b` pulled:

```bash
ollama pull llama3.2:3b
```

Requires a free NVIDIA API key for embeddings — get one at [build.nvidia.com](https://build.nvidia.com/nvidia/nemotron-3-embed-1b), then create a `.env` file in the project root:

```
NVIDIA_API_KEY=nvapi-your-key-here
```

---

## Usage

**Streamlit UI:**
```bash
streamlit run app.py
```

**CLI:**
```bash
python run_summarizer.py
```

To change the topic, edit the `topic` variable in `run_summarizer.py` or use the text input in the UI.

---

## Evaluation Metrics

Two lightweight metrics are computed after each run — no external dependencies:

| Metric | Definition |
|--------|-----------|
| `context_relevance` | Fraction of query terms found in the retrieved chunks |
| `answer_faithfulness` | Fraction of answer words grounded in the retrieved context |

Both metrics are computed against the actual reranked chunks used for generation (not raw pre-retrieval chunks).

---

## Example Output

**Topic:** `NVIDIA GPU chip demand and AI data center semiconductor manufacturing competition`

| Metric | Value |
|--------|-------|
| Context Relevance | 0.70 |
| Answer Faithfulness | 0.548 |
| Chunks Retrieved | 6 |
| Articles Fetched | 49 |

> The AIB market is experiencing increased competition and supply chain pressure, particularly in the notebook laptop sector. Nvidia maintained its dominant position, gaining 1.6% market share in Q4 to end 2025 with a 94% share. A shortage of RAM — driven by a shift in production capacity from traditional DRAM to high-bandwidth memory (HBM) for data center AI accelerators — has resulted in price hikes and delayed product launches. Micron Technology has introduced a new 256GB SOCAMM2 LPDRAM module, considered the industry's highest capacity for AI data center infrastructure, co-designed with Nvidia 12 months prior.

---

## Optimizations

| Change | Impact |
|--------|--------|
| Fixed double L2 normalization in FAISS | Was silently distorting all similarity scores |
| Thread-local SQLite connections | Eliminated new connection overhead per concurrent fetch call |
| Single `ThreadPoolExecutor` across all feeds | Removed per-feed pool creation/destruction overhead |
| Concurrent Ollama chunk summarization | `max_workers=3` instead of sequential loop |
| Client-side embedding normalization | Guarantees FAISS's cosine-similarity invariant regardless of API normalization guarantees |
| BM25 stopword removal | Common words no longer dilute lexical match scores |
| `shelve` embedding cache | Previously computed embeddings reused across runs |

---

## Limitations

- No persistent vector index — FAISS runs in-memory per session
- Embedding cache uses `shelve` — not safe for concurrent multi-process access
- RSS scraping quality depends on source formatting and paywalls
- Hallucination control relies on similarity thresholding only
- No ROUGE / BERTScore evaluation
- Not designed for production scale

---

## Why This Project Exists

Built to understand RAG architecture from the ground up:

- Design and implement hybrid retrieval (BM25 + dense + cross-encoder)
- Learn vector indexing, normalization, and ranking tradeoffs
- Explore structured two-stage summarization
- Build a foundation for future scalable systems

**No OpenAI API. No hosted LLMs. No external vector databases. Generation runs fully local; embeddings use a free-tier hosted API.**
