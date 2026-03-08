import streamlit as st

from src.ingestion.fetch_news import fetch_news
from src.ingestion.source_selector import select_sources
from src.preprocessing.clean_text import clean_text
from src.preprocessing.chunk_text import chunk_text
from src.generation.summarize_news import summarize_news
from src.evaluation.evaluate import evaluate

st.set_page_config(page_title="RAG News Pipeline", layout="wide")
st.title("RAG News Summarizer")
st.caption("Local pipeline — Ollama + FAISS + BM25 + Cross-encoder")

topic = st.text_input(
    "Topic",
    placeholder="e.g. AI chip manufacturing and semiconductor competition"
)

col_run, col_k = st.columns([3, 1])
with col_k:
    top_k = st.slider("BM25 top-k", min_value=5, max_value=30, value=15)

run = col_run.button("Run Pipeline", disabled=not topic.strip(), use_container_width=True)

if run:
    with st.status("Running pipeline...", expanded=True) as status:

        st.write("Selecting sources...")
        rss_urls = select_sources(topic)
        st.write(f"Selected {len(rss_urls)} feed(s): `{'`, `'.join(rss_urls)}`")

        st.write("Fetching articles (concurrent)...")
        articles = fetch_news(rss_urls)
        st.write(f"Fetched {len(articles)} article(s)")

        if not articles:
            status.update(label="No articles found", state="error")
            st.stop()

        st.write("Cleaning and chunking...")
        all_chunks = []
        for article in articles:
            cleaned = clean_text(article["raw_text"])
            chunks = chunk_text(cleaned)
            all_chunks.extend(chunks)

        all_chunks = [c for c in all_chunks if len(c) > 150]
        st.write(f"Created {len(all_chunks)} chunk(s)")

        if not all_chunks:
            status.update(label="No content to process", state="error")
            st.stop()

        st.write("Generating summary (BM25 → FAISS → cross-encoder → Ollama)...")
        summary, retrieved_chunks = summarize_news(topic, all_chunks, top_k=top_k)

        metrics = evaluate(topic, retrieved_chunks, summary)
        status.update(label="Done", state="complete", expanded=False)

    # --- Results layout ---
    left, right = st.columns([2, 1])

    with left:
        st.subheader("Summary")
        st.markdown(summary)

    with right:
        st.subheader("Pipeline Metrics")
        st.metric("Context Relevance", metrics["context_relevance"],
                  help="Fraction of query terms found in retrieved chunks")
        st.metric("Answer Faithfulness", metrics["answer_faithfulness"],
                  help="Fraction of answer words grounded in retrieved context")
        st.metric("Chunks Retrieved", metrics["chunks_retrieved"])
        st.metric("Articles Fetched", len(articles))

    with st.expander("Fetched Articles"):
        for a in articles:
            st.markdown(f"**{a['title']}** — *{a['source']}*  \n{a['url']}")

    with st.expander("Raw Chunks (first 10)"):
        for i, chunk in enumerate(all_chunks[:10]):
            st.markdown(f"**Chunk {i+1}**")
            st.text(chunk)
