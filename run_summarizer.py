print("run_summarizer.py started")

from src.ingestion.fetch_news import fetch_news
from src.preprocessing.clean_text import clean_text
from src.preprocessing.chunk_text import chunk_text
from src.generation.summarize_news import summarize_news
from src.ingestion.source_selector import select_sources



#rss_urls = select_sources(topic)
#articles = fetch_news(rss_urls)

print("=== PIPELINE START ===")



topic = "Intel AMD Nvidia AI chips semiconductor competition manufacturing"

print("Selecting sources...")
rss_urls = select_sources(topic)
print("Selected feeds:", rss_urls)

print("\nFetching articles...")
articles = fetch_news(rss_urls)
print("Number of articles fetched:", len(articles))
print("Selected feeds:", rss_urls)

print("\nCleaning and chunking...")
all_chunks = []


for i,article in enumerate(articles):
    cleaned = clean_text(article.get("raw_text", ""))
     # Debug: check cleaned length
    print(f"Article {i+1} cleaned length:", len(cleaned))

    chunks = chunk_text(cleaned)

    # Debug: check chunks created per article
    print(f"Article {i+1} chunks:", len(chunks))

    all_chunks.extend(chunks)

all_chunks = [c for c in all_chunks if len(c) > 400]

print("Total chunks created:", len(all_chunks))

print("Total articles fetched:", len(articles))

if not all_chunks:
    print("No chunks available. Stopping.")
    exit()

print("\nGenerating summary...")
summary = summarize_news(topic, all_chunks)

print("\n=== FINAL SUMMARY ===\n")
print(summary)
print("\nSummary length (characters):", len(summary))
print("\n=== PIPELINE END ===")