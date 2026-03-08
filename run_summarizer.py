from src.ingestion.fetch_news import fetch_news
from src.preprocessing.clean_text import clean_text
from src.preprocessing.chunk_text import chunk_text
from src.generation.summarize_news import summarize_news
from src.ingestion.source_selector import select_sources


print("=== PIPELINE START ===")

# --------------------------------------------------
# Define Topic
# --------------------------------------------------

topic = "Stock market earnings reports and revenue growth in major tech companies"

print("Selecting sources...")
rss_urls = select_sources(topic)
print("Selected feeds:", rss_urls)

# --------------------------------------------------
# Fetch Articles
# --------------------------------------------------

print("\nFetching articles...")
articles = fetch_news(rss_urls)
print("Number of articles fetched:", len(articles))

# --------------------------------------------------
# Clean + Chunk
# --------------------------------------------------

print("\nCleaning and chunking...")
all_chunks = []

for i, article in enumerate(articles):
    cleaned = clean_text(article["raw_text"])
    print(f"Article {i+1} cleaned length:", len(cleaned))

    chunks = chunk_text(cleaned)
    print(f"Article {i+1} chunks:", len(chunks))

    all_chunks.extend(chunks)

# Remove extremely short fragments only
all_chunks = [c for c in all_chunks if len(c) > 150]

print("\nTotal chunks created:", len(all_chunks))
print("Total articles fetched:", len(articles))

if not all_chunks:
    print("No chunks available. Stopping.")
    exit()

# --------------------------------------------------
# Generate Summary
# --------------------------------------------------

print("\nGenerating summary...")
summary, _ = summarize_news(topic, all_chunks)

if "No sufficiently relevant" in summary:
    print("\nNo strong relevant content found in selected feeds.")

print("\n=== FINAL SUMMARY ===\n")
print(summary)
print("\nSummary length (characters):", len(summary))

print("\n=== PIPELINE END ===")
