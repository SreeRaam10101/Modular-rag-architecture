import feedparser
from datetime import datetime, timezone
from typing import List, Dict, Optional
from newspaper import Article
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.ingestion.article_store import has_article, mark_seen


def extract_full_article(url: str) -> str:
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text.strip()
    except Exception:
        return ""


def _process_entry(
    entry: Dict,
    source_name: str,
    source_category: str
) -> Optional[Dict]:
    title = entry.get("title", "").strip()
    link = entry.get("link", "").strip()

    if not link:
        return None

    article_id = entry.get("id") or entry.get("guid") or link

    if has_article(article_id):
        print(f"Skipping already-seen: {title[:60]}")
        return None

    published_at = entry.get("published") or entry.get("updated") or None

    raw_text = extract_full_article(link)
    if not raw_text or len(raw_text) < 500:
        return None

    fetched_at = datetime.now(timezone.utc).isoformat()
    mark_seen(article_id, fetched_at)

    print("Extracted length:", len(raw_text))
    return {
        "id": article_id,
        "title": title,
        "source": source_name,
        "category": source_category,
        "published_at": published_at,
        "url": link,
        "raw_text": raw_text,
        "fetched_at": fetched_at,
    }


def fetch_news(rss_urls: List[str], max_workers: int = 8) -> List[Dict]:
    """
    Fetch articles from RSS feeds concurrently.
    Skips articles already seen in previous runs via SQLite deduplication.
    Uses a single thread pool across all feeds for efficiency.
    """
    articles: List[Dict] = []
    futures = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for url in rss_urls:
            feed = feedparser.parse(url)
            source_name = feed.feed.get("title", "").strip()
            source_category = feed.feed.get("category", "") or source_name

            if not hasattr(feed, "entries"):
                continue

            for entry in feed.entries[:20]:
                fut = executor.submit(_process_entry, entry, source_name, source_category)
                futures[fut] = entry

        for future in as_completed(futures):
            result = future.result()
            if result:
                articles.append(result)

    return articles