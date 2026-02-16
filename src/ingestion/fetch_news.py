import feedparser
from datetime import datetime
from typing import List, Dict
from newspaper import Article
import time


def extract_full_article(url: str) -> str:
    """
    Extract full article text using newspaper3k.
    Returns empty string if extraction fails.
    """
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text.strip()
    except Exception:
        return ""


def fetch_news(rss_urls: List[str]) -> List[Dict]:
    """
    Fetch articles from RSS feeds and extract full content.

    Returns structured article objects containing:
        - id
        - title
        - source
        - category
        - published_at
        - url
        - raw_text
        - fetched_at
    """

    articles: List[Dict] = []

    for url in rss_urls:
        feed = feedparser.parse(url)

        source_name = feed.feed.get("title", "").strip()
        source_category = feed.feed.get("category", "") or source_name

        if not hasattr(feed, "entries"):
            continue

        for entry in feed.entries[:20]:

            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()

            if not link:
                continue

            published_at = (
                entry.get("published")
                or entry.get("updated")
                or None
            )

            article_id = (
                entry.get("id")
                or entry.get("guid")
                or link
            )

            # 🔹 Full article extraction
            raw_text = extract_full_article(link)

            if not raw_text or len(raw_text) < 200:
                # Skip low-content pages
                continue

            # Light politeness delay
            time.sleep(0.5)

            article = {
                "id": article_id,
                "title": title,
                "source": source_name,
                "category": source_category,
                "published_at": published_at,
                "url": link,
                "raw_text": raw_text,
                "fetched_at": datetime.utcnow().isoformat()
            }

            print("Extracted length:", len(raw_text))
            articles.append(article)

    return articles