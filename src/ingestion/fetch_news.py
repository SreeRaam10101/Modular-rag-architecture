import feedparser
from datetime import datetime
from typing import List,Dict
from newspaper import Article
import time


def extract_full_article(url: str) -> str:
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except Exception:
        return ""



def fetch_news(rss_urls: List[str]) -> List[Dict]:
    articles: List[Dict] = []

    for url in rss_urls:
        feed = feedparser.parse(url)
        source = feed.feed.get("title", "")

        if not hasattr(feed, "entries"):
            continue

        for entry in feed.entries[:20]:
            title = entry.get("title", "")
            link = entry.get("link", "")
            published_at = (
                entry.get("published") or
                entry.get("updated") or
                None
            )
            article_id = entry.get("id") or entry.get("guid") or link

            # 🔹 Full article extraction instead of RSS summary
            raw_text = extract_full_article(link)

            if not raw_text:
                continue

            time.sleep(0.5)

            article = {
                "id": article_id,
                "title": title,
                "source": source,
                "published_at": published_at,
                "url": link,
                "raw_text": raw_text,
                "fetched_at": datetime.utcnow().isoformat()
            }

            articles.append(article)

    return articles