import sqlite3
import os
import threading

DB_PATH = os.path.join(os.path.dirname(__file__), "../../.articles.db")

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn"):
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS seen_articles (
                article_id TEXT PRIMARY KEY,
                fetched_at TEXT
            )
        """)
        conn.commit()
        _local.conn = conn
    return _local.conn


def has_article(article_id: str) -> bool:
    conn = _get_conn()
    row = conn.execute(
        "SELECT 1 FROM seen_articles WHERE article_id = ?", (article_id,)
    ).fetchone()
    return row is not None


def mark_seen(article_id: str, fetched_at: str) -> None:
    conn = _get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO seen_articles (article_id, fetched_at) VALUES (?, ?)",
        (article_id, fetched_at)
    )
    conn.commit()
