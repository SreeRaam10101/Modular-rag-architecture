from pathlib import Path
import yaml
from typing import List, Dict


# Get directory where this file lives
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "rss_sources.yaml"

def load_sources_from_yaml() -> Dict[str, List[str]]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"RSS config not found at {CONFIG_PATH}")

    with open(CONFIG_PATH, "r") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid YAML format for RSS sources.")

    return data

# Load once at import time
NEWS_SOURCES: Dict[str, List[str]] = load_sources_from_yaml()


TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "ai": [
        "ai",
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "llm",
        "neural network",
    ],
    "hardware": [
        "hardware",
        "chip",
        "gpu",
        "cpu",
        "semiconductor",
        "processor",
        "data center",
    ],
    "business": [
        "business",
        "market",
        "economy",
        "finance",
        "earnings",
        "stocks",
    ],
}


def select_sources(topic: str) -> List[str]:
    """
    Select RSS feeds based on topic text.
    """

    if not topic:
        return NEWS_SOURCES.get("general", [])

    topic_lower = topic.lower()
    selected_sources = set()

    for category, keywords in TOPIC_KEYWORDS.items():
        for keyword in keywords:
            if keyword in topic_lower:
                selected_sources.update(NEWS_SOURCES.get(category, []))
                break

    if not selected_sources:
        selected_sources.update(NEWS_SOURCES.get("general", []))

    return list(selected_sources)