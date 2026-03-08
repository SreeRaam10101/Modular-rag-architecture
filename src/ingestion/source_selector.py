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
        "generative",
        "chatgpt",
        "openai",
    ],

    "hardware": [
        "hardware",
        "chip",
        "gpu",
        "cpu",
        "semiconductor",
        "processor",
        "data center",
        "tsmc",
        "nvidia",
        "amd",
        "intel",
    ],

    "business": [
        "business",
        "market",
        "economy",
        "finance",
        "earnings",
        "stocks",
        "revenue",
        "valuation",
        "ipo",
        "investment",
        "acquisition",
        "merger",
        "competition",
        "antitrust",
        "lawsuit",
        "financial",
        "profit",
        "loss",
        "funding",
        "venture capital",
    ],

    "government": [
        "regulation",
        "law",
        "policy",
        "eu",
        "europe",
        "european union",
        "government",
        "compliance",
        "ban",
        "sanctions",
        "privacy",
        "gdpr",
        "ai act",
        "legislation",
        "parliament",
        "congress",
        "white house",
        "federal",
        "enforcement",
        "doj",
        "commission",
    ],

    "cybersecurity": [
        "hack",
        "hacked",
        "breach",
        "ransomware",
        "vulnerability",
        "cybersecurity",
        "malware",
        "zero-day",
        "zero day",
        "cve",
        "exploit",
        "phishing",
        "data leak",
        "cyberattack",
        "infosec",
        "cisa",
    ],

    "crypto": [
        "bitcoin",
        "crypto",
        "cryptocurrency",
        "blockchain",
        "ethereum",
        "defi",
        "web3",
        "nft",
        "stablecoin",
        "altcoin",
        "token",
        "coinbase",
        "binance",
    ],

    "science": [
        "research",
        "quantum",
        "space",
        "nasa",
        "climate",
        "energy",
        "biology",
        "physics",
        "astronomy",
        "genetics",
        "neuroscience",
        "particle",
        "laboratory",
        "scientific",
    ],

    "health": [
        "health",
        "biotech",
        "pharma",
        "pharmaceutical",
        "drug",
        "fda",
        "clinical trial",
        "medical",
        "hospital",
        "cancer",
        "vaccine",
        "disease",
        "therapy",
        "patient",
    ],
}


def select_sources(topic: str) -> List[str]:
    """
    Select RSS feeds based on topic text.
    Controlled routing to prevent noisy multi-domain mixing.
    """

    if not topic:
        return NEWS_SOURCES.get("general", [])

    topic_lower = topic.lower()

    # Priority order: most specific / least ambiguous first

    if any(word in topic_lower for word in ["gdpr", "ai act", "regulation", "privacy", "enforcement", "europe", "eu", "congress", "parliament", "legislation"]):
        print("Routing to: government feeds")
        return NEWS_SOURCES.get("government", [])

    if any(word in topic_lower for word in ["hack", "breach", "ransomware", "vulnerability", "cybersecurity", "malware", "zero-day", "zero day", "cve", "exploit", "phishing", "cyberattack"]):
        print("Routing to: cybersecurity feeds")
        return NEWS_SOURCES.get("cybersecurity", [])

    if any(word in topic_lower for word in ["bitcoin", "crypto", "cryptocurrency", "blockchain", "ethereum", "defi", "web3", "nft", "stablecoin"]):
        print("Routing to: crypto feeds")
        return NEWS_SOURCES.get("crypto", [])

    if any(word in topic_lower for word in ["health", "biotech", "pharma", "fda", "clinical trial", "medical", "hospital", "vaccine", "disease", "therapy"]):
        print("Routing to: health feeds")
        return NEWS_SOURCES.get("health", [])

    if any(word in topic_lower for word in ["quantum", "space", "nasa", "climate", "astronomy", "genetics", "neuroscience", "particle", "scientific research"]):
        print("Routing to: science feeds")
        return NEWS_SOURCES.get("science", [])

    if any(word in topic_lower for word in ["earnings", "ipo", "stock", "valuation", "revenue", "market", "investment", "acquisition", "merger", "funding"]):
        print("Routing to: business feeds")
        return NEWS_SOURCES.get("business", [])

    if any(word in topic_lower for word in ["chip", "gpu", "semiconductor", "nvidia", "amd", "intel", "cpu", "tsmc"]):
        print("Routing to: hardware feeds")
        return NEWS_SOURCES.get("hardware", [])

    if any(word in topic_lower for word in ["ai", "artificial intelligence", "machine learning", "llm", "openai", "generative"]):
        print("Routing to: ai feeds")
        return NEWS_SOURCES.get("ai", [])

    # Fallback
    print("Routing to: general feeds")
    return NEWS_SOURCES.get("general", [])