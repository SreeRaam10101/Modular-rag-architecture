#Take raw text from RSS (raw_text)
#Return cleaned plain text
#Preserve meaning
#Be deterministic (same input → same output)

from lxml import html
import html as html_lib
import re

def clean_text(text: str) -> str:
    if not text:
        return ""
    
    try:
        doc = html.fromstring(text)
        text = doc.text_content()
    except Exception:
        return ""
    
    text = html_lib.unescape(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove low-quality meta/report style content
    if "The report" in text or "News Highlights" in text:
        return ""

    return text.strip()


