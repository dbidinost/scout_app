"""
Product Hunt + TechCrunch connectors that return normalized `scraped_docs`
Each scraped_doc has shape:
{
  "doc_id": "...",        # slugified id (safe)
  "type": "producthunt"|'techcrunch'|'page'|'jobs'|'press'|'blog',
  "url": "...",
  "date": "2025-08-01T12:00:00Z" or original string,
  "text": "cleaned text snippet (title + summary + optional page snippet)"
}
"""
from typing import List, Dict, Any, Optional
import feedparser
import requests
from bs4 import BeautifulSoup
from slugify import slugify
from dateutil import parser as dateparser
from datetime import datetime
import logging
import time

logger = logging.getLogger("connectors")
logger.setLevel(logging.INFO)

USER_AGENT = "Aim4Next/Scout/1.0 (+mailto:denis.bidinost@nekko.co.uk)"

# --------- Helpers ---------
def _clean_html_to_text(html: str) -> str:
    """Strip HTML and collapse whitespace."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    # remove script/style
    for s in soup(["script", "style", "noscript"]):
        s.extract()
    text = soup.get_text(separator=" ", strip=True)
    # collapse whitespace
    text = " ".join(text.split())
    return text

def _slug_from_url(u: str, prefix: str = "") -> str:
    base = (u or "")[:200]
    s = slugify(base)
    if prefix:
        return f"{prefix}-{s}"[:100]
    return s[:100]

def _to_iso_date(d: Optional[str]) -> str:
    """Try to parse many date formats to ISO; fallback to raw str or empty."""
    if not d:
        return ""
    try:
        dt = dateparser.parse(d)
        # return ISO date
        return dt.isoformat()
    except Exception:
        return str(d)

def _fetch_page_text(url: str, timeout: int = 6) -> Optional[str]:
    """Fetch page and return short cleaned text (best-effort)."""
    try:
        headers = {"User-Agent": USER_AGENT}
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return _clean_html_to_text(resp.text)[:3200]
    except Exception as e:
        logger.debug("Failed to fetch page %s: %s", url, e)
        return None

# --------- Normalizer for RSS feed entries ---------
def rss_feed_to_scraped_docs(entries: List[Dict[str, Any]], source_tag: str,
                             enrich_page: bool = False, max_page_fetch_per_feed: int = 5
                             ) -> List[Dict[str, Any]]:
    """
    Turn feedparser entries into a list of scraped_doc dicts.
    entries: feedparser.parse(...).entries
    source_tag: small string to indicate origin (e.g. 'producthunt', 'techcrunch')
    enrich_page: if True, attempt to fetch the article page to get a longer snippet
    """
    docs = []
    page_fetch_count = 0
    for e in entries:
        # normalize fields
        title = e.get("title", "") or e.get("name", "") or ""
        link = e.get("link", "") or e.get("url", "") or ""
        published = e.get("published") or e.get("updated") or e.get("pubDate") or ""
        # summary sometimes contains HTML
        summary = e.get("summary", "") or e.get("description", "") or ""
        # build text (title + summary)
        text_parts = []
        if title:
            text_parts.append(title)
        if summary:
            text_parts.append(_clean_html_to_text(summary))
        page_text = None
        if enrich_page and page_fetch_count < max_page_fetch_per_feed and link:
            page_text = _fetch_page_text(link)
            if page_text:
                page_fetch_count += 1
                text_parts.append(page_text[:2000])  # limit per doc
        text_blob = "\n\n".join([p for p in text_parts if p])
        doc = {
            "doc_id": _slug_from_url(link, prefix=source_tag),
            "type": source_tag,
            "url": link,
            "date": _to_iso_date(published),
            "text": text_blob
        }
        docs.append(doc)
    return docs

# --------- Product Hunt connector (RSS) ---------
def fetch_producthunt_rss(feed_url: str = "https://www.producthunt.com/feed",
                          max_items: int = 20,
                          enrich_page: bool = False) -> List[Dict[str, Any]]:
    """
    Fetch Product Hunt RSS and return normalized scraped_docs
    """
    try:
        parsed = feedparser.parse(feed_url)
    except Exception as e:
        logger.warning("Product Hunt feed parse failed: %s", e)
        return []
    entries = parsed.entries[:max_items] if getattr(parsed, "entries", None) else []
    return rss_feed_to_scraped_docs(entries, source_tag="producthunt", enrich_page=enrich_page)

# --------- TechCrunch connector (RSS) ---------
def fetch_techcrunch_rss(feed_url: str = "https://techcrunch.com/feed/",
                          max_items: int = 20,
                          enrich_page: bool = False) -> List[Dict[str, Any]]:
    """
    Fetch TechCrunch RSS and return normalized scraped_docs
    """
    try:
        parsed = feedparser.parse(feed_url)
    except Exception as e:
        logger.warning("TechCrunch feed parse failed: %s", e)
        return []
    entries = parsed.entries[:max_items] if getattr(parsed, "entries", None) else []
    return rss_feed_to_scraped_docs(entries, source_tag="techcrunch", enrich_page=enrich_page)

# --------- Example: attach docs to a company entity ---------
def attach_docs_to_company(company: Dict[str, Any], docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Append scraped_docs to company dict (ensures scraped_docs exists),
    and update tagline if missing.
    """
    company.setdefault("scraped_docs", [])
    company["scraped_docs"].extend(docs)
    # if no tagline, take first doc title/snippet
    if not company.get("tagline") and docs:
        # choose the first doc text's first 160 chars
        t = docs[0].get("text", "")
        company["tagline"] = (t[:160] + "...") if len(t) > 160 else t
    return company

# --------- Usage example (run as script) ---------
if __name__ == "__main__":
    # Minimal demo: fetch producthunt + techcrunch docs and print their counts
    ph_docs = fetch_producthunt_rss(max_items=10, enrich_page=False)
    tc_docs = fetch_techcrunch_rss(max_items=10, enrich_page=False)
    print(f"Product Hunt docs: {len(ph_docs)}")
    print(f"TechCrunch docs: {len(tc_docs)}")
    # Example company
    company_example = {
        "company_id": "acme-001",
        "name": "Acme Robotics",
        "tagline": "",
        "website": "https://acme.example.com",
        "sectors": ["robotics"],
        "stage": "seed",
        "ticket_min": 100000,
        "ticket_max": 1000000,
        "location": "UK"
    }
    # attach docs and show a sample
    attach_docs_to_company(company_example, ph_docs[:2] + tc_docs[:2])
    import json
    print(json.dumps(company_example, indent=2, ensure_ascii=False))
