#from respectful_listing_scraper import scrape_listing_page, build_companies_from_docs
# respectful_listing_scraper.py is included in this same file
import requests
import time
import logging
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Any, Optional
import urllib.robotparser
from slugify import slugify
from scout_func import compute_score, _combine_prev_investments

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Polite default headers (include contact email)
USER_AGENT = "ScoutBot/1.0 (+mailto:you@example.com)"
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}

# Optional: set up requests-cache for development to avoid hammering site
# pip install requests-cache
try:
    import requests_cache
    requests_cache_installed = True
except Exception:
    requests_cache_installed = False


def check_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    """Return True if allowed to fetch URL per robots.txt (conservative)."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        # If robots.txt cannot be fetched, be conservative: allow but log warning
        logger.warning("Could not read robots.txt at %s; proceed cautiously.", robots_url)
        return True

# USING requests: 
#
# def safe_get(url: str, session: Optional[requests.Session] = None, timeout: int = 10) -> Optional[requests.Response]:
#     """HTTP GET with simple backoff and headers."""
#     s = session or requests.Session()
#     s.headers.update(HEADERS)
#     backoff = 1.0
#     for attempt in range(4):
#         try:
#             r = s.get(url, timeout=timeout)
#             r.raise_for_status()
#             return r
#         except requests.HTTPError as e:
#             logger.warning("HTTP error fetching %s: %s", url, e)
#             if 500 <= getattr(e.response, "status_code", 500) < 600:
#                 time.sleep(backoff)
#                 backoff *= 2
#                 continue
#             return None
#         except Exception as e:
#             logger.debug("Connection error fetching %s: %s", url, e)
#             time.sleep(backoff)
#             backoff *= 2
#     return None
###########
# Using httpx:
import httpx
import time
import logging
from typing import Optional


HEADERS = {"User-Agent": "ScoutBot/1.0 (+mailto:you@example.com)"}

def safe_get_sync(url: str, client: Optional[httpx.Client] = None, timeout: int = 10) -> Optional[httpx.Response]:
    """Sync HTTP GET with simple backoff using httpx.Client."""
    c = client or httpx.Client(headers=HEADERS, timeout=timeout)
    backoff = 1.0
    for attempt in range(4):
        try:
            resp = c.get(url)
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as e:
            status = e.response.status_code if e.response is not None else None
            logger.warning("HTTP status error fetching %s: %s", url, status)
            if status and 500 <= status < 600:
                time.sleep(backoff)
                backoff *= 2
                continue
            return None
        except httpx.RequestError as e:
            logger.debug("Request error fetching %s: %s", url, e)
            time.sleep(backoff)
            backoff *= 2
    return None

def extract_text(html: str, max_len: int = 2000) -> str:
    """Strip HTML and return a compact text snippet."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for s in soup(["script", "style", "noscript"]):
        s.extract()
    text = soup.get_text(separator=" ", strip=True)
    text = " ".join(text.split())
    return text[:max_len]


def scrape_listing_page(
    listing_url: str,
    listing_selectors: Dict[str, str],
    max_items: int = 25,
    fetch_company_page: bool = True,
    rate_limit_seconds: float = 1.0,
    use_cache: bool = False
) -> List[Dict[str, Any]]:
    """
    Generic scraper for a listing page.

    listing_selectors: mapping of CSS selectors for the target site:
      {
        "entry": ".campaign-card",           # selector for each listing entry
        "title": ".campaign-title",         # relative selector within entry
        "link": "a.campaign-link",          # relative selector within entry (href)
        "summary": ".campaign-summary",     # optional
        "date": ".campaign-date",           # optional
        "amount": ".campaign-amount"        # optional
      }

    Returns a list of scraped_doc-style dicts (doc_id,type,url,date,text).
    """

    if use_cache and requests_cache_installed:
        requests_cache.install_cache("scraper_cache", expire_after=3600)

    if not check_robots(listing_url):
        logger.warning("robots.txt disallows scraping of %s -- aborting.", listing_url)
        return []

    # resp = safe_get(listing_url)

    # one-off client (context manager ensures it closes)
    with httpx.Client(headers={"User-Agent": "ScoutBot/1.0 (+mailto:you@example.com)"}, timeout=10.0) as client:
        resp = safe_get_sync(listing_url, client=client, timeout=10)
        if resp is not None:
            html = resp.text
            print("fetched length:", len(html))
        else:
            print("fetch failed or returned non-2xx")

    soup = BeautifulSoup(resp.text, "html.parser")
    entries = soup.select(listing_selectors["entry"])[:max_items]
    docs: List[Dict[str, Any]] = []

    session = requests.Session()
    session.headers.update(HEADERS)

    for i, ent in enumerate(entries):
        # Extract link
        link_tag = ent.select_one(listing_selectors["link"])
        if not link_tag:
            continue
        href = link_tag.get("href")
        if not href:
            continue
        company_url = urljoin(listing_url, href)

        title = ent.select_one(listing_selectors.get("title")).get_text(strip=True) if ent.select_one(listing_selectors.get("title")) else ""
        summary = ent.select_one(listing_selectors.get("summary")).get_text(" ", strip=True) if listing_selectors.get("summary") and ent.select_one(listing_selectors.get("summary")) else ""

        snippet = " - ".join([p for p in [title, summary] if p])

        # Optionally fetch company/campaign page for richer snippet
        page_text = ""
        if fetch_company_page and check_robots(company_url):
            time.sleep(rate_limit_seconds)  # be polite before fetching company page
            #r = safe_get(company_url, session=session)
            with httpx.Client(headers={"User-Agent": "ScoutBot/1.0 (+mailto:you@example.com)"}, timeout=10.0) as client:
                r = safe_get_sync(company_url, client=client, timeout=10)
                if r is not None:
                    html = r.text
                else:
                    # handle failure
                    html = None
            if r:
                page_text = extract_text(r.text, max_len=3000)

        # create doc
        doc = {
            "doc_id": slugify(company_url)[:120],
            "type": "campaign",   # you can set 'crowdfund' or the platform name
            "url": company_url,
            "date": None,        # try to fill if you can extract a date element
            "text": (snippet + "\n\n" + page_text).strip()
        }

        # attempt to extract date/amount if selectors provided (best-effort)
        if listing_selectors.get("date") and ent.select_one(listing_selectors["date"]):
            doc["date"] = ent.select_one(listing_selectors["date"]).get_text(strip=True)
        elif page_text:
            # naive attempt: look for year patterns or "closing" term
            doc["date"] = None

        if listing_selectors.get("amount") and ent.select_one(listing_selectors["amount"]):
            doc["amount"] = ent.select_one(listing_selectors["amount"]).get_text(strip=True)

        docs.append(doc)
        # polite pause between listing entries (avoid many rapid requests)
        time.sleep(rate_limit_seconds)

    return docs


def build_companies_from_docs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Turn scraped docs into company dicts matching mock_scout shape.
    We dedupe by domain and set scraped_docs list.
    """
    companies = {}
    for d in docs:
        domain = urlparse(d["url"]).netloc.lower() or d["doc_id"]
        key = domain
        if key not in companies:
            companies[key] = {
                "company_id": slugify(key)[:64],
                "name": d.get("title") or domain,
                "tagline": (d.get("text") or "")[:200],
                "website": f"https://{domain}" if domain else d["url"],
                "sectors": [],
                "stage": None,
                "ticket_min": None,
                "ticket_max": None,
                "location": None,
                "scraped_docs": []
            }
        companies[key]["scraped_docs"].append(d)
    return list(companies.values())


# --- Example usage -- fill selectors by inspecting the site with devtools ---
SEEDRS_SELECTORS_EXAMPLE = {
    "entry": ".campaign-card",        # <-- change to the real selector
    "title": ".campaign-title",      # <-- change to the real selector
    "link": "a.campaign-link",       # <-- change to the real selector
    "summary": ".campaign-summary",
    "date": ".campaign-closing-date",
    "amount": ".campaign-target"
}


## 
# MAIN SCOUT FUNCTION
##
def scout_crowdfund(profile, prev_investments, listing_url, selectors):
    docs = scrape_listing_page(listing_url, selectors, max_items=30, fetch_company_page=True, rate_limit_seconds=1.0)
    companies = build_companies_from_docs(docs)
    # compute prev blob as your app does
    #prev_blob = build_prev_text(prev_investments)   # or combine prev_investments
    results = []
    for c in companies:
        score_obj = compute_score(c, profile, prev_investments)
        row = {
            'company_id': c['company_id'],
            'name': c['name'],
            'tagline': c['tagline'],
            'website': c['website'],
            'total_score': score_obj.get('total'),
            'hard_excluded': score_obj.get('hard_excluded', False),
            'components': score_obj.get('components', {})
        }
        results.append((row, c))
    # sort as your UI expects
    return sorted(results, key=lambda x: x[0].get('total_score') or 0, reverse=True)
