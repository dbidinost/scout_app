# scout_mvp.py
import requests
import feedparser
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
from datetime import datetime
from slugify import slugify
from typing import List, Dict, Any, Optional
import re
import logging
from rich import print as rprint
from rich.pretty import pprint as pretty
import dateparser
from dateutil import tz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

### 
# Custom CSS for Streamlit app
#
###
def apply_custom_css():
    import streamlit as st
    st.markdown("""
    <style>
    /* Import modern fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* COMPREHENSIVE FIX for keyboard_double_arrow_right issue */
    
    /* Block Google Material Icons completely to prevent loading issues */
    @font-face {
        font-family: 'Material Icons';
        src: none !important;
    }
    
    @font-face {
        font-family: 'Material Icons Outlined';
        src: none !important;
    }
    
    @font-face {
        font-family: 'Material Symbols Outlined';
        src: none !important;
    }
    
    /* Hide all pseudo-elements that might contain problematic icons */
    *::before, *::after {
        font-family: 'Inter', monospace, sans-serif !important;
    }
    
    /* Override any Material Design icon classes */
    .material-icons,
    .material-icons-outlined,
    .material-symbols-outlined,
    .material-icons-round,
    .material-icons-sharp,
    .material-icons-two-tone {
        display: none !important;
        visibility: hidden !important;
        font-size: 0 !important;
        width: 0 !important;
        height: 0 !important;
    }
    
    /* Fix Streamlit specific elements */
    .stExpander > div:first-child::before {
        content: "▶" !important;
        font-family: monospace !important;
        font-size: 12px !important;
        color: #666 !important;
    }
    
    .stExpander[aria-expanded="true"] > div:first-child::before {
        content: "▼" !important;
    }
    
    /* Fix sidebar icons */
    .stSidebar *::before,
    .stSidebar *::after {
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Hide any elements containing keyboard_double_arrow text */
    *[class*="keyboard"],
    *[title*="keyboard"],
    *[aria-label*="keyboard"] {
        display: none !important;
    }
    
    /* Force clean text rendering across the app */
    .stApp,
    .stApp * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    
    /* Override Streamlit's default icon fonts */
    .css-1dp5vir,
    .css-1inwz65,
    .css-16txtl3,
    .css-1v0mbdj {
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Remove any content from problematic classes */
    [class*="double_arrow"]::before,
    [class*="double_arrow"]::after,
    [class*="keyboard"]::before,
    [class*="keyboard"]::after {
        content: none !important;
        display: none !important;
    }
    
    /* END comprehensive keyboard_double_arrow_right fix */
    
    /* Global font settings */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'Helvetica Neue', Arial, sans-serif;
    }
    
    /* Main app styling - increase top padding significantly */
    .main > div {
        padding-top: 4rem !important;  /* Increase from 4rem to 6rem */
        font-family: 'Inter', sans-serif;
        max-width: 1200px;
        margin: 0 auto;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    
    /* Main content container - also increase */
    .block-container {
        max-width: 1200px !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 4rem !important;  /* This is teh MOST important   */
    }
    
    /* Additional top spacing for the entire app */
    .stApp > div:first-child {
        padding-top: 1rem !important;
    }
    
    /* Header styling */
    .app-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        margin-top: 2rem;  /* Add back some margin-top */
        color: white;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        max-width: 1200px;
        margin-left: auto;
        margin-right: auto;
    }
    
    .app-title {
        font-family: 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    
    .app-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        font-weight: 400;
        opacity: 0.9;
        letter-spacing: 0.01em;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        padding: 1rem 0;
        border-bottom: 2px solid #e5e7eb;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 3rem;
        padding: 0 1.5rem;
        border-radius: 8px 8px 0 0;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.95rem;
        border: none;
        background-color: transparent;
        color: #6b7280;
        letter-spacing: 0.01em;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
        font-weight: 600;
    }
    
    /* Sidebar styling - ensure consistent padding */
    .css-1d391kg {
        background-color: #f8fafc;
        border-right: 1px solid #e5e7eb;
        font-family: 'Inter', sans-serif;
        padding-top: 1rem;
    }
    
    /* Remove default streamlit padding that might cause misalignment */
    .css-1y4p8pa {
        padding-top: 0rem !important;
    }
    
    /* Headers and text */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
    }
    
    p, div, span, label {
        font-family: 'Inter', sans-serif !important;
        font-weight: 400 !important;
    }
    
    /* Cards and containers */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        font-family: 'Inter', sans-serif;
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        border: none;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.875rem;
        transition: all 0.2s ease;
        letter-spacing: 0.01em;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Company cards */
    .company-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.5rem;
        transition: all 0.2s ease;
        font-family: 'Inter', sans-serif;
    }
    
    .company-card:hover {
        border-color: #667eea;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.15);
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        font-family: 'Inter', sans-serif !important;
        font-weight: 400 !important;
        border-radius: 8px !important;
    }
    
    /* Sidebar elements */
    .sidebar .sidebar-content {
        font-family: 'Inter', sans-serif;
    }
    
    /* COMPREHENSIVE SIDEBAR FIX for keyboard_double_arrow_right */
    
    /* Hide all sidebar pseudo-elements that could contain problematic icons */
    .stSidebar *::before,
    .stSidebar *::after {
        content: "" !important;
        display: none !important;
    }
    
    /* Fix sidebar multiselect dropdowns */
    .stSidebar .stMultiSelect *::before,
    .stSidebar .stMultiSelect *::after {
        content: none !important;
        font-family: system-ui, sans-serif !important;
    }
    
    /* Fix sidebar selectbox dropdowns */
    .stSidebar .stSelectbox *::before,
    .stSidebar .stSelectbox *::after {
        content: none !important;
    }
    
    /* Fix sidebar file uploader */
    .stSidebar .stFileUploader *::before,
    .stSidebar .stFileUploader *::after {
        content: none !important;
    }
    
    /* Fix sidebar buttons */
    .stSidebar .stButton *::before,
    .stSidebar .stButton *::after {
        content: none !important;
    }
    
    /* Fix sidebar number inputs */
    .stSidebar .stNumberInput *::before,
    .stSidebar .stNumberInput *::after {
        content: none !important;
    }
    
    /* Hide any sidebar collapse/expand icons */
    .stSidebar [data-testid="collapsedControl"],
    .stSidebar [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    
    /* Force sidebar to use clean fonts */
    .stSidebar, .stSidebar * {
        font-family: system-ui, -apple-system, sans-serif !important;
    }
    
    /* Override any problematic Streamlit sidebar classes */
    .css-1d391kg *::before,
    .css-1d391kg *::after {
        content: none !important;
    }
    
    /* Custom arrow for multiselect instead of problematic material icons */
    .stSidebar .stMultiSelect > div > div > div::after {
        content: "▼" !important;
        font-family: monospace !important;
        font-size: 12px !important;
        color: #666 !important;
    }
    
    /* Custom arrow for selectbox */
    .stSidebar .stSelectbox > div > div > div::after {
        content: "▼" !important;
        font-family: monospace !important;
        font-size: 12px !important;
        color: #666 !important;
    }
    
    /* END SIDEBAR FIX */
    
    /* Additional custom styles can go here */
    
    /* MINIMAL FIX - Just hide the problematic text */
    .stExpander summary::before {
        content: "▶ " !important;
        font-family: system-ui !important;
    }
    
    .stExpander[open] summary::before {
        content: "▼ " !important;
    }
    
    /* Hide any text that contains keyboard_double_arrow */
    :not(script):not(style) {
        text-replace: "keyboard_double_arrow_right" "";
    }
    
    </style>
    """, unsafe_allow_html=True)

def _fetch_url_text(url: str, timeout: int = 8) -> Optional[str]:
    """Fetch URL and return cleaned text (title + meta description + body snippet)."""
    try:
        headers = {"User-Agent": "NekkoScout/1.0 (+mailto:you@example.com)"}
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        doc = BeautifulSoup(resp.text, "html.parser")
        # title
        title = (doc.title.string or "").strip() if doc.title else ""
        # meta description / og:description
        desc = ""
        og = doc.find("meta", {"property": "og:description"}) or doc.find("meta", {"name": "description"})
        if og and og.get("content"):
            desc = og["content"].strip()
        # best-effort body text snippet (first paragraphs)
        paragraphs = [p.get_text(" ", strip=True) for p in doc.find_all("p")][:5]
        body = " ".join(paragraphs)
        text_parts = [p for p in [title, desc, body] if p]
        return "\n\n".join(text_parts)[:4000]  # truncate to reasonable size
    except Exception as e:
        logger.debug("Failed to fetch %s: %s", url, e)
        return None


def _parse_rss_feed(feed_url: str, max_items: int = 10) -> List[Dict[str, Any]]:
    """Return a list of simple items {title, link, published, summary} from RSS."""
    items = []
    try:
        parsed = feedparser.parse(feed_url)
        for entry in (parsed.entries[:max_items] if parsed.entries else []):
            title = entry.get("title", "")
            link = entry.get("link", "")
            published = entry.get("published") or entry.get("updated") or ""
            summary = entry.get("summary", "") or entry.get("description", "")
            items.append({"title": title, "link": link, "published": published, "summary": summary})
    except Exception as e:
        logger.warning("RSS parse failed for %s: %s", feed_url, e)
    return items


def _extract_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


USER_AGENT = "NekkoScout/1.0 (+mailto:you@example.com)"

# Add missing helper functions for text similarity and keyword counting
TFIDF_VEC = None
CORPUS_CACHE = []

def ensure_tfidf(corpus: List[str]):
    global TFIDF_VEC, CORPUS_CACHE
    if TFIDF_VEC is None or CORPUS_CACHE != corpus:
        TFIDF_VEC = TfidfVectorizer(stop_words='english', max_features=5000)
        TFIDF_VEC.fit(corpus)
        CORPUS_CACHE = list(corpus)

def compute_text_similarity(a: str, b: str) -> float:
    # a and b are strings
    corpus = [a, b]
    try:
        ensure_tfidf(corpus)
        mats = TFIDF_VEC.transform(corpus)
        sim = cosine_similarity(mats[0:1], mats[1:2])[0][0]
        return float(sim)
    except Exception:
        # fallback naive overlap
        aset = set(a.lower().split())
        bset = set(b.lower().split())
        if not aset or not bset:
            return 0.0
        return float(len(aset.intersection(bset)) / max(1, len(aset.union(bset))))

def keywords_count(text: str, keywords: List[str]) -> int:
    t = text.lower() if isinstance(text, str) else ''
    return sum(1 for k in keywords if k in t)

# --------- Helpers ---------
def _combine_prev_investments(prev_investments: List[Dict[str, Any]]) -> str:
    """Create a single text blob describing previous investments (used by compute_score)."""
    parts = []
    for inv in prev_investments or []:
        name = inv.get("name", "")
        sector = inv.get("sector", "")
        stage = inv.get("stage", "")
        notes = inv.get("notes", "")
        parts.append(f"{name}. Sector: {sector}. Stage: {stage}. Notes: {notes}")
    return "\n".join(parts)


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


# -----------------------------
# Scoring engine
# -----------------------------
def compute_score(company: Dict[str, Any], profile: Dict[str, Any], prev_investments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Score a company based on investor profile and previous investment history.
    
    Args:
        company: Company dict with scraped_docs, sectors, stage, etc.
        profile: Investor preferences (min_ticket, max_ticket, sectors, stages, geography, risk_appetite)
        prev_investments: List of previous investment dicts
        
    Returns:
        Dict with total score, components breakdown, and hard_excluded flag
    """
    
    company_id = company.get('company_id', 'unknown')
    company_name = company.get('name', 'unknown')
    
    # LOG: Company dict values
    logger.info("=" * 80)
    logger.info("SCORING COMPANY: %s (%s)", company_name, company_id)
    logger.info("=" * 80)
    
    logger.info("Company Dict Values:")
    for key, value in company.items():
        if key == 'scraped_docs':
            logger.info("  %s: %d documents", key, len(value) if value else 0)
            for i, doc in enumerate(value or []):
                logger.info("    Doc %d: type=%s, url=%s, text_length=%d", 
                          i+1, doc.get('type', ''), doc.get('url', '')[:50], len(doc.get('text', '')))
        else:
            logger.info("  %s: %s", key, value)
    
    logger.info("\nProfile Dict Values:")
    for key, value in profile.items():
        logger.info("  %s: %s", key, value)
    
    logger.info("\nPrevious Investments: %d items", len(prev_investments))
    for i, inv in enumerate(prev_investments or []):
        logger.info("  Inv %d: %s", i+1, inv)
    
    # Initialize scoring components
    components = {
        'sector_match': 0.0,
        'stage_match': 0.0,
        'ticket_match': 0.0,
        'geography_match': 0.0,
        'traction_score': 0.0,
        'freshness_score': 0.0,
        'history_similarity': 0.0
    }
    
    hard_excluded = False
    
    logger.info("\nDETAILED SCORING BREAKDOWN:")
    logger.info("-" * 50)
    
    # 1. SECTOR MATCHING (25% weight)
    company_sectors = company.get('sectors', [])
    profile_sectors = profile.get('sectors', [])
    
    logger.info("1. SECTOR MATCHING:")
    logger.info("   Company sectors: %s", company_sectors)
    logger.info("   Profile sectors: %s", profile_sectors)
    
    if profile_sectors and company_sectors:
        # Check for overlap
        sector_overlap = len(set(company_sectors) & set(profile_sectors))
        overlapping_sectors = list(set(company_sectors) & set(profile_sectors))
        components['sector_match'] = min(sector_overlap / len(profile_sectors), 1.0) * 25
        logger.info("   Overlapping sectors: %s", overlapping_sectors)
        logger.info("   Overlap count: %d / %d", sector_overlap, len(profile_sectors))
        logger.info("   Score: %.2f/25", components['sector_match'])
    elif not profile_sectors:  # No sector preference = neutral
        components['sector_match'] = 15  # Neutral score
        logger.info("   No sector preference - neutral score: %.2f", components['sector_match'])
    else:
        logger.info("   No company sectors found - score: %.2f", components['sector_match'])
    
    # 2. STAGE MATCHING (20% weight)
    company_stage = company.get('stage', '').lower()
    profile_stages = [s.lower() for s in profile.get('stages', [])]
    
    logger.info("\n2. STAGE MATCHING:")
    logger.info("   Company stage: '%s'", company_stage)
    logger.info("   Profile stages: %s", profile_stages)
    
    if profile_stages and company_stage:
        if company_stage in profile_stages:
            components['stage_match'] = 20
            logger.info("   MATCH FOUND - Score: %.2f/20", components['stage_match'])
        else:
            components['stage_match'] = 5  # Penalty for wrong stage
            logger.info("   NO MATCH - Penalty score: %.2f/20", components['stage_match'])
    elif not profile_stages:
        components['stage_match'] = 12  # Neutral
        logger.info("   No stage preference - neutral score: %.2f", components['stage_match'])
    else:
        logger.info("   No company stage found - score: %.2f", components['stage_match'])
    
    # 3. TICKET SIZE MATCHING (15% weight)
    min_ticket = profile.get('min_ticket', 0)
    max_ticket = profile.get('max_ticket', float('inf'))
    company_min = company.get('ticket_min')
    company_max = company.get('ticket_max')
    
    logger.info("\n3. TICKET SIZE MATCHING:")
    logger.info("   Profile range: £%s - £%s", 
               f"{min_ticket:,}" if min_ticket else "0", 
               f"{max_ticket:,}" if max_ticket != float('inf') else "∞")
    logger.info("   Company range: £%s - £%s", 
               f"{company_min:,}" if company_min else "unknown",
               f"{company_max:,}" if company_max else "unknown")
    
    if company_min is not None and company_max is not None:
        # Check if there's overlap between investor range and company range
        overlap_start = max(min_ticket, company_min)
        overlap_end = min(max_ticket, company_max)
        
        logger.info("   Overlap calculation: max(%d, %d) to min(%d, %d)", 
                   min_ticket, company_min, max_ticket if max_ticket != float('inf') else 999999999, company_max)
        logger.info("   Overlap range: £%s - £%s", f"{overlap_start:,}", f"{overlap_end:,}")
        
        if overlap_start <= overlap_end:
            components['ticket_match'] = 15  # Perfect match
            logger.info("   OVERLAP EXISTS - Score: %.2f/15", components['ticket_match'])
        else:
            components['ticket_match'] = 2   # No overlap
            logger.info("   NO OVERLAP - Score: %.2f/15", components['ticket_match'])
            if company_min > max_ticket or company_max < min_ticket:
                hard_excluded = True  # Hard exclusion for ticket mismatch
                logger.info("   HARD EXCLUDED due to ticket mismatch!")
    else:
        components['ticket_match'] = 8  # Unknown ticket size
        logger.info("   Unknown company ticket size - default score: %.2f", components['ticket_match'])
    
    # 4. GEOGRAPHY MATCHING (10% weight)
    profile_geo = profile.get('geography', '').lower()
    company_location = company.get('location', '').lower()
    
    logger.info("\n4. GEOGRAPHY MATCHING:")
    logger.info("   Profile geography: '%s'", profile_geo)
    logger.info("   Company location: '%s'", company_location)
    
    if profile_geo and company_location:
        if profile_geo in company_location or company_location in profile_geo:
            components['geography_match'] = 10
            logger.info("   LOCATION MATCH - Score: %.2f/10", components['geography_match'])
        else:
            components['geography_match'] = 3
            logger.info("   NO LOCATION MATCH - Score: %.2f/10", components['geography_match'])
    else:
        components['geography_match'] = 6  # Neutral when unknown
        logger.info("   Unknown geography info - neutral score: %.2f", components['geography_match'])
    
    # 5. TRACTION SCORE (15% weight) - based on text analysis
    traction_keywords = [
        'revenue', 'customers', 'users', 'growth', 'funded', 'raised',
        'series', 'round', 'investment', 'profitable', 'million', 'thousand',
        'partnerships', 'contracts', 'pilot', 'traction', 'scale'
    ]
    
    company_text = ""
    for doc in company.get('scraped_docs', []):
        company_text += doc.get('text', '') + " "
    company_text = company_text.lower()
    
    logger.info("\n5. TRACTION ANALYSIS:")
    logger.info("   Total text length: %d characters", len(company_text))
    logger.info("   Traction keywords to search: %s", traction_keywords)
    
    found_keywords = []
    for keyword in traction_keywords:
        if keyword in company_text:
            found_keywords.append(keyword)
    
    traction_count = len(found_keywords)
    components['traction_score'] = min(traction_count * 2, 15)  # Cap at 15
    
    logger.info("   Found keywords: %s", found_keywords)
    logger.info("   Keyword count: %d", traction_count)
    logger.info("   Score: %.2f/15 (capped)", components['traction_score'])
    
    # 6. FRESHNESS SCORE (5% weight) - newer companies score higher
    from datetime import datetime, timedelta
    
    company_date = company.get('date')
    logger.info("\n6. FRESHNESS ANALYSIS:")
    logger.info("   Company date: '%s'", company_date)
    
    if company_date:
        try:
            # Simple date parsing - adjust as needed
            company_dt = datetime.fromisoformat(company_date.replace('Z', '+00:00'))
            days_old = (datetime.now() - company_dt).days
            
            logger.info("   Parsed date: %s", company_dt)
            logger.info("   Days old: %d", days_old)
            
            if days_old <= 7:
                components['freshness_score'] = 5
                logger.info("   Very fresh (≤7 days) - Score: %.2f/5", components['freshness_score'])
            elif days_old <= 30:
                components['freshness_score'] = 3
                logger.info("   Fresh (≤30 days) - Score: %.2f/5", components['freshness_score'])
            elif days_old <= 90:
                components['freshness_score'] = 1
                logger.info("   Moderately fresh (≤90 days) - Score: %.2f/5", components['freshness_score'])
            else:
                components['freshness_score'] = 0
                logger.info("   Old (>90 days) - Score: %.2f/5", components['freshness_score'])
        except Exception as e:
            components['freshness_score'] = 2  # Unknown date
            logger.info("   Date parsing failed (%s) - default score: %.2f", e, components['freshness_score'])
    else:
        components['freshness_score'] = 2
        logger.info("   No date provided - default score: %.2f", components['freshness_score'])
    
    # 7. HISTORY SIMILARITY (10% weight) - compare with previous investments
    logger.info("\n7. HISTORY SIMILARITY:")
    logger.info("   Previous investments count: %d", len(prev_investments))
    
    if prev_investments:
        # Simple keyword-based similarity
        prev_text = " ".join([
            f"{inv.get('name', '')} {inv.get('sector', '')} {inv.get('notes', '')}"
            for inv in prev_investments
        ]).lower()
        
        logger.info("   Previous investments text: '%s'", prev_text[:200] + "..." if len(prev_text) > 200 else prev_text)
        
        # Count common meaningful words (excluding stop words)
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'a', 'an'}
        company_words = set(company_text.split()) - stop_words
        prev_words = set(prev_text.split()) - stop_words
        
        common_words = company_words & prev_words
        logger.info("   Company meaningful words: %d total", len(company_words))
        logger.info("   Previous meaningful words: %d total", len(prev_words))
        logger.info("   Common words: %s", list(common_words)[:10])  # Show first 10
        
        if prev_words:
            similarity = len(common_words) / len(prev_words)
            components['history_similarity'] = min(similarity * 20, 10)  # Cap at 10
            logger.info("   Similarity ratio: %.3f (%d/%d)", similarity, len(common_words), len(prev_words))
            logger.info("   Score: %.2f/10 (capped)", components['history_similarity'])
        else:
            logger.info("   No previous words to compare - score: %.2f", components['history_similarity'])
    else:
        logger.info("   No previous investments - score: %.2f", components['history_similarity'])
    
    # RISK APPETITE ADJUSTMENT
    risk_appetite = profile.get('risk_appetite', 'medium').lower()
    risk_multiplier = {
        'low': 0.8,
        'medium': 1.0,
        'high': 1.2
    }.get(risk_appetite, 1.0)
    
    logger.info("\n8. RISK APPETITE ADJUSTMENT:")
    logger.info("   Risk appetite: '%s'", risk_appetite)
    logger.info("   Risk multiplier: %.2f", risk_multiplier)
    
    # Apply risk adjustment to traction and stage scores
    old_traction = components['traction_score']
    old_stage = components['stage_match']
    
    components['traction_score'] *= risk_multiplier
    components['stage_match'] *= risk_multiplier
    
    logger.info("   Traction score: %.2f → %.2f", old_traction, components['traction_score'])
    logger.info("   Stage score: %.2f → %.2f", old_stage, components['stage_match'])
    
    # Calculate total score
    total_score = sum(components.values())
    
    logger.info("\nFINAL SCORE CALCULATION:")
    logger.info("   Component scores sum: %.2f", total_score)
    
    # Apply penalties for hard exclusions
    if hard_excluded:
        old_total = total_score
        total_score *= 0.1  # Severe penalty but don't completely exclude
        logger.info("   HARD EXCLUSION PENALTY: %.2f → %.2f (×0.1)", old_total, total_score)
    
    logger.info("   FINAL TOTAL SCORE: %.2f/100", total_score)
    
    result = {
        'total': round(total_score, 2),
        'components': {k: round(v, 2) for k, v in components.items()},
        'hard_excluded': hard_excluded,
        'explanation': _generate_score_explanation(components, total_score, hard_excluded)
    }
    
    logger.info("\nFINAL RESULT: %s", result)
    logger.info("=" * 80)
    
    return result

### -------------------------------
# Explanation generator for scores
### -------------------------------

def _generate_score_explanation(components: Dict[str, float], total: float, hard_excluded: bool) -> str:
    """Generate human-readable explanation of the score."""
    explanation = f"Total Score: {total:.1f}/100\n\n"
    
    if hard_excluded:
        explanation += "⚠️ HARD EXCLUDED: Ticket size mismatch\n\n"
    
    explanation += "Score Breakdown:\n"
    for component, score in components.items():
        component_name = component.replace('_', ' ').title()
        explanation += f"• {component_name}: {score:.1f}\n"
    
    # Add interpretation
    if total >= 70:
        explanation += "\n🟢 Excellent match - strong recommendation"
    elif total >= 50:
        explanation += "\n🟡 Good match - worth considering"
    elif total >= 30:
        explanation += "\n🟠 Moderate match - review carefully"
    else:
        explanation += "\n🔴 Poor match - likely not suitable"
    
    return explanation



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

## OLD SCOUT

# def scout(profile: Dict[str, Any],
#           prev_investments: List[Dict[str, Any]],
#           sources: List[Dict[str, Any]],
#           top_k: int = 50,
#           mvp_mode: bool = True) -> List[Dict[str, Any]]:
#     """
#     MVP scout() skeleton.
#     - profile: investor profile dict (min/max ticket, sectors, stages, geography...)
#     - prev_investments: list of investments (optional; currently unused by MVP)
#     - sources: list of source descriptors, each dict should contain:
#         { "id": "producthunt", "type": "rss", "url": "https://.../feed" }
#     - returns: list of company dicts matching the shape used by mock_scout()
#     """
#     # 1) Collect raw candidate items (from RSS or simple JSON APIs)
#     raw_items = []
#     for src in sources:
#         stype = src.get("type")
#         url = src.get("url")
#         if not url:
#             continue
#         if stype == "rss":
#             logger.info("Fetching RSS: %s", url)
#             entries = _parse_rss_feed(url, max_items=20)
#             for e in entries:
#                 e["_source_id"] = src.get("id")
#             raw_items.extend(entries)
#         elif stype == "http":  # simple JSON API or feed-like endpoint
#             logger.info("Fetching HTTP source (simple): %s", url)
#             try:
#                 resp = requests.get(url, timeout=8)
#                 resp.raise_for_status()
#                 # naive handling: if JSON array of items, try to normalise
#                 j = resp.json()
#                 if isinstance(j, list):
#                     for it in j[:20]:
#                         it["_source_id"] = src.get("id")
#                         raw_items.append(it)
#             except Exception as e:
#                 logger.warning("Failed to fetch http source %s: %s", url, e)
#         else:
#             logger.info("Unsupported source type (skipping): %s", stype)

#     # 2) Turn items into company-like entries (very simple heuristics)
#     companies_by_domain = {}
#     for item in raw_items:
#         # create a minimal company object
#         cand = _heuristic_extract_company_from_item(item)
#         domain = _extract_domain(item.get("link", cand["website"]))
#         if not domain:
#             # fallback use slug of name
#             domain = slugify(cand["name"])[:64]

#         # canonical key is domain
#         key = domain
#         if key not in companies_by_domain:
#             companies_by_domain[key] = {
#                 "company_id": slugify(f"{key}")[:64],
#                 "name": cand["name"],
#                 "tagline": cand["tagline"],
#                 "website": cand["website"],
#                 "sectors": [],
#                 "stage": None,
#                 "ticket_min": None,
#                 "ticket_max": None,
#                 "location": None,
#                 "scraped_docs": []
#             }

#         # Add the RSS/entry summary as a scraped doc
#         text = item.get("summary") or item.get("title", "")
#         url = item.get("link", cand["website"])
#         date = item.get("published") or item.get("updated") or ""
#         doc = _build_doc("rss", url, text, date)
#         companies_by_domain[key]["scraped_docs"].append(doc)

#         # Try to fetch the target page and extract more text (jobs / press detection)
#         html_text = _fetch_url_text(url)
#         if html_text:
#             doc_type = "page"
#             # very simple signal detection: jobs / hiring / raise / seed / funding
#             low = html_text.lower()
#             if re.search(r"\bheadof|we are hiring|hiring|vacancy\b", low):
#                 doc_type = "jobs"
#             elif re.search(r"\braised? \$|\bseed round\b|\bseries [ab]\b|\bfunded\b|\binvest(ed)?\b", low):
#                 doc_type = "press"
#             doc2 = _build_doc(doc_type, url, html_text, date)
#             companies_by_domain[key]["scraped_docs"].append(doc2)

#     # 3) Simple dedupe: keep one company per domain, merge scraped_docs already done.
#     companies = list(companies_by_domain.values())

#     # 4) Optional: quick heuristic filters (MVP)
#     filtered = []
#     for c in companies:
#         # example hard filter: geography if provided in profile (very simple)
#         geo = profile.get("geography")
#         if geo:
#             # try find geo keywords in scraped docs
#             joined = " ".join([d["text"] for d in c["scraped_docs"]]).lower()
#             if geo.lower() not in joined:
#                 # For MVP we don't drop — just tag location as unknown. If you want strict filtering, uncomment the next line:
#                 # continue
#                 c["location"] = None
#         filtered.append(c)

#     # 5) Final shape: ensure fields exist / normalise
#     for c in filtered:
#         c.setdefault("sectors", [])
#         c.setdefault("stage", None)
#         c.setdefault("ticket_min", None)
#         c.setdefault("ticket_max", None)
#         c.setdefault("location", None)
#         c.setdefault("scraped_docs", [])

#     # 6) Optionally: compute a short tagline from scraped text if empty
#     for c in filtered:
#         if not c.get("tagline"):
#             texts = [d["text"] for d in c["scraped_docs"][:3]]
#             c["tagline"] = (texts[0][:160] if texts else "No description available")

#     # 7) Limit results and return (unsorted; caller can compute score and sort)
#     result = filtered[:top_k]

#     # NOTE: Integration point - you can run compute_score(c, profile, prev_blob) here
#     # and attach a 'score' or 'score_components' key before returning.
#     #
#     # Example (pseudocode):
#     # prev_blob = combine_prev_investments(prev_investments)
#     # for c in result:
#     #     score_obj = compute_score(c, profile, prev_blob)
#     #     c['score'] = score_obj['total']
#     #     c['score_components'] = score_obj['components']

#     return result

####
# EXAMPLES USING RSS CONNECTORS
#### 
def scout_with_rss_connectors(
    profile: Dict[str, Any],
    prev_investments: List[Dict[str, Any]],
    sources: List[Dict[str, Any]] = None,
    top_k: int = 50,
    max_items_per_feed: int = 20,
    enrich_page: bool = False
) -> List[tuple]:
    """
    Integrate Product Hunt + TechCrunch connectors and return scored_list:
    List of tuples: (row_dict, company_dict) where row_dict contains total_score/components.
    """

    # 1) Fetch docs from connectors (you can add conditional logic depending on `sources`)
    docs = []

    # If sources is provided, respect it; otherwise fetch both by default
    src_ids = {s.get("id") for s in (sources or [])}
    use_producthunt = (not sources) or ("producthunt" in src_ids)
    use_techcrunch = (not sources) or ("techcrunch" in src_ids)
    logger.info(
        "Fetching docs from Product Hunt: %s, TechCrunch: %s",
        use_producthunt,
        use_techcrunch
    )
    if use_producthunt:
        try:
            ph_docs = fetch_producthunt_rss(max_items=max_items_per_feed, enrich_page=enrich_page)
            for d in ph_docs:
                d["_source"] = "producthunt"
            docs.extend(ph_docs)
            logger.info("Fetched %d Product Hunt docs", len(ph_docs))
        except Exception as e:
            logger.warning("Product Hunt fetch failed: %s", e)

    if use_techcrunch:
        try:
            tc_docs = fetch_techcrunch_rss(max_items=max_items_per_feed, enrich_page=enrich_page)
            for d in tc_docs:
                d["_source"] = "techcrunch"
            docs.extend(tc_docs)
            logger.info("Fetched %d TechCrunch docs", len(tc_docs))
        except Exception as e:
            logger.warning("TechCrunch fetch failed: %s", e)
    logger.info("Fetched %d documents. First few: %s", len(docs),
     pretty(docs[:4]) if docs else "No documents")
    # 2) Group docs by domain (simple entity resolution)
    companies_by_domain: Dict[str, Dict[str, Any]] = {}
    for doc in docs:
        url = doc.get("url", "") or ""
        domain = _extract_domain(url)
        if not domain:
            # fallback to slug of doc_id
            domain = slugify(doc.get("doc_id", "unknown"))[:60]

        key = domain
        if key not in companies_by_domain:
            # create a minimal company container (fields match mock_scout/company shape)
            companies_by_domain[key] = {
                "company_id": slugify(f"{key}")[:64],
                "name": domain,               # we'll try to improve name below
                "tagline": "",
                "website": f"https://{domain}" if domain else "",
                "sectors": [],
                "stage": None,
                "ticket_min": None,
                "ticket_max": None,
                "location": None,
                "scraped_docs": []
            }

        # append doc into scraped_docs
        companies_by_domain[key]["scraped_docs"].append(doc)

        # if company name is still just domain, try to use doc title snippet
        if companies_by_domain[key].get("name") == domain:
            # try to extract human-friendly name from doc text/title
            title = ""
            # doc['text'] often contains title as first line (because connectors built it that way)
            if doc.get("text"):
                title = doc["text"].split("\n")[0].strip()
            if title:
                companies_by_domain[key]["name"] = title[:120]

    # 3) Optionally: run quick normalization (dedupe scraped_docs, limit doc count)
    for k, comp in companies_by_domain.items():
        # dedupe by url
        seen_urls = set()
        deduped = []
        for d in comp["scraped_docs"]:
            u = d.get("url") or d.get("doc_id")
            if u in seen_urls:
                continue
            seen_urls.add(u)
            deduped.append(d)
        comp["scraped_docs"] = deduped[:30]  # limit docs per company for MVP

    # 4) Compute prev_investments blob (for history similarity)
    prev_blob = _combine_prev_investments(prev_investments)

    # 5) Score each company using your compute_score() function and build the (row,company) tuples
    scored_list = []
    for domain_key, company in companies_by_domain.items():
        try:
            score_obj = compute_score(company, profile, prev_blob)  # uses your scoring engine
        except Exception as e:
            logger.exception("compute_score failed for %s: %s", domain_key, e)
            score_obj = {"total": 0, "components": {}, "hard_excluded": False, "reasons": ["scoring_failed"]}

        # build row (UI-friendly) and attach score components
        row = {
            "company_id": company.get("company_id"),
            "name": company.get("name"),
            "tagline": company.get("tagline"),
            "website": company.get("website"),
            "total_score": score_obj.get("total"),
            "hard_excluded": score_obj.get("hard_excluded", False),
            "components": score_obj.get("components", {})
        }

        scored_list.append((row, company))

    # 6) Sort by score desc and return top_k
    scored_list_sorted = sorted(scored_list, key=lambda x: (x[0].get("total_score") or 0), reverse=True)
    return scored_list_sorted[:top_k]

# # Example usage:
# if __name__ == "__main__:
#     profile_example = {"geography": "UK", "sectors": ["robotics"], "min_ticket": 50000, "max_ticket": 500000}
#     prev_invests_example = [{"name": "OldCo", "sector": "robotics", "stage": "seed"}]
#     sources_example = [
#         {"id": "producthunt", "type": "rss", "url": "https://www.producthunt.com/feed"},
#         # add more feed or JSON endpoints here
#     ]
#     candidates = scout(profile_example, prev_invests_example, sources_example, top_k=20)
#     for c in candidates:
#         print(c["company_id"], c["name"], len(c["scraped_docs"]))
