"""
Streamlit GenAI MVP: Investor Scout + Scoring + RAG Chat
Single-file MVP combining:
- Investor preference form + previous investments CSV upload
- Mock scouted results (sample scraped snippets)
- Matching & explainable scoring (sector, stage, traction, history similarity, freshness)
- Streamlit UI: ranked results, Explain Score, Save/Export
- Simple RAG-style chat scoped to a company. If OPENAI_API_KEY is set,
  the app will call OpenAI for polished answers; otherwise it uses a
  deterministic evidence-based summarizer (no hallucinations).

Run:
  pip install streamlit pandas scikit-learn numpy openai
  streamlit run scout_app.py

Notes:
- This is an MVP skeleton. Replace the `mock_scout()` with real scrapers
  and replace the TF-IDF similarity with embeddings for better quality.
- The app stores session state in Streamlit; for production use a DB.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from io import StringIO
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import textwrap
from dateutil import tz
from datetime import timezone
from local_data_source import load_local_startup_data
from scout_func import scout_with_rss_connectors, compute_score, apply_custom_css
from rich import print as rprint
from rich.pretty import pprint as pretty
from crowdfund import scout_crowdfund
import logging
from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()
# Optional OpenAI usage
USE_OPENAI = bool(os.getenv('openai_api_key'))
if USE_OPENAI:
    import openai
    openai.api_key = os.getenv('openai_api_key')

# -----------------------------
# Utilities
# -----------------------------

def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def safe_lower(x):
    return x.lower() if isinstance(x, str) else ''


def keywords_count(text: str, keywords: List[str]) -> int:
    t = safe_lower(text)
    return sum(1 for k in keywords if k in t)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# -----------------------------
# Helper compare function (outside to avoid forward ref)
# -----------------------------

def compare_companies(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    # simple comparison on sectors, stage, traction, latest doc date
    lines = []
    lines.append(f"Comparison: {a['name']} vs {b['name']}")
    lines.append('\nSectors:')
    lines.append(f"- {a['name']}: {', '.join(a.get('sectors',[]))}")
    lines.append(f"- {b['name']}: {', '.join(b.get('sectors',[]))}")
    lines.append('\nStage:')
    lines.append(f"- {a['name']}: {a.get('stage')}")
    lines.append(f"- {b['name']}: {b.get('stage')}")

    def traction_summary(c):
        txt = ' '.join([d['text'] for d in c.get('scraped_docs', [])])
        kc = sum(keywords_count(txt, k) for k in [['hiring'], ['raise','$','seed'], ['pilot','launch']])
        return kc
    lines.append('\nTraction signals (heuristic counts):')
    lines.append(f"- {a['name']}: {traction_summary(a)}")
    lines.append(f"- {b['name']}: {traction_summary(b)}")

    # latest doc date
    def latest_date(c):
        dates = []
        for d in c.get('scraped_docs',[]):
            try:
                dates.append(datetime.fromisoformat(d['date']))
            except Exception:
                try:
                    dates.append(datetime.strptime(d['date'],'%Y-%m-%d'))
                except Exception:
                    pass
        return max(dates) if dates else None
    ld_a = latest_date(a)
    ld_b = latest_date(b)
    lines.append('\nLatest scraped update:')
    lines.append(f"- {a['name']}: {ld_a.date() if ld_a else 'n/a'}")
    lines.append(f"- {b['name']}: {ld_b.date() if ld_b else 'n/a'}")
    return '\n'.join(lines)

# -----------------------------
# Mock scouted data
# -----------------------------

def mock_scout() -> List[Dict[str, Any]]:
    # Return a small set of companies each with scraped "chunks" (snippets)
    return [
        {
            "company_id": "acme-001",
            "name": "Acme Robotics",
            "tagline": "Autonomous warehouse robotics for SMBs",
            "website": "https://acme.example.com",
            "sectors": ["robotics", "logistics", "enterprise"],
            "stage": "seed",
            "ticket_min": 100000,
            "ticket_max": 1000000,
            "location": "UK",
            "scraped_docs": [
                {
                    "doc_id": "acme-d1",
                    "type": "press",
                    "url": "https://example.com/acme-seed",
                    "date": "2025-07-03",
                    "text": "Acme Robotics raised a $1.2M seed round to expand its\
robotics fleet. The company plans to hire engineers and sales people."
                },
                {
                    "doc_id": "acme-d2",
                    "type": "jobs",
                    "url": "https://jobs.example.com/acme",
                    "date": "2025-08-01",
                    "text": "We're hiring senior robotics engineers and a Head of Sales\
— remote friendly. Join us as we scale pilots with logistics partners."
                },
                {
                    "doc_id": "acme-d3",
                    "type": "blog",
                    "url": "https://acme.example.com/blog/pilot-success",
                    "date": "2025-06-15",
                    "text": "Pilot deployments at 3 SMB warehouses showed 30% throughput\
improvement in packing and picking."
                }
            ]
        },
        {
            "company_id": "beta-002",
            "name": "Beta Health",
            "tagline": "Subscription telehealth for chronic condition support",
            "website": "https://beta.example.com",
            "sectors": ["healthcare", "saas", "telehealth"],
            "stage": "pre-seed",
            "ticket_min": 50000,
            "ticket_max": 250000,
            "location": "Italy",
            "scraped_docs": [
                {
                    "doc_id": "beta-d1",
                    "type": "announcement",
                    "url": "https://news.example.com/beta-launch",
                    "date": "2025-07-20",
                    "text": "Beta Health launches closed beta for patients with diabetes.\
Seeking pilot partners and early backers."
                },
                {
                    "doc_id": "beta-d2",
                    "type": "jobs",
                    "url": "https://jobs.example.com/beta",
                    "date": "2025-07-25",
                    "text": "Hiring community managers and clinical operations lead.\
Part time roles available."
                }
            ]
        }
    ]




# -----------------------------
# Text similarity helpers
# -----------------------------

# We'll use TF-IDF vectorizer as a lightweight fallback; for production you
# should replace with a modern embedding model.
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


# -----------------------------
# Retrieval for RAG chat
# -----------------------------


def retrieve_chunks(company: Dict[str, Any], query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    # Score each doc by TF-IDF cosine similarity between query and doc text
    texts = [d['text'] for d in company.get('scraped_docs', [])]
    ids = [d['doc_id'] for d in company.get('scraped_docs', [])]
    ensure_tfidf(texts + [query])
    mats = TFIDF_VEC.transform(texts + [query])
    query_vec = mats[-1:]
    doc_vecs = mats[:-1]
    sims = cosine_similarity(doc_vecs, query_vec).flatten()
    ranked_idx = np.argsort(-sims)[:top_k]
    results = []
    for i in ranked_idx:
        results.append({
            'doc_id': ids[i],
            'score': float(sims[i]),
            'text': texts[i],
            'url': company['scraped_docs'][i]['url'],
            'type': company['scraped_docs'][i]['type'],
            'date': company['scraped_docs'][i]['date']
        })
    return results


def compose_answer_from_evidence(user_query: str, evidence: List[Dict[str, Any]]) -> str:
    # Deterministic summarizer: concat top evidence with small lead
    if not evidence:
        return "I couldn't find evidence for that query in the scraped docs."
    pieces = []
    for e in evidence:
        # truncate long texts
        txt = textwrap.shorten(e['text'].replace('\n', ' '), width=350, placeholder='...')
        pieces.append(f"- ({e['type']}) {txt} [source: {e['url']}]")
    summary = '\n'.join(pieces)
    answer = f"Based on the scraped evidence, here are the most relevant snippets:\n\n{summary}"
    return answer


def openai_chat_answer(user_query: str, evidence: List[Dict[str, Any]]) -> str:
    system_p = (
        "You are an assistant that answers investor queries about a company."
        " Use first the provided evidence snippets and always cite URL + date."
        " If you have no evidence, respond with your general knowledge. Be concise (max 250 words)."
    )
    evidence_text = ''
    for i, e in enumerate(evidence, start=1):
        evidence_text += f"[{i}] ({e['type']}) {e['text']} -- source: {e['url']} (date: {e['date']})\n"

    prompt = (
        f"User query: {user_query}\n\nEvidence:\n{evidence_text}\n\n"
    )
    try:
        # Updated OpenAI API syntax for v1.0+
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv('openai_api_key'))
        
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {"role": "system", "content": system_p},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"OpenAI call failed: {e}.\nFalling back to deterministic summarizer.\n\n" + compose_answer_from_evidence(user_query, evidence)
# Replace the SEEDRS_CONFIG section (around line 297) with:

REPUBLIC_EUROPE_CONFIG = {
    "name": "Republic Europe",
    "listing_url": "https://republic.com/companies",
    "selectors": {
        "entry": ".startup-card, .investment-card, [data-testid='startup-card']",
        "title": ".startup-name, .company-name, h3, .card-title",
        "link": "a, .startup-link, .card-link",
        "summary": ".startup-description, .pitch-summary, .description, .card-description",
        "date": ".end-date, .deadline, .campaign-end, .closing-date",
        "amount": ".funding-goal, .target-amount, .goal, .funding-target"
    }
}

# Update your Run Scout section to use the new config:


# Fallback mock data for testing when scraping fails
def get_mock_crowdfund_data():
    return [
        {
            "company_id": "seedrs-001",
            "name": "GreenTech Solutions",
            "tagline": "Sustainable energy storage for commercial buildings",
            "website": "https://greentech.example.com",
            "sectors": ["cleantech", "energy", "enterprise"],
            "stage": "seed",
            "ticket_min": 100000,
            "ticket_max": 2000000,
            "location": "UK",
            "scraped_docs": [
                {
                    "doc_id": "green-d1",
                    "type": "campaign",
                    "url": "https://seedrs.com/greentech",
                    "date": "2025-09-15",
                    "text": "GreenTech Solutions is raising £1.5M to scale our battery storage technology. We have 5 pilot customers and contracts worth £500K in pipeline."
                },
                {
                    "doc_id": "green-d2", 
                    "type": "update",
                    "url": "https://seedrs.com/greentech/updates",
                    "date": "2025-10-01",
                    "text": "Exciting news! We've signed our first enterprise customer - a major retail chain. Revenue growing 40% month-over-month."
                }
            ]
        },
        {
            "company_id": "seedrs-002",
            "name": "HealthAI Diagnostics",
            "tagline": "AI-powered medical imaging for early cancer detection",
            "website": "https://healthai.example.com", 
            "sectors": ["healthcare", "ai", "medtech"],
            "stage": "series-a",
            "ticket_min": 250000,
            "ticket_max": 5000000,
            "location": "UK",
            "scraped_docs": [
                {
                    "doc_id": "health-d1",
                    "type": "campaign",
                    "url": "https://seedrs.com/healthai",
                    "date": "2025-08-20",
                    "text": "HealthAI has developed breakthrough AI algorithms with 95% accuracy in early cancer detection. Seeking £3M Series A for regulatory approval and scale."
                }
            ]
        }
    ]

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title='GenAI Investor Scout', layout='wide')

apply_custom_css()  # Apply the custom CSS styling

# Enhanced header with modern styling - removed emoji and adjusted spacing
st.markdown("""
<div class="app-header" style="margin-top: 0;">
    <div class="app-title">Aim4Next - GenAI Investor Scout</div>
    <div class="app-subtitle">AI-powered investment opportunity discovery and analysis</div>
</div>
""", unsafe_allow_html=True)

sectors_list = ['Healthcare','Financial','logistics','Agritech and Farming','IT','Cleantech','Webservices',\
    'Industrial','Construction&Property','Retail','ConsumerProducts','Consumer Services','Education','Investment',\
        'Media & Entertainment','Sport','Web Services']

####
# START Sidebar: profile & CSV upload
####
# LOGO:
try:
    st.sidebar.image('https://firebasestorage.googleapis.com/v0/b/hba-project-a3852-match-reports/o/public%2Faim4next.png?alt=media&token=308d547f-6b29-4eb3-98c0-595d8dbad816',
                      width=400)
except:
    st.sidebar.markdown('**[Your Logo Here]**')

st.sidebar.header('Investor Profile')
min_ticket = st.sidebar.number_input('Min ticket (£)', value=50000, step=5000)
max_ticket = st.sidebar.number_input('Max ticket (£)', value=500000, step=5000)
sectors = st.sidebar.multiselect('Sectors (multi-select)', options=sectors_list, default=[])
stages = st.sidebar.multiselect('Stages', options=['pre-seed','seed','series-a','growth'], default=['seed'])
geography = st.sidebar.text_input('Geography (e.g. UK, Italy)')
fit = st.sidebar.selectbox('Product Market Fit', options=["Problem → Solution Fit", "MVP / Validation", 
                                            "Finding Product–Market Fit", "Growth / Scale", "Maturity / Optimization or New Market"])
profile = {
        'min_ticket': min_ticket,
        'max_ticket': max_ticket,
        'sectors': sectors,
        'stages': stages,
        'geography': geography,
        'fit': fit
}
st.sidebar.markdown('Upload previous investments CSV (columns: name, sector, stage, ticket, notes)')
uploaded = st.sidebar.file_uploader('Previous investments CSV', type=['csv'])
if uploaded is not None:
    prev_df = pd.read_csv(uploaded)
    st.sidebar.success(f'Loaded {len(prev_df)} previous investments')
else:
    prev_df = pd.DataFrame()

# Keep previous investments text
if 'prev_text' not in st.session_state:
    st.session_state['prev_text'] = ''
if uploaded is not None:
    parts = []
    for _, r in prev_df.iterrows():
        parts.append(f"{r.get('name','')}. Sector: {r.get('sector','')}. Stage: {r.get('stage','')}. Notes: {r.get('notes','')}")
    st.session_state['prev_text'] = '\n'.join(parts)

st.sidebar.markdown('---')
if st.sidebar.button('Export ratings (if any)'):
    ratings = st.session_state.get('ratings', [])
    if ratings:
        rdf = pd.DataFrame(ratings)
        st.sidebar.download_button('Download ratings CSV', data=rdf.to_csv(index=False), file_name='ratings.csv')
    else:
        st.sidebar.info('No ratings captured yet.')

#### END Sidebar

# Create tabbed interface
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Scout & Analyze", "💼 Portfolio", "📊 Analytics", "⚙️ Settings"])

###
# Tab1 - Scout & Analyze    
### 
with tab1:
    st.header("Investment Opportunity Discovery")
    
    col1, col2 = st.columns([1,3])
    with col1:
    #####
    # SCOUT LOCAL DATABASE
    #####
        if st.button('Run Scout'):
            # Fix undefined variables
            prev_investments = st.session_state.get('prev_text', '')
            logger.info("=" * 50)
            logger.info("STARTING SCOUT RUN - LOCAL DATA MODE")
            logger.info("=" * 50)
            
            # Use local data instead of scraping
            with st.spinner('Loading local startup database...'):
                try:
                    logger.info("Loading from local startup database...")
                    scouted_companies = load_local_startup_data()
                    
                    if scouted_companies and len(scouted_companies) > 0:
                        st.session_state['scouted'] = scouted_companies
                        logger.info("SUCCESS: Loaded %d companies", len(scouted_companies))
                        st.success(f'✅ Loaded {len(scouted_companies)} companies from local database')
                        
                        # Log each company
                        for i, company in enumerate(scouted_companies, 1):
                            logger.info("Company %d: %s - %s", i, company.get('name'), company.get('tagline'))
                    else:
                        st.error('No companies found in local database')
                        
                except Exception as e:
                    logger.error("ERROR loading local data: %s", str(e), exc_info=True)
                    st.error(f'❌ Error loading local data: {str(e)}')
                
            #####MOCK SCOUT: 
            #st.session_state['scouted'] = mock_scout()
            
    ### END SCOUT LOCAL DATABASE
    ### SCOUT CROWDFUND
        #     listing_url = REPUBLIC_EUROPE_CONFIG["listing_url"]
        #     selectors = REPUBLIC_EUROPE_CONFIG["selectors"]
        #     platform_name = REPUBLIC_EUROPE_CONFIG["name"]
        #     st.session_state['scouted'] = scout_crowdfund(profile, prev_investments, listing_url, selectors)
        #     st.success('Scouting done (data loaded).')
        #     ####
        # if st.button('Clear Scouted'):
        #     st.session_state.pop('scouted', None)
        #     st.success('Cleared scouted results.')
    ### END SCOUT CROWDFUND
    with col2:
        st.markdown('Use the `Run Scout` button to load scouted companies.')
    # Load scouted results
    scouted = st.session_state.get('scouted', [])

    if not scouted:
        st.info('No scouted results yet — press "Run Scout" to load data')
    else:
        prev_text = st.session_state.get('prev_text','')
        scored_list = []
        
        for i, c in enumerate(scouted):
            try:
                s = compute_score(c, profile, prev_text)
                
                row = {
                    'company_id': c['company_id'],
                    'name': c['name'],
                    'tagline': c['tagline'],
                    'website': c['website'],
                    'total_score': s['total'],
                    'hard_excluded': s['hard_excluded'],
                    'components': s['components']
                }
                scored_list.append((row, c))
                
            except Exception as e:
                st.error(f"Error scoring company {c.get('name', 'Unknown')}: {e}")
                # Create a fallback row
                row = {
                    'company_id': c.get('company_id', f'error-{i}'),
                    'name': c.get('name', 'Error'),
                    'tagline': c.get('tagline', 'Error processing'),
                    'website': c.get('website', ''),
                    'total_score': 0.0,
                    'hard_excluded': True,
                    'components': {}
                }
                scored_list.append((row, c))

        # Sort by score desc
        scored_list = sorted(scored_list, key=lambda x: x[0]['total_score'], reverse=True)
        
        # Display summary and top results
        top_k = st.number_input('Show top K results', min_value=1, max_value=50, value=10)

        # A place to keep saved picks
        if 'saved_picks' not in st.session_state:
            st.session_state['saved_picks'] = []

        # Layout: left column list of companies, right column detail/chat
        left_col, right_col = st.columns([1,2])

        with left_col:
            st.subheader('Ranked Candidates')
            
            for row, c in scored_list[:top_k]:
                # Try different expander title formats to avoid the encoding issue
                try:
                    # Simple string concatenation instead of f-string
                    company_name = str(row['name'])
                    score_val = float(row['total_score'])
                    title = company_name + " - Score: " + str(round(score_val, 1))
                except Exception as e:
                    title = "Error in display"
                    st.error(f"Title formatting error: {e}")
                
                with st.expander(title):
                    st.write(row['tagline'])
                    st.markdown(f"**Website:** [{row['website']}]({row['website']})")
                    
                    # Show components breakdown
                    comps = row['components']
                    try:
                        if comps and isinstance(comps, dict):
                            # Convert all values to float to ensure consistent data types
                            clean_comps = {k: float(v) for k, v in comps.items()}
                            
                            # Create DataFrame with explicit column creation
                            comp_data = []
                            for component, score in clean_comps.items():
                                comp_data.append({
                                    'Component': component.replace('_', ' ').title(),
                                    'Points': score
                                })
                            
                            comp_df = pd.DataFrame(comp_data)
                            st.dataframe(comp_df, width='stretch')
                        else:
                            st.write("No components data available")
                            
                    except Exception as e:
                        st.write(f"Score breakdown unavailable - Error: {str(e)}")
                        # Fallback: show raw data
                        if comps:
                            st.write("**Raw Score Components:**")
                            for comp_name, comp_score in comps.items():
                                st.text(f"• {comp_name.replace('_', ' ').title()}: {comp_score}")
                    
                    # Action buttons
                    cols = st.columns([1.5,1,1])
                    if cols[0].button('Explain score', key=f"explain-{row['company_id']}"):
                        st.session_state['last_explain'] = {'company': c, 'score': row}
                    if cols[1].button('Chat', key=f"chat-{row['company_id']}"):
                        st.session_state['chat_company'] = c
                        st.session_state['chat_history'] = []
                    if cols[2].button('Save', key=f"save-{row['company_id']}"):
                        saved_pick = {
                            'company_id': row['company_id'], 
                            'name': row['name'], 
                            'score': row['total_score'], 
                            'website': row['website']
                        }
                        st.session_state['saved_picks'].append(saved_pick)
                        st.success(f"Saved {row['name']}")

            st.markdown('### Saved picks')
            if st.session_state['saved_picks']:
                sdf = pd.DataFrame(st.session_state['saved_picks'])
                st.dataframe(sdf)
                csv = sdf.to_csv(index=False)
                st.download_button('Export saved picks (CSV)', data=csv, file_name='saved_picks.csv')
            else:
                st.write('No saved picks yet.')

        with right_col:
            st.subheader('Inspector & Chat')
            # Explain score panel
            if 'last_explain' in st.session_state and st.session_state['last_explain']:
                ex = st.session_state['last_explain']
                # make score access robust: sometimes we store the raw compute_score dict,
                # sometimes we stored the displayed "row" dict. Support both keys.
                score_data = ex.get('score', {})
                # Resolve company name for header
                header_name = score_data.get('name') or ex.get('company', {}).get('name', 'Company')
                # Resolve total score from either 'total' (compute_score) or 'total_score' (row)
                total_val = score_data.get('total') if isinstance(score_data, dict) else None
                if total_val is None:
                    total_val = score_data.get('total_score') if isinstance(score_data, dict) else None
                if total_val is None:
                    total_val = 'n/a'
                st.markdown(f"### Explain score — {header_name}")
                st.write('Total score: ', total_val)
                if 'components' in score_data and isinstance(score_data['components'], dict):
                    st.write('Breakdown:')
                    st.write(pd.DataFrame([score_data['components']]).T.rename(columns={0:'points'}))
                else:
                    st.write('No breakdown available.')
                st.markdown('**Evidence snippets:**')
                for d in ex['company']['scraped_docs']:
                    st.write(f"- ({d['type']}) {textwrap.shorten(d['text'], width=200)} — [{d['url']}]({d['url']})")
                if st.button('Close explanation'):
                    st.session_state['last_explain'] = None

            # Chat panel
            chat_company = st.session_state.get('chat_company')
            if chat_company:
                st.markdown(f"### Chat about {chat_company['name']}")
                # Show quick actions: explain score, compare
                cols = st.columns([1,1,1])
                if cols[0].button('Explain score (context)', key='explain_ctx'):
                    # find the row dict for this company (if available)
                    match = next((r for r,c in scored_list if c['company_id']==chat_company['company_id']), None)                #st.session_state['last_explain'] = {'company': chat_company, 'score': next((r for r,c in scored_list if c['company_id']==chat_company['company_id'])[0], {})}
                    st.session_state['last_explain'] = {
                        'company': chat_company, 
                        'score': next((r for r, c in scored_list if c['company_id'] == chat_company['company_id']), ({}, None))[0]
                    }
                if cols[1].button('Compare with...', key='compare_btn'):
                    # simple selection
                    other_options = {c['company_id']: c['name'] for _,c in scored_list if c['company_id'] != chat_company['company_id']}
                    choice = st.selectbox('Select company to compare', options=list(other_options.keys()), format_func=lambda k: other_options[k])
                    if st.button('Run compare'):
                        other = next((c for _,c in scored_list if c['company_id']==choice), None)
                        if other:
                            # produce compare summary
                            compare_text = compare_companies(chat_company, other)
                            st.text_area('Comparison', value=compare_text, height=200)
                if cols[2].button('Close chat', key='close_chat'):
                    st.session_state.pop('chat_company', None)
                    st.session_state.pop('chat_history', None)

                # Conversation area
                history = st.session_state.get('chat_history', [])
                for turn in history:
                    role = turn['role']
                    content = turn['content']
                    if role == 'user':
                        st.markdown(f"**You:** {content}")
                    else:
                        st.markdown(f"**Assistant:** {content}")

                user_input = st.text_input('Ask about this company (e.g. Why was it scored 82?)', key='chat_input')
                if st.button('Send', key='send_chat') and user_input.strip():
                    # Retrieve top-k chunks
                    ev = retrieve_chunks(chat_company, user_input, top_k=3)
                    if USE_OPENAI:
                        ans = openai_chat_answer(user_input, ev)
                        logger.info("OpenAI generated answer.")
                    else:
                        ans = compose_answer_from_evidence(user_input, ev)
                        logger.info("Deterministic answer composed.")
                    history.append({'role': 'user', 'content': user_input})
                    history.append({'role': 'assistant', 'content': ans})
                    st.session_state['chat_history'] = history
                    # show answer
                    st.markdown('**Assistant:**')
                    st.write(ans)
                    # show evidence panel
                    st.markdown('**Evidence used**')
                    for e in ev:
                        st.write(f"- ({e['type']}) {textwrap.shorten(e['text'],200)} — [{e['url']}]({e['url']})")
                    # rating
                    rating = st.radio('Rate this answer', options=[1,2,3,4,5], horizontal=True, key=f"rating-{len(history)}")
                    if st.button('Submit rating', key=f"submit-rating-{len(history)}"):
                        if 'ratings' not in st.session_state:
                            st.session_state['ratings'] = []
                        st.session_state['ratings'].append({'company_id': chat_company['company_id'], 'query': user_input, 'rating': rating, 'time': now_iso()})
                        st.success('Rating saved')

            else:
                st.write('Open a company by clicking Chat in the left panel to start a conversation.')

    # End of scouted display


with tab2:
    st.header("Portfolio Management")
    st.info("Portfolio tracking features coming soon...")

with tab3:
    st.header("Investment Analytics")
    st.info("Analytics dashboard coming soon...")

with tab4:
    st.header("Application Settings")
    st.info("Settings panel coming soon...")

# Remove the old st.title line
# st.title('Aim4Next - GenAI Investor Scout')

# ...existing code (sectors_list, sidebar, etc. remains the same)...

# -----------------------------
# Crowdfunding Platform Configuration
# -----------------------------

# Start with one platform - Seedrs (UK-based equity crowdfunding)
