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
  streamlit run streamlit_genai_mvp.py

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

# Optional OpenAI usage
USE_OPENAI = bool(os.getenv('OPENAI_API_KEY'))
if USE_OPENAI:
    import openai
    openai.api_key = os.getenv('OPENAI_API_KEY')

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


# -----------------------------
# Footer: export ratings & debug
# -----------------------------

st.sidebar.markdown('---')
if st.sidebar.button('Export ratings (if any)'):
    ratings = st.session_state.get('ratings', [])
    if ratings:
        rdf = pd.DataFrame(ratings)
        st.sidebar.download_button('Download ratings CSV', data=rdf.to_csv(index=False), file_name='ratings.csv')
    else:
        st.sidebar.info('No ratings captured yet.')

st.sidebar.markdown('')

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
# Scoring engine
# -----------------------------

def compute_score(company: Dict[str, Any], profile: Dict[str, Any],
                  prev_invest_text: str) -> Dict[str, Any]:
    """Compute an explainable score and return breakdown and total (0-100).
    Components:
      - sector_match (0-40)
      - stage_match (0-20)
      - traction_score (0-20)
      - history_similarity (0-10)
      - freshness (0-10)
    """
    # Hard filters
    hard_excluded = False
    reasons = []

    # Ticket filter
    if profile.get('min_ticket') is not None and company.get('ticket_max') is not None:
        if company['ticket_max'] < profile['min_ticket'] or company['ticket_min'] > profile['max_ticket']:
            hard_excluded = True
            reasons.append('Ticket outside preferred range')

    # Geography filter (simple contains)
    if profile.get('geography'):
        if profile['geography'].lower() not in company.get('location','').lower():
            # allow if profile geography is empty
            hard_excluded = True
            reasons.append('Location mismatch')

    # Sector match
    sectors_pref = [s.lower() for s in profile.get('sectors', [])]
    company_sectors = [s.lower() for s in company.get('sectors', [])]
    sector_score = 0.0
    if not sectors_pref:
        sector_score = 1.0
    else:
        # exact match increases score
        inter = set(sectors_pref).intersection(set(company_sectors))
        if inter:
            sector_score = 1.0
        else:
            # partial fuzzy: check substrings
            matches = 0
            for ps in sectors_pref:
                for cs in company_sectors:
                    if ps in cs or cs in ps:
                        matches += 1
            sector_score = min(1.0, matches / max(1, len(sectors_pref)))

    # Stage match
    stage_pref = [s.lower() for s in profile.get('stages', [])]
    stage_score = 0.0
    if not stage_pref:
        stage_score = 1.0
    else:
        if company.get('stage','').lower() in stage_pref:
            stage_score = 1.0
        else:
            stage_score = 0.0

    # Traction signals (simple keyword heuristics)
    traction_keywords = ['hiring', 'we are hiring', 'raised', '$', 'seed', 'series', 'pilot', 'mvp']
    traction_count = 0
    for doc in company.get('scraped_docs', []):
        traction_count += keywords_count(doc.get('text','').lower(), ['hiring','hired'])
        traction_count += keywords_count(doc.get('text','').lower(), ['raise','raised','$','seed','series','fund'])
        traction_count += keywords_count(doc.get('text','').lower(), ['pilot','launch','launched','mvp'])
    # normalize to 0..1 assuming up to 5 signals
    traction_score = min(1.0, traction_count / 5.0)

    # History similarity: cosine similarity between company combined text and prev investments text
    company_text = company.get('tagline','') + '\n' + '\n'.join([d['text'] for d in company.get('scraped_docs', [])])
    history_sim = 0.0
    if prev_invest_text.strip():
        history_sim = compute_text_similarity(company_text, prev_invest_text)
        # cap
        history_sim = float(history_sim)
        history_sim = min(1.0, history_sim)

    # Freshness: based on most recent doc date
    freshness_score = 0.0
    dates = []
    for d in company.get('scraped_docs', []):
        try:
            dates.append(datetime.fromisoformat(d['date']))
        except Exception:
            # try parsing YYYY-MM-DD
            try:
                dates.append(datetime.strptime(d['date'], '%Y-%m-%d'))
            except Exception:
                pass
    if dates:
        latest = max(dates)
        latest = latest.replace(tzinfo=tz.tzutc())
        now = datetime.now(tz.tzutc())
        days = (now - latest).days
        if days <= 30:
            freshness_score = 1.0
        elif days <= 90:
            freshness_score = 0.6
        else:
            freshness_score = 0.2

    # Compose weighted score
    weights = {
        'sector': 40,
        'stage': 20,
        'traction': 20,
        'history': 10,
        'freshness': 10
    }
    comp = {
        'sector_match': round(sector_score * weights['sector'], 2),
        'stage_match': round(stage_score * weights['stage'], 2),
        'traction_score': round(traction_score * weights['traction'], 2),
        'history_similarity': round(history_sim * weights['history'], 2),
        'freshness': round(freshness_score * weights['freshness'], 2)
    }
    total = sum(comp.values())

    return {
        'total': int(round(total)),
        'components': comp,
        'hard_excluded': hard_excluded,
        'reasons': reasons
    }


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
        " Use only the provided evidence snippets and always cite URL + date."
        " If you have no evidence, say you don't know. Be concise (max 250 words)."
    )
    evidence_text = ''
    for i, e in enumerate(evidence, start=1):
        evidence_text += f"[{i}] ({e['type']}) {e['text']} -- source: {e['url']} (date: {e['date']})\n"

    prompt = (
        f"User query: {user_query}\n\nEvidence:\n{evidence_text}\n\n"
        "Answer using only the evidence above and list the top supporting snippet numbers."
    )
    try:
        resp = openai.ChatCompletion.create(
            model='gpt-4o-mini',
            messages=[
                {"role": "system", "content": system_p},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.0
        )
        return resp['choices'][0]['message']['content'].strip()
    except Exception as e:
        return f"OpenAI call failed: {e}.\nFalling back to deterministic summarizer.\n\n" + compose_answer_from_evidence(user_query, evidence)


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title='GenAI Investor Scout MVP', layout='wide')

st.title('Aim4Next - GenAI Investor Scout')

# Sidebar: profile & CSV upload
st.sidebar.header('Investor Profile')
min_ticket = st.sidebar.number_input('Min ticket (£)', value=50000, step=5000)
max_ticket = st.sidebar.number_input('Max ticket (£)', value=500000, step=5000)
sectors = st.sidebar.multiselect('Sectors (multi-select)', options=['robotics','healthcare','saas','fintech','logistics','agritech','IT','Cleantech','Webservices',\
    'Industrial','Construction&Property','Retail','ConsumerProducts'], default=['robotics','saas'])
stages = st.sidebar.multiselect('Stages', options=['pre-seed','seed','series-a','growth'], default=['seed'])
geography = st.sidebar.text_input('Geography (e.g. UK, Italy)')
risk = st.sidebar.selectbox('Risk appetite', ['low','medium','high'])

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
    # build a single text blob describing previous investments
    parts = []
    for _, r in prev_df.iterrows():
        parts.append(f"{r.get('name','')}. Sector: {r.get('sector','')}. Stage: {r.get('stage','')}. Notes: {r.get('notes','')}")
    st.session_state['prev_text'] = '\n'.join(parts)

# Buttons
col1, col2 = st.columns([1,3])
with col1:
    if st.button('Run Scout'):
        st.session_state['scouted'] = mock_scout()
        st.success('Scouting done (data loaded).')

    if st.button('Clear Scouted'):
        st.session_state.pop('scouted', None)
        st.success('Cleared scouted results.')

with col2:
    st.markdown('Use the `Run Scout` button to load scouted companies.')

# Load scouted results
scouted = st.session_state.get('scouted', [])

if not scouted:
    st.info('No scouted results yet — press "Run Scout" to load data')
else:
    # Score each company according to profile and previous investments
    profile = {
        'min_ticket': min_ticket,
        'max_ticket': max_ticket,
        'sectors': sectors,
        'stages': stages,
        'geography': geography,
        'risk': risk
    }
    prev_text = st.session_state.get('prev_text','')
    scored_list = []
    for c in scouted:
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

    # Sort by score desc
    scored_list = sorted(scored_list, key=lambda x: x[0]['total_score'], reverse=True)
    print('scored_list ', scored_list)
    # Display summary and top results
    top_k = st.number_input('Show top K results', min_value=1, max_value=50, value=10)
    display = [r for r,c in scored_list][:top_k]

    # A place to keep saved picks
    if 'saved_picks' not in st.session_state:
        st.session_state['saved_picks'] = []

    # Layout: left column list of companies, right column detail/chat
    left_col, right_col = st.columns([1,2])

    with left_col:
        st.subheader('Ranked Candidates')
        for row,c in scored_list:
            with st.expander(f"{row['name']} — score: {row['total_score']}"):
                st.write(row['tagline'])
                st.markdown(f"**Website:** {row['website']}")
                # show mini breakdown
                comps = row['components']
                st.write(pd.DataFrame([comps]).T.rename(columns={0:'points'}))
                cols = st.columns([1,1,1])
                if cols[0].button('Explain score', key=f"explain-{row['company_id']}"):
                    st.session_state['last_explain'] = {'company': c, 'score': row}
                if cols[1].button('Chat', key=f"chat-{row['company_id']}"):
                    st.session_state['chat_company'] = c
                    st.session_state['chat_history'] = []
                if cols[2].button('Save', key=f"save-{row['company_id']}"):
                    st.session_state['saved_picks'].append({'company_id': row['company_id'], 'name': row['name'], 'score': row['total_score'], 'website': row['website']})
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
                else:
                    ans = compose_answer_from_evidence(user_input, ev)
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


# End of file
