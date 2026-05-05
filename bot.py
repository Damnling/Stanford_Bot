"""
Stanford Faculty Intelligence — bot.py
Search pipeline: Stanford CAP → Semantic Scholar → Ollama re-ranking.
"""

import math
import json
import requests
import concurrent.futures
import streamlit as st
from sentence_transformers import SentenceTransformer, util


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING MODEL
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(text):
    return get_embedding_model().encode(text, convert_to_tensor=True)


def compute_semantic_score(query_emb, text_emb):
    return max(0, util.cos_sim(query_emb, text_emb).item() * 100)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

STANFORD_API        = "https://profiles.stanford.edu/proxy/api/cap/search/keyword"
SCHOLAR_API         = "https://api.semanticscholar.org/graph/v1/author/search"
SCHOLAR_FIELDS      = "name,affiliations,paperCount,citationCount,hIndex"

# Minimum confidence to accept a Scholar ↔ Stanford identity match.
MATCH_THRESHOLD     = 2

# How many profiles to send to Ollama for re-ranking.
OLLAMA_RERANK_LIMIT = 8


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA
# ─────────────────────────────────────────────────────────────────────────────

def ask_ollama(prompt, expect_json=False):
    """
    Send a prompt to the local Ollama llama3 instance.
    If expect_json=True, instructs the model to respond ONLY with valid JSON
    and strips any accidental markdown fences before returning.
    """
    url    = "http://localhost:11434/api/generate"
    system = (
        "You are an expert academic research assistant helping rank and evaluate "
        "university faculty by their relevance to a search query. "
        "Be concise, precise, and base your judgements on academic merit."
    )

    full_prompt = f"[SYSTEM]\n{system}\n\n[USER]\n{prompt}"
    if expect_json:
        full_prompt += "\n\nRespond ONLY with valid JSON. No markdown, no backticks, no explanation."

    payload = {
        "model":  "llama3",
        "prompt": full_prompt,
        "stream": False,
    }
    if expect_json:
        payload["format"] = "json"

    response = requests.post(url, json=payload)
    response.raise_for_status()
    text = response.json()["response"].strip()

    if expect_json:
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.lower().startswith("json"):
                text = text[4:]
        text = text.strip().rstrip("`").strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA — QUERY EXPANSION
# ─────────────────────────────────────────────────────────────────────────────

def ollama_expand_query(query):
    """
    Uses Ollama to suggest 2–3 alternative phrasings of the query.
    Falls back to [query] silently if Ollama is unavailable.
    """
    prompt = f"""A user is searching for Stanford faculty with this query: "{query}"

Suggest 2 alternative phrasings that a Stanford professor working on this topic
might use in their bio or research description.
Be specific to academic/research language.

Return a JSON array of strings (just the alternatives, not the original):
["phrase one", "phrase two"]"""

    try:
        raw          = ask_ollama(prompt, expect_json=True)
        alternatives = json.loads(raw)
        if isinstance(alternatives, list):
            seen   = {query.lower()}
            result = [query]
            for alt in alternatives:
                if isinstance(alt, str) and alt.lower() not in seen:
                    seen.add(alt.lower())
                    result.append(alt)
            return result
    except Exception as e:
        print(f"⚠️  Query expansion failed ({type(e).__name__}: {e}). Using original query.")

    return [query]


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA — BUILD CANDIDATE SUMMARY FOR PROMPTING
# ─────────────────────────────────────────────────────────────────────────────

def _build_candidate_block(idx, prof):
    """
    Builds a rich single-candidate text block for Ollama.
    The raw profile dict (_raw_profile) is intentionally excluded.
    """
    lines = [f"[{idx}] {prof['name']} — {prof['title']}"]

    if prof.get("research_desc"):
        lines.append(f"    Research: {prof['research_desc'][:300]}")

    if prof.get("full_bio") and prof["full_bio"] != "No bio available.":
        lines.append(f"    Bio: {prof['full_bio']}")

    if prof.get("citation_count") is not None:
        lines.append(
            f"    Citations: {prof['citation_count']:,}  |  "
            f"h-index: {prof['h_index']}  |  "
            f"Papers: {prof['scholar_paper_count']}"
        )

    if prof.get("recent_papers"):
        lines.append(f"    Recent work: {' / '.join(prof['recent_papers'][:2])}")

    if prof.get("active_grants"):
        lines.append(f"    Active grants: {'; '.join(prof['active_grants'][:2])}")

    if prof.get("honors"):
        lines.append(f"    Honors: {'; '.join(prof['honors'][:2])}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA — RE-RANKING
# ─────────────────────────────────────────────────────────────────────────────

def ollama_rerank(query, profiles):
    """
    Uses Ollama (llama3) to perform a final semantic re-ranking pass over the
    top OLLAMA_RERANK_LIMIT candidates.
    """
    candidates = profiles[:OLLAMA_RERANK_LIMIT]
    if not candidates:
        return profiles

    candidate_blocks = "\n\n".join(
        _build_candidate_block(i, p) for i, p in enumerate(candidates)
    )

    prompt = f"""You are ranking Stanford faculty by how well they match a search query.

Search query: "{query}"

Candidates (index in brackets):
{candidate_blocks}

Task:
1. Rank all candidates from most to least relevant to the query.
2. For each, write ONE sentence explaining why they are or aren't a strong match.
3. Read their full bio and write a 1-2 sentence AI summary of their background.

Return a JSON object in exactly this format (no extra keys):
{{
  "ranking": [2, 0, 3, 1, ...],
  "explanations": {{
    "0": "One sentence about candidate 0.",
    "1": "One sentence about candidate 1.",
    ...
  }},
  "bio_summaries": {{
    "0": "One or two sentences summarizing their bio.",
    "1": "One or two sentences summarizing their bio.",
    ...
  }}
}}"""

    try:
        raw  = ask_ollama(prompt, expect_json=True)
        data = json.loads(raw)

        if not isinstance(data, dict) or "ranking" not in data:
            raise ValueError("Ollama returned JSON, but not in the requested schema.")

        ranking       = data.get("ranking",       [])
        explanations  = data.get("explanations",  {})
        bio_summaries = data.get("bio_summaries", {})

        # Fill in any missing indices so the ranking is always complete.
        expected = set(range(len(candidates)))
        received = set(ranking)
        if not expected.issubset(received):
            ranking = ranking + sorted(expected - received)

        rank_position = {idx: pos + 1 for pos, idx in enumerate(ranking)}
        for i, prof in enumerate(candidates):
            prof["ollama_rank"]        = rank_position.get(i, i + 1)
            prof["ollama_explanation"] = explanations.get(str(i),  "")
            prof["ollama_bio_summary"] = bio_summaries.get(str(i), "")

        reranked = sorted(candidates, key=lambda p: p["ollama_rank"])
        return reranked + profiles[OLLAMA_RERANK_LIMIT:]

    except (json.JSONDecodeError, KeyError, ValueError, requests.RequestException) as e:
        print(f"⚠️  Ollama re-ranking failed ({type(e).__name__}: {e}). Using unified_score order.")
        return profiles


# ─────────────────────────────────────────────────────────────────────────────
# STANFORD — FETCH
# ─────────────────────────────────────────────────────────────────────────────

def get_stanford_results(query):
    """
    Fetches raw profile results from the Stanford CAP API.
    Raises RuntimeError with a user-readable message on any failure.
    """
    try:
        response = requests.get(STANFORD_API, params={"q": query}, timeout=10)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise RuntimeError("Stanford API timed out. Please try again.")
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Stanford API returned HTTP {e.response.status_code}.")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Could not reach Stanford API: {e}")

    try:
        return response.json()["data"]["values"]
    except (KeyError, ValueError):
        raise RuntimeError("Stanford API returned an unexpected data format.")


# ─────────────────────────────────────────────────────────────────────────────
# STANFORD — FACULTY GATE
# ─────────────────────────────────────────────────────────────────────────────

def is_faculty(profile):
    """Returns False for students, postdocs, and other non-faculty roles."""
    title   = profile.get("shortTitle", {}).get("label", {}).get("text", "").lower()
    exclude = ["student", "ph.d", "phd", "postdoctoral", "postdoc", "masters"]
    return not any(word in title for word in exclude)


# ─────────────────────────────────────────────────────────────────────────────
# STANFORD — FILTER + SCORE
# ─────────────────────────────────────────────────────────────────────────────

def filter_results(results, query):
    """
    Filters to faculty profiles containing the exact query phrase, then
    produces three independent scoring signals:

    tier_score     — academic seniority (Professor=10, Scientist/Director=7, ...)
    keyword_score  — weighted term frequency (title×3 | research×2 | bio×1)
    semantic_score — cosine similarity of query embedding vs full profile text
    """
    query_lower = query.lower()
    query_words = query_lower.split()
    query_emb   = embed(query_lower)
    scored      = []

    for r in results:
        profile = r["profile"]

        if not is_faculty(profile):
            continue

        name     = profile.get("displayName", "").lower()
        title    = profile.get("shortTitle", {}).get("label", {}).get("text", "").lower()
        raw_bio  = profile.get("bio", "")
        bio      = (raw_bio.get("text", "") if isinstance(raw_bio, dict) else str(raw_bio)).lower()
        research = str(profile.get("researchDesc", "")).lower()
        full_text = f"{name} {title} {bio} {research}"

        text_emb       = embed(full_text)
        semantic_score = compute_semantic_score(query_emb, text_emb)

        # Exact-phrase gate — query must appear verbatim somewhere in the profile.
        if query_lower not in full_text:
            continue

        # Tier score
        if "professor" in title:
            tier_score = 10
        elif "scientist" in title or "director" in title:
            tier_score = 7
        elif "lecturer" in title or "fellow" in title:
            tier_score = 4
        else:
            tier_score = 1

        # Keyword frequency score
        keyword_score = sum(
            title.count(w)    * 3 +
            research.count(w) * 2 +
            bio.count(w)      * 1
            for w in query_words
        )

        r["tier_score"]      = tier_score
        r["keyword_score"]   = keyword_score
        r["semantic_score"]  = semantic_score
        r["relevance_score"] = tier_score + keyword_score + (semantic_score * 0.15)
        scored.append(r)

    scored.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored


# ─────────────────────────────────────────────────────────────────────────────
# HIDDEN FIELD EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_hidden_fields(profile):
    """
    Safely traverses the raw Stanford CAP profile dict and pulls out
    fields that aren't exposed by the main extraction path.

    Every access uses .get() with a safe default so a missing key never
    crashes the pipeline.
    """
    hidden = {}

    # ── Grants / Funding ─────────────────────────────────────────────────────
    raw_grants = profile.get("grants", [])
    if not isinstance(raw_grants, list):
        raw_grants = []

    active_grants, all_grants = [], []
    for grant in raw_grants:
        if not isinstance(grant, dict):
            continue
        title   = grant.get("title",   "Unnamed Grant").strip()
        status  = grant.get("status",  "").strip()
        sponsor = grant.get("sponsor", "").strip()
        role    = grant.get("role",    "").strip()
        label   = title
        if sponsor:
            label += f" ({sponsor})"
        if role:
            label += f" — {role}"
        all_grants.append(label)
        if status.lower() in ("active", "current"):
            active_grants.append(label)

    hidden["active_grants"] = active_grants
    hidden["all_grants"]    = all_grants

    # ── Courses Taught ────────────────────────────────────────────────────────
    raw_courses = profile.get("courses", [])
    if not isinstance(raw_courses, list):
        raw_courses = []

    courses = []
    for c in raw_courses:
        if not isinstance(c, dict):
            continue
        course_title  = c.get("title",        "").strip()
        course_number = c.get("courseNumber",  "").strip()
        year          = c.get("academicYear",  "").strip()
        if course_title:
            label = f"{course_number} — {course_title}" if course_number else course_title
            if year:
                label += f" ({year})"
            courses.append(label)

    hidden["courses_taught"] = courses

    # ── External Websites / Lab Links ─────────────────────────────────────────
    raw_links = profile.get("websites", [])
    if not isinstance(raw_links, list):
        raw_links = []

    lab_links, other_links = [], []
    for link in raw_links:
        if not isinstance(link, dict):
            continue
        label = link.get("label", "").strip()
        url   = link.get("url",   "").strip()
        if not url:
            continue
        entry = {"label": label or url, "url": url}
        if any(kw in label.lower() for kw in ("lab", "laboratory", "group", "center", "centre")):
            lab_links.append(entry)
        else:
            other_links.append(entry)

    hidden["lab_links"]   = lab_links
    hidden["other_links"] = other_links

    # ── Honors & Awards ───────────────────────────────────────────────────────
    raw_honors = profile.get("honors", [])
    if not isinstance(raw_honors, list):
        raw_honors = []

    honors = []
    for h in raw_honors:
        if not isinstance(h, dict):
            continue
        honor_name = h.get("honor",        "").strip()
        year       = h.get("year",         "").strip()
        org        = h.get("organization", "").strip()
        if honor_name:
            label = honor_name
            if org:
                label += f", {org}"
            if year:
                label += f" ({year})"
            honors.append(label)

    hidden["honors"] = honors

    # ── Media Mentions / Press ────────────────────────────────────────────────
    raw_media = profile.get("media", [])
    if not isinstance(raw_media, list):
        raw_media = []

    media_mentions = []
    for m in raw_media:
        if not isinstance(m, dict):
            continue
        title = m.get("title",           "").strip()
        pub   = m.get("publicationName", "").strip()
        url   = m.get("url",             "").strip()
        date  = m.get("date",            "").strip()
        if title:
            media_mentions.append({"title": title, "publication": pub, "url": url, "date": date})

    hidden["media_mentions"] = media_mentions

    # ── Clinical Trials ───────────────────────────────────────────────────────
    raw_trials = profile.get("clinicalTrials", [])
    if not isinstance(raw_trials, list):
        raw_trials = []

    clinical_trials = []
    for t in raw_trials:
        if not isinstance(t, dict):
            continue
        trial_title = t.get("title",  "").strip()
        status      = t.get("status", "").strip()
        nct_id      = t.get("nctId",  "").strip()
        phase       = t.get("phase",  "").strip()
        if trial_title:
            clinical_trials.append({
                "title":  trial_title,
                "status": status,
                "nct_id": nct_id,
                "phase":  phase,
            })

    hidden["clinical_trials"] = clinical_trials

    # ── Academic Appointments ─────────────────────────────────────────────────
    raw_appts = profile.get("appointments", [])
    if not isinstance(raw_appts, list):
        raw_appts = []

    appointments = []
    for appt in raw_appts:
        if not isinstance(appt, dict):
            continue
        label      = appt.get("label",      {})
        dept       = appt.get("department", {})
        appt_title = (label.get("text", "") if isinstance(label, dict) else str(label)).strip()
        dept_name  = (dept.get("text",  "") if isinstance(dept,  dict) else str(dept)).strip()
        if appt_title:
            entry = appt_title
            if dept_name:
                entry += f" — {dept_name}"
            appointments.append(entry)

    hidden["appointments"] = appointments

    # ── Raw payload preserved for debug expander ──────────────────────────────
    hidden["_raw_profile"] = profile

    return hidden


# ─────────────────────────────────────────────────────────────────────────────
# STANFORD — EXTRACT CLEAN DATA
# ─────────────────────────────────────────────────────────────────────────────

def extract_profile_data(results, limit=10):
    """
    Converts scored API result objects into clean, UI-agnostic dicts.
    Scholar + Ollama fields are pre-populated as None/False so the UI
    never needs .get() fallbacks.

    Hidden fields (grants, courses, websites, honors, media, trials,
    appointments) are extracted via extract_hidden_fields() and merged in.
    """
    clean = []

    for r in results[:limit]:
        profile = r["profile"]

        name  = profile.get("displayName", "N/A")
        title = profile.get("shortTitle", {}).get("label", {}).get("text", "N/A")
        alias = profile.get("alias", "")

        # Bio
        raw_bio  = profile.get("bio", {})
        bio_text = (
            raw_bio.get("text", "No bio available.")
            if isinstance(raw_bio, dict)
            else (str(raw_bio) if raw_bio else "No bio available.")
        )
        bio_preview = bio_text[:147] + "..." if len(bio_text) > 150 else bio_text

        # Publications
        publications  = profile.get("publications", [])
        pub_count     = len(publications)
        sorted_pubs   = sorted(
            publications,
            key=lambda p: int(p.get("year", 0)) if str(p.get("year", "0")).isdigit() else 0,
            reverse=True,
        )
        recent_papers = []
        for pub in sorted_pubs:
            pub_title = pub.get("title", "").strip()
            if pub_title:
                year = pub.get("year", "")
                recent_papers.append(f"{pub_title} ({year})" if year else pub_title)
            if len(recent_papers) == 3:
                break

        # Email
        contacts = profile.get("directoryContacts", [])
        email    = None
        if isinstance(contacts, list):
            for contact in contacts:
                if isinstance(contact, dict) and contact.get("email"):
                    email = contact["email"]
                    break

        # Research description — stored full for Ollama prompts
        research_desc = str(profile.get("researchDesc", "")).strip()

        hidden = extract_hidden_fields(profile)

        record = {
            # Stanford core fields
            "name":                name,
            "title":               title,
            "score":               r.get("relevance_score", 0),
            "tier_score":          r.get("tier_score", 1),
            "keyword_score":       r.get("keyword_score", 0),
            "semantic_score":      r.get("semantic_score", 0),
            "email":               email,
            "publications_listed": pub_count,
            "recent_papers":       recent_papers,
            "bio_preview":         bio_preview,
            "full_bio":            bio_text,
            "research_desc":       research_desc,
            "url":                 f"https://profiles.stanford.edu/{alias}",
            # Scholar fields — populated by match_and_enrich()
            "scholar_matched":     False,
            "scholar_id":          None,
            "citation_count":      None,
            "h_index":             None,
            "scholar_paper_count": None,
            "match_confidence":    0,
            # Unified score — populated by match_and_enrich()
            "unified_score":       0.0,
            "sources":             ["stanford"],
            # Ollama fields — populated by ollama_rerank()
            "ollama_rank":         None,
            "ollama_explanation":  None,
            "ollama_bio_summary":  None,
            # Hidden / extra fields — populated by extract_hidden_fields()
            "active_grants":    hidden.get("active_grants",    []),
            "all_grants":       hidden.get("all_grants",       []),
            "courses_taught":   hidden.get("courses_taught",   []),
            "lab_links":        hidden.get("lab_links",        []),
            "other_links":      hidden.get("other_links",      []),
            "honors":           hidden.get("honors",           []),
            "media_mentions":   hidden.get("media_mentions",   []),
            "clinical_trials":  hidden.get("clinical_trials",  []),
            "appointments":     hidden.get("appointments",     []),
            # Raw profile for debug expander — excluded from Ollama prompts
            "_raw_profile":     hidden.get("_raw_profile",    {}),
        }

        clean.append(record)

    return clean


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC SCHOLAR — FETCH
# ─────────────────────────────────────────────────────────────────────────────

def get_scholar_results(query):
    """
    Fetches up to 25 author candidates from Semantic Scholar in a single call.
    Raises RuntimeError on all failures; caller degrades to Stanford-only.
    """
    try:
        response = requests.get(
            SCHOLAR_API,
            params={"query": query, "fields": SCHOLAR_FIELDS, "limit": 25},
            timeout=10,
        )
        if response.status_code == 429:
            raise RuntimeError(
                "Semantic Scholar rate limit reached. Showing Stanford-only results."
            )
        response.raise_for_status()
    except RuntimeError:
        raise
    except requests.exceptions.Timeout:
        raise RuntimeError("Semantic Scholar API timed out.")
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Semantic Scholar API returned HTTP {e.response.status_code}.")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Could not reach Semantic Scholar: {e}")

    try:
        return response.json().get("data", [])
    except ValueError:
        raise RuntimeError("Unexpected Semantic Scholar response format.")


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-DATABASE — IDENTITY MATCHING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def compute_match_confidence(stanford_name, scholar_author):
    """
    Deterministic confidence score for a Stanford ↔ Scholar identity match.

    Signal                          Points
    ──────────────────────────────  ──────
    Last name exact match           Required gate — returns 0 if fails
    Full first name match           +2
    First initial match only        +1
    "stanford" in affiliations      +2
    Semantic name similarity        up to +2 (scaled)
    """
    s_parts  = stanford_name.lower().strip().split()
    sc_parts = scholar_author.get("name", "").lower().strip().split()

    if not s_parts or not sc_parts:
        return 0
    if s_parts[-1] != sc_parts[-1]:
        return 0

    confidence = 0
    s_first, sc_first = s_parts[0], sc_parts[0]

    if s_first == sc_first:
        confidence += 2
    elif s_first and sc_first and s_first[0] == sc_first[0]:
        confidence += 1

    affiliations = [a.lower() for a in scholar_author.get("affiliations", [])]
    if any("stanford" in a for a in affiliations):
        confidence += 2

    name_similarity = compute_semantic_score(
        embed(stanford_name),
        embed(scholar_author.get("name", ""))
    )
    confidence += name_similarity * 0.02

    return confidence


def match_and_enrich(profiles, scholar_authors):
    """
    Finds the highest-confidence Scholar match for each Stanford profile,
    attaches Scholar data, and computes the unified score.
    """
    for prof in profiles:
        best_author     = None
        best_confidence = 0

        for scholar in scholar_authors:
            conf = compute_match_confidence(prof["name"], scholar)
            if conf > best_confidence:
                best_confidence = conf
                best_author     = scholar

        if best_confidence >= MATCH_THRESHOLD and best_author:
            prof["scholar_matched"]     = True
            prof["scholar_id"]          = best_author.get("authorId")
            prof["citation_count"]      = best_author.get("citationCount")
            prof["h_index"]             = best_author.get("hIndex")
            prof["scholar_paper_count"] = best_author.get("paperCount")
            prof["match_confidence"]    = best_confidence
            prof["sources"]             = ["stanford", "semantic_scholar"]

        prof["unified_score"] = compute_unified_score(
            keyword_score = prof["keyword_score"],
            tier_score    = prof["tier_score"],
            scholar_data  = best_author if best_confidence >= MATCH_THRESHOLD else None,
        )

    return profiles


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED SCORING
# ─────────────────────────────────────────────────────────────────────────────

def compute_unified_score(keyword_score, tier_score, scholar_data):
    """
    Produces a single 0–100 score combining three independent signals.

    With Scholar data:   keyword 40% | rank 20% | citation-impact 40%
    Without Scholar:     keyword 67% | rank 33%

    log10 citation scaling prevents superstars from collapsing others to zero.
    """
    keyword_normalized = min(keyword_score / 30 * 100, 100)
    rank_normalized    = (tier_score / 10) * 100

    if scholar_data:
        citations           = scholar_data.get("citationCount") or 0
        citation_normalized = min(math.log10(max(citations, 1)) / 5 * 100, 100)
        unified = (
            keyword_normalized  * 0.40 +
            rank_normalized     * 0.20 +
            citation_normalized * 0.40
        )
    else:
        unified = keyword_normalized * 0.67 + rank_normalized * 0.33

    return round(unified, 1)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SEARCH FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def search(query, limit=10, use_ollama=True):
    """
    Orchestrates the full pipeline:

      1. (Optional) Ollama query expansion — catch alternative terminology
      2. Stanford fetch + filter + score for each query variant (parallel)
      3. Deduplicate merged results; keep highest score per profile
      4. Semantic Scholar enrichment (soft failure — degrades gracefully)
      5. Unified scoring
      6. (Optional) Ollama re-ranking — semantic final ordering
      7. Return sorted profiles

    Stanford failure → RuntimeError propagates to caller (hard failure).
    Scholar failure  → caught here; Stanford-only results returned.
    Ollama failure   → caught inside helpers; original order preserved.
    """

    # ── Step 1: Query expansion ───────────────────────────────────────────────
    queries = ollama_expand_query(query) if use_ollama else [query]
    if len(queries) > 1:
        print(f"🔍 Expanded query into {len(queries)} variants: {queries}")

    # ── Step 2: Fetch + filter Stanford for all query variants (parallel) ─────
    seen_names    = {}
    ordered_names = []

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_query = {executor.submit(get_stanford_results, q): q for q in queries}

        for future in concurrent.futures.as_completed(future_to_query):
            q = future_to_query[future]
            try:
                raw_results = future.result()
                filtered    = filter_results(raw_results, q)
                batch       = extract_profile_data(filtered, limit=limit * 2)

                for prof in batch:
                    name = prof["name"]
                    if name not in seen_names:
                        seen_names[name] = prof
                        ordered_names.append(name)
                    elif prof["score"] > seen_names[name]["score"]:
                        seen_names[name] = prof

            except RuntimeError:
                if q == query:
                    raise   # Hard failure on the primary query
                continue    # Soft failure on expanded variants

    profiles = [seen_names[n] for n in ordered_names][:limit]

    if not profiles:
        return profiles

    # ── Step 3: Semantic Scholar enrichment ───────────────────────────────────
    scholar_warn = None
    try:
        scholar_authors = get_scholar_results(query)
        profiles        = match_and_enrich(profiles, scholar_authors)
    except RuntimeError as e:
        scholar_warn = str(e)
        for prof in profiles:
            prof["unified_score"] = compute_unified_score(
                keyword_score = prof["keyword_score"],
                tier_score    = prof["tier_score"],
                scholar_data  = None,
            )

    # ── Step 4: Sort by unified score before handing to Ollama ───────────────
    profiles.sort(key=lambda x: x["unified_score"], reverse=True)

    if scholar_warn:
        print(f"⚠️  {scholar_warn}")

    # ── Step 5: Ollama re-ranking ─────────────────────────────────────────────
    if use_ollama:
        print(f"🤖 Sending top {min(OLLAMA_RERANK_LIMIT, len(profiles))} candidates to Ollama…")
        profiles = ollama_rerank(query, profiles)

    return profiles


# ─────────────────────────────────────────────────────────────────────────────
# CLI TEST MODE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🎓 Stanford Faculty Intelligence — Ollama-Powered Search")
    print("Type 'exit' to quit | prefix query with '--no-llm ' to skip Ollama\n")

    while True:
        raw_input = input("Search: ").strip()
        if raw_input.lower() == "exit":
            break

        use_ollama = True
        query      = raw_input
        if raw_input.startswith("--no-llm "):
            use_ollama = False
            query      = raw_input[9:].strip()

        try:
            results = search(query, use_ollama=use_ollama)
            if not results:
                print("No results found.\n")
                continue

            for rank, prof in enumerate(results, 1):
                print(f"\n{'─' * 64}")
                ollama_tag = f"  [Ollama #{prof['ollama_rank']}]" if prof.get("ollama_rank") else ""
                print(f"  #{rank}{ollama_tag}  {prof['name']}  ({prof['title']})")
                print(
                    f"  Unified: {prof['unified_score']}/100  |  "
                    f"Semantic: {prof['semantic_score']:.1f}  |  "
                    f"Sources: {', '.join(prof['sources'])}"
                )
                if prof["scholar_matched"]:
                    cites = f"{prof['citation_count']:,}" if prof["citation_count"] is not None else "N/A"
                    print(
                        f"  Citations: {cites}  |  "
                        f"h-index: {prof['h_index']}  |  "
                        f"Scholar papers: {prof['scholar_paper_count']}"
                    )
                if prof.get("ollama_explanation"):
                    print(f"  💬 {prof['ollama_explanation']}")
                if prof["email"]:
                    print(f"  📧 {prof['email']}")
                if prof["recent_papers"]:
                    print(f"  📄 {prof['recent_papers'][0]}")
                if prof.get("active_grants"):
                    print(f"  💰 Active grants: {len(prof['active_grants'])}")
                if prof.get("honors"):
                    print(f"  🏆 Honors: {prof['honors'][0]}")
            print()

        except RuntimeError as e:
            print(f"Error: {e}\n")