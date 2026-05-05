"""
Stanford Faculty Intelligence — app.py
Refactored: deduplicated render, single-pass filtering, analytics dashboard, export.
"""

import io
import json
import streamlit as st
import pandas as pd

from bot import search

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Stanford Faculty Intelligence",
    page_icon="🎓",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE  (single-pass initialisation)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULTS = {
    "raw_results":      [],
    "last_query":       "",
    "last_limit":       5,
    "api_error":        None,
    "scholar_note":     None,
    "ollama_used":      False,
    "expanded_queries": [],
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED SEARCH
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cached_search(q: str, limit: int, use_ai: bool):
    return search(q, limit=limit, use_ollama=use_ai)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def passes_filters(p, min_unified, email_only, scholar_only, grants_only, min_citations):
    if p["unified_score"] < min_unified:
        return False
    if email_only and not p["email"]:
        return False
    if scholar_only and not p["scholar_matched"]:
        return False
    if grants_only and not p.get("active_grants"):
        return False
    if min_citations > 0 and p["scholar_matched"]:
        if (p["citation_count"] or 0) < min_citations:
            return False
    return True


def get_populated_fields(prof):
    counts = {
        "Grants":          len(prof.get("all_grants",      [])),
        "Courses":         len(prof.get("courses_taught",  [])),
        "Honors":          len(prof.get("honors",          [])),
        "Clinical Trials": len(prof.get("clinical_trials", [])),
        "Media Mentions":  len(prof.get("media_mentions",  [])),
        "Links":           len(prof.get("lab_links",       [])) + len(prof.get("other_links", [])),
        "Appointments":    len(prof.get("appointments",    [])),
    }
    return {k: v for k, v in counts.items() if v > 0}


def results_to_dataframe(results: list) -> pd.DataFrame:
    """Flatten result dicts into a tidy DataFrame for analysis & export."""
    rows = []
    for p in results:
        rows.append({
            "Name":              p.get("name", ""),
            "Title":             p.get("title", ""),
            "Email":             p.get("email", ""),
            "Unified Score":     p.get("unified_score", 0),
            "Keyword Score":     p.get("keyword_score", 0),
            "Tier Score":        p.get("tier_score", 0),
            "Semantic Score":    round(p.get("semantic_score", 0), 2),
            "Citations":         p.get("citation_count"),
            "h-index":           p.get("h_index"),
            "Scholar Papers":    p.get("scholar_paper_count"),
            "Publications Listed": p.get("publications_listed", 0),
            "Scholar Matched":   p.get("scholar_matched", False),
            "Match Confidence":  p.get("match_confidence"),
            "Ollama Rank":       p.get("ollama_rank"),
            "Active Grants":     len(p.get("active_grants", [])),
            "All Grants":        len(p.get("all_grants", [])),
            "Courses Taught":    len(p.get("courses_taught", [])),
            "Honors":            len(p.get("honors", [])),
            "Clinical Trials":   len(p.get("clinical_trials", [])),
            "Media Mentions":    len(p.get("media_mentions", [])),
            "Stanford URL":      p.get("url", ""),
            "Scholar ID":        p.get("scholar_id", ""),
            "AI Bio Summary":    p.get("ollama_bio_summary", ""),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# RENDER: single profile card  (called once per result)
# ─────────────────────────────────────────────────────────────────────────────

def render_profile_card(prof, display_rank):
    with st.container(border=True):

        # ── Name, title, badge ────────────────────────────────────────────
        name_col, badge_col = st.columns([5, 1])
        with name_col:
            label = (
                f"🤖 #{prof['ollama_rank']}  👤 {prof['name']}"
                if prof.get("ollama_rank") is not None
                else f"#{display_rank}  👤 {prof['name']}"
            )
            st.subheader(label)
            st.caption(prof["title"])

        with badge_col:
            if prof.get("scholar_matched", False):
                confidence = prof["match_confidence"]
                badge = "🔗 Scholar" + (" ✓✓" if confidence >= 4 else " ✓")
                st.success(badge)
            else:
                st.info("📁 Stanford Only")

        # ── Ollama explanation ────────────────────────────────────────────
        if prof.get("ollama_explanation"):
            st.info(f"💬 **Why ranked here:** {prof['ollama_explanation']}")

        # ── Metrics row ───────────────────────────────────────────────────
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Unified Score",   f"{prof['unified_score']}/100",
                    help="Keyword 40% + Academic rank 20% + Citation impact 40%")
        col2.metric("Semantic Score",  f"{prof['semantic_score']:.1f}",
                    help="Embedding cosine similarity vs query (0–100)")
        col3.metric("Publications",    prof["publications_listed"],
                    help="Total listed on Stanford profile")
        col4.metric("Citations",
                    f"{prof['citation_count']:,}" if prof["citation_count"] is not None else "—",
                    help="Total citations from Semantic Scholar")
        col5.metric("h-index",
                    prof["h_index"] if prof["h_index"] is not None else "—",
                    help="h-index from Semantic Scholar")
        col6.metric("Scholar Papers",
                    prof["scholar_paper_count"] if prof["scholar_paper_count"] is not None else "—",
                    help="Total papers indexed on Semantic Scholar")

        # ── Email ─────────────────────────────────────────────────────────
        if prof["email"]:
            st.write(f"📧 **Email:** {prof['email']}")

        # ── Bio ───────────────────────────────────────────────────────────
        if prof.get("ollama_bio_summary"):
            st.write(f"✨ **AI Bio Summary:** {prof['ollama_bio_summary']}")
            with st.expander("Show Full Uncut Bio"):
                st.write(prof.get("full_bio", prof.get("bio_preview", "")))
        else:
            st.write(f"**Bio:** {prof.get('full_bio', prof.get('bio_preview', ''))}")

        # ── Expandable sections ───────────────────────────────────────────
        if prof.get("appointments"):
            with st.expander(f"🏛️ Academic Appointments ({len(prof['appointments'])})"):
                for appt in prof["appointments"]:
                    st.markdown(f"- {appt}")

        if prof.get("active_grants"):
            with st.expander(f"💰 Active Grants ({len(prof['active_grants'])})"):
                for g in prof["active_grants"]:
                    st.markdown(f"- {g}")
        elif prof.get("all_grants"):
            with st.expander(f"📋 Grants — Historical ({len(prof['all_grants'])})"):
                for g in prof["all_grants"]:
                    st.markdown(f"- {g}")

        if prof.get("courses_taught"):
            with st.expander(f"📚 Courses Taught ({len(prof['courses_taught'])})"):
                for c in prof["courses_taught"]:
                    st.markdown(f"- {c}")

        if prof.get("honors"):
            with st.expander(f"🏆 Honors & Awards ({len(prof['honors'])})"):
                for h in prof["honors"]:
                    st.markdown(f"- {h}")

        if prof.get("clinical_trials"):
            with st.expander(f"🔬 Clinical Trials ({len(prof['clinical_trials'])})"):
                for trial in prof["clinical_trials"]:
                    icon = "🟢" if "active" in trial["status"].lower() else "⚪"
                    parts = [f"{icon} **{trial['title']}**"]
                    if trial["phase"]:
                        parts.append(f" — Phase {trial['phase']}")
                    if trial["nct_id"]:
                        url = f"https://clinicaltrials.gov/study/{trial['nct_id']}"
                        parts.append(f" ([{trial['nct_id']}]({url}))")
                    st.markdown("".join(parts))

        if prof.get("media_mentions"):
            with st.expander(f"📰 Media Mentions ({len(prof['media_mentions'])})"):
                for item in prof["media_mentions"]:
                    parts = [f"- **{item['title']}**"]
                    if item["publication"]:
                        parts.append(f" — *{item['publication']}*")
                    if item["date"]:
                        parts.append(f" ({item['date']})")
                    if item["url"]:
                        parts.append(f" [→]({item['url']})")
                    st.markdown("".join(parts))

        if prof.get("lab_links") or prof.get("other_links"):
            all_links = prof.get("lab_links", []) + prof.get("other_links", [])
            with st.expander(f"🌐 External Links ({len(all_links)})"):
                for link in prof.get("lab_links", []):
                    st.markdown(f"🔬 [{link['label']}]({link['url']})")
                for link in prof.get("other_links", []):
                    st.markdown(f"🔗 [{link['label']}]({link['url']})")

        if prof["recent_papers"]:
            with st.expander(f"📄 Recent Publications ({len(prof['recent_papers'])} shown)"):
                for paper in prof["recent_papers"]:
                    st.markdown(f"- {paper}")
        else:
            st.caption("No publication titles available from the Stanford API.")

        # ── Score Breakdown ───────────────────────────────────────────────
        with st.expander("📊 Score breakdown"):
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Tier Score",    prof["tier_score"],
                       help="Academic seniority: Prof=10, Scientist=7, Lecturer=4, other=1")
            sc2.metric("Keyword Score", prof["keyword_score"],
                       help="Weighted term frequency: title×3, research×2, bio×1")
            sc3.metric("Semantic Score", f"{prof['semantic_score']:.1f}",
                       help="Embedding similarity (0–100)")
            if prof.get("ollama_rank") is not None:
                st.caption(
                    f"Ollama re-rank position: **#{prof['ollama_rank']}** | "
                    f"Match confidence: **{prof['match_confidence']:.1f}**"
                )
            populated = get_populated_fields(prof)
            if populated:
                st.caption(
                    "Hidden fields found: "
                    + " · ".join(f"**{k}** ({v})" for k, v in populated.items())
                )
            else:
                st.caption(
                    "No hidden fields found for this profile. "
                    "Enable the debug toggle in the sidebar to inspect the raw payload."
                )

        # ── Profile Links ─────────────────────────────────────────────────
        link_col1, link_col2 = st.columns(2)
        link_col1.markdown(f"[🔗 Stanford Profile]({prof['url']})")
        if prof["scholar_id"]:
            scholar_url = f"https://www.semanticscholar.org/author/{prof['scholar_id']}"
            link_col2.markdown(f"[📚 Semantic Scholar]({scholar_url})")


# ─────────────────────────────────────────────────────────────────────────────
# RENDER: analytics dashboard
# ─────────────────────────────────────────────────────────────────────────────

def render_analytics(results: list):
    df = results_to_dataframe(results)

    st.subheader("📈 Dataset Analytics")

    # ── Top-level KPIs ────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Profiles",      len(df))
    k2.metric("Scholar Matched",     int(df["Scholar Matched"].sum()))
    k3.metric("With Email",          int(df["Email"].astype(bool).sum()))
    k4.metric("With Active Grants",  int((df["Active Grants"] > 0).sum()))
    k5.metric("Avg Unified Score",   f"{df['Unified Score'].mean():.1f}")

    st.divider()

    # ── Score distributions ───────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Unified Score Distribution**")
        score_bins = pd.cut(df["Unified Score"], bins=[0,20,40,60,80,100],
                            labels=["0-20","21-40","41-60","61-80","81-100"])
        st.bar_chart(score_bins.value_counts().sort_index())

    with col_b:
        st.markdown("**Citations Distribution** *(Scholar-matched only)*")
        cit = df[df["Scholar Matched"] & df["Citations"].notna()]["Citations"]
        if not cit.empty:
            cit_bins = pd.cut(cit, bins=5)
            st.bar_chart(cit_bins.value_counts().sort_index().rename(lambda x: str(x)))
        else:
            st.caption("No Scholar-matched profiles with citation data.")

    st.divider()

    # ── Profile coverage heatmap ──────────────────────────────────────────
    st.markdown("**Data Coverage per Profile** *(which fields are populated)*")
    coverage_cols = [
        "Email", "Active Grants", "All Grants", "Courses Taught",
        "Honors", "Clinical Trials", "Media Mentions",
    ]
    coverage_df = df[["Name"] + coverage_cols].set_index("Name")
    # Convert to 0/1 presence
    presence = (coverage_df > 0).astype(int)
    st.dataframe(
        presence.style.map(lambda v: "background-color: #2ecc71" if v else "background-color: #e74c3c"),
        use_container_width=True,
        height=min(400, 45 + 35 * len(df)),
    )

    st.divider()

    # ── Score correlation table ───────────────────────────────────────────
    st.markdown("**Score Correlations**")
    numeric_cols = ["Unified Score", "Keyword Score", "Tier Score",
                    "Semantic Score", "Citations", "h-index", "Scholar Papers"]
    corr = df[numeric_cols].corr().round(2)
    st.dataframe(corr, use_container_width=True)

    st.divider()

    # ── Raw data table ────────────────────────────────────────────────────
    st.markdown("**Full Results Table** *(sortable, filterable)*")
    st.dataframe(df, use_container_width=True, height=400)


# ─────────────────────────────────────────────────────────────────────────────
# RENDER: export panel
# ─────────────────────────────────────────────────────────────────────────────

def render_export(results: list, query: str):
    df = results_to_dataframe(results)

    st.subheader("📤 Export Data")
    ec1, ec2, ec3 = st.columns(3)

    # CSV
    csv_bytes = df.to_csv(index=False).encode()
    ec1.download_button(
        label="⬇️ Download CSV",
        data=csv_bytes,
        file_name=f"stanford_faculty_{query.replace(' ', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Excel
    excel_buf = io.BytesIO()
    with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
        # Coverage sheet
        coverage_cols = ["Name", "Active Grants", "All Grants", "Courses Taught",
                         "Honors", "Clinical Trials", "Media Mentions"]
        df[coverage_cols].to_excel(writer, index=False, sheet_name="Coverage")
    ec2.download_button(
        label="⬇️ Download Excel",
        data=excel_buf.getvalue(),
        file_name=f"stanford_faculty_{query.replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    # JSON
    json_bytes = json.dumps(results, indent=2, default=str).encode()
    ec3.download_button(
        label="⬇️ Download JSON (raw)",
        data=json_bytes,
        file_name=f"stanford_faculty_{query.replace(' ', '_')}.json",
        mime="application/json",
        use_container_width=True,
    )

    # Email list quick-copy
    emails = [p["email"] for p in results if p.get("email")]
    if emails:
        st.text_area(
            f"📧 Email list ({len(emails)} addresses — copy/paste ready)",
            value=", ".join(emails),
            height=80,
        )


# ─────────────────────────────────────────────────────────────────────────────
# RENDER: main results view  (called ONCE — no duplication)
# ─────────────────────────────────────────────────────────────────────────────

def render_results(
    raw_results, show_debug,
    min_unified, email_only, scholar_only, grants_only, min_citations,
):
    if not raw_results:
        return

    # ── Single pass: filter + aggregate ──────────────────────────────────
    filtered      = []
    matched       = 0
    ollama_ranked = 0
    for p in raw_results:
        if p.get("scholar_matched"):
            matched += 1
        if p.get("ollama_rank") is not None:
            ollama_ranked += 1
        if passes_filters(p, min_unified, email_only, scholar_only, grants_only, min_citations):
            filtered.append(p)

    total   = len(raw_results)
    showing = len(filtered)
    hidden  = total - showing

    # ── Debug panel ───────────────────────────────────────────────────────
    if show_debug:
        first = raw_results[0]
        with st.expander(
            f"🕵️ Debug — Raw Stanford API payload for: {first['name']}",
            expanded=True,
        ):
            st.caption(
                "Full JSON from the Stanford CAP API. "
                "Look for keys like `grants`, `courses`, `websites`, `honors`, "
                "`clinicalTrials`, `appointments`, and `media`."
            )
            raw = first.get("_raw_profile", {})
            if raw:
                st.json(raw)
            else:
                st.warning(
                    "Raw profile not available — make sure `_raw_profile` is "
                    "being set in `extract_hidden_fields()` in bot.py."
                )

    # ── Summary bar ───────────────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)
    col_a.success(
        f"Showing **{showing}** of **{total}** profiles "
        f"for: *{st.session_state.last_query}*"
    )
    col_b.info(f"🔗 **{matched} / {total}** cross-matched with Semantic Scholar")
    if hidden > 0:
        col_c.warning(f"**{hidden}** hidden by active filters")

    # ── Ollama status ─────────────────────────────────────────────────────
    if st.session_state.ollama_used:
        if ollama_ranked > 0:
            st.success(
                f"🤖 Ollama re-ranked top **{ollama_ranked}** candidates. "
                "Order reflects semantic relevance, not just keyword score."
            )
        else:
            st.warning(
                "🤖 Ollama re-ranking was requested but did not complete — "
                "results are sorted by unified score. "
                "Check that Ollama is running on `localhost:11434`."
            )

    st.write("")

    # ── Tab layout: Results | Analytics | Export ──────────────────────────
    tab_results, tab_analytics, tab_export = st.tabs([
        f"🔍 Results ({showing})",
        "📊 Analytics",
        "📤 Export",
    ])

    with tab_results:
        if not filtered:
            st.warning(
                "No profiles match your current filters. "
                "Try lowering the minimum score, reducing the citation threshold, "
                "or disabling the Scholar / email / grants toggles."
            )
        else:
            for display_rank, prof in enumerate(filtered, 1):
                render_profile_card(prof, display_rank)

    with tab_analytics:
        render_analytics(raw_results)

    with tab_export:
        render_export(raw_results, st.session_state.last_query)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("🔍 Search")

    query = st.text_input(
        "Keyword or research area",
        placeholder="e.g. machine learning fairness",
    )

    result_limit = st.selectbox(
        "Max results to fetch",
        options=[3, 5, 10, 20],
        index=1,
    )

    st.divider()
    st.header("🤖 Ollama (AI Layer)")

    use_ollama = st.toggle(
        "Enable AI re-ranking",
        value=True,
        help=(
            "Uses a local llama3 model to:\n"
            "① Expand your query into alternate phrasings\n"
            "② Re-rank the top results semantically\n"
            "③ Generate a one-line explanation per result\n\n"
            "Disable to use keyword + citation scoring only."
        ),
    )

    st.caption(
        "✅ Query expansion + semantic re-ranking active"
        if use_ollama
        else "⚙️ Keyword + citation scoring only"
    )

    search_clicked = st.button("Search Database", use_container_width=True)

    st.divider()
    st.header("⚙️ Filters")
    st.caption("Applied client-side — no extra API call.")

    min_unified = st.slider(
        "Minimum unified score",
        min_value=0, max_value=100, value=0, step=5,
    )
    min_citations = st.number_input(
        "Min citations (Scholar-matched only)",
        min_value=0, value=0, step=500,
    )
    email_only   = st.toggle("Only show profiles with public email",  value=False)
    scholar_only = st.toggle("Only show Scholar-matched profiles",    value=False)
    grants_only  = st.toggle("Only show profiles with active grants", value=False)

    st.divider()
    st.header("🛠️ Developer")
    show_debug = st.toggle(
        "Show raw API payload (first result)",
        value=False,
        help=(
            "Reveals the full JSON from the Stanford CAP API for the top result. "
            "Use this to discover hidden fields like grants, courses, or clinical trials."
        ),
    )

    st.divider()
    st.caption("**Data sources**")
    st.caption("🟢 Stanford Profiles API — identity, bio, email, grants, courses, honors")
    st.caption("🔵 Semantic Scholar — citations, h-index, papers")
    st.caption("🟣 Ollama (llama3) — query expansion + re-ranking")


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH TRIGGER
# ─────────────────────────────────────────────────────────────────────────────

if search_clicked:
    if not query.strip():
        st.error("Please enter a search term.")
    else:
        query_changed = (
            query.strip()  != st.session_state.last_query
            or use_ollama  != st.session_state.ollama_used
            or result_limit != st.session_state.last_limit
        )

        if query_changed or not st.session_state.raw_results:
            spinner_msg = (
                "Expanding query → fetching Stanford + Scholar → AI re-ranking…"
                if use_ollama
                else "Querying Stanford Profiles + Semantic Scholar…"
            )
            with st.spinner(spinner_msg):
                try:
                    results = cached_search(query.strip(), limit=result_limit, use_ai=use_ollama)

                    st.session_state.raw_results      = results
                    st.session_state.last_query       = query.strip()
                    st.session_state.last_limit       = result_limit
                    st.session_state.api_error        = None
                    st.session_state.scholar_note     = None
                    st.session_state.ollama_used      = use_ollama
                    st.session_state.expanded_queries = []

                    if results:
                        matched_count = sum(1 for p in results if p.get("scholar_matched", False))
                        if matched_count == 0:
                            st.session_state.scholar_note = (
                                "No Semantic Scholar cross-matches found for this query. "
                                "Profiles are ranked by Stanford data only."
                            )

                except Exception as e:
                    st.session_state.api_error   = f"{type(e).__name__}: {e}"
                    st.session_state.raw_results = []


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎓 Stanford Faculty Intelligence")

score_desc = (
    "Profiles ranked by **Ollama semantic re-ranking** (AI layer), "
    "with a unified score combining keyword relevance (40%), "
    "academic rank (20%), and citation impact (40%) used as the pre-filter."
    if st.session_state.ollama_used
    else
    "Profiles ranked by a **unified score** combining keyword relevance (40%), "
    "academic rank (20%), and citation impact (40%)."
)
st.markdown(
    "Dual-source academic search across **Stanford Profiles** and **Semantic Scholar**. "
    + score_desc
)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN RENDER  (called exactly once)
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.api_error:
    st.error(f"⚠️ {st.session_state.api_error}")

elif st.session_state.raw_results:
    if st.session_state.scholar_note:
        st.info(f"ℹ️ {st.session_state.scholar_note}")

    render_results(
        raw_results   = st.session_state.raw_results,
        show_debug    = show_debug,
        min_unified   = min_unified,
        email_only    = email_only,
        scholar_only  = scholar_only,
        grants_only   = grants_only,
        min_citations = min_citations,
    )

else:
    st.info(
        "Enter a keyword or research area in the sidebar and click "
        "**Search Database** to begin."
    )
