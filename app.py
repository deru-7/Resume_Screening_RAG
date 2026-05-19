"""
app.py  –  Smart Resume Screening with RAG
Streamlit front-end
"""

import streamlit as st
import time
import re
import uuid
from typing import List, Dict

# ── page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="RecruitRAG · Smart Resume Screener",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ───── Fonts ───── */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

/* ───── Tokens ───── */
:root {
  --bg:       #09090f;
  --surface:  #111118;
  --card:     #16161f;
  --card2:    #1c1c28;
  --border:   #27273a;
  --border2:  #35355a;

  --teal:     #00e5c3;
  --teal-dim: #00c9aa33;
  --violet:   #8b5cf6;
  --violet-dim:#8b5cf622;
  --amber:    #f59e0b;
  --amber-dim:#f59e0b22;
  --rose:     #f43f5e;
  --rose-dim: #f43f5e22;
  --sky:      #38bdf8;

  --text:     #e2e8f0;
  --muted:    #64748b;
  --faint:    #2d2d42;

  --radius:   12px;
}

/* ───── Reset ───── */
html, body, [class*="css"] {
  font-family: 'Outfit', sans-serif !important;
  background: var(--bg) !important;
  color: var(--text) !important;
}
.stApp { background: var(--bg) !important; }

/* ───── Scrollbar ───── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 10px; }

/* ───── Hero banner ───── */
.hero {
  background: linear-gradient(135deg, #16161f 0%, #1c1c2e 60%, #1a1030 100%);
  border: 1px solid var(--border);
  border-top: 3px solid var(--teal);
  border-radius: var(--radius);
  padding: 2.2rem 2.8rem;
  margin-bottom: 1.8rem;
  position: relative;
  overflow: hidden;
}
.hero::after {
  content: "RAG";
  position: absolute; right: -8px; top: 50%;
  transform: translateY(-50%);
  font-family: 'JetBrains Mono', monospace;
  font-size: 9rem; font-weight: 700;
  color: var(--teal); opacity: 0.04;
  pointer-events: none;
}
.hero-title {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.9rem; font-weight: 700;
  color: var(--teal) !important;
  letter-spacing: -1px; margin: 0 0 0.3rem;
}
.hero-sub { color: var(--muted); font-size: 0.92rem; margin: 0; }
.hero-pills { margin-top: 1rem; display: flex; gap: 0.5rem; flex-wrap: wrap; }
.hero-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem; padding: 0.22rem 0.7rem;
  border-radius: 20px; border: 1px solid var(--border2);
  color: var(--muted); background: var(--faint);
}

/* ───── Section label ───── */
.slabel {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem; color: var(--muted);
  text-transform: uppercase; letter-spacing: 2.5px;
  margin: 0 0 0.7rem;
}

/* ───── Glass card ───── */
.gcard {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.4rem 1.6rem;
  margin-bottom: 1rem;
  transition: border-color .2s, box-shadow .2s;
}
.gcard:hover { border-color: var(--border2); box-shadow: 0 4px 24px #0006; }

/* ───── Metric pill ───── */
.mpill {
  background: var(--card2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.3rem;
  text-align: center;
}
.mpill .val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 2rem; font-weight: 700; color: var(--teal);
}
.mpill .lbl { color: var(--muted); font-size: 0.75rem; margin-top: 0.15rem; }

/* ───── Rank card ───── */
.rcard {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.5rem 1.8rem;
  margin-bottom: 0.9rem;
  transition: border-color .2s;
}
.rcard-gold   { border-left: 4px solid #fbbf24; }
.rcard-silver { border-left: 4px solid #94a3b8; }
.rcard-bronze { border-left: 4px solid #c97b3a; }
.rcard-other  { border-left: 4px solid var(--border2); }

/* ───── Chips ───── */
.chip {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem; padding: 0.18rem 0.6rem;
  border-radius: 20px; margin: 0.12rem;
}
.chip-teal   { background: var(--teal-dim);   color: var(--teal);   border: 1px solid #00e5c344; }
.chip-rose   { background: var(--rose-dim);   color: var(--rose);   border: 1px solid #f43f5e44; }
.chip-violet { background: var(--violet-dim); color: var(--violet); border: 1px solid #8b5cf644; }
.chip-amber  { background: var(--amber-dim);  color: var(--amber);  border: 1px solid #f59e0b44; }
.chip-muted  { background: var(--faint);      color: var(--muted);  border: 1px solid var(--border); }

/* ───── Score bar ───── */
.bar-track {
  background: var(--faint); border-radius: 20px;
  height: 7px; width: 100%; overflow: hidden; margin-top: 4px;
}
.bar-fill { height: 7px; border-radius: 20px; }

/* ───── Step badge ───── */
.step-badge {
  display: inline-flex; align-items: center; justify-content: center;
  width: 28px; height: 28px;
  border-radius: 50%;
  background: var(--teal-dim);
  border: 1px solid #00e5c366;
  color: var(--teal);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem; font-weight: 700;
  margin-right: 0.5rem;
}

/* ───── Info box ───── */
.ibox {
  background: var(--violet-dim);
  border: 1px solid #8b5cf633;
  border-radius: 8px;
  padding: 0.9rem 1.1rem;
  font-size: 0.85rem; color: #a78bfa;
  margin: 0.8rem 0;
}

/* ───── Verdict banner ───── */
.verdict-great { background: #00e5c311; border: 1px solid #00e5c344; border-radius: 8px; padding: 0.8rem 1rem; }
.verdict-good  { background: #38bdf811; border: 1px solid #38bdf844; border-radius: 8px; padding: 0.8rem 1rem; }
.verdict-poor  { background: #f43f5e11; border: 1px solid #f43f5e44; border-radius: 8px; padding: 0.8rem 1rem; }

/* ───── Streamlit overrides ───── */
div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  font-family: 'Outfit', sans-serif !important;
}
div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {
  border-color: var(--teal) !important;
  box-shadow: 0 0 0 2px var(--teal-dim) !important;
}

.stButton > button {
  background: linear-gradient(135deg, #00c9aa, #00e5c3) !important;
  color: #09090f !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 8px !important;
  letter-spacing: 0.3px !important;
  transition: opacity .15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stTabs [data-baseweb="tab"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.8rem !important;
  color: var(--muted) !important;
}
.stTabs [aria-selected="true"] { color: var(--teal) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--teal) !important; }

.stExpander {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

.stSidebar > div { background: var(--surface) !important; }
.stSidebar .stSlider > div > div { background: var(--teal) !important; }

[data-testid="stSelectbox"] > div > div {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
}

.element-container { margin-bottom: 0.4rem !important; }

hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ── Lazy imports (avoid crashing on import errors) ─────────────────────────
@st.cache_resource(show_spinner=False)
def get_pipeline():
    from rag_pipeline import ResumeRAGPipeline
    return ResumeRAGPipeline()


# ── Helpers ────────────────────────────────────────────────────────────────
def bar(pct: float, color: str = "var(--teal)"):
    st.markdown(
        f'<div class="bar-track"><div class="bar-fill" '
        f'style="width:{pct}%;background:{color};"></div></div>',
        unsafe_allow_html=True,
    )


def chips(items: List[str], cls: str):
    if not items:
        return
    html = " ".join(f'<span class="chip {cls}">{s}</span>' for s in items)
    st.markdown(html, unsafe_allow_html=True)


def rank_card_class(rank: int) -> str:
    return {1: "rcard rcard-gold", 2: "rcard rcard-silver", 3: "rcard rcard-bronze"}.get(rank, "rcard rcard-other")


def score_color(score: float) -> str:
    if score >= 75: return "var(--teal)"
    if score >= 50: return "var(--sky)"
    if score >= 35: return "var(--amber)"
    return "var(--rose)"


# ── Pipeline loader ────────────────────────────────────────────────────────
def load_pipeline_with_status():
    status_placeholder = st.empty()
    status_placeholder.markdown('<div class="ibox">⏳ Loading NLP models (spaCy · NLTK · FastEmbed)… first run may take ~30 s</div>', unsafe_allow_html=True)
    pipe = get_pipeline()
    status_placeholder.empty()
    return pipe


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Scoring Weights")
        st.caption("Must sum ≤ 1.0  (remainder goes to semantic)")

        w_skills = st.slider("🧩 Skill Match",    0.10, 0.70, 0.40, 0.05)
        w_sem    = st.slider("🔍 Semantic (RAG)", 0.10, 0.60, 0.35, 0.05)
        w_exp    = st.slider("📅 Experience",     0.05, 0.40, 0.15, 0.05)
        w_edu    = st.slider("🎓 Education",      0.05, 0.30, 0.10, 0.05)

        total_w = w_skills + w_sem + w_exp + w_edu
        if abs(total_w - 1.0) > 0.01:
            st.warning(f"Weights sum to {total_w:.2f} – normalising automatically.")

        st.markdown("---")
        st.markdown("### 🔬 RAG Architecture")
        st.markdown("""
| Layer | Tool |
|-------|------|
| Text NLP | **spaCy** en_core_web_sm |
| Tokenise/Lemma | **NLTK** |
| Embeddings | **FastEmbed** bge-small-en |
| Vector DB | **Qdrant** in-memory |
| Retrieval | Cosine ANN search |
| Re-rank | Multi-factor scoring |
""")
        st.markdown("---")
        top_k = st.number_input("Max candidates to return", 1, 20, 5)

    # normalise weights
    n = w_skills + w_sem + w_exp + w_edu
    weights = {
        "skills":     w_skills / n,
        "semantic":   w_sem    / n,
        "experience": w_exp    / n,
        "education":  w_edu    / n,
    }
    return weights, int(top_k)


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 – JOB DESCRIPTION
# ══════════════════════════════════════════════════════════════════════════
def tab_jd():
    from sample_data import SAMPLE_JDS

    st.markdown('<p class="slabel">Step 1 · Define the Role</p>', unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 2])
    with col_l:
        use_sample = st.checkbox("Load a sample JD", value=True)
        if use_sample:
            jd_choice = st.selectbox("Choose sample", list(SAMPLE_JDS.keys()))
        jd_title = st.text_input("Job Title", value=jd_choice if use_sample else "", placeholder="e.g. Senior ML Engineer")

    with col_r:
        sample_text = SAMPLE_JDS[jd_choice]["text"] if use_sample else ""
        jd_text = st.text_area(
            "Job Description",
            value=sample_text,
            height=320,
            placeholder="Paste the full job description here…",
        )

    if jd_text and jd_title:
        pipe = load_pipeline_with_status()
        from rag_pipeline import JobDescription
        jd = JobDescription(title=jd_title, jd_text=jd_text)
        pipe.process_jd(jd)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="mpill"><div class="val">{len(jd.required_skills)}</div><div class="lbl">Skills detected</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="mpill"><div class="val">{int(jd.min_experience)}+</div><div class="lbl">Years required</div></div>', unsafe_allow_html=True)
        with col3:
            edu_str = jd.education_req[0].upper() if jd.education_req else "—"
            st.markdown(f'<div class="mpill"><div class="val" style="font-size:1.2rem;padding-top:0.4rem">{edu_str}</div><div class="lbl">Education</div></div>', unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<p class="slabel">Detected Required Skills</p>', unsafe_allow_html=True)
        chips(jd.required_skills, "chip-teal")

        st.session_state["jd_obj"] = jd

    return jd_title, jd_text


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 – CANDIDATES
# ══════════════════════════════════════════════════════════════════════════
def tab_candidates():
    from sample_data import SAMPLE_CANDIDATES

    st.markdown('<p class="slabel">Step 2 · Load Candidate Resumes</p>', unsafe_allow_html=True)

    if "candidates_raw" not in st.session_state:
        st.session_state["candidates_raw"] = []

    col_a, col_b = st.columns([3, 2])
    with col_a:
        use_samples = st.checkbox("Load sample candidates", value=True)
        if use_samples and not st.session_state["candidates_raw"]:
            st.session_state["candidates_raw"] = [
                {"name": c["name"], "text": c["resume"]}
                for c in SAMPLE_CANDIDATES
            ]

    # Add new candidate
    with st.expander("➕  Add a new candidate"):
        new_name = st.text_input("Full Name", key="new_name")
        new_resume = st.text_area("Paste Resume Text", height=220, key="new_resume")
        if st.button("Add Candidate") and new_name.strip() and new_resume.strip():
            st.session_state["candidates_raw"].append({"name": new_name.strip(), "text": new_resume.strip()})
            st.success(f"✅ {new_name.strip()} added.")
            st.rerun()

    # List current candidates
    cands = st.session_state.get("candidates_raw", [])
    if cands:
        st.markdown(f'<p class="slabel">{len(cands)} candidates in pool</p>', unsafe_allow_html=True)
        for i, c in enumerate(cands):
            col1, col2, col3 = st.columns([4, 1, 1])
            with col1:
                st.markdown(f"**{i+1}. {c['name']}**  `{len(c['text'].split())} words`")
            with col2:
                if st.button("👁 View", key=f"view_{i}"):
                    st.session_state[f"show_{i}"] = not st.session_state.get(f"show_{i}", False)
            with col3:
                if st.button("🗑", key=f"del_{i}"):
                    st.session_state["candidates_raw"].pop(i)
                    st.rerun()
            if st.session_state.get(f"show_{i}"):
                with st.expander(f"Resume – {c['name']}", expanded=True):
                    st.text(c["text"][:3000])
    else:
        st.markdown('<div class="ibox">No candidates yet. Enable sample data or add manually above.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 – SCREEN & RESULTS
# ══════════════════════════════════════════════════════════════════════════
def tab_results(weights: Dict, top_k: int):
    st.markdown('<p class="slabel">Step 3 · Run RAG Screening</p>', unsafe_allow_html=True)

    jd_obj  = st.session_state.get("jd_obj")
    cands_r = st.session_state.get("candidates_raw", [])

    if not jd_obj:
        st.markdown('<div class="ibox">⬅️  Complete the <b>Job Description</b> tab first.</div>', unsafe_allow_html=True)
        return
    if not cands_r:
        st.markdown('<div class="ibox">⬅️  Add candidates in the <b>Candidates</b> tab first.</div>', unsafe_allow_html=True)
        return

    if st.button("⚡  Run RAG Screening", use_container_width=True):
        from rag_pipeline import Candidate, ResumeRAGPipeline

        pipe = load_pipeline_with_status()
        candidates = [Candidate(name=c["name"], resume_text=c["text"]) for c in cands_r]

        progress_bar = st.progress(0, text="Embedding resumes…")
        time.sleep(0.3)
        progress_bar.progress(30, text="Storing in Qdrant vector DB…")
        time.sleep(0.3)
        progress_bar.progress(60, text="Running semantic retrieval…")

        results = pipe.screen(candidates, jd_obj, weights=weights, top_k=top_k)

        progress_bar.progress(90, text="Multi-factor re-ranking…")
        time.sleep(0.2)
        progress_bar.progress(100, text="Done!")
        time.sleep(0.3)
        progress_bar.empty()

        st.session_state["results"] = results

    if "results" not in st.session_state:
        return

    results = st.session_state["results"]
    if not results:
        st.warning("No results returned. Check that your JD and candidates are populated.")
        return

    # ── Summary metrics ────────────────────────────────────────────────
    st.markdown("---")
    top_score  = results[0].total_score
    avg_score  = sum(r.total_score for r in results) / len(results)
    qualified  = sum(1 for r in results if r.total_score >= 60)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, len(results),         "Screened"),
        (c2, f"{top_score:.0f}%",  "Top Score"),
        (c3, f"{avg_score:.0f}%",  "Avg Score"),
        (c4, qualified,            "Qualified ≥60%"),
    ]:
        with col:
            st.markdown(f'<div class="mpill"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

    # ── Ranked cards ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="slabel">Candidate Rankings</p>', unsafe_allow_html=True)

    rank_icon = {1: "🥇", 2: "🥈", 3: "🥉"}

    for r in results:
        icon  = rank_icon.get(r.rank, f"#{r.rank}")
        cls   = rank_card_class(r.rank)
        color = score_color(r.total_score)

        verdict_cls  = "verdict-great" if r.total_score >= 75 else ("verdict-good" if r.total_score >= 50 else "verdict-poor")
        verdict_text = "🟢 Strong match" if r.total_score >= 75 else ("🟡 Partial match" if r.total_score >= 50 else "🔴 Weak match")

        with st.expander(
            f"{icon}  {r.candidate.name}   —   {r.total_score:.1f}% overall match",
            expanded=(r.rank == 1),
        ):
            st.markdown(f'<div class="{verdict_cls}">{verdict_text} · {r.explanation}</div>', unsafe_allow_html=True)
            st.markdown("")

            col_left, col_right = st.columns([3, 2])

            with col_left:
                st.markdown('<p class="slabel">Score Breakdown</p>', unsafe_allow_html=True)
                for label, val, col_clr in [
                    ("Overall",         r.total_score,        color),
                    ("Skill Match",     r.skill_match_score,  "var(--teal)"),
                    ("Semantic (RAG)",  r.semantic_score,     "var(--violet)"),
                    ("Experience",      r.experience_score,   "var(--sky)"),
                    ("Education",       r.education_score,    "var(--amber)"),
                ]:
                    st.markdown(
                        f"<small style='color:var(--muted)'>{label}</small>"
                        f"&ensp;<b style='color:{col_clr}'>{val:.1f}%</b>",
                        unsafe_allow_html=True,
                    )
                    bar(val, col_clr)
                    st.markdown("")

            with col_right:
                st.markdown('<p class="slabel">Candidate Details</p>', unsafe_allow_html=True)

                exp_col = "var(--teal)" if r.candidate.experience_years >= (r.candidate.experience_years) else "var(--amber)"
                st.markdown(
                    f"📅 **Experience:** {r.candidate.experience_years:.0f} yrs &nbsp;"
                    f"📚 **Education:** `{', '.join(r.candidate.education[:2]) or 'N/A'}`"
                )
                if r.candidate.organizations:
                    orgs = list(set(r.candidate.organizations))[:4]
                    st.markdown(f"🏢 **Companies:** {', '.join(orgs)}")

                st.markdown("")
                st.markdown('<p class="slabel">Skills</p>', unsafe_allow_html=True)
                st.markdown("✅ **Matched**")
                chips(r.matched_skills or ["—"], "chip-teal")
                st.markdown("❌ **Missing**")
                chips(r.missing_skills or ["—"], "chip-rose")
                if r.bonus_skills:
                    st.markdown("➕ **Bonus**")
                    chips(r.bonus_skills, "chip-violet")

    # ── Download ───────────────────────────────────────────────────────
    st.markdown("---")
    import json as _json

    report = []
    for r in results:
        report.append({
            "rank": r.rank,
            "name": r.candidate.name,
            "total_score": r.total_score,
            "semantic_score": r.semantic_score,
            "skill_match_score": r.skill_match_score,
            "experience_score": r.experience_score,
            "education_score": r.education_score,
            "matched_skills": r.matched_skills,
            "missing_skills": r.missing_skills,
            "bonus_skills": r.bonus_skills,
            "experience_years": r.candidate.experience_years,
            "education": r.candidate.education,
            "explanation": r.explanation,
        })

    st.download_button(
        label="⬇️  Download Results (JSON)",
        data=_json.dumps(report, indent=2),
        file_name="rag_screening_results.json",
        mime="application/json",
    )


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 – ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════
def tab_architecture():
    st.markdown("""
## 🏗️ RAG Pipeline Architecture

```
  ┌─────────────────────────────────────────────────────────────────┐
  │                   Smart Resume Screening RAG                    │
  └─────────────────────────────────────────────────────────────────┘

  JOB DESCRIPTION                     RESUME CORPUS
       │                                    │
       ▼                                    ▼
  ┌──────────┐                      ┌──────────────┐
  │  spaCy   │  NER · tokenise      │  spaCy/NLTK  │  NER · lemmatise
  │  NLTK    │  lemmatise           │  Feature Ext │  skill · exp · edu
  └────┬─────┘                      └──────┬───────┘
       │                                   │
       ▼                                   ▼
  ┌──────────┐                      ┌──────────────┐
  │FastEmbed │  bge-small-en-v1.5   │  FastEmbed   │  same model
  └────┬─────┘  384-d embedding     └──────┬───────┘
       │                                   │
       │                            ┌──────▼───────┐
       │                            │    Qdrant    │  in-memory
       │                            │  Vector DB   │  cosine ANN
       │                            └──────┬───────┘
       │                                   │
       └───────── query vector ────────────►  semantic retrieval
                                           │
                                    ┌──────▼───────┐
                                    │  Re-ranker   │  multi-factor
                                    │              │  skill 40%
                                    │              │  semantic 35%
                                    │              │  experience 15%
                                    │              │  education 10%
                                    └──────┬───────┘
                                           │
                                    ┌──────▼───────┐
                                    │   Results    │  ranked + explained
                                    └──────────────┘
```

### Why RAG for resume screening?

| Approach | Problem |
|----------|---------|
| Keyword matching | Misses synonyms ("ML" vs "Machine Learning"), context |
| TF-IDF | No semantic understanding, brittle to phrasing |
| **RAG (this app)** | Dense embeddings capture meaning; Qdrant enables fast ANN retrieval across thousands of resumes |

### Component Details

**spaCy** — Named Entity Recognition extracts organisations, persons, locations from free-text resumes. Dependency parsing enables structured information extraction.

**NLTK** — Tokenisation, lemmatisation, and stopword removal pre-process raw text before embedding. WordNet lemmatizer normalises skill variants ("running" → "run").

**FastEmbed (BAAI/bge-small-en-v1.5)** — Lightweight 384-dimensional sentence embeddings. Quantised for fast CPU inference. Captures semantic meaning far beyond keyword overlap.

**Qdrant** — High-performance vector database with approximate nearest-neighbour search. In-memory mode used here; swap to `QdrantClient(url="...")` for production with persistence.

**Multi-factor Re-ranking** — Pure semantic search has noise; the re-ranker combines semantic similarity with explicit skill gap analysis, experience comparison, and education-level matching for explainable decisions.
""")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    # Hero
    st.markdown("""
    <div class="hero">
      <div class="hero-title">⚡ RecruitRAG</div>
      <p class="hero-sub">Smart Resume Screening powered by Retrieval-Augmented Generation</p>
      <div class="hero-pills">
        <span class="hero-pill">spaCy</span>
        <span class="hero-pill">NLTK</span>
        <span class="hero-pill">FastEmbed · bge-small-en</span>
        <span class="hero-pill">Qdrant Vector DB</span>
        <span class="hero-pill">Cosine ANN</span>
        <span class="hero-pill">Multi-factor Re-rank</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Pipeline init indicator
    weights, top_k = render_sidebar()

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋  Job Description",
        "👥  Candidates",
        "⚡  Screen & Results",
        "🏗️  Architecture",
    ])

    with tab1:
        tab_jd()

    with tab2:
        tab_candidates()

    with tab3:
        tab_results(weights, top_k)

    with tab4:
        tab_architecture()


if __name__ == "__main__":
    main()
