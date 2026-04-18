"""
NASA Technical Reports Document Intelligence System
Powered by ColPali + Gemini 1.5 Flash

Features:
  - Upload your own PDFs or use pre-indexed NASA dataset
  - ColPali visual retrieval (no OCR, no chunking)
  - Gemini 1.5 Flash VLM answer generation
  - Page-level citation attribution with visual previews
  - Interactive chat history
  - Real-time streaming responses
"""

import os
import sys
import time
import json
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image
from dotenv import load_dotenv

# Add src/ to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

load_dotenv()

# ──────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="NASA DocIntel — Multi-Modal RAG",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 50%, #0d3b56 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid #1e4d7a;
    }

    .main-header h1 {
        font-family: 'Space Mono', monospace;
        color: #e0f4ff;
        font-size: 2rem;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .main-header p {
        color: #7ec8e3;
        margin: 0.5rem 0 0 0;
        font-size: 0.95rem;
    }

    .badge {
        display: inline-block;
        background: #1e4d7a;
        color: #7ec8e3;
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        padding: 3px 10px;
        border-radius: 20px;
        margin-right: 6px;
        margin-top: 8px;
        border: 1px solid #2a6fa8;
    }

    .retrieval-card {
        background: #0d1b2a;
        border: 1px solid #1e4d7a;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .retrieval-card .score-badge {
        background: #0d3b56;
        color: #7ec8e3;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 4px;
    }

    .answer-box {
        background: #0a1628;
        border-left: 3px solid #3a9bd5;
        padding: 1.2rem 1.5rem;
        border-radius: 0 10px 10px 0;
        margin: 1rem 0;
        line-height: 1.7;
    }

    .metric-box {
        background: #0d1b2a;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        text-align: center;
    }

    .metric-box .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.4rem;
        color: #3a9bd5;
        font-weight: 700;
    }

    .metric-box .metric-label {
        font-size: 0.75rem;
        color: #7ec8e3;
        margin-top: 2px;
    }

    .stTextInput > div > div > input {
        background: #0d1b2a !important;
        border: 1px solid #1e4d7a !important;
        color: #e0f4ff !important;
        border-radius: 8px !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #1e4d7a, #0d3b56) !important;
        color: #e0f4ff !important;
        border: 1px solid #2a6fa8 !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.85rem !important;
        letter-spacing: 0.5px;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #2a6fa8, #1e4d7a) !important;
        border-color: #3a9bd5 !important;
    }

    .chat-user {
        background: #111f30;
        border-radius: 10px 10px 2px 10px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #2a6fa8;
        color: #e0f4ff;
    }

    .chat-assistant {
        background: #0a1628;
        border-radius: 10px 10px 10px 2px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #3a9bd5;
        color: #d4eaf7;
    }

    .sidebar-section {
        background: #0d1b2a;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border: 1px solid #1e3a5f;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────
# Initialize session state
# ──────────────────────────────────────────────
def init_state():
    defaults = {
        "retriever": None,
        "generator": None,
        "pipeline_loaded": False,
        "chat_history": [],
        "indexed_files": [],
        "last_retrieval_results": [],
        "total_queries": 0,
        "total_pages_indexed": 0,
        "loading_progress": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ──────────────────────────────────────────────
# Pipeline loading (cached)
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline(index_name: str = "nasa_index"):
    """Load ColPali retriever and Gemini generator (cached across reruns)."""
    from retriever import MultiModalRetriever
    from generator import AnswerGenerator

    retriever = MultiModalRetriever(index_name).load()
    generator = AnswerGenerator().load()
    return retriever, generator


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style='font-family: Space Mono, monospace; color: #7ec8e3; font-size: 0.8rem; 
                    margin-bottom: 1rem; letter-spacing: 1px;'>
         NASA DOC-INTEL v1.0
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Pipeline status ──
    st.markdown("**📡 System Status**")
    api_key_set = bool(os.getenv("GOOGLE_API_KEY"))
    index_exists = (Path("./index/nasa_index")).exists()

    col1, col2 = st.columns(2)
    col1.markdown(
        f"<div class='metric-box'><div class='metric-value'>{'✅' if index_exists else '❌'}</div>"
        f"<div class='metric-label'>Index</div></div>",
        unsafe_allow_html=True,
    )
    col2.markdown(
        f"<div class='metric-box'><div class='metric-value'>{'✅' if api_key_set else '⚠️'}</div>"
        f"<div class='metric-label'>API Key</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Load pipeline ──
    if not st.session_state["pipeline_loaded"]:
        if index_exists:
            if st.button("Load Pipeline", use_container_width=True):
                with st.spinner("Loading ColPali + Gemini..."):
                    try:
                        retriever, generator = load_pipeline("nasa_index")
                        st.session_state["retriever"] = retriever
                        st.session_state["generator"] = generator
                        st.session_state["pipeline_loaded"] = True
                        st.success("Pipeline ready!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Load failed: {e}")
        else:
            st.info("No index found. Run `python src/ingest.py` first, or upload PDFs below.")

    else:
        st.success("Pipeline loaded")

    st.markdown("---")

    # ── Upload PDFs ──
    st.markdown("**Upload PDFs**")
    uploaded = st.file_uploader(
        "Add documents to index",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded:
        st.info(f"{len(uploaded)} PDF(s) selected — run ingestion in terminal to index.")

    st.markdown("---")

    # ── Settings ──
    st.markdown("**Retrieval Settings**")
    top_k = st.slider("Top-K pages", min_value=1, max_value=5, value=3)
    use_reranking = st.checkbox("Enable keyword re-ranking fallback", value=True)

    st.markdown("---")

    # ── Stats ──
    st.markdown("**Session Stats**")
    st.markdown(
        f"""
        <div class='sidebar-section'>
        <div style='color: #7ec8e3; font-size: 0.8rem;'>
        Queries: <b style='color: #3a9bd5;'>{st.session_state['total_queries']}</b><br>
        Chat turns: <b style='color: #3a9bd5;'>{len(st.session_state['chat_history'])}</b>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Clear History", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state["last_retrieval_results"] = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        "<div style='font-size: 0.7rem; color: #3a5a7a;'>DSAI 413 · Assignment 1<br>"
        "ColPali + Gemini 1.5 Flash<br>"
        "Dataset: NASA NTRS (Public Domain)</div>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────
# MAIN CONTENT
# ──────────────────────────────────────────────
st.markdown(
    """
    <div class='main-header'>
    <h1> NASA Document Intelligence</h1>
    <p>Multi-Modal RAG · ColPali Visual Retrieval · Gemini Vision LLM</p>
    <span class='badge'>ColPali v1.2</span>
    <span class='badge'>Gemini 1.5 Flash</span>
    <span class='badge'>NASA NTRS</span>
    <span class='badge'>Late-Interaction MaxSim</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Layout: Chat + Retrieved Pages ──
chat_col, pages_col = st.columns([3, 2])

with chat_col:
    st.markdown("### Document QA Chat")

    # Chat history display
    for turn in st.session_state["chat_history"]:
        if turn["role"] == "user":
            st.markdown(
                f"<div class='chat-user'> {turn['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='chat-assistant'> {turn['content']}</div>",
                unsafe_allow_html=True,
            )

    # Query input
    query = st.text_input(
        "Ask a question about the NASA documents",
        placeholder="e.g. What does the thrust efficiency graph show? What are the mission parameters?",
        label_visibility="collapsed",
        key="query_input",
    )

    col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
    with col_btn1:
        submit = st.button("Search & Answer", use_container_width=True)
    with col_btn2:
        example = st.button("Example", use_container_width=True)
    with col_btn3:
        clear_query = st.button("Clear", use_container_width=True)

    EXAMPLE_QUERIES = [
        "What are the key performance metrics shown in the technical figures?",
        "Describe the main engineering diagram and its components",
        "What experimental data is presented in the tables?",
        "What mathematical equations govern the system described?",
        "What are the primary conclusions of the study?",
    ]

    if example:
        import random
        st.session_state["example_query"] = random.choice(EXAMPLE_QUERIES)
        st.info(f"Example: *{st.session_state['example_query']}*")

    # ── Process query ──
    if submit and query:
        if not st.session_state["pipeline_loaded"]:
            st.error(" Please load the pipeline first (sidebar → ⚡ Load Pipeline)")
        else:
            st.session_state["chat_history"].append({"role": "user", "content": query})
            st.session_state["total_queries"] += 1

            with st.spinner("ColPali retrieving pages..."):
                t0 = time.time()
                try:
                    retriever = st.session_state["retriever"]
                    if use_reranking:
                        results = retriever.retrieve_with_fallback(query, top_k=top_k)
                    else:
                        results = retriever.retrieve(query, top_k=top_k)

                    retrieval_time = time.time() - t0
                    st.session_state["last_retrieval_results"] = results

                except Exception as e:
                    st.error(f"Retrieval error: {e}")
                    results = []
                    retrieval_time = 0

            if results:
                with st.spinner("Gemini generating answer..."):
                    t1 = time.time()
                    try:
                        generator = st.session_state["generator"]
                        answer = generator.generate(query, results, stream=False)
                        gen_time = time.time() - t1
                    except Exception as e:
                        answer = f"Generation error: {e}"
                        gen_time = 0

                # Show timing metrics
                m1, m2, m3 = st.columns(3)
                m1.markdown(
                    f"<div class='metric-box'><div class='metric-value'>{retrieval_time:.2f}s</div>"
                    f"<div class='metric-label'>Retrieval</div></div>",
                    unsafe_allow_html=True,
                )
                m2.markdown(
                    f"<div class='metric-box'><div class='metric-value'>{gen_time:.2f}s</div>"
                    f"<div class='metric-label'>Generation</div></div>",
                    unsafe_allow_html=True,
                )
                m3.markdown(
                    f"<div class='metric-box'><div class='metric-value'>{results[0].score:.3f}</div>"
                    f"<div class='metric-label'>Top Score</div></div>",
                    unsafe_allow_html=True,
                )

                st.session_state["chat_history"].append({"role": "assistant", "content": answer})
                st.rerun()
            else:
                st.warning("No relevant pages found. Try a different query.")


with pages_col:
    st.markdown("### Retrieved Pages")

    results = st.session_state.get("last_retrieval_results", [])

    if not results:
        st.markdown(
            """
            <div style='text-align: center; padding: 3rem 1rem; color: #3a5a7a;
                        border: 1px dashed #1e3a5f; border-radius: 10px;'>
            <div style='font-size: 3rem;'> </div>
            <div style='font-family: Space Mono, monospace; font-size: 0.8rem; margin-top: 1rem;'>
            Retrieved pages will appear here after a query
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for i, result in enumerate(results):
            with st.expander(
                f"Page {i+1} — {result.citation} (score: {result.score:.3f})",
                expanded=(i == 0),
            ):
                # Show the page image
                try:
                    display_img = result.page_image.copy()
                    # Resize for display
                    max_w, max_h = 700, 900
                    w, h = display_img.size
                    scale = min(max_w / w, max_h / h, 1.0)
                    if scale < 1.0:
                        display_img = display_img.resize(
                            (int(w * scale), int(h * scale)), Image.LANCZOS
                        )
                    st.image(display_img, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render page image: {e}")

                # Metadata
                meta = result.metadata
                if meta.get("text_snippet"):
                    st.markdown(
                        f"<div style='font-size: 0.75rem; color: #7ec8e3; "
                        f"background: #0d1b2a; padding: 0.5rem; border-radius: 6px; "
                        f"margin-top: 0.5rem;'>"
                        f"<b>Text preview:</b> {meta['text_snippet'][:200]}...</div>",
                        unsafe_allow_html=True,
                    )

    # ── Architecture diagram ──
    st.markdown("---")
    st.markdown("### Pipeline Architecture")
    st.markdown(
        """
        <div style='font-family: Space Mono, monospace; font-size: 0.7rem; 
                    color: #7ec8e3; background: #0d1b2a; padding: 1rem; 
                    border-radius: 8px; border: 1px solid #1e3a5f; line-height: 2;'>
        PDF Pages → ColPali (ViT patches)<br>
        &nbsp;&nbsp;&nbsp;&nbsp;↓ Multi-vector embeddings<br>
        FAISS Index (MaxSim retrieval)<br>
        &nbsp;&nbsp;&nbsp;&nbsp;↓ Top-K visual pages<br>
        Gemini 1.5 Flash (VLM)<br>
        &nbsp;&nbsp;&nbsp;&nbsp;↓ Grounded answer<br>
        Citation-backed response 
        </div>
        """,
        unsafe_allow_html=True,
    )