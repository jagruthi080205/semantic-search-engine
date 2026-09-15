import os
import sys
import time
import pandas as pd
import streamlit as st

# Add src to python path
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

try:
    from src.data_loader import fetch_and_prepare_dataset, OUTPUT_CSV, DATA_DIR
    from src.vector_store import VectorSearchEngine, MODEL_NAME
    from src.bm25_search import BM25SearchEngine
    from src.hybrid_search import HybridSearchEngine
    from src.evaluate import TEST_BENCHMARK_QUERIES
except ImportError:
    from data_loader import fetch_and_prepare_dataset, OUTPUT_CSV, DATA_DIR
    from vector_store import VectorSearchEngine, MODEL_NAME
    from bm25_search import BM25SearchEngine
    from hybrid_search import HybridSearchEngine
    from evaluate import TEST_BENCHMARK_QUERIES

# Page Configuration
st.set_page_config(
    page_title="Neural Semantic Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-dense { background-color: #E0E7FF; color: #3730A3; }
    .badge-bm25 { background-color: #FEF3C7; color: #92400E; }
    .badge-hybrid { background-color: #D1FAE5; color: #065F46; }
    .result-card {
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid #E5E7EB;
        background-color: #FAFAFA;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.06);
    }
    .card-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #1F2937;
        margin-bottom: 4px;
    }
    .score-text {
        font-weight: bold;
        color: #2563EB;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Resource Loading & Caching ----------------- #
@st.cache_data
def get_or_create_corpus():
    if not os.path.exists(OUTPUT_CSV):
        df = fetch_and_prepare_dataset(num_samples=1000)
    else:
        df = pd.read_csv(OUTPUT_CSV)
    return df

@st.cache_resource
def init_search_engines():
    df = get_or_create_corpus()
    
    # 1. Dense Vector Engine
    vector_engine = VectorSearchEngine()
    # Check if index needs building
    if vector_engine.collection.count() == 0:
        vector_engine.index_documents(df)
        
    # 2. BM25 Engine
    bm25_engine = BM25SearchEngine(df)
    
    # 3. Hybrid Engine
    hybrid_engine = HybridSearchEngine(vector_engine, bm25_engine)
    
    return vector_engine, bm25_engine, hybrid_engine, df

# Load engines
with st.spinner("Initializing Vector Index & Neural Embeddings..."):
    vector_engine, bm25_engine, hybrid_engine, corpus_df = init_search_engines()

# ----------------- Sidebar Configuration ----------------- #
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/database.png", width=60)
    st.header("⚙️ Search Controls")
    
    search_mode = st.radio(
        "Search Algorithm:",
        options=["Dense Semantic Search", "Traditional BM25 (Keyword)", "Hybrid Search (Dense + BM25)", "Side-by-Side Comparison"],
        index=0
    )
    
    top_k = st.slider("Top Results (K):", min_value=1, max_value=10, value=5)
    
    st.divider()
    st.subheader("📊 System Status")
    st.write(f"• **Corpus Size:** {len(corpus_df):,} documents")
    st.write(f"• **Embedding Model:** `{MODEL_NAME}`")
    st.write(f"• **Vector DB:** `ChromaDB (HNSW + Cosine)`")
    st.write(f"• **Dimensions:** `384 dense vectors`")

    st.divider()
    st.subheader("💡 Example Queries")
    example_options = ["Custom query..."] + [item["query"] for item in TEST_BENCHMARK_QUERIES]
    selected_example = st.selectbox("Quick query presets:", example_options)

# ----------------- Main Interface ----------------- #
st.markdown('<div class="main-title">🔍 Neural Semantic Search Engine</div>', unsafe_allow_html=True)
st.caption("Dense Vector Information Retrieval using Sentence Transformers & ChromaDB Vector Database")

# Query input
default_query = "" if selected_example == "Custom query..." else selected_example
query = st.text_input(
    "Enter a search query or question in natural language:",
    value=default_query,
    placeholder="e.g., how to prevent cardiovascular disease and stroke through nutrition"
)

if query:
    st.markdown("---")
    
    if search_mode == "Side-by-Side Comparison":
        col1, col2 = st.columns(2)
        
        # Dense Search
        with col1:
            st.subheader("🧠 Dense Semantic (ChromaDB)")
            results_dense, lat_dense = vector_engine.search(query, top_k=top_k)
            st.caption(f"⚡ Retrieved in **{lat_dense:.2f} ms**")
            for idx, r in enumerate(results_dense, start=1):
                pct = int(r['score'] * 100)
                st.markdown(f"""
                <div class="result-card">
                    <span class="metric-badge badge-dense">Rank #{idx}</span>
                    <span class="score-text">Relevance: {pct}%</span>
                    <div class="card-title">{r['title']}</div>
                    <p style="color: #4B5563; font-size: 0.9rem;">{r['text'][:220]}...</p>
                    <small style="color: #9CA3AF;">Category: {r['category']}</small>
                </div>
                """, unsafe_allow_html=True)
                
        # BM25 Search
        with col2:
            st.subheader("🔤 Traditional BM25 (Keyword)")
            results_bm25, lat_bm25 = bm25_engine.search(query, top_k=top_k)
            st.caption(f"⚡ Retrieved in **{lat_bm25:.2f} ms**")
            if not results_bm25:
                st.info("No exact keyword matches found for this query in BM25.")
            for idx, r in enumerate(results_bm25, start=1):
                pct = int(r['score'] * 100)
                st.markdown(f"""
                <div class="result-card">
                    <span class="metric-badge badge-bm25">Rank #{idx}</span>
                    <span class="score-text">BM25 Score: {r['raw_bm25_score']}</span>
                    <div class="card-title">{r['title']}</div>
                    <p style="color: #4B5563; font-size: 0.9rem;">{r['text'][:220]}...</p>
                    <small style="color: #9CA3AF;">Category: {r['category']}</small>
                </div>
                """, unsafe_allow_html=True)

    else:
        # Single mode execution
        if search_mode == "Dense Semantic Search":
            results, lat = vector_engine.search(query, top_k=top_k)
            badge_class = "badge-dense"
            engine_title = "🧠 Dense Vector Search (Sentence-Transformers + ChromaDB)"
        elif search_mode == "Traditional BM25 (Keyword)":
            results, lat = bm25_engine.search(query, top_k=top_k)
            badge_class = "badge-bm25"
            engine_title = "🔤 BM25 Lexical Keyword Search"
        else: # Hybrid
            results, lat = hybrid_engine.search(query, top_k=top_k)
            badge_class = "badge-hybrid"
            engine_title = "⚡ Hybrid Search (Dense + BM25 via Reciprocal Rank Fusion)"

        # Metrics bar
        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.metric("Retrieved Documents", len(results))
        with mcol2:
            st.metric("Retrieval Latency", f"{lat:.2f} ms")
        with mcol3:
            st.metric("Engine Selected", search_mode.split(' ')[0])

        st.subheader(f"Results from {engine_title}")

        if not results:
            st.warning("No matching documents found.")
        else:
            for idx, r in enumerate(results, start=1):
                score_val = r['score'] * 100
                with st.expander(f"#{idx} — {r['title']} (Score: {score_val:.1f}%)", expanded=(idx == 1)):
                    st.markdown(f"**Category:** `{r['category']}` | **Document ID:** `{r['doc_id']}` | **Engine:** `{r['engine']}`")
                    st.markdown("---")
                    st.write(r['text'])

else:
    st.info("👆 Type a natural language query above or select one from the sidebar examples to test semantic search!")
