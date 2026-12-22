import json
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
    from src.reranker import CrossEncoderReranker, RerankedHybridSearchEngine, DEFAULT_RERANKER_MODEL
    from src.evaluate import TEST_BENCHMARK_QUERIES
except ImportError:
    from data_loader import fetch_and_prepare_dataset, OUTPUT_CSV, DATA_DIR
    from vector_store import VectorSearchEngine, MODEL_NAME
    from bm25_search import BM25SearchEngine
    from hybrid_search import HybridSearchEngine
    from reranker import CrossEncoderReranker, RerankedHybridSearchEngine, DEFAULT_RERANKER_MODEL
    from evaluate import TEST_BENCHMARK_QUERIES

BENCHMARK_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "benchmark_results.json")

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
    .badge-rerank { background-color: #FCE7F3; color: #9D174D; }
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

@st.cache_resource
def init_reranked_engine(_hybrid_engine):
    """Lazy-load Cross-Encoder only when selected to keep startup fast and RAM low."""
    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL)
    return RerankedHybridSearchEngine(_hybrid_engine, reranker, candidate_pool=30)


@st.cache_data
def load_benchmark_results():
    if not os.path.exists(BENCHMARK_JSON):
        return None
    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


# Load engines
with st.spinner("Initializing Vector Index & Neural Embeddings..."):
    vector_engine, bm25_engine, hybrid_engine, corpus_df = init_search_engines()

# ----------------- Sidebar Configuration ----------------- #
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/database.png", width=60)
    st.header("⚙️ Search Controls")

    search_mode = st.radio(
        "Search Algorithm:",
        options=[
            "Hybrid Search (Dense + BM25)",
            "Dense Semantic Search",
            "Traditional BM25 (Keyword)",
            "Hybrid + Cross-Encoder Reranker",
            "Side-by-Side Comparison",
        ],
        index=0,
    )

    top_k = st.slider("Top Results (K):", min_value=1, max_value=10, value=5)

    st.divider()
    st.subheader("📊 System Status")
    st.write(f"• **Corpus Size:** {len(corpus_df):,} documents")
    st.write(f"• **Embedding Model:** `{MODEL_NAME}`")
    st.write(f"• **Reranker (optional):** `ms-marco-MiniLM-L-6-v2`")
    st.write(f"• **Vector DB:** `ChromaDB (HNSW + Cosine)`")
    st.write(f"• **Dimensions:** `384 dense vectors`")

    st.divider()
    st.subheader("💡 Example Queries")
    example_options = ["Custom query..."] + [item["query"] for item in TEST_BENCHMARK_QUERIES]
    selected_example = st.selectbox("Quick query presets:", example_options)

# ----------------- Main Interface ----------------- #
st.markdown('<div class="main-title">🔍 Neural Semantic Search Engine</div>', unsafe_allow_html=True)
st.caption("Hybrid Information Retrieval (BM25 + ChromaDB + RRF + Cross-Encoder) benchmarked on BEIR/SciFact")

tab_search, tab_bench = st.tabs(["🔍 Interactive Search", "📊 BEIR/SciFact Benchmark"])

with tab_search:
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
            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("🧠 Dense (ChromaDB)")
                results_dense, lat_dense = vector_engine.search(query, top_k=top_k)
                st.caption(f"⚡ Retrieved in **{lat_dense:.2f} ms**")
                for idx, r in enumerate(results_dense, start=1):
                    pct = int(r['score'] * 100)
                    st.markdown(f"""
                    <div class="result-card">
                        <span class="metric-badge badge-dense">Rank #{idx}</span>
                        <span class="score-text">Relevance: {pct}%</span>
                        <div class="card-title">{r['title']}</div>
                        <p style="color: #4B5563; font-size: 0.9rem;">{r['text'][:180]}...</p>
                        <small style="color: #9CA3AF;">Category: {r['category']}</small>
                    </div>
                    """, unsafe_allow_html=True)

            with col2:
                st.subheader("🔤 BM25 (Keyword)")
                results_bm25, lat_bm25 = bm25_engine.search(query, top_k=top_k)
                st.caption(f"⚡ Retrieved in **{lat_bm25:.2f} ms**")
                if not results_bm25:
                    st.info("No exact keyword matches found for this query in BM25.")
                for idx, r in enumerate(results_bm25, start=1):
                    st.markdown(f"""
                    <div class="result-card">
                        <span class="metric-badge badge-bm25">Rank #{idx}</span>
                        <span class="score-text">BM25: {r['raw_bm25_score']}</span>
                        <div class="card-title">{r['title']}</div>
                        <p style="color: #4B5563; font-size: 0.9rem;">{r['text'][:180]}...</p>
                        <small style="color: #9CA3AF;">Category: {r['category']}</small>
                    </div>
                    """, unsafe_allow_html=True)

            with col3:
                st.subheader("⚡ Hybrid (RRF)")
                results_hyb, lat_hyb = hybrid_engine.search(query, top_k=top_k)
                st.caption(f"⚡ Retrieved in **{lat_hyb:.2f} ms**")
                for idx, r in enumerate(results_hyb, start=1):
                    pct = int(r['score'] * 100)
                    st.markdown(f"""
                    <div class="result-card">
                        <span class="metric-badge badge-hybrid">Rank #{idx}</span>
                        <span class="score-text">RRF Norm: {pct}%</span>
                        <div class="card-title">{r['title']}</div>
                        <p style="color: #4B5563; font-size: 0.9rem;">{r['text'][:180]}...</p>
                        <small style="color: #9CA3AF;">Category: {r['category']}</small>
                    </div>
                    """, unsafe_allow_html=True)

        else:
            # Single mode execution
            if search_mode == "Dense Semantic Search":
                results, lat = vector_engine.search(query, top_k=top_k)
                engine_title = "🧠 Dense Vector Search (Sentence-Transformers + ChromaDB)"
                short_name = "Dense"
            elif search_mode == "Traditional BM25 (Keyword)":
                results, lat = bm25_engine.search(query, top_k=top_k)
                engine_title = "🔤 BM25 Lexical Keyword Search"
                short_name = "BM25"
            elif search_mode == "Hybrid + Cross-Encoder Reranker":
                with st.spinner("Running 2-stage Hybrid RRF + Cross-Encoder reranking on CPU..."):
                    reranked_engine = init_reranked_engine(hybrid_engine)
                    results, lat = reranked_engine.search(query, top_k=top_k)
                engine_title = "🎯 Hybrid RRF + Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"
                short_name = "Hybrid+CE"
            else:  # Hybrid
                results, lat = hybrid_engine.search(query, top_k=top_k)
                engine_title = "⚡ Hybrid Search (Dense + BM25 via Reciprocal Rank Fusion)"
                short_name = "Hybrid"

            # Metrics bar
            mcol1, mcol2, mcol3 = st.columns(3)
            with mcol1:
                st.metric("Retrieved Documents", len(results))
            with mcol2:
                st.metric("Retrieval Latency", f"{lat:.2f} ms")
            with mcol3:
                st.metric("Engine Selected", short_name)

            st.subheader(f"Results from {engine_title}")

            if not results:
                st.warning("No matching documents found.")
            else:
                for idx, r in enumerate(results, start=1):
                    score_val = r['score'] * 100
                    extra_meta = ""
                    if "stage1_rank" in r:
                        extra_meta = f" | **Stage-1 RRF Rank:** `#{r['stage1_rank']}`"
                    with st.expander(f"#{idx} — {r['title']} (Score: {score_val:.1f}%)", expanded=(idx == 1)):
                        st.markdown(f"**Category:** `{r['category']}` | **Document ID:** `{r['doc_id']}` | **Engine:** `{r['engine']}`{extra_meta}")
                        st.markdown("---")
                        st.write(r['text'])

    else:
        st.info("👆 Type a natural language query above or select one from the sidebar examples to test semantic search!")

with tab_bench:
    st.subheader("📊 BEIR / SciFact Retrieval Benchmark & Failure Analysis")
    bench = load_benchmark_results()

    if not bench:
        st.warning("Benchmark results file (`results/benchmark_results.json`) not found. Run `python src/benchmark_eval.py` to generate it.")
    else:
        meta = bench["meta"]
        summaries = bench["summaries"]
        analysis = bench["analysis"]

        st.caption(
            f"Dataset: **{meta['dataset']}** (`{meta['split']}` split) · "
            f"**{meta['corpus_size']:,} abstracts** · "
            f"**{meta['num_eval_queries']} human-annotated test queries** · "
            f"Candidate pool: `Top-{meta['candidate_pool']}` · "
            f"Run: `{meta['generated_at_utc']}`"
        )

        # Highlight KPI row
        hybrid_row = next((s for s in summaries if "Hybrid RRF (k=60)" in s["pipeline"]), summaries[0])
        bm25_row = next((s for s in summaries if "BM25" in s["pipeline"]), summaries[0])
        rerank_row = next((s for s in summaries if "Reranker" in s["pipeline"]), None)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Hybrid Recall@10",
            f"{hybrid_row['recall@10']:.4f}",
            f"+{(hybrid_row['recall@10'] - bm25_row['recall@10']) * 100:.1f} pp vs BM25",
        )
        k2.metric(
            "Hybrid NDCG@10",
            f"{hybrid_row['ndcg@10']:.4f}",
            f"+{(hybrid_row['ndcg@10'] - bm25_row['ndcg@10']):.4f} vs BM25",
        )
        k3.metric("Hybrid p50 Latency", f"{hybrid_row['latency_p50_ms']:.1f} ms")
        k4.metric("Eval Test Queries", meta["num_eval_queries"])

        st.markdown("### Aggregate Metrics Comparison")
        df_sum = pd.DataFrame(summaries).rename(columns={
            "pipeline": "Pipeline",
            "recall@5": "Recall@5",
            "recall@10": "Recall@10",
            "mrr@10": "MRR@10",
            "ndcg@10": "NDCG@10",
            "hit@1": "Hit@1",
            "hit@10": "Hit@10",
            "latency_p50_ms": "p50 (ms)",
            "latency_p95_ms": "p95 (ms)",
        })
        display_cols = ["Pipeline", "Recall@5", "Recall@10", "MRR@10", "NDCG@10", "Hit@1", "Hit@10", "p50 (ms)", "p95 (ms)"]
        st.dataframe(df_sum[display_cols], use_container_width=True, hide_index=True)

        # Charts side by side
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("#### Retrieval Quality (higher is better)")
            quality_df = df_sum.set_index("Pipeline")[["Recall@5", "Recall@10", "MRR@10", "NDCG@10"]]
            st.bar_chart(quality_df)
        with chart_col2:
            st.markdown("#### Query Latency in ms (lower is better)")
            lat_df = df_sum.set_index("Pipeline")[["p50 (ms)", "p95 (ms)"]]
            st.bar_chart(lat_df)

        if rerank_row:
            slowdown = rerank_row["latency_p50_ms"] / max(0.1, hybrid_row["latency_p50_ms"])
            st.info(
                f"**Key Engineering Takeaway:** On this domain-specific scientific corpus, **Hybrid RRF (`k=60`)** "
                f"beats both single retrievers and the zero-shot web cross-encoder (`{hybrid_row['ndcg@10']:.4f}` vs "
                f"`{rerank_row['ndcg@10']:.4f}` NDCG@10), while staying **~{slowdown:.0f}× faster** at p50 "
                f"(`{hybrid_row['latency_p50_ms']:.1f} ms` vs `{rerank_row['latency_p50_ms']:.1f} ms` on CPU)."
            )

        st.markdown("### Notable Rescue Cases (Hybrid + Reranker)")
        if analysis.get("rescued_cases"):
            st.dataframe(
                pd.DataFrame(analysis["rescued_cases"])[
                    ["query_id", "query", "relevant_doc_id", "bm25_rank", "dense_rank", "hybrid_rank", "rerank_rank"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown(f"### Failure Analysis (Top-10 Misses: {analysis.get('total_failures', 0)} / {meta['num_eval_queries']})")
        if analysis.get("failure_cases"):
            st.dataframe(
                pd.DataFrame(analysis["failure_cases"])[
                    ["query_id", "query", "relevant_doc_id", "bm25_rank", "dense_rank", "hybrid_rank", "predicted_top1_title"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            "Transparency Note: Metrics reflect the indexed 1,200-document BEIR/SciFact subset "
            f"({meta['num_eval_queries']} matched test queries), not the full 5,183-document BEIR leaderboard. "
            "Reproduce locally with `python src/benchmark_eval.py`."
        )
