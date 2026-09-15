import os
import sys
import time
import pandas as pd
from typing import List, Dict, Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

try:
    from src.vector_store import VectorSearchEngine
    from src.bm25_search import BM25SearchEngine
    from src.hybrid_search import HybridSearchEngine
    from src.data_loader import DATA_DIR, OUTPUT_CSV
except ImportError:
    from vector_store import VectorSearchEngine
    from bm25_search import BM25SearchEngine
    from hybrid_search import HybridSearchEngine
    from data_loader import DATA_DIR, OUTPUT_CSV

TEST_BENCHMARK_QUERIES = [
    {
        "query": "how do neural networks learn from representations",
        "expected_keywords": ["neural", "learning", "abstraction", "deep learning"]
    },
    {
        "query": "vector indexing approximate nearest neighbor techniques",
        "expected_keywords": ["chroma", "faiss", "hnsw", "vector database"]
    },
    {
        "query": "gene editing tools for treating hereditary diseases",
        "expected_keywords": ["crispr", "dna", "genome", "cystic fibrosis"]
    },
    {
        "query": "combining lexical and semantic retrieval",
        "expected_keywords": ["bm25", "hybrid", "reciprocal rank fusion", "rrf"]
    },
    {
        "query": "preventing heart disease and stroke through nutrition",
        "expected_keywords": ["cardiovascular", "diet", "aerobic", "hypertension"]
    }
]

def evaluate_retrievers(df: pd.DataFrame, num_queries: int = 5):
    print("=" * 60)
    print("      INFORMATION RETRIEVAL EVALUATION & BENCHMARK")
    print("=" * 60)

    # Initialize engines
    vector_engine = VectorSearchEngine()
    bm25_engine = BM25SearchEngine(df)
    hybrid_engine = HybridSearchEngine(vector_engine, bm25_engine)

    queries = TEST_BENCHMARK_QUERIES[:num_queries]
    
    metrics = {
        "BM25 (Keyword)": {"latencies": [], "hits_at_3": 0, "mrr_score": 0.0},
        "Dense Semantic (Vector)": {"latencies": [], "hits_at_3": 0, "mrr_score": 0.0},
        "Hybrid Search (RRF)": {"latencies": [], "hits_at_3": 0, "mrr_score": 0.0}
    }

    for test_item in queries:
        q = test_item["query"]
        expected = test_item["expected_keywords"]

        # 1. BM25
        res_bm25, lat_bm25 = bm25_engine.search(q, top_k=5)
        metrics["BM25 (Keyword)"]["latencies"].append(lat_bm25)
        
        # 2. Dense Vector
        res_vec, lat_vec = vector_engine.search(q, top_k=5)
        metrics["Dense Semantic (Vector)"]["latencies"].append(lat_vec)

        # 3. Hybrid
        res_hyb, lat_hyb = hybrid_engine.search(q, top_k=5)
        metrics["Hybrid Search (RRF)"]["latencies"].append(lat_hyb)

        # Scoring function: check if any expected keyword is present in top 3
        for name, results in [("BM25 (Keyword)", res_bm25), ("Dense Semantic (Vector)", res_vec), ("Hybrid Search (RRF)", res_hyb)]:
            hit_rank = 0
            for rank, r in enumerate(results[:3], start=1):
                text_lower = r["text"].lower()
                if any(k.lower() in text_lower for k in expected):
                    hit_rank = rank
                    break
            if hit_rank > 0:
                metrics[name]["hits_at_3"] += 1
                metrics[name]["mrr_score"] += (1.0 / hit_rank)

    # Summary table
    total_q = len(queries)
    summary_data = []
    for engine_name, data in metrics.items():
        avg_latency = sum(data["latencies"]) / len(data["latencies"])
        hit_rate = (data["hits_at_3"] / total_q) * 100
        mrr = data["mrr_score"] / total_q
        summary_data.append({
            "Retriever Model": engine_name,
            "Hit Rate @ 3 (%)": f"{hit_rate:.1f}%",
            "MRR (Mean Reciprocal Rank)": f"{mrr:.3f}",
            "Avg Query Latency (ms)": f"{avg_latency:.2f} ms"
        })

    summary_df = pd.DataFrame(summary_data)
    print("\nBenchmark Results Summary:")
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 60)
    return summary_df

if __name__ == "__main__":
    if os.path.exists(OUTPUT_CSV):
        df = pd.read_csv(OUTPUT_CSV)
    else:
        from data_loader import fetch_and_prepare_dataset
        df = fetch_and_prepare_dataset()
    evaluate_retrievers(df)
