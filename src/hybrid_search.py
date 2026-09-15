import os
import sys
import time
from typing import List, Dict, Any, Tuple
import pandas as pd

try:
    from .vector_store import VectorSearchEngine
    from .bm25_search import BM25SearchEngine
except ImportError:
    from vector_store import VectorSearchEngine
    from bm25_search import BM25SearchEngine

class HybridSearchEngine:
    """
    Hybrid Search combining Dense Embeddings (ChromaDB) and Sparse Lexical (BM25)
    using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, vector_engine: VectorSearchEngine, bm25_engine: BM25SearchEngine, rrf_k: int = 60):
        self.vector_engine = vector_engine
        self.bm25_engine = bm25_engine
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 5, candidate_pool: int = 20) -> Tuple[List[Dict[str, Any]], float]:
        start_time = time.time()
        
        # 1. Retrieve candidate lists from both engines
        dense_results, _ = self.vector_engine.search(query, top_k=candidate_pool)
        bm25_results, _ = self.bm25_engine.search(query, top_k=candidate_pool)

        # 2. Compute RRF (Reciprocal Rank Fusion) score: Score(d) = sum(1 / (k + rank_i))
        rrf_scores: Dict[str, float] = {}
        doc_lookup: Dict[str, Dict[str, Any]] = {}

        for rank, item in enumerate(dense_results):
            doc_id = item["doc_id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            doc_lookup[doc_id] = item

        for rank, item in enumerate(bm25_results):
            doc_id = item["doc_id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            if doc_id not in doc_lookup:
                doc_lookup[doc_id] = item

        # 3. Sort by aggregated RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True)[:top_k]
        
        latency_ms = (time.time() - start_time) * 1000

        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
        final_results = []
        for did in sorted_ids:
            item = doc_lookup[did].copy()
            item["score"] = round(rrf_scores[did] / max_rrf, 4)
            item["rrf_raw"] = round(rrf_scores[did], 6)
            item["engine"] = "Hybrid Fusion (Dense + BM25 via RRF)"
            final_results.append(item)

        return final_results, latency_ms
