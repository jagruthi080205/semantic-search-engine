"""
Fast, deterministic unit tests for core IR logic (no network, no GPU, no HF downloads).

Compatible with both `python -m unittest discover -s tests -v` and `pytest`.
"""

from __future__ import annotations

import math
import unittest
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.bm25_search import BM25SearchEngine, simple_tokenize
from src.hybrid_search import HybridSearchEngine
from src.metrics import (
    aggregate_query_metrics,
    dcg_at_k,
    first_relevant_rank,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)
from src.reranker import CrossEncoderReranker, RerankedHybridSearchEngine, _sigmoid


class _FakeRetriever:
    """Minimal stub returning pre-scripted ranked documents."""

    def __init__(self, results: List[Dict[str, Any]]):
        self._results = results

    def search(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
        return [item.copy() for item in self._results[:top_k]], 1.5


class TestIRMetrics(unittest.TestCase):
    def test_recall_and_precision(self):
        ranked = ["d1", "d2", "d3", "d4"]
        relevant = {"d2", "d4"}
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 4), 1.0)
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 4), 0.5)

    def test_deduplicates_ranked_ids(self):
        ranked = ["d1", "d1", "d2"]
        relevant = {"d1", "d2"}
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 2), 1.0)
        self.assertAlmostEqual(mrr_at_k(ranked, {"d2"}, 2), 0.5)

    def test_mrr_and_hit_rate(self):
        ranked = ["d1", "d2", "d3"]
        self.assertAlmostEqual(mrr_at_k(ranked, {"d1"}, 3), 1.0)
        self.assertAlmostEqual(mrr_at_k(ranked, {"d3"}, 3), 1.0 / 3.0)
        self.assertAlmostEqual(mrr_at_k(ranked, {"d9"}, 3), 0.0)
        self.assertEqual(hit_rate_at_k(ranked, {"d3"}, 2), 0.0)
        self.assertEqual(hit_rate_at_k(ranked, {"d3"}, 3), 1.0)
        self.assertEqual(first_relevant_rank(ranked, {"d2"}), 2)
        self.assertIsNone(first_relevant_rank(ranked, {"d9"}))

    def test_ndcg_exact_and_graded(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 2), 1.0)
        expected_dcg = 1.0 / math.log2(3.0)  # doc "a" at rank 2
        expected_idcg = 1.0 / math.log2(2.0)  # doc "a" at ideal rank 1
        self.assertAlmostEqual(dcg_at_k(["x", "a"], {"a": 1}, 2), expected_dcg)
        self.assertAlmostEqual(ndcg_at_k(["x", "a"], {"a": 1}, 2), expected_dcg / expected_idcg)
        self.assertEqual(ndcg_at_k(["x", "y"], {}, 5), 0.0)

    def test_percentile_and_aggregate(self):
        self.assertAlmostEqual(percentile([10, 20, 30, 40, 50], 50), 30.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 95), 38.5)
        self.assertEqual(percentile([], 50), 0.0)
        with self.assertRaises(ValueError):
            percentile([1, 2], 120)
        agg = aggregate_query_metrics([{"mrr": 1.0, "r": 0.5}, {"mrr": 0.5, "r": 1.0}])
        self.assertEqual(agg, {"mrr": 0.75, "r": 0.75})


class TestBM25Search(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            [
                {
                    "doc_id": "101",
                    "title": "CRISPR Gene Editing",
                    "text": "CRISPR-Cas9 edits DNA sequences to treat cystic fibrosis.",
                    "category": "Biology",
                },
                {
                    "doc_id": "102",
                    "title": "Vector Databases with HNSW",
                    "text": "ChromaDB uses HNSW approximate nearest neighbor indexing.",
                    "category": "CS",
                },
                {
                    "doc_id": "103",
                    "title": "Mediterranean Diet and Heart Health",
                    "text": "Aerobic exercise lowers hypertension and cardiovascular risk.",
                    "category": "Medicine",
                },
            ]
        )
        self.engine = BM25SearchEngine(self.df)

    def test_tokenize(self):
        self.assertEqual(simple_tokenize("CRISPR-Cas9, DNA!"), ["crispr", "cas9", "dna"])

    def test_exact_match_ranks_first(self):
        hits, latency = self.engine.search("HNSW indexing ChromaDB", top_k=2)
        self.assertGreaterEqual(latency, 0.0)
        self.assertEqual(hits[0]["doc_id"], "102")
        self.assertLessEqual(len(hits), 2)

    def test_empty_query_returns_empty(self):
        hits, latency = self.engine.search("   !!!  ", top_k=3)
        self.assertEqual(hits, [])
        self.assertEqual(latency, 0.0)

    def test_uninitialized_engine_raises(self):
        with self.assertRaises(ValueError):
            BM25SearchEngine().search("test")


class TestHybridRRFAndReranker(unittest.TestCase):
    def test_rrf_boosts_consensus_document(self):
        dense = _FakeRetriever(
            [
                {"doc_id": "A", "title": "A", "text": "alpha", "category": "T"},
                {"doc_id": "B", "title": "B", "text": "beta consensus", "category": "T"},
            ]
        )
        bm25 = _FakeRetriever(
            [
                {"doc_id": "C", "title": "C", "text": "gamma", "category": "T"},
                {"doc_id": "B", "title": "B", "text": "beta consensus", "category": "T"},
            ]
        )
        hybrid = HybridSearchEngine(dense, bm25, rrf_k=60)
        hits, _ = hybrid.search("beta", top_k=3, candidate_pool=5)

        self.assertEqual(hits[0]["doc_id"], "B")
        self.assertAlmostEqual(hits[0]["score"], 1.0)
        expected_raw = round(2.0 / 62.0, 6)
        self.assertAlmostEqual(hits[0]["rrf_raw"], expected_raw)
        self.assertEqual(len({h["doc_id"] for h in hits}), 3)

    def test_sigmoid_stability(self):
        self.assertAlmostEqual(_sigmoid(0.0), 0.5)
        self.assertGreater(_sigmoid(100.0), 0.9999)
        self.assertLess(_sigmoid(-100.0), 0.0001)

    def test_reranker_reorders_by_cross_encoder_logit(self):
        candidates = [
            {"doc_id": "d1", "title": "First stage #1", "text": "weak match"},
            {"doc_id": "d2", "title": "First stage #2", "text": "exact answer"},
            {"doc_id": "d3", "title": "First stage #3", "text": "irrelevant"},
        ]
        # Assign highest logit to candidate index 1 ("d2")
        reranker = CrossEncoderReranker(scorer=lambda pairs: [-1.2, 4.5, -5.0])
        reranked, latency = reranker.rerank("question", candidates, top_k=2)

        self.assertGreaterEqual(latency, 0.0)
        self.assertEqual([r["doc_id"] for r in reranked], ["d2", "d1"])
        self.assertEqual(reranked[0]["stage1_rank"], 2)
        self.assertAlmostEqual(reranked[0]["reranker_raw_score"], 4.5)
        self.assertGreater(reranked[0]["score"], 0.98)

    def test_reranked_hybrid_pipeline_end_to_end(self):
        dense = _FakeRetriever(
            [
                {"doc_id": "d1", "title": "Doc 1", "text": "generic overview"},
                {"doc_id": "d2", "title": "Doc 2", "text": "precise scientific evidence"},
            ]
        )
        bm25 = _FakeRetriever(
            [
                {"doc_id": "d1", "title": "Doc 1", "text": "generic overview"},
                {"doc_id": "d2", "title": "Doc 2", "text": "precise scientific evidence"},
            ]
        )
        hybrid = HybridSearchEngine(dense, bm25, rrf_k=60)
        reranker = CrossEncoderReranker(
            scorer=lambda pairs: [3.0 if "precise" in doc else -0.5 for _, doc in pairs]
        )
        pipeline = RerankedHybridSearchEngine(hybrid, reranker, candidate_pool=10)
        results, total_ms = pipeline.search("evidence", top_k=2)

        self.assertGreaterEqual(total_ms, 0.0)
        self.assertEqual(results[0]["doc_id"], "d2")
        self.assertIn("Cross-Encoder", results[0]["engine"])

    def test_reranker_empty_candidates(self):
        reranker = CrossEncoderReranker(scorer=lambda pairs: [])
        hits, latency = reranker.rerank("query", [])
        self.assertEqual(hits, [])
        self.assertEqual(latency, 0.0)


if __name__ == "__main__":
    unittest.main()
