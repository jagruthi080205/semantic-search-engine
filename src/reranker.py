"""
Second-stage Cross-Encoder Reranker for Hybrid Semantic Search.

Re-scores candidate documents retrieved by BM25 / Dense / Hybrid RRF using a
joint query-document transformer (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping raw logits to (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """
    Reranks a list of retrieved candidate dicts using a Cross-Encoder model.

    Accepts an optional `scorer` callable `(pairs) -> List[float]` so unit tests
    can verify ranking logic cleanly without loading PyTorch or downloading weights.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        scorer: Optional[Callable[[List[Tuple[str, str]]], List[float]]] = None,
        local_files_only: bool = False,
        max_doc_chars: int = 1200,
    ):
        self.model_name = model_name
        self.max_doc_chars = max_doc_chars
        self._scorer = scorer
        self._model = None
        self._local_files_only = local_files_only

    def _ensure_model(self) -> Callable[[List[Tuple[str, str]]], List[float]]:
        if self._scorer is not None:
            return self._scorer
        if self._model is None:
            from sentence_transformers import CrossEncoder

            kwargs: Dict[str, Any] = {}
            if self._local_files_only:
                kwargs["local_files_only"] = True
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model.predict

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Re-score `candidates` for `query` and return `(reranked_list, latency_ms)`.
        """
        if not candidates:
            return [], 0.0

        predict_fn = self._ensure_model()
        pairs = [
            (query, str(item.get("text") or item.get("title") or "")[: self.max_doc_chars])
            for item in candidates
        ]

        start = time.time()
        raw_scores = predict_fn(pairs)
        latency_ms = (time.time() - start) * 1000.0

        scored: List[Dict[str, Any]] = []
        for idx, (item, raw) in enumerate(zip(candidates, raw_scores)):
            logit = float(raw)
            updated = item.copy()
            updated["stage1_rank"] = idx + 1
            updated["reranker_raw_score"] = round(logit, 4)
            updated["score"] = round(_sigmoid(logit), 4)
            updated["engine"] = f"Hybrid RRF + Cross-Encoder ({self.model_name.split('/')[-1]})"
            scored.append(updated)

        # Deterministic sort: highest logit first, then preserve original rank
        scored.sort(key=lambda x: (-x["reranker_raw_score"], x["stage1_rank"]))
        if top_k is not None:
            scored = scored[:top_k]
        return scored, latency_ms


class RerankedHybridSearchEngine:
    """Two-stage retrieval: Hybrid RRF candidate generation + Cross-Encoder reranking."""

    def __init__(
        self,
        hybrid_engine: Any,
        reranker: CrossEncoderReranker,
        candidate_pool: int = 30,
    ):
        self.hybrid_engine = hybrid_engine
        self.reranker = reranker
        self.candidate_pool = candidate_pool

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_pool: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        pool_size = max(top_k, candidate_pool or self.candidate_pool)
        candidates, stage1_ms = self.hybrid_engine.search(
            query, top_k=pool_size, candidate_pool=pool_size
        )
        reranked, stage2_ms = self.reranker.rerank(query, candidates, top_k=top_k)
        return reranked, stage1_ms + stage2_ms
