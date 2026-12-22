"""
Pure Information Retrieval (IR) Evaluation Metrics.

Zero heavy dependencies so these functions can be imported and unit-tested
directly in fast CI environments without PyTorch or ChromaDB.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Set


def _unique_prefix(ranked_ids: Sequence[str], k: int) -> List[str]:
    """Return up to k unique document IDs preserving ranked order."""
    if k <= 0:
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for doc_id in ranked_ids:
        key = str(doc_id)
        if key not in seen:
            seen.add(key)
            out.append(key)
            if len(out) == k:
                break
    return out


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of relevant documents retrieved within the top k results."""
    rel = {str(d) for d in relevant_ids}
    if not rel:
        return 0.0
    top_k = _unique_prefix(ranked_ids, k)
    hits = sum(1 for d in top_k if d in rel)
    return hits / len(rel)


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the top k retrieved results that are relevant."""
    if k <= 0:
        return 0.0
    rel = {str(d) for d in relevant_ids}
    top_k = _unique_prefix(ranked_ids, k)
    hits = sum(1 for d in top_k if d in rel)
    return hits / k


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """1.0 if at least one relevant document appears in top k, else 0.0."""
    rel = {str(d) for d in relevant_ids}
    if not rel:
        return 0.0
    return 1.0 if any(d in rel for d in _unique_prefix(ranked_ids, k)) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Reciprocal rank of the first relevant document in top k (0.0 if absent)."""
    rel = {str(d) for d in relevant_ids}
    if not rel:
        return 0.0
    for rank, doc_id in enumerate(_unique_prefix(ranked_ids, k), start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_ids: Sequence[str], relevance_map: Mapping[str, float], k: int) -> float:
    """Discounted Cumulative Gain at k using standard (2^rel - 1) / log2(rank + 1)."""
    rel = {str(doc_id): float(score) for doc_id, score in relevance_map.items()}
    total = 0.0
    for rank, doc_id in enumerate(_unique_prefix(ranked_ids, k), start=1):
        gain = rel.get(doc_id, 0.0)
        if gain > 0.0:
            total += (2.0 ** gain - 1.0) / math.log2(rank + 1.0)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], relevance_map: Mapping[str, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k in [0.0, 1.0]."""
    rel_values = sorted((float(v) for v in relevance_map.values() if float(v) > 0.0), reverse=True)
    if not rel_values or k <= 0:
        return 0.0
    ideal_dcg = sum(
        (2.0 ** gain - 1.0) / math.log2(rank + 1.0)
        for rank, gain in enumerate(rel_values[:k], start=1)
    )
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance_map, k) / ideal_dcg


def first_relevant_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> int | None:
    """1-based rank of the first relevant document, or None if not found."""
    rel = {str(d) for d in relevant_ids}
    seen: Set[str] = set()
    rank = 0
    for doc_id in ranked_ids:
        key = str(doc_id)
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        if key in rel:
            return rank
    return None


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100) without external deps."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Percentile p must be in [0, 100], got {p}")
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (p / 100.0) * (len(sorted_vals) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_vals[lower]
    frac = pos - lower
    return sorted_vals[lower] + frac * (sorted_vals[upper] - sorted_vals[lower])


def aggregate_query_metrics(per_query: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Compute mean of each metric key across a list of per-query metric dicts."""
    if not per_query:
        return {}
    keys = list(per_query[0].keys())
    return {
        k: round(sum(row[k] for row in per_query) / len(per_query), 4)
        for k in keys
    }
