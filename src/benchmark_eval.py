"""
Reproducible BEIR/SciFact Information Retrieval Benchmark & Failure Analysis Harness.

Compares four retrieval pipelines on real human-annotated SciFact test queries
whose ground-truth relevant documents appear inside the indexed corpus:
  1. BM25 (Lexical Baseline)
  2. Dense Vector (ChromaDB + all-MiniLM-L6-v2)
  3. Hybrid RRF (Dense + BM25, k=60)
  4. Hybrid RRF + Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)

Outputs:
  - results/benchmark_results.json
  - results/benchmark_report.md
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bm25_search import BM25SearchEngine
from src.hybrid_search import HybridSearchEngine
from src.metrics import (
    aggregate_query_metrics,
    first_relevant_rank,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from src.reranker import CrossEncoderReranker, RerankedHybridSearchEngine
from src.vector_store import VectorSearchEngine

CORPUS_CSV = os.path.join(ROOT_DIR, "data", "raw_documents.csv")
EVAL_DIR = os.path.join(ROOT_DIR, "data", "eval")
QUERIES_JSON = os.path.join(EVAL_DIR, "scifact_queries.json")
QRELS_JSON = os.path.join(EVAL_DIR, "scifact_qrels.json")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
RESULTS_JSON = os.path.join(RESULTS_DIR, "benchmark_results.json")
REPORT_MD = os.path.join(RESULTS_DIR, "benchmark_report.md")


def load_eval_dataset(
    corpus_csv: str = CORPUS_CSV,
    queries_json: str = QUERIES_JSON,
    qrels_json: str = QRELS_JSON,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, str]]:
    """Load corpus and filter SciFact test queries whose relevant docs exist in corpus."""
    df = pd.read_csv(corpus_csv)
    df["doc_id"] = df["doc_id"].astype(str)
    corpus_ids: Set[str] = set(df["doc_id"].tolist())
    doc_titles: Dict[str, str] = dict(zip(df["doc_id"], df["title"].astype(str)))

    with open(queries_json, "r", encoding="utf-8") as f:
        queries_raw = json.load(f)
    query_lookup = {str(q["query_id"]): str(q["text"]) for q in queries_raw}

    with open(qrels_json, "r", encoding="utf-8") as f:
        qrels_raw = json.load(f)

    grouped_qrels: Dict[str, Dict[str, float]] = {}
    for row in qrels_raw:
        qid = str(row["query_id"])
        did = str(row["doc_id"])
        score = float(row["score"])
        if score <= 0 or did not in corpus_ids or qid not in query_lookup:
            continue
        grouped_qrels.setdefault(qid, {})[did] = score

    eval_queries = [
        {
            "query_id": qid,
            "query": query_lookup[qid],
            "relevance_map": rel_map,
        }
        for qid, rel_map in sorted(grouped_qrels.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
    ]
    return df, eval_queries, doc_titles


def evaluate_pipeline(
    name: str,
    search_fn: Any,
    eval_queries: List[Dict[str, Any]],
    top_k: int = 10,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run all evaluation queries against one retriever and collect metrics + trace."""
    per_query_metrics: List[Dict[str, float]] = []
    latencies_ms: List[float] = []
    traces: List[Dict[str, Any]] = []

    for item in eval_queries:
        query = item["query"]
        rel_map = item["relevance_map"]
        rel_ids = list(rel_map.keys())

        results, latency_ms = search_fn(query, top_k)
        ranked_ids = [str(r["doc_id"]) for r in results]
        latencies_ms.append(float(latency_ms))

        q_metrics = {
            "recall@5": recall_at_k(ranked_ids, rel_ids, 5),
            "recall@10": recall_at_k(ranked_ids, rel_ids, 10),
            "mrr@10": mrr_at_k(ranked_ids, rel_ids, 10),
            "ndcg@10": ndcg_at_k(ranked_ids, rel_map, 10),
            "hit@1": hit_rate_at_k(ranked_ids, rel_ids, 1),
            "hit@10": hit_rate_at_k(ranked_ids, rel_ids, 10),
        }
        per_query_metrics.append(q_metrics)

        rank = first_relevant_rank(ranked_ids, rel_ids)
        traces.append(
            {
                "query_id": item["query_id"],
                "query": query,
                "relevant_doc_ids": rel_ids,
                "top_doc_ids": ranked_ids[:5],
                "first_relevant_rank": rank,
                "latency_ms": round(float(latency_ms), 2),
                "ndcg@10": round(q_metrics["ndcg@10"], 4),
            }
        )

    agg = aggregate_query_metrics(per_query_metrics)
    summary = {
        "pipeline": name,
        "num_queries": len(eval_queries),
        "recall@5": agg.get("recall@5", 0.0),
        "recall@10": agg.get("recall@10", 0.0),
        "mrr@10": agg.get("mrr@10", 0.0),
        "ndcg@10": agg.get("ndcg@10", 0.0),
        "hit@1": agg.get("hit@1", 0.0),
        "hit@10": agg.get("hit@10", 0.0),
        "latency_p50_ms": round(percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(percentile(latencies_ms, 95), 2),
        "latency_mean_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }
    return summary, traces


def analyze_cases(
    traces_by_name: Dict[str, List[Dict[str, Any]]],
    doc_titles: Dict[str, str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Identify concrete rescue cases (where reranker beat baselines) and failure cases."""
    bm25_map = {t["query_id"]: t for t in traces_by_name["BM25 (Lexical)"]}
    dense_map = {t["query_id"]: t for t in traces_by_name["Dense (all-MiniLM-L6-v2)"]}
    hybrid_map = {t["query_id"]: t for t in traces_by_name["Hybrid RRF (k=60)"]}
    rerank_map = {t["query_id"]: t for t in traces_by_name["Hybrid RRF + Reranker"]}

    rescued: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for qid, rt in rerank_map.items():
        bt = bm25_map[qid]
        dt = dense_map[qid]
        ht = hybrid_map[qid]

        r_rank = rt["first_relevant_rank"]
        b_rank = bt["first_relevant_rank"]
        d_rank = dt["first_relevant_rank"]
        h_rank = ht["first_relevant_rank"]

        rel_id = rt["relevant_doc_ids"][0]
        rel_title = doc_titles.get(rel_id, "")

        # Track failure cases where even two-stage retrieval missed top-10
        if r_rank is None:
            top_pred = rt["top_doc_ids"][0] if rt["top_doc_ids"] else None
            failures.append(
                {
                    "query_id": qid,
                    "query": rt["query"],
                    "relevant_doc_id": rel_id,
                    "relevant_title": rel_title,
                    "bm25_rank": b_rank,
                    "dense_rank": d_rank,
                    "hybrid_rank": h_rank,
                    "rerank_rank": r_rank,
                    "predicted_top1_id": top_pred,
                    "predicted_top1_title": doc_titles.get(top_pred, "") if top_pred else "",
                }
            )
            continue

        # Track clear rescue cases where reranker improved over worst/hybrid baseline
        best_single_rank = min(
            [x for x in (b_rank, d_rank) if x is not None],
            default=99,
        )
        b_score = b_rank if b_rank is not None else 99
        d_score = d_rank if d_rank is not None else 99
        h_score = h_rank if h_rank is not None else 99
        gain_vs_hybrid = h_score - r_rank
        gain_vs_worst = max(b_score, d_score) - r_rank

        if r_rank <= 3 and (gain_vs_hybrid >= 2 or gain_vs_worst >= 5):
            rescued.append(
                {
                    "query_id": qid,
                    "query": rt["query"],
                    "relevant_doc_id": rel_id,
                    "relevant_title": rel_title,
                    "bm25_rank": b_rank,
                    "dense_rank": d_rank,
                    "hybrid_rank": h_rank,
                    "rerank_rank": r_rank,
                    "best_single_rank": None if best_single_rank == 99 else best_single_rank,
                    "gain_vs_hybrid": gain_vs_hybrid,
                }
            )

    rescued.sort(key=lambda x: (-x["gain_vs_hybrid"], x["rerank_rank"]))
    return {"rescued_cases": rescued[:5], "failure_cases": failures[:5], "total_failures": len(failures)}


def format_markdown_report(payload: Dict[str, Any]) -> str:
    """Render a clean, GitHub-ready Markdown benchmark report."""
    meta = payload["meta"]
    summaries = payload["summaries"]
    analysis = payload["analysis"]

    lines = [
        "# Retrieval Evaluation Benchmark Report (BEIR / SciFact)",
        "",
        f"- **Generated:** `{meta['generated_at_utc']}`",
        f"- **Corpus:** {meta['corpus_size']} scientific abstracts (`data/raw_documents.csv`, BEIR/SciFact subset)",
        f"- **Evaluation Queries:** {meta['num_eval_queries']} official SciFact **test** queries with ground-truth relevant docs inside the indexed corpus",
        f"- **Candidate Pool (Hybrid / Reranker):** Top-{meta['candidate_pool']} per stage",
        f"- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-d cosine HNSW in ChromaDB)",
        f"- **Cross-Encoder Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`",
        "",
        "> **Transparency Note:** Metrics reflect the indexed 1,200-document BEIR/SciFact subset (87 matched test queries), not the full 5,183-document BEIR leaderboard.",
        "",
        "## Aggregate Metrics Comparison",
        "",
        "| Pipeline | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Hit@1 | Hit@10 | Latency p50 (ms) | Latency p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in summaries:
        lines.append(
            f"| **{s['pipeline']}** | {s['recall@5']:.4f} | {s['recall@10']:.4f} | "
            f"{s['mrr@10']:.4f} | {s['ndcg@10']:.4f} | {s['hit@1']:.4f} | "
            f"{s['hit@10']:.4f} | {s['latency_p50_ms']:.2f} | {s['latency_p95_ms']:.2f} |"
        )

    lines.extend(["", "## Notable Rescue Cases (Where Hybrid + Reranker Improved Ranking)", ""])
    if analysis["rescued_cases"]:
        lines.extend(
            [
                "| Query ID | Query | Relevant Doc | BM25 | Dense | Hybrid RRF | Hybrid + Rerank |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in analysis["rescued_cases"]:
            b = c["bm25_rank"] if c["bm25_rank"] is not None else "Miss"
            d = c["dense_rank"] if c["dense_rank"] is not None else "Miss"
            h = c["hybrid_rank"] if c["hybrid_rank"] is not None else "Miss"
            lines.append(
                f"| `{c['query_id']}` | {c['query']} | `{c['relevant_doc_id']}` — {c['relevant_title'][:60]} | "
                f"{b} | {d} | {h} | **{c['rerank_rank']}** |"
            )
    else:
        lines.append("_No major rank-rescue examples met the threshold._")

    lines.extend(
        [
            "",
            f"## Failure Analysis (Top-10 Misses: {analysis['total_failures']} / {meta['num_eval_queries']})",
            "",
        ]
    )
    if analysis["failure_cases"]:
        lines.extend(
            [
                "| Query ID | Query | Missed Relevant Doc | BM25 | Dense | Hybrid | Top-1 Returned Instead |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for f in analysis["failure_cases"]:
            b = f["bm25_rank"] if f["bm25_rank"] is not None else "Miss"
            d = f["dense_rank"] if f["dense_rank"] is not None else "Miss"
            h = f["hybrid_rank"] if f["hybrid_rank"] is not None else "Miss"
            lines.append(
                f"| `{f['query_id']}` | {f['query']} | `{f['relevant_doc_id']}` — {f['relevant_title'][:50]} | "
                f"{b} | {d} | {h} | `{f['predicted_top1_id']}` — {f['predicted_top1_title'][:50]} |"
            )
    else:
        lines.append("_Zero Top-10 misses on this evaluation slice._")

    lines.extend(["", "## Reproduce", "", "```bash", "python src/benchmark_eval.py", "```", ""])
    return "\n".join(lines)


def run_benchmark(candidate_pool: int = 30) -> Dict[str, Any]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 72)
    print("  BEIR / SCIFACT RETRIEVAL BENCHMARK & FAILURE ANALYSIS HARNESS")
    print("=" * 72)

    df, eval_queries, doc_titles = load_eval_dataset()
    print(f"[*] Loaded corpus: {len(df)} documents | Matched test queries: {len(eval_queries)}")

    vector_engine = VectorSearchEngine()
    if vector_engine.collection.count() < len(df):
        print(
            f"[*] ChromaDB has {vector_engine.collection.count()} docs; indexing all {len(df)} documents..."
        )
        vector_engine.index_documents(df, batch_size=128)
    else:
        print(f"[OK] ChromaDB already has {vector_engine.collection.count()} documents indexed.")

    bm25_engine = BM25SearchEngine(df)
    hybrid_engine = HybridSearchEngine(vector_engine, bm25_engine, rrf_k=60)
    reranker = CrossEncoderReranker(local_files_only=True)
    reranked_hybrid = RerankedHybridSearchEngine(
        hybrid_engine, reranker, candidate_pool=candidate_pool
    )

    # Warm-up pass so model loading doesn't pollute p50/p95 query latencies
    print("[*] Warming up dense encoder and cross-encoder...")
    warm_q = eval_queries[0]["query"]
    _ = bm25_engine.search(warm_q, top_k=5)
    _ = vector_engine.search(warm_q, top_k=5)
    _ = hybrid_engine.search(warm_q, top_k=5, candidate_pool=candidate_pool)
    _ = reranked_hybrid.search(warm_q, top_k=5, candidate_pool=candidate_pool)

    pipelines = [
        ("BM25 (Lexical)", lambda q, k: bm25_engine.search(q, top_k=k)),
        ("Dense (all-MiniLM-L6-v2)", lambda q, k: vector_engine.search(q, top_k=k)),
        (
            "Hybrid RRF (k=60)",
            lambda q, k: hybrid_engine.search(q, top_k=k, candidate_pool=candidate_pool),
        ),
        (
            "Hybrid RRF + Reranker",
            lambda q, k: reranked_hybrid.search(q, top_k=k, candidate_pool=candidate_pool),
        ),
    ]

    summaries: List[Dict[str, Any]] = []
    traces_by_name: Dict[str, List[Dict[str, Any]]] = {}

    for name, fn in pipelines:
        print(f"\n[*] Evaluating: {name} ...")
        t0 = time.time()
        summary, traces = evaluate_pipeline(name, fn, eval_queries, top_k=10)
        elapsed = time.time() - t0
        summaries.append(summary)
        traces_by_name[name] = traces
        print(
            f"    Recall@5={summary['recall@5']:.4f} | Recall@10={summary['recall@10']:.4f} | "
            f"MRR@10={summary['mrr@10']:.4f} | NDCG@10={summary['ndcg@10']:.4f} | "
            f"p50={summary['latency_p50_ms']:.1f}ms | p95={summary['latency_p95_ms']:.1f}ms "
            f"({elapsed:.1f}s total)"
        )

    analysis = analyze_cases(traces_by_name, doc_titles)

    payload = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "dataset": "BeIR/scifact (subset)",
            "split": "test",
            "corpus_size": len(df),
            "num_eval_queries": len(eval_queries),
            "candidate_pool": candidate_pool,
            "dense_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "rrf_k": 60,
        },
        "summaries": summaries,
        "analysis": analysis,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    report_md = format_markdown_report(payload)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n" + "=" * 72)
    print(f"[OK] Saved JSON results : {RESULTS_JSON}")
    print(f"[OK] Saved MD report    : {REPORT_MD}")
    print("=" * 72)
    return payload


if __name__ == "__main__":
    run_benchmark(candidate_pool=30)
