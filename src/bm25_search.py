import os
import sys
import re
import time
import pandas as pd
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_CSV = os.path.join(DATA_DIR, "raw_documents.csv")

def simple_tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric word tokens."""
    return re.findall(r'\b\w+\b', text.lower())

class BM25SearchEngine:
    def __init__(self, df: pd.DataFrame = None):
        self.df = df
        self.bm25 = None
        self.tokenized_corpus = []
        if df is not None and len(df) > 0:
            self.build_index(df)

    def build_index(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        full_texts = [f"{row['title']} {row['text']}" for _, row in self.df.iterrows()]
        self.tokenized_corpus = [simple_tokenize(doc) for doc in full_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"[OK] BM25 Index built with {len(self.tokenized_corpus)} documents.")

    def search(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
        if self.bm25 is None or self.df is None:
            raise ValueError("BM25 index not initialized with a corpus.")
            
        start_time = time.time()
        tokenized_query = simple_tokenize(query)
        if not tokenized_query:
            return [], 0.0

        scores = self.bm25.get_scores(tokenized_query)
        latency_ms = (time.time() - start_time) * 1000

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0

        for idx in top_indices:
            raw_score = scores[idx]
            if raw_score <= 0:
                continue
            row = self.df.iloc[idx]
            norm_score = min(1.0, raw_score / max_score)
            results.append({
                "doc_id": str(row.get("doc_id", f"doc_{idx}")),
                "title": row.get("title", "Untitled"),
                "category": row.get("category", "General"),
                "text": f"{row['title']}\n{row['text']}",
                "raw_bm25_score": round(float(raw_score), 4),
                "score": round(float(norm_score), 4),
                "engine": "Lexical Keyword (BM25)"
            })

        return results, latency_ms


if __name__ == "__main__":
    if os.path.exists(DEFAULT_CSV):
        df = pd.read_csv(DEFAULT_CSV).head(100)
        bm25_engine = BM25SearchEngine(df)
        hits, lat = bm25_engine.search("neural network algorithms", top_k=3)
        print(f"BM25 Search found {len(hits)} results in {lat:.2f} ms:")
        for h in hits:
            print(f" - [{h['score']:.2f}] {h['title']}")
