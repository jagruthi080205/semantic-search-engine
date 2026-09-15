import os
import sys
import time
import pandas as pd
from typing import List, Dict, Any, Tuple
import chromadb
from chromadb.utils import embedding_functions

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")
DEFAULT_CSV = os.path.join(DATA_DIR, "raw_documents.csv")
COLLECTION_NAME = "semantic_search_docs"
MODEL_NAME = "all-MiniLM-L6-v2"

class VectorSearchEngine:
    def __init__(self, chroma_path: str = CHROMA_PATH, model_name: str = MODEL_NAME):
        self.chroma_path = chroma_path
        self.model_name = model_name
        os.makedirs(self.chroma_path, exist_ok=True)
        
        # Initialize persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=self.chroma_path)
        
        # Initialize embedding function
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.model_name
        )
        
        # Initialize or fetch collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def index_documents(self, df: pd.DataFrame, batch_size: int = 128) -> int:
        """
        Embeds and stores document texts and metadata into the ChromaDB collection.
        """
        print(f"[*] Indexing {len(df)} documents into ChromaDB...")
        start_time = time.time()
        
        count_before = self.collection.count()
        if count_before > 0:
            print(f"[*] Found {count_before} existing documents. Updating index...")

        total = len(df)
        for i in range(0, total, batch_size):
            batch = df.iloc[i:min(i + batch_size, total)]
            ids = [str(x) for x in batch["doc_id"].tolist()]
            docs = [f"{row['title']}\n{row['text']}" for _, row in batch.iterrows()]
            metadatas = [
                {
                    "title": str(row.get("title", "")),
                    "category": str(row.get("category", "General")),
                    "original_id": str(row.get("doc_id", ""))
                }
                for _, row in batch.iterrows()
            ]
            
            self.collection.upsert(
                ids=ids,
                documents=docs,
                metadatas=metadatas
            )
            print(f"[>] Indexed {min(i + batch_size, total)} / {total} items...")

        elapsed = time.time() - start_time
        print(f"[OK] Indexing complete! Total items in collection: {self.collection.count()} (took {elapsed:.2f}s)")
        return self.collection.count()

    def search(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
        """
        Performs dense semantic search using cosine similarity.
        Returns ranked list of documents with similarity scores and latency.
        """
        start_time = time.time()
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        latency_ms = (time.time() - start_time) * 1000

        formatted_results = []
        if results and results["documents"] and len(results["documents"][0]) > 0:
            for doc, meta, dist, doc_id in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                results["ids"][0]
            ):
                similarity_score = max(0.0, min(1.0, 1.0 - (dist / 2.0) if dist > 1.0 else 1.0 - dist))
                formatted_results.append({
                    "doc_id": doc_id,
                    "title": meta.get("title", "Untitled"),
                    "category": meta.get("category", "General"),
                    "text": doc,
                    "score": round(similarity_score, 4),
                    "distance": round(dist, 4),
                    "engine": "Dense Semantic (ChromaDB + all-MiniLM-L6-v2)"
                })
        
        return formatted_results, latency_ms


if __name__ == "__main__":
    from data_loader import fetch_and_prepare_dataset
    
    if not os.path.exists(DEFAULT_CSV):
        df = fetch_and_prepare_dataset(num_samples=100)
    else:
        df = pd.read_csv(DEFAULT_CSV).head(100)

    engine = VectorSearchEngine()
    engine.index_documents(df)
    
    test_query = "neural network for healthcare diagnosis"
    print(f"\n[*] Testing Search Query: '{test_query}'")
    hits, lat = engine.search(test_query, top_k=3)
    print(f"[OK] Search took {lat:.2f} ms. Found {len(hits)} results:")
    for h in hits:
        print(f"  - [{h['score']*100:.1f}%] {h['title']} ({h['category']})")
