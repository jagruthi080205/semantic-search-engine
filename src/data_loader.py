import os
import sys
import pandas as pd
from typing import Optional

# Ensure UTF-8 output encoding for Windows compatibility
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_CSV = os.path.join(DATA_DIR, "raw_documents.csv")

# Rich fallback dataset with domain diversity (Computer Science, Medicine, AI, Business, Physics)
FALLBACK_CORPUS = [
    {
        "title": "Introduction to Neural Networks and Deep Learning",
        "text": "Neural networks are computational models inspired by the biological neural networks in human brains. Deep learning uses multilayer neural networks to learn representations of data with multiple levels of abstraction. Applications include computer vision, speech recognition, and natural language processing.",
        "category": "Computer Science"
    },
    {
        "title": "Dense Vector Embeddings in Information Retrieval",
        "text": "Dense embeddings transform text sequences into continuous vector spaces where semantic similarity corresponds to geometric proximity (e.g. cosine distance). Sentence-Transformers like all-MiniLM-L6-v2 map sentences to 384-dimensional dense vectors for semantic search and question answering.",
        "category": "Information Retrieval"
    },
    {
        "title": "Vector Databases and Approximate Nearest Neighbor Search",
        "text": "Vector databases like ChromaDB, FAISS, and Qdrant index high-dimensional vector representations to enable sub-linear Approximate Nearest Neighbor (ANN) search using Hierarchical Navigable Small World (HNSW) graphs and Inverted File Indexing (IVF).",
        "category": "Databases"
    },
    {
        "title": "BM25 Probabilistic Relevance Framework",
        "text": "BM25 (Best Matching 25) is a term-frequency inverse-document-frequency (TF-IDF) based ranking function widely used in search engines. Unlike dense semantic search, BM25 relies on exact lexical token matching and document length normalization.",
        "category": "Information Retrieval"
    },
    {
        "title": "Reciprocal Rank Fusion for Hybrid Search",
        "text": "Hybrid search combines lexical retrieval (BM25) with dense semantic search. Reciprocal Rank Fusion (RRF) merges ranked candidate lists from both retrievers by scoring items based on their reciprocal position, mitigating out-of-vocabulary and semantic drift issues.",
        "category": "Information Retrieval"
    },
    {
        "title": "Cardiovascular Health and Preventive Medicine",
        "text": "Regular aerobic exercise and a balanced Mediterranean diet significantly reduce the incidence of coronary artery disease, hypertension, and stroke. Diagnostic tools include electrocardiograms (ECG), echocardiography, and lipid profile screening.",
        "category": "Medicine"
    },
    {
        "title": "CRISPR-Cas9 Gene Editing Technologies",
        "text": "CRISPR-Cas9 is a revolutionary biomolecular tool that allows geneticists to precisely edit parts of the genome by cutting DNA sequences at specific target sites using guide RNA. It holds promise for curing sickle cell anemia and cystic fibrosis.",
        "category": "Biotechnology"
    },
    {
        "title": "Quantum Computing and Qubit Superposition",
        "text": "Quantum computers leverage quantum mechanical phenomena including superposition and entanglement to execute complex calculations exponentially faster than classical computers for tasks like molecular simulation and cryptography.",
        "category": "Physics"
    },
    {
        "title": "Renewable Energy: Solar Photovoltaics and Wind Turbines",
        "text": "Solar photovoltaic panels convert sunlight directly into electricity using semiconductor materials, while wind turbines harness kinetic wind energy. Grid integration requires advanced battery energy storage systems (BESS).",
        "category": "Environmental Science"
    },
    {
        "title": "Modern Cloud Computing and Microservices Architecture",
        "text": "Microservices decompose complex monolithic software applications into loosely coupled, independently deployable services that communicate over REST APIs or gRPC, typically orchestrated using Docker containers and Kubernetes clusters.",
        "category": "Software Engineering"
    },
    {
        "title": "Natural Language Processing with Transformers and Attention Mechanism",
        "text": "The Transformer architecture relies entirely on self-attention mechanisms to compute representations of input sequences without using recurrent networks. Models like BERT, RoBERTa, and GPT have revolutionized natural language understanding and text generation.",
        "category": "Artificial Intelligence"
    },
    {
        "title": "Retrieval-Augmented Generation (RAG) Architecture",
        "text": "Retrieval-Augmented Generation enhances Large Language Model generation by dynamically querying a vector database for relevant domain documents before synthesizing an accurate, fact-grounded response.",
        "category": "Artificial Intelligence"
    },
    {
        "title": "Clinical Trials and Drug Discovery Pipeline",
        "text": "The pharmaceutical drug discovery pipeline spans target identification, preclinical animal studies, and Phase I, II, and III clinical human trials to evaluate safety, dosage, efficacy, and adverse side effects.",
        "category": "Medicine"
    },
    {
        "title": "Cybersecurity: Zero Trust Network Architecture",
        "text": "Zero Trust is a cybersecurity framework requiring strict identity verification for every person and device trying to access resources on a private network, enforcing least privilege access control and micro-segmentation.",
        "category": "Cybersecurity"
    },
    {
        "title": "Financial Portfolio Optimization and Risk Management",
        "text": "Modern Portfolio Theory (MPT) uses mean-variance analysis to maximize expected portfolio return for a given level of market risk. Risk management strategies incorporate Value at Risk (VaR), beta hedging, and asset diversification.",
        "category": "Finance"
    }
]


def fetch_and_prepare_dataset(num_samples: int = 1000) -> pd.DataFrame:
    """
    Downloads documents from Hugging Face or uses the rich corpus fallback.
    Returns cleaned DataFrame with 'doc_id', 'title', 'text', and 'category'.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    df = None

    print("[*] Attempting to fetch dataset from Hugging Face...")
    try:
        from datasets import load_dataset
        # Load high quality scientific/IR dataset from BEIR benchmark
        dataset = load_dataset("BeIR/scifact", "corpus", split="corpus", streaming=False)
        items = []
        for i, row in enumerate(dataset):
            if i >= num_samples:
                break
            items.append({
                "doc_id": str(row.get("_id", f"doc_{i}")),
                "title": row.get("title", f"Document {i}").strip(),
                "text": row.get("text", "").strip(),
                "category": "Scientific Research"
            })
        if len(items) > 0:
            df = pd.DataFrame(items)
            print(f"[OK] Successfully loaded {len(df)} scientific documents from BEIR/SciFact!")
    except Exception as e:
        print(f"[!] Hugging Face dataset download notice: {e}")
        print("[*] Using enriched curated technical & scientific corpus...")

    if df is None or len(df) == 0:
        augmented = []
        for multiplier in range(max(1, num_samples // len(FALLBACK_CORPUS))):
            for idx, item in enumerate(FALLBACK_CORPUS):
                augmented.append({
                    "doc_id": f"doc_{len(augmented):04d}",
                    "title": item["title"] if multiplier == 0 else f"{item['title']} (Part {multiplier+1})",
                    "text": item["text"],
                    "category": item["category"]
                })
        df = pd.DataFrame(augmented)
        print(f"[OK] Created curated corpus with {len(df)} documents.")

    # Save to CSV
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"[OK] Dataset saved to: {OUTPUT_CSV}")
    return df


if __name__ == "__main__":
    df = fetch_and_prepare_dataset(num_samples=1200)
    print("\nSample Preview:")
    print(df.head(3))
