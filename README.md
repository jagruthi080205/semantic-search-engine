# Semantic Search Engine using Dense Embeddings & Vector Database

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Sentence-Transformers](https://img.shields.io/badge/Embeddings-Sentence--Transformers-yellow.svg)](https://www.sbert.net/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)

A complete Information Retrieval (IR) system implementing **Dense Vector Embeddings**, **Vector Database indexing (ChromaDB)**, **Traditional BM25 Lexical Baseline**, and **Hybrid Search (Reciprocal Rank Fusion)** with an interactive Streamlit UI.

---

## 📌 Project Overview

Traditional search systems (e.g. TF-IDF / BM25) match exact keywords. If a user queries *"preventing stroke and cardiac arrest"*, documents mentioning *"cardiovascular health and blood pressure diet"* might get low relevance scores due to lack of lexical overlap.

**This project implements Neural Semantic Search**:
- Text is converted into **384-dimensional dense vectors** via Transformer models (`all-MiniLM-L6-v2`).
- Vectors are indexed into **ChromaDB** using **Hierarchical Navigable Small World (HNSW)** graphs.
- Real-time search queries compute **Cosine Similarity** to retrieve conceptually related documents in milliseconds.
- Hybrid fusion merges BM25 keyword matching with Dense Vectors via **Reciprocal Rank Fusion (RRF)**.

---

## 🏛️ System Architecture

```
User Query ("neural network learning")
    │
    ├───────────► BM25 Tokenizer ───────► Sparse Lexical Scores
    │
    └───────────► Transformer Encoder ──► 384-d Vector ──► ChromaDB (HNSW) ──► Dense Cosine Scores
                                                                                  │
                                                                                  ▼
                                                                      Reciprocal Rank Fusion (RRF)
                                                                                  │
                                                                                  ▼
                                                                       Top-K Ranked Results
```

---

## 🚀 Quick Start Guide

### 1. Installation
```powershell
pip install -r requirements.txt
```

### 2. Download Dataset & Prepare Index
```powershell
# 1. Fetch data
python src/data_loader.py

# 2. Build ChromaDB Vector Index
python src/vector_store.py
```

### 3. Run the Evaluation Benchmark
```powershell
python src/evaluate.py
```

### 4. Launch the Web Application
```powershell
streamlit run app.py
```

---

## 📊 Evaluation & Comparative Study

| Retrieval Approach | Technique | Strengths | Failure Modes |
| :--- | :--- | :--- | :--- |
| **BM25 (Baseline)** | Term Frequency & IDF | Exact acronyms, part numbers, fast | Vocabulary mismatch / synonyms |
| **Dense Semantic** | `all-MiniLM-L6-v2` + ChromaDB | Concept understanding, paraphrase matching | Rare proper nouns, out-of-domain words |
| **Hybrid Search** | Reciprocal Rank Fusion (RRF) | Best of both worlds (robust & contextual) | Minor overhead computing both scores |

---

## 📁 Project Structure

```
semantic-search-engine/
├── data/                      # Local vector database storage & document corpus
│   ├── raw_documents.csv      # Extracted documents
│   └── chroma_db/             # Persistent ChromaDB embeddings
├── src/
│   ├── data_loader.py         # Data download & parsing
│   ├── vector_store.py        # Sentence-Transformer & ChromaDB pipeline
│   ├── bm25_search.py         # BM25 lexical keyword baseline
│   ├── hybrid_search.py       # Hybrid retrieval (Dense + Sparse via RRF)
│   └── evaluate.py            # IR Evaluation metrics (MRR@K, Latency)
├── app.py                     # Streamlit web search dashboard
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```
