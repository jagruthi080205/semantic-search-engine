# 🔍 Neural Semantic Search Engine

[![Live App](https://img.shields.io/badge/Streamlit_App-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://semantic-search-engine-7nmvxzhi6snwef8csrkwk9.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-6A0DAD?style=for-the-badge&logo=databricks&logoColor=white)](https://www.trychroma.com/)
[![HuggingFace](https://img.shields.io/badge/Embeddings-Sentence--Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://www.sbert.net/)

> **A high-performance Information Retrieval (IR) system implementing Dense Neural Vector Embeddings, ChromaDB (HNSW Indexing), BM25 Lexical Baseline, and Hybrid Search via Reciprocal Rank Fusion (RRF).**

---

### 🌐 **Live Web Application**
👉 **[Click Here to Launch Live Semantic Search Demo](https://semantic-search-engine-7nmvxzhi6snwef8csrkwk9.streamlit.app/)**

---

## 📌 Problem Statement & Solution

Traditional search engines (like TF-IDF or BM25) rely purely on **lexical keyword matching**. If a user searches for *"preventing heart disease and stroke"*, relevant documents using scientific phrasing like *"cardiovascular wellness, atherosclerosis, and hypertension"* often receive low rankings due to lack of lexical overlap (the *vocabulary mismatch problem*).

**This project implements Neural Semantic Search**:
- Text is transformed into **384-dimensional dense vectors** via `sentence-transformers/all-MiniLM-L6-v2`.
- Embeddings are indexed in **ChromaDB** using **Hierarchical Navigable Small World (HNSW)** graph indexing.
- Search queries compute **Cosine Similarity** to retrieve conceptually related documents in sub-25 milliseconds.
- Integrates a **Hybrid Retrieval Engine** combining BM25 keyword matching with Dense Vectors via **Reciprocal Rank Fusion (RRF)**.

---

## 🏛️ System Architecture

```
                     User Natural Language Query
                                  │
         ┌────────────────────────┴────────────────────────┐
         ▼                                                 ▼
   BM25 Lexical Tokenizer                         Transformer Encoder
(Term Frequency / Inverse Doc Freq)              (`all-MiniLM-L6-v2` 384-d vector)
         │                                                 │
         ▼                                                 ▼
   BM25 Scores                                      ChromaDB (HNSW)
(Exact Keyword Matches)                        (Cosine Similarity Vectors)
         │                                                 │
         └────────────────────────┬────────────────────────┘
                                  ▼
                    Reciprocal Rank Fusion (RRF)
                                  │
                                  ▼
                    Top-K Ranked Hybrid Results
```

---

## 🧮 Theoretical Background

### 1. Cosine Similarity in Dense Vector Space
$$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$$
Because embeddings are $L_2$-normalized ($\|u\| = 1$), cosine similarity simplifies directly to the dot product $u \cdot v$, enabling fast matrix multiplication during retrieval.

### 2. Reciprocal Rank Fusion (RRF)
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_m(d)}$$
Where $k = 60$ is a rank smoothing constant. RRF merges multiple ranking systems without requiring calibration or normalization of disparate raw score scales.

---

## 📊 Evaluation & Comparative Analysis

| Retrieval Method | Technique | Strengths | Failure Modes |
| :--- | :--- | :--- | :--- |
| **BM25 (Baseline)** | TF-IDF Lexical Matching | Exact acronyms, part numbers, fast | Synonymy & Vocabulary mismatch |
| **Dense Semantic** | `all-MiniLM-L6-v2` + ChromaDB | Paraphrases, conceptual understanding | Rare proper nouns, out-of-domain terms |
| **Hybrid Search (RRF)** | Reciprocal Rank Fusion | Best of both worlds (robust & contextual) | Minor overhead computing both scores |

---

## 📁 Project Structure

```
semantic-search-engine/
├── app.py                     # Interactive Streamlit Web Search Dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation & Architecture
├── data/                      # Persistent storage
│   ├── raw_documents.csv      # Processed corpus dataset
│   └── chroma_db/             # ChromaDB HNSW vector index
└── src/
    ├── __init__.py
    ├── data_loader.py         # Data download & document chunking pipeline
    ├── vector_store.py        # Sentence-Transformer & ChromaDB pipeline
    ├── bm25_search.py         # BM25 lexical keyword baseline
    ├── hybrid_search.py       # Hybrid retrieval (Dense + Sparse via RRF)
    └── evaluate.py            # Information retrieval evaluation benchmark (MRR@K, Latency)
```

---

## 🚀 Local Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/jagruthi080205/semantic-search-engine.git
cd semantic-search-engine
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application
```bash
streamlit run app.py
```

### 4. Run the Evaluation Benchmark
```bash
python src/evaluate.py
```

---

## 👥 Author
- **Jagruthi** - [GitHub Profile](https://github.com/jagruthi080205)
