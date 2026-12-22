# 🔍 Neural Semantic Search Engine

[![CI](https://github.com/jagruthi080205/semantic-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/jagruthi080205/semantic-search-engine/actions/workflows/ci.yml)
[![Live App](https://img.shields.io/badge/Streamlit_App-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://semantic-search-engine-7nmvxzhi6snwef8csrkwk9.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-6A0DAD?style=for-the-badge&logo=databricks&logoColor=white)](https://www.trychroma.com/)
[![HuggingFace](https://img.shields.io/badge/Embeddings-Sentence--Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://www.sbert.net/)

> **A benchmarked, CI-tested Information Retrieval (IR) system combining Dense Neural Embeddings (ChromaDB + HNSW), BM25 Lexical Retrieval, Hybrid Search via Reciprocal Rank Fusion (RRF), and optional Cross-Encoder Reranking — evaluated on real human-annotated BEIR/SciFact queries.**

---

### 🌐 **Live Web Application**
https://semantic-search-engine-7nmvxzhi6snwef8csrkwk9.streamlit.app/

---

## 📌 Problem Statement & Solution

Traditional search engines (like TF-IDF or BM25) rely purely on **lexical keyword matching**. If a user searches for *"preventing heart disease and stroke"*, relevant documents using scientific phrasing like *"cardiovascular wellness, atherosclerosis, and hypertension"* often receive low rankings due to lack of lexical overlap (the *vocabulary mismatch problem*).

**This project implements and rigorously benchmarks a multi-stage retrieval stack**:
- **Dense Semantic Search:** 384-d embeddings via `sentence-transformers/all-MiniLM-L6-v2` indexed in **ChromaDB** (HNSW cosine index).
- **Lexical Baseline:** `BM25Okapi` sparse keyword scoring for exact acronyms, drug names, and biomedical terms.
- **Hybrid Fusion (RRF):** Merges both ranked lists using **Reciprocal Rank Fusion** ($k = 60$) with zero score calibration needed.
- **Second-Stage Reranking (Optional):** `cross-encoder/ms-marco-MiniLM-L-6-v2` joint query-document scorer (`src/reranker.py`).
- **Evaluation & CI:** Reproducible BEIR/SciFact benchmark harness (`src/benchmark_eval.py`), pure IR metric library (`src/metrics.py`), 14 unit tests (`tests/test_search_engine.py`), and GitHub Actions CI.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    Q["User Query"] --> BM25["BM25 Lexical Retriever<br/>(BM25Okapi)"]
    Q --> Dense["Dense Bi-Encoder<br/>(all-MiniLM-L6-v2, 384-d)"]
    Dense --> Chroma["ChromaDB HNSW Index<br/>(Cosine Distance)"]
    BM25 --> RRF["Reciprocal Rank Fusion<br/>(k = 60, Top-30 Candidates)"]
    Chroma --> RRF
    RRF --> Out1["Hybrid Results<br/>(p50: 19.7 ms | NDCG@10: 0.7864)"]
    RRF -. "Optional Stage 2" .-> CE["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
    CE -.-> Out2["Reranked Results"]
    Out1 --> Eval["Evaluation Harness<br/>(Recall@K, MRR@10, NDCG@10, p50/p95)"]
    Out2 -.-> Eval
```

---

## 🧮 Theoretical Background

### 1. Cosine Similarity in Dense Vector Space
$$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$$
Because embeddings are $L_2$-normalized ($\|u\| = 1$), cosine similarity simplifies directly to the dot product $u \cdot v$, enabling fast similarity lookup during retrieval.

### 2. Reciprocal Rank Fusion (RRF)
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_m(d)}$$
Where $k = 60$ is a rank smoothing constant. RRF merges multiple ranking systems without requiring calibration or normalization of disparate raw score scales.

---

## 📊 BEIR / SciFact Benchmark Results

Measured reproducibly with `python src/benchmark_eval.py` (full report & failure analysis in [`results/benchmark_report.md`](results/benchmark_report.md)):

- **Corpus:** 1,200 scientific abstracts (`data/raw_documents.csv`, BEIR/SciFact subset)
- **Queries:** 87 official SciFact **test** queries with human-annotated relevant documents inside the indexed corpus
- **Hardware:** CPU inference (models warmed up before measuring `p50`/`p95` latency)

> **Scope Note:** Metrics reflect the indexed 1,200-document BEIR/SciFact subset (87 matched test queries), not the full 5,183-document BEIR leaderboard.

| Pipeline | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Hit@1 | Hit@10 | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical)** | 0.8506 | 0.8736 | **0.7502** | 0.7803 | **0.6897** | 0.8736 | **3.07** | **5.32** |
| **Dense (`all-MiniLM-L6-v2`)** | 0.8218 | 0.8391 | 0.6973 | 0.7331 | 0.5977 | 0.8391 | 12.37 | 20.80 |
| **Hybrid RRF (`k=60`)** | **0.8736** | **0.9310** | 0.7410 | **0.7864** | 0.6437 | **0.9310** | 19.70 | 25.63 |
| **Hybrid RRF + Reranker** | 0.8046 | 0.9080 | 0.6993 | 0.7489 | 0.5977 | 0.9080 | 1295.76 | 1520.74 |

### Key Engineering Takeaways
1. **Hybrid RRF is the clear production winner:** Combining sparse + dense retrieval boosted **Recall@10 to `0.9310`** (**+5.7 pp over BM25**, **+9.2 pp over Dense**) and achieved the highest **NDCG@10 (`0.7864`)** while staying under **26 ms at p95**.
2. **Why zero-shot MS-MARCO reranking hurt here:** Although `ms-marco-MiniLM-L-6-v2` rescued several conceptual queries (e.g., query `1241` moved from `Miss → #1`, query `873` from `#6 → #2`), overall it **lowered NDCG@10 (`0.7864 → 0.7489`)** and added **~66× latency (`19.7 ms → 1295.8 ms` on CPU)** due to domain shift from web QA to biomedical claim verification (subtle negation, typos like `methyltrasnferase`, and exact gene/drug terms).
3. **Next step for further gains:** Fine-tune or swap in a domain-adapted reranker (e.g., scientific/biomedical cross-encoder) and tune weighted RRF so lexical precision is preserved.

---

## 📁 Project Structure

```
semantic-search-engine/
├── .github/workflows/
│   └── ci.yml                 # Automated GitHub Actions CI (Python 3.11 & 3.12)
├── app.py                     # Interactive Streamlit Web Search Dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation & real benchmarks
├── data/
│   ├── raw_documents.csv      # 1,200 BEIR/SciFact abstracts
│   ├── chroma_db/             # Persistent ChromaDB HNSW vector index (1,200 docs)
│   └── eval/                  # Official SciFact queries & test qrels
├── results/
│   ├── benchmark_results.json # Structured benchmark metrics & traces
│   └── benchmark_report.md    # Markdown report with rescue & failure analysis
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Data download & preparation pipeline
│   ├── vector_store.py        # Sentence-Transformer & ChromaDB engine
│   ├── bm25_search.py         # BM25 lexical keyword baseline
│   ├── hybrid_search.py       # Hybrid retrieval (Dense + BM25 via RRF)
│   ├── reranker.py            # Second-stage Cross-Encoder reranker
│   ├── metrics.py             # Pure IR metrics (Recall, Precision, MRR, NDCG, p50/p95)
│   ├── benchmark_eval.py      # Reproducible BEIR/SciFact benchmark harness
│   └── evaluate.py            # Quick keyword smoke-test evaluator
└── tests/
    └── test_search_engine.py  # 14 fast, offline unit & regression tests
```

---

## 🚀 Local Installation, Tests & Benchmarking

### 1. Clone the Repository
```bash
git clone https://github.com/jagruthi080205/semantic-search-engine.git
cd semantic-search-engine
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Unit & Regression Tests (Offline, < 1s)
```bash
python -m unittest discover -s tests -v
```

### 4. Reproduce the BEIR / SciFact Benchmark
```bash
python src/benchmark_eval.py
```

### 5. Launch the Streamlit Application
```bash
streamlit run app.py
```

---

## 👥 Author
- **Jagruthi Boyapati** - [GitHub Profile](https://github.com/jagruthi080205)
