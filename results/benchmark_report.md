# Retrieval Evaluation Benchmark Report (BEIR / SciFact)

- **Generated:** `2026-12-22 07:22:29 UTC`
- **Corpus:** 1200 scientific abstracts (`data/raw_documents.csv`, BEIR/SciFact subset)
- **Evaluation Queries:** 87 official SciFact **test** queries with ground-truth relevant docs inside the indexed corpus
- **Candidate Pool (Hybrid / Reranker):** Top-30 per stage
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-d cosine HNSW in ChromaDB)
- **Cross-Encoder Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

> **Transparency Note:** Metrics reflect the indexed 1,200-document BEIR/SciFact subset (87 matched test queries), not the full 5,183-document BEIR leaderboard.

## Aggregate Metrics Comparison

| Pipeline | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Hit@1 | Hit@10 | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical)** | 0.8506 | 0.8736 | 0.7502 | 0.7803 | 0.6897 | 0.8736 | 3.07 | 5.32 |
| **Dense (all-MiniLM-L6-v2)** | 0.8218 | 0.8391 | 0.6973 | 0.7331 | 0.5977 | 0.8391 | 12.37 | 20.80 |
| **Hybrid RRF (k=60)** | 0.8736 | 0.9310 | 0.7410 | 0.7864 | 0.6437 | 0.9310 | 19.70 | 25.63 |
| **Hybrid RRF + Reranker** | 0.8046 | 0.9080 | 0.6993 | 0.7489 | 0.5977 | 0.9080 | 1295.76 | 1520.74 |

## Notable Rescue Cases (Where Hybrid + Reranker Improved Ranking)

| Query ID | Query | Relevant Doc | BM25 | Dense | Hybrid RRF | Hybrid + Rerank |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `1241` | The myocardial lineage develops from cardiac progenitors of mesodermal origin. | `4427392` — Human cardiovascular progenitor cells develop from a KDR+ em | Miss | 1 | Miss | **1** |
| `834` | NOX2-independent pathways can generate peroxynitrite by reacting with nitrogen intermediates. | `5483793` — Altered recognition of antigen is a mechanism of CD8+ T cell | 3 | Miss | 7 | **2** |
| `873` | Obesity is determined solely by environmental factors. | `1180972` — Genetics of obesity in adult adoptees and their biological s | Miss | 2 | 6 | **2** |
| `913` | PPAR-RXRs are inhibited by PPAR ligands. | `3203590` — Unique response pathways are established by allosteric inter | Miss | 2 | 5 | **2** |
| `1368` | Vitamin D deficiency effects the term of delivery. | `2425364` — Association between maternal serum 25-hydroxyvitamin D level | 5 | 3 | 5 | **2** |

## Failure Analysis (Top-10 Misses: 8 / 87)

| Query ID | Query | Missed Relevant Doc | BM25 | Dense | Hybrid | Top-1 Returned Instead |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `619` | Increased vessel density along with a reduction in fibrosis decreases the efficacy of chemotherapy treatments. | `2565138` — Hyaluronan impairs vascular function and drug deli | Miss | Miss | Miss | `1171121` — Microvessel Density and Status of p53 Protein as P |
| `660` | Ivermectin is used to treat onchocerciasis. | `1215116` — “Rapid-Impact Interventions”: How a Policy of Inte | 2 | Miss | 6 | `5402581` — Risk of death with atypical antipsychotic drug tre |
| `768` | Mercaptopurine is anabolized into the inactive methylmercaptopurine by thiopurine methyltrasnferase (TPMT). | `6421792` — Activating mutations in the NT5C2 nucleotidase gen | 6 | Miss | 2 | `1373287` — Prognostic importance of 6-mercaptopurine dose int |
| `830` | NF2 (Merlin) causes phosphorylation and subsequent cytoplasmic sequestration of YAP in Drosophila by activating LATS1/2 kinases. | `1897324` — A genetic screen identifies an LKB1–MARK signallin | 4 | 10 | 5 | `1964163` — Brain-Specific Phosphorylation of MeCP2 Regulates  |
| `831` | NF2 (Merlin) prevents phosphorylation and subsequent cytoplasmic sequestration of YAP in Drosophila. | `1897324` — A genetic screen identifies an LKB1–MARK signallin | 5 | Miss | Miss | `4324278` — The TOR signalling pathway controls nuclear locali |

## Reproduce

```bash
python src/benchmark_eval.py
```
