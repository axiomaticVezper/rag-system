| Configuration | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Median latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| Dense only | 0.761 | 0.831 | 0.706 | 0.673 | 32 | 52 |
| BM25 only | 0.728 | 0.771 | 0.655 | 0.623 | 42 | 63 |
| Hybrid (RRF) | 0.775 | 0.841 | 0.715 | 0.682 | 72 | 110 |
| Hybrid + reranker | 0.792 | 0.874 | 0.732 | 0.693 | 16270 | 18533 |
