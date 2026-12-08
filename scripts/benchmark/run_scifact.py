"""
Evaluate retrieval configurations on BEIR SciFact (test split) against the
bench_scifact collection. Chunks are deduplicated to documents before scoring.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Must be set BEFORE importing any app module (the name is read at import time).
os.environ["RAG_COLLECTION"] = "bench_scifact"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

from app.chunking.indexer import COLLECTION_NAME
from app.core.models import AccessLevel
from app.retrieval.dense_search import dense_search
from app.retrieval.fusion import hybrid_search
from app.retrieval.sparse_search import sparse_search

assert COLLECTION_NAME == "bench_scifact", f"Wrong collection: {COLLECTION_NAME}"

TOP_K = 20  # chunks requested per query; deduplicated to papers before scoring
LEVEL = AccessLevel.PUBLIC

CONFIGS = {
    "Dense only": lambda q: dense_search(q, LEVEL, top_k=TOP_K),
    "BM25 only": lambda q: sparse_search(q, LEVEL, top_k=TOP_K),
    "Hybrid (RRF)": lambda q: hybrid_search(q, LEVEL, top_k=TOP_K, use_reranker=False),
    "Hybrid + reranker": lambda q: hybrid_search(q, LEVEL, top_k=TOP_K, use_reranker=True),
}


def ranked_doc_ids(results):
    """Collapse chunk results to unique doc_ids, keeping first-appearance order."""
    if results and "doc_id" not in results[0]:
        raise KeyError(f"No 'doc_id' in result; keys are {list(results[0])}")
    seen, ordered = set(), []
    for r in results:
        if r["doc_id"] not in seen:
            seen.add(r["doc_id"])
            ordered.append(r["doc_id"])
    return ordered


def recall_at(k, ranked, relevant):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at(k, ranked, relevant):
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at(k, ranked, relevant):
    dcg = sum(relevant.get(d, 0) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="use only the first N queries")
    args = parser.parse_args()

    _, queries, qrels = GenericDataLoader("data/benchmark/scifact").load(split="test")
    qrels = {qid: {d: s for d, s in rel.items() if s > 0} for qid, rel in qrels.items()}
    qids = [q for q in queries if qrels.get(q)]
    if args.limit:
        qids = qids[: args.limit]
    print(f"Evaluating {len(qids)} queries on collection '{COLLECTION_NAME}'")

    results = {}
    for name, search in CONFIGS.items():
        search(queries[qids[0]])  # warm-up: loads models / builds the BM25 index, not timed
        scores = {"recall@5": [], "recall@10": [], "ndcg@10": [], "mrr@10": []}
        latencies = []
        for qid in tqdm(qids, desc=name):
            start = time.perf_counter()
            hits = search(queries[qid])
            latencies.append((time.perf_counter() - start) * 1000)
            ranked = ranked_doc_ids(hits)
            rel = qrels[qid]
            scores["recall@5"].append(recall_at(5, ranked, rel))
            scores["recall@10"].append(recall_at(10, ranked, rel))
            scores["ndcg@10"].append(ndcg_at(10, ranked, rel))
            scores["mrr@10"].append(mrr_at(10, ranked, rel))
        row = {m: sum(v) / len(v) for m, v in scores.items()}
        latencies.sort()
        row["latency_ms"] = latencies[len(latencies) // 2]  # median
        row["latency_p95_ms"] = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        row["latency_max_ms"] = latencies[-1]
        results[name] = row

    lines = [
        "| Configuration | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Median latency (ms) | p95 latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | "
            f"{r['ndcg@10']:.3f} | {r['mrr@10']:.3f} | "
            f"{r['latency_ms']:.0f} | {r['latency_p95_ms']:.0f} |"
        )
    table = "\n".join(lines)
    print("\n" + table)

    suffix = f"_limit{args.limit}" if args.limit else ""
    out = Path("benchmarks")
    out.mkdir(exist_ok=True)
    (out / f"scifact_results{suffix}.md").write_text(table + "\n", encoding="utf-8")
    (out / f"scifact_results{suffix}.json").write_text(
        json.dumps(
            {
                "dataset": "BEIR SciFact (test)",
                "collection": COLLECTION_NAME,
                "queries": len(qids),
                "top_k_chunks": TOP_K,
                "run_at": datetime.now().isoformat(timespec="seconds"),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()