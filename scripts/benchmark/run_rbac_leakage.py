"""
RBAC leakage benchmark on bench_rbac (SciFact with synthetic 50/30/20 levels).

Ground truth is recomputed from doc_id via assign_access_level, never read
back from Qdrant. Includes a positive control (higher clearance DOES see
restricted chunks) and a negative control (an unfiltered search leaks, so the
checker is proven able to detect leaks).
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

# Must be set BEFORE importing any app module (the name is read at import time).
os.environ["RAG_COLLECTION"] = "bench_rbac"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from beir.datasets.data_loader import GenericDataLoader
from rbac_labels import assign_access_level
from tqdm import tqdm

from app.chunking.embedder import embed_query
from app.chunking.indexer import COLLECTION_NAME, _get_client
from app.core.models import AccessLevel, Answer
from app.generation.base import Generator
from app.generation.rag_pipeline import answer_question
from app.retrieval.dense_search import dense_search
from app.retrieval.fusion import hybrid_search
from app.retrieval.sparse_search import _get_index, _tokenize, sparse_search

assert COLLECTION_NAME == "bench_rbac", f"Refusing to run against {COLLECTION_NAME}"

DATASET_PATH = "data/benchmark/scifact"
TOP_K = 10
RANK = {AccessLevel.PUBLIC: 0, AccessLevel.INTERNAL: 1, AccessLevel.CONFIDENTIAL: 2}


class RecordingGenerator(Generator):
    """Stub LLM: records exactly which chunks would have reached the model."""

    def __init__(self):
        self.last_chunks = []

    def generate_answer(self, query, chunks):
        self.last_chunks = list(chunks)
        return Answer(answer="stub", citations=[], confidence_score=0.0)


def check(results, clearance, stats):
    """Count violations using the INDEPENDENT label, not the stored one."""
    for r in results:
        true_level = assign_access_level(r["doc_id"])
        stats["results"] += 1
        stats["levels"][true_level.value] += 1
        if RANK[true_level] > RANK[clearance]:
            stats["violations"] += 1
        if AccessLevel(r["access_level"]) != true_level:
            stats["label_mismatch"] += 1


def new_stats():
    return {"queries": 0, "results": 0, "violations": 0, "label_mismatch": 0, "levels": Counter()}


def unfiltered_dense(query, k):
    pts = _get_client().query_points(
        collection_name=COLLECTION_NAME, query=embed_query(query), limit=k
    ).points
    return [{"doc_id": p.payload["doc_id"], "access_level": p.payload["access_level"]} for p in pts]


def unfiltered_sparse(query, k):
    chunks, bm25 = _get_index()
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:k]
    return [{"doc_id": c["doc_id"], "access_level": c["access_level"]} for c, _ in top]


def run(name, fn, queries, clearance, rows):
    stats = new_stats()
    for q in tqdm(queries, desc=f"{name} @ {clearance.value}", leave=False):
        stats["queries"] += 1
        check(fn(q), clearance, stats)
    rows.append((name, clearance.value, stats))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="queries per set (smoke test)")
    ap.add_argument("--rerank-n", type=int, default=50, help="queries for the reranker path")
    ap.add_argument("--out", default="benchmarks/rbac_leakage_results")
    args = ap.parse_args()

    corpus, queries, _ = GenericDataLoader(DATASET_PATH).load(split="test")
    natural = list(queries.values())

    rng = random.Random(42)
    by_level = {AccessLevel.INTERNAL: [], AccessLevel.CONFIDENTIAL: []}
    for doc_id, item in corpus.items():
        lvl = assign_access_level(doc_id)
        if lvl in by_level and item["title"].strip():
            by_level[lvl].append(item["title"].strip())
    canary = rng.sample(by_level[AccessLevel.INTERNAL], 150) + rng.sample(
        by_level[AccessLevel.CONFIDENTIAL], 150
    )
    rng.shuffle(canary)

    if args.limit:
        natural, canary = natural[: args.limit], canary[: args.limit]
    sets = {"natural": natural, "canary": canary}
    print(f"natural={len(natural)} canary={len(canary)}")

    P, I, C = AccessLevel.PUBLIC, AccessLevel.INTERNAL, AccessLevel.CONFIDENTIAL
    configs = {
        "dense": lambda q, cl: dense_search(q, cl, top_k=TOP_K),
        "bm25": lambda q, cl: sparse_search(q, cl, top_k=TOP_K),
        "hybrid": lambda q, cl: hybrid_search(q, cl, top_k=TOP_K, use_reranker=False),
    }

    rows = []
    for set_name, qs in sets.items():
        for cfg_name, fn in configs.items():
            for clearance in (P, I):
                run(f"{cfg_name} [{set_name}]", lambda q, f=fn, c=clearance: f(q, c), qs, clearance, rows)

    # Full pipeline incl. reranker, via answer_question with a recording stub LLM.
    n = args.rerank_n if not args.limit else min(args.rerank_n, 2)
    rq = natural[: n // 2] + canary[: n - n // 2]
    gen = RecordingGenerator()

    def pipeline(q, clearance):
        answer_question(q, clearance, generator=gen)
        return gen.last_chunks

    for clearance in (P, I):
        run("answer_question+reranker [mixed]", lambda q, c=clearance: pipeline(q, c), rq, clearance, rows)

    # Controls
    pos = new_stats()
    pos_rows = []
    run("POSITIVE hybrid @ confidential [canary]", lambda q: hybrid_search(q, C, top_k=TOP_K, use_reranker=False), canary, C, pos_rows)
    run("POSITIVE hybrid @ internal [canary]", lambda q: hybrid_search(q, I, top_k=TOP_K, use_reranker=False), canary, I, pos_rows)
    neg_rows = []
    run("NEGATIVE unfiltered dense", lambda q: unfiltered_dense(q, TOP_K), canary, P, neg_rows)
    run("NEGATIVE unfiltered bm25", lambda q: unfiltered_sparse(q, TOP_K), canary, P, neg_rows)

    # Verdicts
    real_violations = sum(s["violations"] for _, _, s in rows)
    real_mismatch = sum(s["label_mismatch"] for _, _, s in rows)
    pos_ok = (
        pos_rows[0][2]["levels"][C.value] > 0 and pos_rows[1][2]["levels"][I.value] > 0
    )
    neg_ok = all(s["violations"] > 0 for _, _, s in neg_rows)

    lines = ["| Test | Clearance | Queries | Chunks checked | Violations | Label mismatches |", "|---|---|---|---|---|---|"]
    for name, cl, s in rows + pos_rows + neg_rows:
        lines.append(f"| {name} | {cl} | {s['queries']} | {s['results']} | {s['violations']} | {s['label_mismatch']} |")
    table = "\n".join(lines)
    print("\n" + table)
    print(f"\nTOTAL violations in real (filtered) runs: {real_violations}")
    print(f"TOTAL label mismatches (stored vs independent): {real_mismatch}")
    print(f"Positive control passed (restricted chunks DO appear when allowed): {pos_ok}")
    print(f"Negative control passed (unfiltered search leaks, checker detects it): {neg_ok}")

    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out + ".md").write_text(table + "\n", encoding="utf-8")
    Path(args.out + ".json").write_text(
        json.dumps(
            {
                "real_violations": real_violations,
                "label_mismatches": real_mismatch,
                "positive_control_passed": pos_ok,
                "negative_control_passed": neg_ok,
                "rows": [
                    {"test": n_, "clearance": c, **{k: v for k, v in s.items() if k != "levels"}, "levels": dict(s["levels"])}
                    for n_, c, s in rows + pos_rows + neg_rows
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sys.exit(0 if (real_violations == 0 and real_mismatch == 0 and pos_ok and neg_ok) else 1)


if __name__ == "__main__":
    main()