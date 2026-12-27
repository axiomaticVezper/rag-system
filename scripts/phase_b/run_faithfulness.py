"""Score faithfulness and answer relevancy on a fixed sample of SciFact claims.

Progress is saved after every step, so rerunning the same command resumes.
Usage: python scripts/phase_b/run_faithfulness.py --limit 3
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["RAG_COLLECTION"] = "bench_scifact"  # must be set before app imports

from beir.datasets.data_loader import GenericDataLoader

import groq_judge
from groq_generator import GroqGenerator

from app.core.models import AccessLevel
from app.evaluation import metrics
from app.retrieval.fusion import hybrid_search

SAMPLE_SIZE = 100
SEED = 42
TOP_K = 5
CACHE = ROOT / "data/benchmark/phase_b_cache.json"  # holds text, not committed
SUMMARY = ROOT / "benchmarks/phase_b_summary.json"

last_judge_reply = {}


def recording_judge(prompt, model=None):
    reply = groq_judge.call_judge(prompt)
    last_judge_reply.clear()
    last_judge_reply.update(reply)
    return reply


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def summarise(rows):
    done = [r for r in rows if "relevancy" in r]
    if not done:
        return

    def mean(values):
        return round(sum(values) / len(values), 3) if values else None

    answered = [r for r in done if r["confidence"] >= 0.3]
    summary = {
        "questions": len(done),
        "faithfulness": mean([r["faithfulness"] for r in done]),
        "answer_relevancy": mean([r["relevancy"] for r in done]),
        "low_confidence_answers": len(done) - len(answered),
        "answer_relevancy_excluding_low_confidence": mean([r["relevancy"] for r in answered]),
        "faithfulness_excluding_low_confidence": mean(
            [r["faithfulness"] for r in answered]
        ),
        "generator": "qwen/qwen3.8-27b",
        "judge": groq_judge.MODEL,
        "seed": SEED,
        "top_k": TOP_K,
    }
    save(SUMMARY, summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=SAMPLE_SIZE)
    limit = parser.parse_args().limit

    _, queries, _ = GenericDataLoader("data/benchmark/scifact").load(split="test")
    sample = random.Random(SEED).sample(sorted(queries), SAMPLE_SIZE)[:limit]

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    metrics._call_judge = recording_judge
    generator = GroqGenerator()
    faithfulness = metrics.FaithfulnessMetric()
    relevancy = metrics.AnswerRelevancyMetric()

    try:
        for number, qid in enumerate(sample, 1):
            row = cache.setdefault(qid, {"query": queries[qid]})
            if "relevancy" in row:
                continue

            if "answer" not in row:
                chunks = hybrid_search(row["query"], AccessLevel("public"), top_k=TOP_K)
                if not chunks:
                    raise SystemExit("Search returned nothing. Check the collection.")
                answer = generator.generate_answer(row["query"], chunks)
                row["chunks"] = [{"content": c["content"]} for c in chunks]
                row["answer"] = answer.answer
                row["confidence"] = answer.confidence_score
                save(CACHE, cache)

            if "faithfulness" not in row:
                row["faithfulness"] = faithfulness.score(row["answer"], row["chunks"])
                row["faithfulness_detail"] = dict(last_judge_reply)
                save(CACHE, cache)

            row["relevancy"] = relevancy.score(row["query"], row["answer"])
            save(CACHE, cache)
            print(
                f"{number}/{len(sample)} qid={qid} "
                f"faithfulness={row['faithfulness']:.2f} "
                f"relevancy={row['relevancy']:.2f}"
            )
    except groq_judge.DailyLimitReached:
        print("Daily limit reached. Run the same command again tomorrow.")
    except groq_judge.JudgeError as error:
        print(f"Stopped: {error}")

    summarise([cache[q] for q in sample if q in cache])
    print(f"Tokens this run: judge {groq_judge.usage}, generator {generator.usage}")


if __name__ == "__main__":
    main()