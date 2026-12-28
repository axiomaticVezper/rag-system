# RAG System

A production-grade **Retrieval-Augmented Generation (RAG)** system built from scratch — no tutorial shortcuts. It ingests documents, chunks and indexes them into a vector database, retrieves the most relevant content using hybrid search, and generates grounded, cited answers using a local LLM. Access to documents is enforced at every layer via Role-Based Access Control (RBAC).

---

## Results at a glance

| What was tested | Result | Honest limit |
|---|---|---|
| [Retrieval quality](#retrieval-benchmark-beir-scifact) (BEIR SciFact, 300 queries) | Hybrid + reranker reaches Recall@10 of **0.874**, up from 0.831 for dense-only. The reranker costs about 225x the latency on CPU. | Gaps of 1 to 3 points are not significance-tested. |
| [Access-control leakage](#rbac-leakage-test) (600 queries per search path, 3 search paths plus the full pipeline) | **0 violations** at every stage. With the filter removed, 53% to 56% of results leaked, so the test can detect leaks. | Access levels are synthetic, so this tests the filter mechanism, not real document sensitivity. |
| [Answer quality](#answer-quality-faithfulness-and-relevancy) (100 claims, separate free judge model) | Faithfulness **0.938** on the 57 confident answers (0.942 over all 100). | 43 of 100 answers were low-confidence refusals, and the judge made errors in a manual spot check. |

Every result has a script in the repo that reproduces it.

---

## Architecture

```
Documents (PDF / HTML / Markdown)
         │
         ▼
┌─────────────────────┐
│   Ingestion Layer   │  Loaders + RBAC access_level tagging
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Chunking Layer    │  Paragraph-aware semantic chunking (512 tokens, 50 overlap)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Embedding Layer   │  BAAI/bge-small-en-v1.5 (local, free, 384-dim)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Qdrant (Docker)   │  Vector store — access_level in payload for RBAC filtering
└────────┬────────────┘
         │
    Query time
         │
         ▼
┌─────────────────────────────────────────────────────┐
│                 Hybrid Retrieval                     │
│  Dense search (Qdrant)  +  BM25 sparse search       │
│         └──────── RRF Fusion ────────┘              │
│              Cross-encoder Reranking                 │
│         (BAAI/bge-reranker-base, local)             │
└────────┬────────────────────────────────────────────┘
         │  RBAC filter enforced at every step
         ▼
┌─────────────────────┐
│  Generation Layer   │  Ollama llama3.1:8b — structured JSON output with citations
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌─────────────────────┐
│   FastAPI Backend   │────▶│  Streamlit Frontend  │
│  /ask  /ingest      │     │  browser UI + RBAC   │
└─────────────────────┘     └─────────────────────┘
```

---

## Tech Stack

| Component | Tool | Rationale |
|---|---|---|
| Language | Python 3.11+ | Strong AI/ML ecosystem |
| API | FastAPI | Async-ready, auto-generates OpenAPI docs |
| Vector store | Qdrant (Docker) | Native payload filtering for RBAC, production-scalable |
| Embeddings | BAAI/bge-small-en-v1.5 | Free, local, strong retrieval performance (384-dim) |
| Sparse search | BM25 via rank-bm25 | Catches exact keyword matches dense search misses |
| Reranker | BAAI/bge-reranker-base | Cross-encoder precision pass on fused candidates |
| Generation | Ollama llama3.1:8b | Free local LLM, structured JSON output via format mode |
| UI | Streamlit | Fast interactive demo frontend |
| Containerization | Docker Compose | One-command full stack startup |
| CI/CD | GitHub Actions | Runs 41 tests on every push to main |
| Testing | pytest + pytest-asyncio | Unit + integration tests across all layers |

---

## Quick Start

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) running
- [Ollama](https://ollama.com/download/windows) installed with `llama3.1:8b` pulled:
```bash
  ollama pull llama3.1:8b
```

### Run with Docker Compose
```bash
git clone https://github.com/axiomaticVezper/rag-system.git
cd rag-system
docker compose up --build
```

This starts:
- **Qdrant** on `http://localhost:6333`
- **FastAPI API** on `http://localhost:8000` (docs at `/docs`)
- **Streamlit UI** on `http://localhost:8501`

### Populate the vector database
Once containers are running, trigger ingestion via the UI (sidebar → System Maintenance → Run Document Ingestion) or the API:
```bash
curl -X POST http://localhost:8000/ingest
```

### Ask a question
Open `http://localhost:8501`, select your clearance level, and ask away.

Or via the API:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the office hours?", "clearance": "public"}'
```

---

## Local Development

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
source .venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Start Qdrant
docker run -d -p 6333:6333 -v ./qdrant_storage:/qdrant/storage --name qdrant-rag qdrant/qdrant

# Index sample documents
python scripts/run_ingestion_pipeline.py

# Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Start the UI (separate terminal)
streamlit run app/streamlit_app.py

# Interactive CLI demo
python scripts/ask.py
```

---

## RBAC Design

Every document is tagged with an `access_level` at ingestion time:

| Level | Documents |
|---|---|
| `public` | General company info (employee handbook) |
| `internal` | Engineering wiki, internal processes |
| `confidential` | Financial reports, sensitive data |

Access levels are **cumulative** — `internal` clearance sees `public` + `internal` content; `confidential` sees everything.

RBAC is enforced at the **retrieval layer**, not the generation layer — confidential chunks are never sent to the LLM for a public-clearance user, regardless of semantic relevance. Test this:

```bash
# Public user — confidential finance data is blocked
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the Q3 revenue?", "clearance": "public"}'
# → confidence_score: 0.0

# Confidential user — same question, grounded answer
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the Q3 revenue?", "clearance": "confidential"}'
# → confidence_score: 1.0, citation: [0]
```

---

## RBAC Leakage Test

Access control is only worth claiming if it can be shown to hold. This test checks that a user never receives chunks above their clearance, at any stage of the pipeline.

**Setup:** BEIR SciFact (5,183 papers, 5,569 chunks) is indexed into a separate collection, `bench_rbac`, with synthetic access levels assigned by a hash of each paper's ID (50% public, 30% internal, 20% confidential). Each returned chunk is checked against an independently recomputed level, never the level read back from Qdrant, so an indexing bug cannot hide itself. Queries: 300 natural SciFact queries plus 300 "canary" queries built from the titles of internal and confidential papers, whose best match at lower clearance is a forbidden document.

| Search path | Clearance | Queries | Chunks checked | Violations |
|---|---|---|---|---|
| Dense | public | 600 | 6,000 | **0** |
| Dense | internal | 600 | 6,000 | **0** |
| BM25 | public | 600 | 6,000 | **0** |
| BM25 | internal | 600 | 6,000 | **0** |
| Hybrid (RRF) | public | 600 | 6,000 | **0** |
| Hybrid (RRF) | internal | 600 | 6,000 | **0** |
| Full pipeline + reranker | public | 50 | 250 | **0** |
| Full pipeline + reranker | internal | 50 | 250 | **0** |

**Controls (so a pass is meaningful):**
- *Positive:* at `confidential` and `internal` clearance, restricted chunks do appear in results.
- *Negative:* with the filter removed, dense search returned 1,582 of 3,000 chunks (53%) above `public`, and BM25 returned 1,688 (56%). The checker detects leaks.
- Stored levels matched the independently computed levels for every returned chunk (0 mismatches).

**Limits:** access levels are synthetic, so this tests the filtering mechanism, not realistic document sensitivity. The LLM is replaced by a recording stub: "reaches the LLM" means "is passed to the generator", which is its only input. The reranker path covers 50 queries because it takes about 16 s per query on CPU. BM25 term statistics are computed over all chunks before filtering; no forbidden content is returned, but forbidden documents slightly influence scores.

Reproduce: `python scripts/benchmark/index_rbac.py`, then `python scripts/benchmark/run_rbac_leakage.py`. Full results: `benchmarks/rbac_leakage_results.md`.

---

## Retrieval Benchmark (BEIR SciFact)

Four retrieval configurations evaluated on the [BEIR](https://github.com/beir-cellar/beir) SciFact test set (5,183 papers, 300 queries), using this repo's real chunker, embedder and Qdrant index.

| Configuration | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Median latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| Dense only | 0.761 | 0.831 | 0.706 | 0.673 | 32 | 52 |
| BM25 only | 0.728 | 0.771 | 0.655 | 0.623 | 42 | 63 |
| Hybrid (RRF) | 0.775 | 0.841 | 0.715 | 0.682 | 72 | 110 |
| Hybrid + reranker | 0.792 | 0.874 | 0.732 | 0.693 | 16,270 | 18,533 |

**Findings**
- Adding the cross-encoder reranker raised Recall@5 from 0.775 to 0.792 and Recall@10 from 0.841 to 0.874 over hybrid search alone.
- Hybrid (dense + BM25 via RRF) beat dense-only on every metric, though by a small margin.
- Reranking costs about 225x the latency of hybrid search on CPU (median 16.3 s vs 72 ms), so it suits offline or quality-critical use, not interactive use without a GPU.

**Method**
- Collection: `bench_scifact`, separate from the demo collection. All papers tagged `public`, queried at `public` clearance.
- Each query retrieves 20 chunks, which are deduplicated to unique papers before scoring.
- Latency is per query on a laptop CPU (11th Gen Intel Core i5-1135G7 @ 2.40 GHz, 16 GB RAM, no dedicated GPU), with models pre-loaded.

**Limitations**
- Differences of 1 to 3 points on 300 queries have not been tested for statistical significance.
- The reranker only reorders the top 20 candidates from hybrid search.
- BM25 uses a plain tokenizer (no stemming or stop-word removal), so its score is likely below tuned implementations.

**Reproduce** (Qdrant must be running; the benchmark uses its own collection via `RAG_COLLECTION`)
```bash
pip install beir
python scripts/benchmark/prepare_scifact.py
python scripts/benchmark/index_scifact.py
python scripts/benchmark/run_scifact.py
```

Raw results are saved in `benchmarks/`.

---

## Answer quality: faithfulness and relevancy

Evaluated on 100 SciFact test claims (fixed seed 42), using hybrid retrieval with reranking and the top 5 chunks. The judge is a different model from the generator.

- **Generator:** `qwen/qwen3.8-27b` on Groq (reasoning off, temperature 0)
- **Judge:** `openai/gpt-oss-120b` on Groq (reasoning medium, temperature 0)
- **Run dates:** December 2026

| Metric | All 100 claims | 57 answers with confidence ≥ 0.3 |
|---|---|---|
| Faithfulness | 0.942 | 0.938 |
| Answer relevancy | 0.861 | 0.833 |

43 of 100 answers were low confidence (self-reported by the generator, below 0.3).

**Reading these numbers:** refusals ("the chunks do not contain this") cannot contain an unsupported claim, so they score high on faithfulness by construction. 0.942 is therefore not a hallucination rate, and the 0.938 on the 57 confident answers is the more informative figure. For the 43 low-confidence answers, the gold paper was in the retrieved chunks for 31 and missed for 12 (57 confident answers: 55 of 57 retrieved). This is a paper-level match, not a check that the deciding sentence was retrieved.

**Judge spot check:** of the 5 lowest-scoring answers (7 flagged claims), I checked 4 flags by hand against the full chunks. 3 were judge errors and 1 was correct (a wrong refusal by the generator); the other 3 could not be confirmed. The sample is small and covers only the lowest scorers, so errors in the other direction were not tested. The judge prompt does not include the question, so short answers such as "the statement is false" cannot be verified and can be marked unsupported.

**Limitations**
- These scores describe the pipeline with a hosted generator, not the default local model.
- Answers saying the context is insufficient can still score high on faithfulness.
- SciFact inputs are claims rather than questions, which may affect answer relevancy.
- The judge is an LLM, not a frontier model. Its verdicts were spot-checked by hand on a few answers (see above), not validated against human labels at scale.
- Single run with no confidence intervals. Contextual recall was not measured.

Reproduce with `python scripts/phase_b/run_faithfulness.py` (needs `GROQ_API_KEY` and the indexed `bench_scifact` collection).

---

## Running Tests

```bash
# Fast deterministic tests — no LLM required, runs in CI
pytest -v --ignore=tests/test_ollama_generator.py \
          --ignore=tests/test_rag_pipeline.py \
          --ignore=tests/test_evaluation.py

# Full suite (requires Qdrant + Ollama running locally)
pytest -v
```

41 deterministic tests run automatically on every push to `main` via GitHub Actions.

---

## Project Structure

```
rag-system/
├── app/
│   ├── core/           # Pydantic models (Document, Chunk, Answer, AccessLevel)
│   ├── ingestion/      # PDF, HTML, Markdown loaders + pipeline orchestrator
│   ├── chunking/       # Semantic chunker, local embedder, Qdrant indexer
│   ├── retrieval/      # Dense search, BM25, RRF fusion, cross-encoder reranker
│   ├── generation/     # Generator abstraction, OllamaGenerator, RAG pipeline
│   ├── evaluation/     # Faithfulness, relevancy, recall metrics
│   └── main.py         # FastAPI application
├── benchmarks/         # Saved benchmark results (SciFact, RBAC leakage, answer quality)
├── data/               # Sample documents (PDF, HTML, Markdown)
├── scripts/
│   ├── benchmark/      # SciFact and RBAC leakage: download, indexing, evaluation scripts
│   ├── phase_b/        # Faithfulness and relevancy eval with a free hosted judge (Groq)
│   ├── run_ingestion_pipeline.py
│   ├── ask.py          # Interactive CLI demo
│   └── golden_questions.json
├── tests/              # Full test suite (50 tests; 41 run in CI)
├── .github/workflows/  # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── requirements.txt
```

---

## Switching to a Paid LLM

The `Generator` abstraction in `app/generation/base.py` makes this a one-file addition. To use `gpt-4o-mini`:

1. Create `app/generation/openai_generator.py` implementing `Generator`
2. Set `OPENAI_API_KEY` in `.env`
3. Swap the import in `app/generation/rag_pipeline.py`

No other code changes needed.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Sahil** — [github.com/axiomaticVezper](https://github.com/axiomaticVezper)