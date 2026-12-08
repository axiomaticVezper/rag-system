"""
Index the BEIR SciFact corpus into its own Qdrant collection (bench_scifact),
using the real chunker, embedder and indexer, so benchmark results reflect
the actual system. Never touches the demo collection (rag_chunks).
"""

import os
import sys
from pathlib import Path

# Must be set BEFORE importing any app module (the name is read at import time).
os.environ["RAG_COLLECTION"] = "bench_scifact"

# Make `import app...` work when this script is run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

from app.chunking.chunker import chunk_document
from app.chunking.indexer import COLLECTION_NAME, _get_client, index_chunks, reset_collection
from app.core.models import AccessLevel, Document, SourceType

BATCH_SIZE = 128
DATASET_PATH = "data/benchmark/scifact"

assert COLLECTION_NAME == "bench_scifact", f"Refusing to run against {COLLECTION_NAME}"

corpus, _, _ = GenericDataLoader(DATASET_PATH).load(split="test")

reset_collection()  # start from an empty bench_scifact every run

documents = []
for scifact_id, item in corpus.items():
    content = f"{item['title']}. {item['text']}".strip()
    if not content:
        continue
    documents.append(
        Document(
            doc_id=scifact_id,  # keep SciFact's own ID so results can be scored
            source_path=f"scifact/{scifact_id}",
            source_type=SourceType.TEXT,
            access_level=AccessLevel.PUBLIC,
            title=item["title"] or scifact_id,
            content=content,
        )
    )

total_chunks = 0
for start in tqdm(range(0, len(documents), BATCH_SIZE), desc="Indexing"):
    batch = documents[start : start + BATCH_SIZE]
    chunks = [c for doc in batch for c in chunk_document(doc)]
    total_chunks += index_chunks(chunks)

in_qdrant = _get_client().count(collection_name=COLLECTION_NAME, exact=True).count
print(f"documents: {len(documents)}")
print(f"chunks indexed: {total_chunks}")
print(f"points in {COLLECTION_NAME}: {in_qdrant}")