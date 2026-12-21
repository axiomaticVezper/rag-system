"""
Index BEIR SciFact into its own Qdrant collection (bench_rbac) with mixed,
synthetic access levels (50% public / 30% internal / 20% confidential), for
the RBAC leakage test. Never touches rag_chunks or bench_scifact.
"""

import os
import sys
from collections import Counter
from pathlib import Path

# Must be set BEFORE importing any app module (the name is read at import time).
os.environ["RAG_COLLECTION"] = "bench_rbac"

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from beir.datasets.data_loader import GenericDataLoader
from rbac_labels import assign_access_level
from tqdm import tqdm

from app.chunking.chunker import chunk_document
from app.chunking.indexer import COLLECTION_NAME, _get_client, index_chunks, reset_collection
from app.core.models import Document, SourceType

BATCH_SIZE = 128
DATASET_PATH = "data/benchmark/scifact"

assert COLLECTION_NAME == "bench_rbac", f"Refusing to run against {COLLECTION_NAME}"

corpus, _, _ = GenericDataLoader(DATASET_PATH).load(split="test")

reset_collection()  # start from an empty bench_rbac every run

documents = []
for scifact_id, item in corpus.items():
    content = f"{item['title']}. {item['text']}".strip()
    if not content:
        continue
    documents.append(
        Document(
            doc_id=scifact_id,
            source_path=f"scifact/{scifact_id}",
            source_type=SourceType.TEXT,
            access_level=assign_access_level(scifact_id),
            title=item["title"] or scifact_id,
            content=content,
        )
    )

doc_levels = Counter(str(d.access_level) for d in documents)
chunk_levels = Counter()
total_chunks = 0
for start in tqdm(range(0, len(documents), BATCH_SIZE), desc="Indexing"):
    batch = documents[start : start + BATCH_SIZE]
    chunks = [c for doc in batch for c in chunk_document(doc)]
    chunk_levels.update(str(c.access_level) for c in chunks)
    total_chunks += index_chunks(chunks)

in_qdrant = _get_client().count(collection_name=COLLECTION_NAME, exact=True).count
print(f"documents by level: {dict(doc_levels)}")
print(f"chunks by level:    {dict(chunk_levels)}")
print(f"chunks indexed: {total_chunks}")
print(f"points in {COLLECTION_NAME}: {in_qdrant}")  