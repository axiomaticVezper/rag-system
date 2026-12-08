from beir import util
from beir.datasets.data_loader import GenericDataLoader

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

path = util.download_and_unzip(URL, "data/benchmark")
corpus, queries, qrels = GenericDataLoader(path).load(split="test")

print(f"documents: {len(corpus)}")
print(f"queries:   {len(queries)}")
print(f"judged query-doc pairs: {sum(len(v) for v in qrels.values())}")