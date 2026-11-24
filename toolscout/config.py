"""Paths and settings. Switch datasets with the env var TS_DATASET=mock|real."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = os.environ.get("TS_DATASET", "mock")
DATA = ROOT / "data"
PREFIX = "mock_" if DATASET == "mock" else ""

TOOLS = DATA / f"{PREFIX}tools.jsonl"            # enriched field filled by scripts/enrich.py
QUERIES = DATA / f"{PREFIX}queries.jsonl"
QRELS = DATA / f"{PREFIX}qrels.tsv"
TRAJECTORIES = DATA / f"{PREFIX}trajectories.jsonl"   # optional: logged agent tool sequences

ART = ROOT / "artifacts" / DATASET                # indexes, graph, embeddings (git-ignored)
MODELS = ROOT / "models" / DATASET                # LambdaMART model (git-ignored)
RUNS = ROOT / "runs" / DATASET                    # TREC run files + eval tables (committed)
for d in (ART, MODELS, RUNS):
    d.mkdir(parents=True, exist_ok=True)

# Models. TS_ENCODER=tfidf gives an offline stand-in so tests/CI run without downloads.
ENCODER = os.environ.get("TS_ENCODER", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention
RERANKER = os.environ.get("TS_RERANKER", "BAAI/bge-reranker-base")        # "none" disables it

# Pipeline sizes
K_FIRST = 100     # per retriever
K_CANDIDATES = 50 # after RRF, fed to features / LambdaMART
K_RERANK = 20     # cross-encoder only scores the top 20 (CPU latency)
RRF_K = 60
