"""Paths and settings. Switch datasets with the env var TS_DATASET=mock|real."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = os.environ.get("TS_DATASET", "mock")
DATA = ROOT / "data"
PREFIX = "mock_" if DATASET == "mock" else ""

TOOLS = DATA / f"{PREFIX}tools.jsonl"            # enriched field filled by scripts/enrich.py
QUERIES = DATA / f"{PREFIX}queries.jsonl"
QRELS = DATA / f"{PREFIX}qrels.tsv"                  # annotation labels (positives); default for eval
QRELS_LLM = DATA / f"{PREFIX}qrels_llm.tsv"          # LLM-judge grades 0/1/2 (scripts/judge.py pool)
QRELS_GRADED = DATA / f"{PREFIX}qrels_graded.tsv"    # annotation + LLM fill-in, KEEPS grade 0 (judged negative)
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
AGENT_K = 5
# The co-usage graph is off in the final system: tested in isolation it added nothing over hybrid search on
# LiveMCPBench (it holds no LiveMCPBench tools). TS_USE_GRAPH=1 turns it back on for experiments.
USE_GRAPH = os.environ.get("TS_USE_GRAPH", "0") == "1"       # number of tools an agent is given; R@AGENT_K / AllFound@AGENT_K are the headline metrics

# LambdaMART training: weight of candidates with no judgment ("unknown") vs judged pairs (1.0)
UNKNOWN_WEIGHT = float(os.environ.get("TS_UNKNOWN_WEIGHT", "0.3"))
N_FOLDS = 5       # out-of-fold / cross-fitting folds for graph features
