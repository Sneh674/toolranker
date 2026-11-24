"""FROZEN CONTRACT (Day 1). Change only after telling the other two members."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol

# Feature names used by the pipeline, LambdaMART and the demo's score breakdown.
FEATURES = [
    "bm25", "bm25_enriched", "dense", "dense_enriched", "rrf",   # Member B (stage 1)
    "ce",                                                         # Member B (stage 2)
    "pagerank", "cf_hist", "cousage_top1",                        # Member C (graph)
]
# Components the demo / experiments can switch off.
COMPONENTS = ["bm25", "dense", "enrich", "ce", "graph", "ltr"]


@dataclass
class Tool:
    tool_id: str            # "<server>.<tool_name>", lowercase, unique
    server: str
    name: str
    description: str
    params: dict = field(default_factory=dict)
    source: str = ""        # "livemcpbench" | "toolbench" | "mock"
    enriched: str = ""      # LLM-written example tasks (scripts/enrich.py)

    def raw_text(self) -> str:
        p = " ".join(self.params.keys()) if isinstance(self.params, dict) else ""
        return f"{self.name.replace('_', ' ')} {self.server}. {self.description} {p}".strip()

    def enriched_text(self) -> str:
        return f"{self.raw_text()} {self.enriched}".strip()


@dataclass
class Query:
    qid: str
    text: str
    history: list[str] = field(default_factory=list)
    split: str = "train"    # train | dev | test
    source: str = ""


@dataclass
class Candidate:
    tool_id: str
    features: dict[str, float] = field(default_factory=dict)
    final_score: float = 0.0


class Retriever(Protocol):                      # Member B
    def scores(self, query: str) -> "np.ndarray": ...   # one score per tool, catalog order


class GraphSignals(Protocol):                   # Member C
    def score(self, candidates: list[str], history: list[str], top1: str | None) -> dict[str, dict[str, float]]: ...
    def next_tools(self, history: list[str], k: int) -> list[tuple[str, float]]: ...
