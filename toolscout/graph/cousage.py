"""Member C. Co-usage graph, PageRank, item-based CF and next-tool recommendation.

Edges come ONLY from train-split data (leakage rule):
  * qrels of train queries: tools relevant to the same query co-occur (undirected)
  * agent trajectories of successful runs: consecutive calls a->b (directed, for next-tool)
"""
import math
import pickle
from collections import Counter, defaultdict
from itertools import combinations
import networkx as nx
from .. import config
from ..io import load_qrels, load_queries, read_jsonl


class CoUsageGraph:
    def __init__(self):
        self.co = Counter()          # (a, b) sorted pair -> count
        self.freq = Counter()        # tool -> number of queries/trajectories it appears in
        self.trans = Counter()       # (a, b) directed: b called right after a
        self.pr = {}

    # ---------- build ----------
    def add_set(self, tools):
        tools = sorted(set(tools))
        self.freq.update(tools)
        for a, b in combinations(tools, 2):
            self.co[(a, b)] += 1

    def add_sequence(self, calls):
        self.add_set(calls)
        for a, b in zip(calls, calls[1:]):
            if a != b:
                self.trans[(a, b)] += 1

    def finalize(self, damping=0.85):
        G = nx.Graph()
        for (a, b), w in self.co.items():
            G.add_edge(a, b, weight=w)
        self.pr = nx.pagerank(G, alpha=damping, weight="weight") if len(G) else {}
        self.nbrs = defaultdict(dict)
        for (a, b), w in self.co.items():
            s = w / math.sqrt(self.freq[a] * self.freq[b])      # item-item cosine
            self.nbrs[a][b] = s
            self.nbrs[b][a] = s
        for (a, b), w in self.trans.items():                    # boost directed "next" edges
            self.nbrs[a][b] = self.nbrs[a].get(b, 0) + w / self.freq[a]
        return self

    # ---------- signals (GraphSignals contract) ----------
    def sim(self, a, b):
        return self.nbrs.get(a, {}).get(b, 0.0)

    def score(self, candidates, history, top1=None):
        out = {}
        for c in candidates:
            out[c] = {
                "pagerank": self.pr.get(c, 0.0) * len(self.pr),          # ~1.0 = average tool
                "cf_hist": max((self.sim(h, c) for h in history), default=0.0),
                "cousage_top1": self.sim(top1, c) if top1 and top1 != c else 0.0,
            }
        return out

    def next_tools(self, history, k=5, exclude=()):
        agg = Counter()
        for h in history:
            for b, s in self.nbrs.get(h, {}).items():
                if b not in history and b not in exclude:
                    agg[b] += s
        return agg.most_common(k)

    def neighbors(self, tool, k=5):
        return sorted(self.nbrs.get(tool, {}).items(), key=lambda x: -x[1])[:k]

    def stats(self):
        return {"nodes": len(self.freq), "edges": len(self.co),
                "directed_transitions": len(self.trans)}


def build(split="train", exclude_qids=()):
    g = CoUsageGraph()
    qrels = load_qrels(config.QRELS)
    exclude_qids = set(exclude_qids)
    for q in load_queries(config.QUERIES, split):
        if q.qid in exclude_qids:
            continue
        rel = [t for t, gr in qrels.get(q.qid, {}).items() if gr > 0]
        g.add_set(rel + q.history)
    if config.TRAJECTORIES.exists():
        train_ids = {q.qid for q in load_queries(config.QUERIES, split)} - exclude_qids
        for t in read_jsonl(config.TRAJECTORIES):
            if t.get("success") and t.get("qid") in train_ids:
                g.add_sequence(t["calls"])
    return g.finalize()


def load_or_build():
    p = config.ART / "cousage.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    g = build()
    pickle.dump(g, open(p, "wb"))
    return g


class ZeroGraphSignals:
    """Day-1 stand-in so Member B can train LambdaMART before the graph exists."""
    def score(self, candidates, history, top1=None):
        return {c: {"pagerank": 0.0, "cf_hist": 0.0, "cousage_top1": 0.0} for c in candidates}

    def next_tools(self, history, k=5, exclude=()):
        return []
