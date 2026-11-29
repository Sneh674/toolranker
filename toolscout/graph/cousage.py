"""Member C. Co-usage graph, PageRank, item-based CF and next-tool recommendation.

Edges come only from labelled data that never includes the query being scored (leakage rule):
  * qrels of the graph's queries: tools relevant to the same query co-occur (undirected)
  * agent trajectories: tool calls that returned a usable result (per-call outcome `call_ok`, or every call
    of a successful run when `call_ok` is missing) co-occur, and consecutive usable calls a->b give
    directed "next tool" edges. Calls of a failed run are still used when they succeeded on their own.
    Unused tools and failed calls are never turned into negatives: they simply add nothing.

Two graph modes (GraphProvider):
  * "train"    (old behaviour): train-split labels only. It has NO LiveMCPBench tools.
  * "crossfit": train labels + LiveMCPBench dev/test task labels with K-fold cross-fitting: the graph used
    for a query never contains that query's own labels (nor those of its fold).

Trajectory record: {"qid", "success", "calls": [tool_id, ...], optionally "call_ok": [bool, ...]}
"""
import zlib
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


def usable_calls(traj):
    """Tool calls of one trajectory that returned a usable result, in call order."""
    calls, ok = traj.get("calls", []), traj.get("call_ok")
    if ok is None:
        return list(calls) if traj.get("success") else []
    return [c for c, o in zip(calls, ok) if o]


def build(split="train", exclude_qids=(), include_qids=(), qrels=None, trajectories=None):
    """Graph from the labels of queries in `split` (None = no split) plus `include_qids`, minus
    `exclude_qids`. `trajectories` defaults to config.TRAJECTORIES (if it exists); only trajectories of
    included queries are used."""
    g = CoUsageGraph()
    qrels = load_qrels(config.QRELS) if qrels is None else qrels
    exclude_qids = set(exclude_qids)
    allq = load_queries(config.QUERIES)
    keep = {q.qid for q in allq if split is not None and q.split == split} | set(include_qids)
    keep -= exclude_qids
    for q in allq:
        if q.qid not in keep:
            continue
        rel = [t for t, gr in qrels.get(q.qid, {}).items() if gr > 0]
        g.add_set(rel + q.history)
    if trajectories is None and config.TRAJECTORIES.exists():
        trajectories = read_jsonl(config.TRAJECTORIES)
    for t in trajectories or []:
        if t.get("qid") in keep:
            calls = usable_calls(t)
            if calls:
                g.add_sequence(calls)
    return g.finalize()


def fold_of(qid, n_folds=None):
    """Deterministic fold of a query (crc32 of its id), independent of which other queries exist."""
    return zlib.crc32(qid.encode()) % (n_folds or config.N_FOLDS)


class GraphProvider:
    """graph_for(qid) returns a graph that does not contain the labels of qid's fold.

    The pool is the set of labelled queries the graph may learn from: train queries, plus (mode
    "crossfit") LiveMCPBench dev/test tasks. A pool query in fold f gets the graph of pool minus fold f;
    a query outside the pool gets the graph of the whole pool."""

    def __init__(self, mode="train", n_folds=None, qrels=None, trajectories=None):
        assert mode in ("train", "crossfit"), mode
        self.mode, self.n = mode, n_folds or config.N_FOLDS
        self.qrels = load_qrels(config.QRELS) if qrels is None else qrels
        self.traj = trajectories
        qs = load_queries(config.QUERIES)
        self.pool = {q.qid for q in qs if q.split == "train" and q.qid in self.qrels}
        if mode == "crossfit":
            self.pool |= {q.qid for q in qs if q.source == "livemcpbench" and q.split in ("dev", "test")
                          and q.qid in self.qrels}
        self._cache = {}

    def _graph(self, fold):
        if fold not in self._cache:
            out = {q for q in self.pool if fold is not None and fold_of(q, self.n) == fold}
            self._cache[fold] = build(None, include_qids=self.pool - out, qrels=self.qrels,
                                      trajectories=self.traj)
        return self._cache[fold]

    def graph_for(self, qid):
        return self._graph(fold_of(qid, self.n) if qid in self.pool else None)

    def full(self):
        return self._graph(None)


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


def trajectory_judgments(trajectories):
    """Turn agent trajectories into judgments {qid: {tool_id: 2}}: every call that returned a usable result
    is grade 2. Nothing else is judged: tools the agent did not use, calls that failed and the tools of
    failed runs stay UNKNOWN (absent), never grade 0."""
    out = {}
    for t in trajectories:
        for c in usable_calls(t):
            out.setdefault(t["qid"], {})[c] = 2
    return out
