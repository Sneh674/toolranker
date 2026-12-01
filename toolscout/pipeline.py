"""Member B owns (C adds graph hooks). The one function everything calls: find_tools()."""
import json
import sys
import time
import numpy as np
from . import config
from .io import load_tools
from .schemas import Candidate, FEATURES
from .retrieval.bm25 import BM25
from .retrieval.dense import Dense
from .retrieval.fusion import rrf, top_k
from .retrieval.rerank import load_reranker
from .graph.cousage import load_or_build, ZeroGraphSignals

# Hand-set weights used when LambdaMART is off (or not trained yet). Features are z-scored per query.
# pagerank is deliberately NOT in the linear combination: it is a query-independent popularity prior that is
# only non-zero for tools the graph covers. With the train-only graph that is ToolBench tools, so on
# LiveMCPBench queries it pushed irrelevant ToolBench tools up. The graph only enters the linear score
# through query-dependent co-usage (cf_hist, cousage_top1); LambdaMART still sees pagerank as a feature.
LINEAR_WEIGHTS = {"rrf": 1.0, "ce": 1.0, "cf_hist": 0.5, "cousage_top1": 0.3}


def _z(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


class ToolScout:
    def __init__(self, reranker="auto", graph="auto", ltr="auto", ltr_suffix=""):
        t0 = time.time()
        self.tools = load_tools(config.TOOLS)
        self.ids = [t.tool_id for t in self.tools]
        self.by_id = {t.tool_id: t for t in self.tools}
        self.pos = {t: i for i, t in enumerate(self.ids)}
        raw = [t.raw_text() for t in self.tools]
        enr = [t.enriched_text() for t in self.tools]
        self.text_for_ce = enr
        self.bm25_raw, self.bm25_enr = BM25(raw), BM25(enr)
        self.dense_raw, self.dense_enr = Dense(raw), Dense(enr)
        self.reranker = load_reranker() if reranker == "auto" else reranker
        self.graph = (load_or_build() if config.USE_GRAPH else ZeroGraphSignals()) if graph == "auto" else graph
        self.ltr = None
        mp = config.MODELS / f"lambdamart{ltr_suffix}.txt"
        if ltr == "auto" and mp.exists():
            import lightgbm as lgb
            self.ltr = lgb.Booster(model_file=str(mp))
            self.ltr_features = json.load(open(config.MODELS / f"features{ltr_suffix}.json"))
        print(f"[ToolScout] {len(self.tools)} tools loaded in {time.time()-t0:.1f}s "
              f"(reranker={'on' if self.reranker else 'off'}, ltr={'on' if self.ltr else 'off'})", file=sys.stderr)

    # ---------- stage 1 + feature extraction ----------
    def candidates(self, task, history=(), disabled=frozenset(), graph=None) -> list[Candidate]:
        graph = graph or self.graph
        history = [h for h in history if h in self.pos]
        enrich = "enrich" not in disabled
        s = {
            "bm25": self.bm25_raw.scores(task), "bm25_enriched": self.bm25_enr.scores(task),
            "dense": self.dense_raw.scores(task), "dense_enriched": self.dense_enr.scores(task),
        }
        lists = []
        if "bm25" not in disabled:
            lists.append(s["bm25_enriched" if enrich else "bm25"])
        if "dense" not in disabled:
            lists.append(s["dense_enriched" if enrich else "dense"])
        fused = rrf(lists) if lists else np.zeros(len(self.ids), dtype=np.float32)
        cand = [i for i in top_k(fused, config.K_CANDIDATES) if fused[i] > 0]
        if "graph" not in disabled:      # graph can add tools that text search missed
            for t, _ in graph.next_tools(history, k=10):
                if t in self.pos and self.pos[t] not in cand:
                    cand.append(self.pos[t])
        if not cand:
            return []
        cands = []
        for i in cand:
            f = {k: 0.0 for k in FEATURES}
            if "bm25" not in disabled:
                f["bm25"] = float(s["bm25"][i])
                f["bm25_enriched"] = float(s["bm25_enriched"][i]) if enrich else 0.0
            if "dense" not in disabled:
                f["dense"] = float(s["dense"][i])
                f["dense_enriched"] = float(s["dense_enriched"][i]) if enrich else 0.0
            f["rrf"] = float(fused[i])
            cands.append(Candidate(self.ids[i], f))
        # stage 2: cross-encoder on the top K_RERANK by RRF
        if self.reranker and "ce" not in disabled:
            head = cands[: config.K_RERANK]
            texts = [self.text_for_ce[self.pos[c.tool_id]] for c in head]
            ce = self.reranker.scores(task, texts)
            floor = min(ce) - 1.0
            for c, v in zip(head, ce):
                c.features["ce"] = float(v)
            for c in cands[config.K_RERANK:]:
                c.features["ce"] = floor
        # graph signals
        if "graph" not in disabled:
            top1 = cands[0].tool_id
            g = graph.score([c.tool_id for c in cands], history, top1)
            for c in cands:
                c.features.update(g[c.tool_id])
        return cands

    # ---------- stage 3: final ranking ----------
    def rank(self, cands, disabled=frozenset()):
        if not cands:
            return cands
        if self.ltr is not None and "ltr" not in disabled:
            X = np.array([[c.features.get(f, 0.0) for f in self.ltr_features] for c in cands])
            scores = self.ltr.predict(X)
        else:
            scores = np.zeros(len(cands))
            for f, w in LINEAR_WEIGHTS.items():
                scores += w * _z([c.features.get(f, 0.0) for c in cands])
        for c, v in zip(cands, scores):
            c.final_score = float(v)
        return sorted(cands, key=lambda c: -c.final_score)

    def search(self, task, history=(), k=10, disabled=frozenset(), graph=None):
        return self.rank(self.candidates(task, history, disabled, graph=graph), disabled)[:k]

    # ---------- the public contract ----------
    def find_tools(self, task: str, history=(), k: int = 5, disabled=frozenset()) -> dict:
        t0 = time.time()
        disabled = frozenset(disabled)
        ranked = self.search(task, list(history), k, disabled)
        results = [{
            "tool_id": c.tool_id, "name": self.by_id[c.tool_id].name, "server": self.by_id[c.tool_id].server,
            "description": self.by_id[c.tool_id].description, "final_score": round(c.final_score, 4),
            "breakdown": {f: round(v, 4) for f, v in c.features.items()},
        } for c in ranked]
        nxt = []
        if "graph" not in disabled and ranked:
            seeds = list(history) + [ranked[0].tool_id]
            shown = {r["tool_id"] for r in results}
            nxt = [{"tool_id": t, "score": round(s, 3), "reason": f"often used with {', '.join(seeds)}"}
                   for t, s in self.graph.next_tools(seeds, k=3, exclude=shown)]
        return {"results": results, "next_tools": nxt, "latency_ms": round(1000 * (time.time() - t0), 1)}


_INSTANCE = None


def get_toolscout() -> ToolScout:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = ToolScout()
    return _INSTANCE


def find_tools(task, history=(), k=5, disabled=frozenset()):
    return get_toolscout().find_tools(task, history, k, disabled)
