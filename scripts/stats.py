"""Member A. Dataset statistics for the Data slide -> runs/<dataset>/data_stats.md"""
import sys
from collections import Counter
from statistics import mean, median
sys.path.insert(0, ".")
from toolscout import config
from toolscout.io import load_tools, load_queries, load_qrels
from toolscout.graph.cousage import load_or_build

tools, qs, qrels = load_tools(config.TOOLS), load_queries(config.QUERIES), load_qrels(config.QRELS)
g = load_or_build()
wl = lambda s: len(s.split())
rel_n = [sum(1 for v in qrels[q.qid].values() if v > 0) for q in qs if q.qid in qrels]
rows = [
    ("Tools", len(tools)), ("Servers / API providers", len({t.server for t in tools})),
    ("Tools by source", dict(Counter(t.source.split(":")[0] for t in tools))),
    ("Avg description words (raw)", round(mean(wl(t.raw_text()) for t in tools), 1)),
    ("Avg description words (enriched)", round(mean(wl(t.enriched_text()) for t in tools), 1)),
    ("Queries by split/source", dict(Counter(f"{q.split}/{q.source}" for q in qs))),
    ("Labelled queries", len(rel_n)),
    ("Relevant tools per query (mean / median / max)", f"{mean(rel_n):.2f} / {median(rel_n)} / {max(rel_n)}" if rel_n else "-"),
    ("Co-usage graph", g.stats()),
]
md = "| Statistic | Value |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in rows)
(config.RUNS / "data_stats.md").write_text(md)
print(md)
