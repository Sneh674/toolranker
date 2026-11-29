"""Member B. Build (query, candidate, features, label, judged) tables for LambdaMART.

Labels have three states. `judged` = 1 if the (query, tool) pair has a judgment (any grade, 0 included),
0 if nobody judged it. Unknown candidates get label 0 but `judged` 0, so training can down-weight them
(train_lambdamart.py) instead of treating them as confirmed negatives. `judged` is NOT a model feature:
on train it would leak the label (train judgments are positives only).

ToolBench: a query's own `api_list` APIs that are not in its "relevant APIs" are NOT judged 0. In the G1 file
api_list holds every API of the sampled tool (4.8 per query on average, 2.2 relevant). The query was written
for the relevant ones and nobody judged the rest, so they stay unknown like any other unjudged candidate.

Leakage guard: graph features come from a GraphProvider graph that never contains the query's own fold
(out-of-fold), because the graph itself is built from labels. With mode "crossfit" the same holds for the
LiveMCPBench dev/test tasks that enter the graph.
"""
import pandas as pd
from .. import config
from ..io import load_judgments, load_queries, first_gold
from ..schemas import FEATURES
from ..graph.cousage import GraphProvider

META = ["qid", "tool_id", "label", "judged"]


def query_history(q, rel, history="none"):
    """History given to the pipeline. 'first_gold': the query's first gold tool (removed from its labels)."""
    if history == "first_gold":
        g = first_gold(rel)
        return [g] if g else []
    return list(q.history)


def suffix(graph_mode="train", history="none"):
    return "" if (graph_mode, history) == ("train", "none") else f"_{graph_mode}_{history}"


def feature_table(ts, split, graphs=None, history="none", judgments=None):
    graphs = graphs or GraphProvider("train")
    judgments = load_judgments() if judgments is None else judgments
    qs = [q for q in load_queries(config.QUERIES, split)
          if any(g > 0 for g in judgments.get(q.qid, {}).values())]
    rows = []
    for q in qs:
        rel = judgments[q.qid]
        hist = query_history(q, rel, history)
        for c in ts.candidates(q.text, hist, graph=graphs.graph_for(q.qid)):
            if history == "first_gold" and c.tool_id in hist:
                continue                       # the given tool is not something to retrieve
            rows.append({"qid": q.qid, "tool_id": c.tool_id, "label": rel.get(c.tool_id, 0),
                         "judged": int(c.tool_id in rel), **c.features})
    df = pd.DataFrame(rows, columns=META + FEATURES)
    df.to_csv(config.ART / f"features_{split}{suffix(graphs.mode, history)}.csv", index=False)
    return df
