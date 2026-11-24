"""Member B. Build (query, candidate, features, label) tables for LambdaMART.

Leakage guard: graph features for TRAIN queries come from a graph built WITHOUT that query's fold
(out-of-fold), because the graph itself is built from train labels.
"""
import pandas as pd
from .. import config
from ..io import load_qrels, load_queries
from ..schemas import FEATURES
from ..graph.cousage import build


def feature_table(ts, split, n_folds=5):
    qrels = load_qrels(config.QRELS)
    qs = [q for q in load_queries(config.QUERIES, split) if q.qid in qrels]
    rows = []
    for fold in range(n_folds if split == "train" else 1):
        if split == "train":
            fold_q = qs[fold::n_folds]
            graph = build("train", exclude_qids={q.qid for q in fold_q})
        else:
            fold_q, graph = qs, ts.graph
        for q in fold_q:
            for c in ts.candidates(q.text, q.history, graph=graph):
                rows.append({"qid": q.qid, "tool_id": c.tool_id,
                             "label": qrels[q.qid].get(c.tool_id, 0), **c.features})
    df = pd.DataFrame(rows, columns=["qid", "tool_id", "label"] + FEATURES)
    df.to_csv(config.ART / f"features_{split}.csv", index=False)
    return df
