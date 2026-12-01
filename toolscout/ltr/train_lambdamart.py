"""Member B. Train LambdaMART (LightGBM lambdarank) on train, pick hyper-parameters on dev.

python -m toolscout.ltr.train_lambdamart [--reuse] [--graph train|crossfit] [--history none|first_gold]
                                         [--unknown-weight 0.3] [--judged-only]

Sample weights: judged pairs 1.0, unknown candidates --unknown-weight (config.UNKNOWN_WEIGHT, default 0.3).
--judged-only drops unknown candidates instead (a query then needs judged pairs with different grades).
The model is saved as models/<ds>/lambdamart<suffix>.txt. The suffix is empty for --graph train
--history none (the default model the pipeline loads) and "_<graph>_<history>" otherwise.
"""
import argparse
import itertools
import json
import shutil
import lightgbm as lgb
import numpy as np
import pandas as pd
from .. import config
from ..io import load_judgments, first_gold, load_qrels
from ..schemas import FEATURES
GRAPH_FEATURES = ["pagerank", "cf_hist", "cousage_top1"]
from ..eval.metrics import ndcg_at_k, recall_at_k
from .features import feature_table, suffix


def groups(df):
    return df.groupby("qid", sort=False).size().tolist()


def dev_scores(model, dev, qrels, feats=FEATURES):
    dev = dev.assign(pred=model.predict(dev[feats]))
    nd, r5 = [], []
    for q, g in dev.groupby("qid"):
        ranked = g.sort_values("pred", ascending=False).tool_id.tolist()
        nd.append(ndcg_at_k(ranked, qrels[q], 10))
        r5.append(recall_at_k(ranked, qrels[q], config.AGENT_K))
    return float(np.mean(nd)), float(np.mean(r5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--graph", default="train", choices=["train", "crossfit"])
    ap.add_argument("--history", default="none", choices=["none", "first_gold"])
    ap.add_argument("--unknown-weight", type=float, default=config.UNKNOWN_WEIGHT)
    ap.add_argument("--judged-only", action="store_true")
    ap.add_argument("--no-graph", action="store_true", help="train on the search + reranker features only (no co-usage graph)")
    ap.add_argument("--labels", default="judgments", choices=["judgments", "annotation"],
                    help="with --reuse: relabel the saved feature tables from data/qrels.tsv (annotation) or keep them")
    ap.add_argument("--tag", default="", help="appended to the model name, e.g. _judgedonly (keeps other models)")
    ap.add_argument("--out-dir", default=str(config.RUNS), help="where feature_importance<suffix>.csv goes")
    a = ap.parse_args()
    sfx = suffix(a.graph, a.history)
    if a.reuse:
        tr = pd.read_csv(config.ART / f"features_train{sfx}.csv")
        dv = pd.read_csv(config.ART / f"features_dev{sfx}.csv")
    else:
        from ..pipeline import ToolScout
        from ..graph.cousage import GraphProvider
        ts = ToolScout(ltr=None)
        gp = GraphProvider(a.graph)
        tr, dv = feature_table(ts, "train", gp, a.history), feature_table(ts, "dev", gp, a.history)
    if a.reuse and a.labels == "annotation":      # labels from the annotation qrels only (no LLM grades)
        ann = load_qrels(config.QRELS)
        for df in (tr, dv):
            df["label"] = [ann.get(q, {}).get(t, 0) for q, t in zip(df.qid, df.tool_id)]
            df["judged"] = [int(t in ann.get(q, {})) for q, t in zip(df.qid, df.tool_id)]
    feats = [f for f in FEATURES if not (a.no_graph and f in GRAPH_FEATURES)]
    if a.judged_only:
        tr = tr[tr.judged == 1]
    # drop queries without label variety: they carry no ranking signal
    tr = tr[(tr.groupby("qid").label.transform("max") > 0) & (tr.groupby("qid").label.transform("nunique") > 1)]
    if tr.empty:
        raise SystemExit("no training query has judged pairs with different grades "
                         "(train judgments are positives only, so --judged-only leaves nothing to rank)")
    w = np.where(tr.judged == 1, 1.0, a.unknown_weight)
    print(f"train: {tr.qid.nunique()} queries, {len(tr)} rows ({int(tr.judged.sum())} judged, "
          f"{int((tr.judged == 0).sum())} unknown at weight {a.unknown_weight}) | dev: {dv.qid.nunique()} queries")
    judg = load_judgments()
    qrels = {q: {t: g for t, g in d.items() if g > 0} for q, d in judg.items()}
    if a.history == "first_gold":                       # the given tool is removed from the labels
        qrels = {q: {t: g for t, g in d.items() if t != first_gold(d)} for q, d in qrels.items()}
    dv = dv[dv.qid.map(lambda q: bool(qrels.get(q)))]
    best = (-1, None, None, None)
    grid = {"num_leaves": [7, 15, 31], "learning_rate": [0.05, 0.1], "n_estimators": [100, 300]}
    for nl, lr, ne in itertools.product(*grid.values()):
        m = lgb.LGBMRanker(objective="lambdarank", num_leaves=nl, learning_rate=lr, n_estimators=ne,
                           min_child_samples=5, verbose=-1)
        m.fit(tr[feats], tr.label, group=groups(tr), sample_weight=w)
        nd, r5 = dev_scores(m, dv, qrels, feats)
        print(f"num_leaves={nl:<3} lr={lr:<5} trees={ne:<4} dev nDCG@10={nd:.4f} R@{config.AGENT_K}={r5:.4f}")
        if nd > best[0]:
            best = (nd, r5, m, dict(num_leaves=nl, learning_rate=lr, n_estimators=ne))
    nd, r5, m, params = best
    sfx_in, sfx = sfx, sfx + a.tag           # features are read with sfx_in, the model is saved with sfx
    mp = config.MODELS / f"lambdamart{sfx}.txt"
    bak = config.MODELS / "lambdamart_pre_feedback.txt"
    if sfx == "" and mp.exists() and not bak.exists():
        shutil.copy(mp, bak)                            # keep the model behind the old runs/ numbers
    m.booster_.save_model(str(mp))
    json.dump(feats, open(config.MODELS / f"features{sfx}.json", "w"))
    imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    from pathlib import Path
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    imp.to_csv(Path(a.out_dir) / f"feature_importance{sfx}.csv")
    json.dump({**params, "dev_nDCG@10": nd, f"dev_R@{config.AGENT_K}": r5, "graph": a.graph,
               "history": a.history, "unknown_weight": a.unknown_weight, "judged_only": a.judged_only, "no_graph": a.no_graph, "features": feats},
              open(config.MODELS / f"lambdamart{sfx}.json", "w"), indent=1)
    print(f"\nbest {params} dev nDCG@10={nd:.4f} R@{config.AGENT_K}={r5:.4f} -> {mp.name}\n"
          f"feature importance (gain):\n{imp.round(1)}")


if __name__ == "__main__":
    main()
