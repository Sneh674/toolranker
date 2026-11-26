"""Member B. Train LambdaMART (LightGBM lambdarank) on train, pick hyper-parameters on dev.

python -m toolscout.ltr.train_lambdamart [--reuse]   # --reuse: skip feature extraction
"""
import argparse
import itertools
import json
import lightgbm as lgb
import pandas as pd
from .. import config
from ..io import load_qrels
from ..schemas import FEATURES
from ..eval.metrics import ndcg_at_k
from .features import feature_table


def groups(df):
    return df.groupby("qid", sort=False).size().tolist()


def dev_ndcg(model, dev, qrels):
    dev = dev.assign(pred=model.predict(dev[FEATURES]))
    vals = [ndcg_at_k(g.sort_values("pred", ascending=False).tool_id.tolist(), qrels[q], 10)
            for q, g in dev.groupby("qid")]
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.reuse:
        tr = pd.read_csv(config.ART / "features_train.csv")
        dv = pd.read_csv(config.ART / "features_dev.csv")
    else:
        from ..pipeline import ToolScout
        ts = ToolScout(ltr=None)
        tr, dv = feature_table(ts, "train"), feature_table(ts, "dev")
    # drop queries with no relevant candidate: they carry no ranking signal
    tr = tr[tr.groupby("qid").label.transform("max") > 0]
    print(f"train: {tr.qid.nunique()} queries, {len(tr)} rows | dev: {dv.qid.nunique()} queries")
    qrels = load_qrels(config.QRELS)
    best = (-1, None, None)
    grid = {"num_leaves": [7, 15, 31], "learning_rate": [0.05, 0.1], "n_estimators": [100, 300]}
    for nl, lr, ne in itertools.product(*grid.values()):
        m = lgb.LGBMRanker(objective="lambdarank", num_leaves=nl, learning_rate=lr, n_estimators=ne,
                           min_child_samples=5, verbose=-1)
        m.fit(tr[FEATURES], tr.label, group=groups(tr))
        score = dev_ndcg(m, dv, qrels)
        print(f"num_leaves={nl:<3} lr={lr:<5} trees={ne:<4} dev nDCG@10={score:.4f}")
        if score > best[0]:
            best = (score, m, dict(num_leaves=nl, learning_rate=lr, n_estimators=ne))
    score, m, params = best
    m.booster_.save_model(str(config.MODELS / "lambdamart.txt"))
    json.dump(FEATURES, open(config.MODELS / "features.json", "w"))
    imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(config.RUNS / "feature_importance.csv")
    print(f"\nbest {params} dev nDCG@10={score:.4f}\nfeature importance (gain):\n{imp.round(1)}")


if __name__ == "__main__":
    main()
