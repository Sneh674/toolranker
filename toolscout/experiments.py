"""Ablation runner: every config -> run file -> one results table.

python -m toolscout.experiments --split dev
python -m toolscout.experiments --split test --only rrf full_ltr
"""
import argparse
import json
import time
from . import config
from .io import load_queries, write_run
from .eval.run_eval import evaluate, to_markdown

ALL = {"bm25", "dense", "enrich", "ce", "graph", "ltr"}
CONFIGS = {   # name -> components switched OFF. Ordered: one component added at a time.
    "bm25_raw":       {"dense", "enrich", "ce", "graph", "ltr"},
    "dense_raw":      {"bm25", "enrich", "ce", "graph", "ltr"},
    "bm25_enriched":  {"dense", "ce", "graph", "ltr"},
    "dense_enriched": {"bm25", "ce", "graph", "ltr"},
    "rrf":            {"ce", "graph", "ltr"},
    "rrf_ce":         {"graph", "ltr"},
    "rrf_ce_graph":   {"ltr"},          # hand-weighted linear combination
    "full_ltr":       set(),            # LambdaMART over all features
    "full_minus_ce":  {"ce"},
    "full_minus_graph": {"graph"},
}
RETRAINED = {"full_minus_ce": "ce", "full_minus_graph": "graph"}   # config -> ablation model (train_lambdamart --drop)


def load_ablation(drop):
    """Booster + feature list trained without `drop`, or None if it has not been trained."""
    from .ltr.train_lambdamart import model_paths
    model_file, feat_file = model_paths(drop)
    if not model_file.exists():
        return None
    import lightgbm as lgb
    return lgb.Booster(model_file=str(model_file)), json.load(open(feat_file))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--baseline", default="rrf")
    a = ap.parse_args()
    from .pipeline import ToolScout
    ts = ToolScout()
    qs = load_queries(config.QUERIES, a.split)
    out = config.RUNS / a.split
    paths, lat, zeroed = [], {}, []
    if qs:   # warm-up: first calls load models onto the device and would inflate the first config's ms/query
        ts.search(qs[0].text, qs[0].history, 100)
    full = (ts.ltr, getattr(ts, "ltr_features", None))
    for name, off in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        if "ltr" not in off and ts.ltr is None:
            print(f"skip {name}: no LambdaMART model yet (run make ltr)")
            continue
        if "ce" not in off and ts.reranker is None:
            print(f"note {name}: reranker unavailable, running without CE")
        if name in RETRAINED and ts.ltr is not None:
            abl = load_ablation(RETRAINED[name])
            if abl:
                ts.ltr, ts.ltr_features = abl
            else:
                zeroed.append(name)
                print(f"note {name}: no retrained model (train_lambdamart --drop {RETRAINED[name]}); "
                      "using the full model with the feature zeroed")
        t0 = time.time()
        run = {q.qid: [(c.tool_id, c.final_score) for c in ts.search(q.text, q.history, 100, off)] for q in qs}
        lat[name] = 1000 * (time.time() - t0) / max(len(qs), 1)
        ts.ltr, ts.ltr_features = full
        p = out / f"{name}.run"
        write_run(run, p, name)
        paths.append(p)
    df, pq = evaluate(paths, a.split, a.baseline)
    df["ms/query"] = df.method.map(lat).round(1)
    df.to_csv(out / "results.csv", index=False)
    pq.to_csv(out / "per_query.csv")
    md = to_markdown(df)
    notes = ["* = p < 0.05, Wilcoxon signed-rank vs " + a.baseline,
             "95% CI = percentile bootstrap over queries (2,000 resamples)",
             "ms/query = mean wall time per query on this machine, after one warm-up query"]
    notes += [f"{n}: full model with the feature zeroed, NOT retrained" for n in zeroed]
    (out / "results.md").write_text(md + "\n" + "\n".join(notes) + "\n")
    print(df.drop(columns=[c for c in df if c.endswith(("_p", "_lo", "_hi"))]).round(3).to_string(index=False))
    print(f"\nwritten: {out}/results.md, results.csv, per_query.csv")


if __name__ == "__main__":
    main()
