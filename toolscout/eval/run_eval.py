"""Member A. Evaluate one or more run files, with a Wilcoxon test against a baseline.

python -m toolscout.eval.run_eval runs/real/test/*.run --baseline rrf --split test
"""
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon
from .. import config
from ..io import load_run, load_qrels, load_queries
from .metrics import per_query, METRICS


def evaluate(run_paths, split=None, baseline=None, qrels_path=config.QRELS):
    qrels = load_qrels(qrels_path)
    if split:
        keep = {q.qid for q in load_queries(config.QUERIES, split)}
        qrels = {q: r for q, r in qrels.items() if q in keep}
    per = {Path(p).stem: per_query(load_run(p), qrels) for p in run_paths}
    rows = []
    for name, res in per.items():
        row = {"method": name, "n": len(qrels)}
        for m in METRICS:
            row[m] = sum(res[m].values()) / max(len(res[m]), 1)
            if baseline and name != baseline and baseline in per:
                a = [res[m][q] for q in qrels]
                b = [per[baseline][m][q] for q in qrels]
                diff = [x - y for x, y in zip(a, b)]
                p = wilcoxon(a, b).pvalue if any(diff) else 1.0
                row[m + "_p"] = p
        rows.append(row)
    df = pd.DataFrame(rows)
    # per-query table, useful for error analysis
    pq = pd.DataFrame({f"{n}:{m}": res[m] for n, res in per.items() for m in ("R@5", "nDCG@10")})
    return df, pq


def to_markdown(df):
    cols = ["method", "n"] + list(METRICS) + (["ms/query"] if "ms/query" in df else [])
    out = df[cols].copy()
    for m in METRICS:
        if m + "_p" in df:
            out[m] = [f"{v:.3f}{'*' if (p == p and p < 0.05) else ''}" for v, p in zip(df[m], df[m + "_p"])]
        else:
            out[m] = df[m].map("{:.3f}".format)
    head = "| " + " | ".join(out.columns) + " |\n|" + "---|" * len(out.columns) + "\n"
    return head + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in out.values)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split")
    ap.add_argument("--baseline")
    ap.add_argument("--out", help="write summary csv here")
    a = ap.parse_args()
    df, pq = evaluate(a.runs, a.split, a.baseline)
    print(df.round(4).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
        pq.to_csv(a.out.replace(".csv", "_per_query.csv"))
