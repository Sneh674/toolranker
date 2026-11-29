"""Member A. Evaluate one or more run files against a baseline: Wilcoxon p-value + paired bootstrap CI.

python -m toolscout.eval.run_eval runs/real/test/*.run --baseline rrf --split test
        [--qrels annotation|graded] [--source livemcpbench]

--qrels annotation (default): data/qrels.tsv, the benchmark/annotation labels (comparable to older tables).
--qrels graded: data/qrels_graded.tsv, annotation labels + LLM-judge grades for the pairs they do not cover.
Grade 0 and unknown both count as not relevant in the metrics; queries with no relevant tool are skipped.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from .. import config
from ..io import load_run, load_qrels, load_queries, qrels_path
from .metrics import per_query, METRICS, HEADLINE

N_BOOT, SEED = 1000, 0


def bootstrap_ci(diff, n=N_BOOT, seed=SEED, alpha=0.05):
    """Paired bootstrap 95% CI of the mean per-query difference (resample queries with replacement)."""
    diff = np.asarray(diff, dtype=float)
    if len(diff) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def select_qrels(qrels, split=None, source=None):
    """Keep queries of `split` / `source` that have at least one relevant (grade > 0) tool."""
    qs = load_queries(config.QUERIES, split)
    keep = {q.qid for q in qs if source is None or q.source == source}
    return {q: r for q, r in qrels.items() if q in keep and any(g > 0 for g in r.values())}


def evaluate(run_paths=None, split=None, baseline=None, qrels_path=config.QRELS, source=None,
             runs=None, qrels=None):
    """Either run file paths or `runs` = {name: {qid: [tool_id, ...]}}; either a qrels path or a dict."""
    qrels = select_qrels(load_qrels(qrels_path) if qrels is None else qrels, split, source)
    runs = runs or {Path(p).stem: load_run(p) for p in run_paths}
    per = {name: per_query(run, qrels) for name, run in runs.items()}
    rows = []
    qids = list(qrels)
    for name, res in per.items():
        row = {"method": name, "n": len(qrels)}
        for m in METRICS:
            row[m] = sum(res[m].values()) / max(len(res[m]), 1)
            if baseline and name != baseline and baseline in per:
                a = [res[m][q] for q in qids]
                b = [per[baseline][m][q] for q in qids]
                diff = [x - y for x, y in zip(a, b)]
                row[m + "_p"] = wilcoxon(a, b).pvalue if any(diff) else 1.0
                row[m + "_d"] = float(np.mean(diff)) if diff else 0.0
                row[m + "_lo"], row[m + "_hi"] = bootstrap_ci(diff)
        rows.append(row)
    df = pd.DataFrame(rows)
    # per-query table, useful for error analysis
    pq = pd.DataFrame({f"{n}:{m}": res[m] for n, res in per.items() for m in HEADLINE})
    return df, pq


def to_markdown(df, ci=True):
    """Headline metrics first. With a baseline: value (* = Wilcoxon p < 0.05) and, for the headline metrics,
    the mean difference vs the baseline with its paired-bootstrap 95% CI."""
    cols = ["method", "n"] + list(METRICS) + (["ms/query"] if "ms/query" in df else [])
    out = df[cols].copy()
    for m in METRICS:
        if m + "_p" in df:
            out[m] = [f"{v:.3f}{'*' if (p == p and p < 0.05) else ''}" for v, p in zip(df[m], df[m + "_p"])]
        else:
            out[m] = df[m].map("{:.3f}".format)
    if ci:
        for m in HEADLINE:
            if m + "_d" in df:
                pos = list(out.columns).index(m) + 1
                vals = [("" if d != d else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                        for d, lo, hi in zip(df[m + "_d"], df[m + "_lo"], df[m + "_hi"])]
                out.insert(pos, f"Δ{m} [95% CI]", vals)
    head = "| " + " | ".join(out.columns) + " |\n|" + "---|" * len(out.columns) + "\n"
    return head + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in out.values)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split")
    ap.add_argument("--baseline")
    ap.add_argument("--qrels", default="annotation", choices=["annotation", "graded"])
    ap.add_argument("--source", help="only queries from this source, e.g. livemcpbench")
    ap.add_argument("--out", help="write summary csv here")
    a = ap.parse_args()
    df, pq = evaluate(a.runs, a.split, a.baseline, qrels_path(a.qrels), a.source)
    print(df[[c for c in df if not c.endswith(("_p", "_d", "_lo", "_hi"))]].round(4).to_string(index=False))
    if a.baseline:
        print("\n" + to_markdown(df))
    if a.out:
        df.to_csv(a.out, index=False)
        pq.to_csv(a.out.replace(".csv", "_per_query.csv"))
