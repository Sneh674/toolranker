"""Ablation runner: every config -> run file -> results tables.

python -m toolscout.experiments --split dev
python -m toolscout.experiments --split dev --graph crossfit --history first_gold --out runs/real/feedback/x
python -m toolscout.experiments --split test --only rrf full_ltr

--graph train     (default, old behaviour) co-usage graph from train labels only: no LiveMCPBench tools.
--graph crossfit  graph from train + LiveMCPBench dev/test labels, K-fold cross-fitted: the graph used for a
                  query never contains its own labels (cousage.GraphProvider). LambdaMART uses the model
                  trained with the same setting (train_lambdamart --graph crossfit).
--history first_gold  each query gets its first gold tool (highest grade, then tool_id) as history; that tool
                  is removed from the qrels and from the ranked list, so cf_hist is exercised.
--qrels           one or both of annotation (default labels) / graded (annotation + LLM judge); one table each.
Every table is written for all queries of the split and, when present, for LiveMCPBench queries only.
"""
import argparse
import time
from pathlib import Path
from . import config
from .io import load_queries, load_qrels, write_run, qrels_path, first_gold
from .eval.run_eval import evaluate, to_markdown, N_BOOT
from .graph.cousage import GraphProvider
from .ltr.features import suffix

ALL = {"bm25", "dense", "enrich", "ce", "graph", "ltr"}
CONFIGS = {   # name -> components switched OFF. Ordered: one component added at a time.
    "bm25_raw":       {"dense", "enrich", "ce", "graph", "ltr"},
    "dense_raw":      {"bm25", "enrich", "ce", "graph", "ltr"},
    "bm25_enriched":  {"dense", "ce", "graph", "ltr"},
    "dense_enriched": {"bm25", "ce", "graph", "ltr"},
    "rrf":            {"ce", "graph", "ltr"},
    "rrf_graph":      {"ce", "ltr"},    # rrf + graph signals only (linear combination)
    "rrf_ce":         {"graph", "ltr"},
    "rrf_ce_graph":   {"ltr"},          # hand-weighted linear combination
    "full_ltr":       set(),            # LambdaMART over all features
    "full_minus_ce":  {"ce"},
    "full_minus_graph": {"graph"},
}
SOURCES = [(None, "all queries"), ("livemcpbench", "LiveMCPBench only")]


def histories(qs, mode):
    """{qid: history list}. first_gold is taken from the annotation qrels (graded as a fallback), so both
    qrels variants remove the same tool."""
    if mode == "none":
        return {q.qid: list(q.history) for q in qs}
    ann = load_qrels(config.QRELS)
    gr = load_qrels(config.QRELS_GRADED) if config.QRELS_GRADED.exists() else {}
    out = {}
    for q in qs:
        g = first_gold(ann.get(q.qid) or gr.get(q.qid, {}))
        out[q.qid] = [g] if g else []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--baseline", default="rrf")
    ap.add_argument("--graph", default="train", choices=["train", "crossfit"])
    ap.add_argument("--history", default="none", choices=["none", "first_gold"])
    ap.add_argument("--qrels", nargs="+", default=["annotation", "graded"], choices=["annotation", "graded"])
    ap.add_argument("--source", help="only this source's table (default: all queries + LiveMCPBench only)")
    ap.add_argument("--out", help="output dir (default runs/<ds>/<split>)")
    ap.add_argument("--ltr-tag", default="", help="load models/<ds>/lambdamart<suffix><tag>.txt (train_lambdamart --tag)")
    a = ap.parse_args()
    from .pipeline import ToolScout
    sfx = suffix(a.graph, a.history) + a.ltr_tag
    ts = ToolScout(ltr_suffix=sfx)
    gp = GraphProvider(a.graph)
    qs = load_queries(config.QUERIES, a.split)
    hist = histories(qs, a.history)
    out = Path(a.out) if a.out else config.RUNS / a.split
    out.mkdir(parents=True, exist_ok=True)
    runs, lat = {}, {}
    for name, off in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        if "ltr" not in off and ts.ltr is None:
            print(f"skip {name}: no LambdaMART model lambdamart{sfx}.txt (run train_lambdamart "
                  f"--graph {a.graph} --history {a.history})")
            continue
        if "ce" not in off and ts.reranker is None:
            print(f"note {name}: reranker unavailable, running without CE")
        t0 = time.time()
        run = {}
        for q in qs:
            h = hist[q.qid]
            ranked = ts.search(q.text, h, 100, off, graph=gp.graph_for(q.qid))
            run[q.qid] = [(c.tool_id, c.final_score) for c in ranked
                          if not (a.history == "first_gold" and c.tool_id in h)]
        lat[name] = 1000 * (time.time() - t0) / max(len(qs), 1)
        write_run(run, out / f"{name}.run", name)
        runs[name] = {q: [t for t, _ in r] for q, r in run.items()}
    sources = [s for s in SOURCES if a.source in (None, s[0])] if a.source else SOURCES
    if not any(q.source == "livemcpbench" for q in qs):
        sources = [s for s in sources if s[0] is None]
    for variant in a.qrels:
        qrels = load_qrels(qrels_path(variant))
        if a.history == "first_gold":
            qrels = {q: {t: g for t, g in d.items() if t not in hist.get(q, [])} for q, d in qrels.items()}
        md = [f"# {a.split}: graph={a.graph}, history={a.history}, qrels={variant}\n"]
        for src, label in sources:
            df, pq = evaluate(split=a.split, baseline=a.baseline, source=src, runs=runs, qrels=qrels)
            df["ms/query"] = df.method.map(lat).round(1)
            tag = f"{variant}" + (f"_{src}" if src else "")
            df.to_csv(out / f"results_{tag}.csv", index=False)
            pq.to_csv(out / f"per_query_{tag}.csv")
            md.append(f"## {label} (n={int(df.n.iloc[0]) if len(df) else 0})\n\n{to_markdown(df)}")
            print(f"\n[{variant} | {label}]")
            print(df[[c for c in df if not c.endswith(("_p", "_d", "_lo", "_hi"))]].round(3).to_string(index=False))
        md.append(f"* = p < 0.05, Wilcoxon signed-rank vs {a.baseline}. Δ = mean per-query difference vs "
                  f"{a.baseline}, 95% CI from a paired bootstrap over queries ({N_BOOT} resamples, seed 0).\n")
        (out / f"results_{variant}.md").write_text("\n".join(md), encoding="utf-8")
        if variant == "annotation":       # old file name, still referenced by the docs
            (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nwritten: {out}/results_<qrels>.md (+ csv, per_query)")


if __name__ == "__main__":
    main()
