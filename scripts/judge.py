"""Member A. Relevance labels for LiveMCPBench tasks by pooling + LLM judge + human check.

1) pool + judge:   python scripts/judge.py pool --split test --runs bm25_enriched dense_enriched rrf rrf_ce --depth 20
   train negatives: python scripts/judge.py pool --split train --source toolbench --runs rrf rrf_ce --depth 10
                    (needs runs/<ds>/train/*.run: python -m toolscout.experiments --split train --only rrf rrf_ce)
2) human sheet:    python scripts/judge.py sheet --split test --n 20 --out data/human_A.csv   (each labeller gets a copy)
3) agreement:      python scripts/judge.py kappa data/human_A.csv data/human_B.csv
4) merge:          python scripts/judge.py merge --human data/human_A.csv data/human_B.csv  (-> data/qrels_graded.tsv, keeps 0s)
   no human files:  python scripts/merge_qrels.py   (annotation + LLM -> data/qrels_graded.tsv)
Grades: 2 = required for the task, 1 = useful/alternative, 0 = not relevant.
"""
import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "."); sys.path.insert(0, os.path.dirname(__file__))
from toolscout import config
from toolscout.io import load_queries, load_run, load_tools, load_qrels, write_qrels, merge_judgments

PROMPT = """An AI agent must complete this task using tools.
Task: {task}

Candidate tool: {name} (server: {server})
Description: {description}

How relevant is this tool to completing the task? Be strict: most tasks need only 1 to 3 tools.
2 = the tool directly performs a step the task cannot be completed without
1 = the tool is related and could help, but it does not directly perform a required step
0 = not useful for this task, including tools that only share a topic or keyword with it
Answer with only the number."""

LLM_QRELS = config.DATA / "qrels_llm.tsv"


def pool(a):
    qs = load_queries(config.QUERIES, a.split)
    qs = [q for q in qs if a.source == "all" or q.source == a.source]
    runs = [load_run(config.RUNS / a.split / f"{r}.run") for r in a.runs]
    tools = {t.tool_id: t for t in load_tools(config.TOOLS)}
    old = load_qrels(LLM_QRELS) if LLM_QRELS.exists() else {}
    pairs = sorted({(q.qid, t) for q in qs for run in runs for t in run.get(q.qid, [])[: a.depth]
                    if t not in old.get(q.qid, {})})          # resumable: already-judged pairs are skipped
    text = {q.qid: q.text for q in qs}
    print(f"judging {len(pairs)} pairs for {len(qs)} tasks")
    from llm import chat

    def judge(p):
        t = tools[p[1]]
        out = chat(PROMPT.format(task=text[p[0]][:2000], name=t.name, server=t.server, description=t.description[:800]),
                   max_tokens=5, temperature=0)
        m = re.search(r"[012]", out)
        return int(m.group()) if m else 0
    with ThreadPoolExecutor(a.workers) as ex:
        grades = list(ex.map(judge, pairs))
    for (qid, tid), g in zip(pairs, grades):
        old.setdefault(qid, {})[tid] = g
    write_qrels(old, LLM_QRELS)
    print("grade distribution:", {g: grades.count(g) for g in (0, 1, 2)})


def sheet(a):
    llm = load_qrels(LLM_QRELS)
    qs = [q for q in load_queries(config.QUERIES, a.split) if q.qid in llm][: a.n]
    tools = {t.tool_id: t for t in load_tools(config.TOOLS)}
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "task", "tool_id", "description", "human_grade"])  # LLM grade hidden on purpose
        for q in qs:
            for tid in llm[q.qid]:
                w.writerow([q.qid, q.text, tid, tools[tid].description[:300], ""])
    print("wrote", a.out)


def _read(p):
    return {(r["qid"], r["tool_id"]): int(r["human_grade"]) for r in csv.DictReader(open(p)) if r["human_grade"].strip()}


def kappa(a):
    from sklearn.metrics import cohen_kappa_score
    h1, h2 = _read(a.files[0]), _read(a.files[1])
    llm = load_qrels(LLM_QRELS)
    common = sorted(set(h1) & set(h2))
    print(f"{len(common)} pairs labelled by both")
    print("kappa human-human:", round(cohen_kappa_score([h1[k] for k in common], [h2[k] for k in common], weights="linear"), 3))
    print("kappa human-LLM:  ", round(cohen_kappa_score([h1[k] for k in common], [llm[k[0]][k[1]] for k in common], weights="linear"), 3))


def merge(a):
    """Human-agreed grades override the LLM. Two outputs:
    * data/qrels_graded.tsv: every judgment INCLUDING grade 0 (annotation > human > LLM, pair by pair)
    * data/qrels.tsv: positives added for pairs the annotations do not cover (existing labels are kept;
      before, a merged query's whole annotation dict was replaced and grade-0 judgments were dropped)."""
    llm = load_qrels(LLM_QRELS)
    hs = [_read(p) for p in a.human]
    human = {}
    for k in set().union(*hs):
        votes = [h[k] for h in hs if k in h]
        if len(set(votes)) == 1:                    # humans agree -> override LLM
            human.setdefault(k[0], {})[k[1]] = votes[0]
    qrels = load_qrels(config.QRELS)
    graded = merge_judgments(qrels, llm, human)
    write_qrels(graded, config.QRELS_GRADED)
    n0 = sum(1 for d in graded.values() for g in d.values() if g == 0)
    print(f"{config.QRELS_GRADED.name}: {len(graded)} queries, {n0} judged-0 pairs kept")
    if a.update_qrels:
        for q, d in graded.items():
            for t, g in d.items():
                if g > 0 and t not in qrels.get(q, {}):
                    qrels.setdefault(q, {})[t] = g
        write_qrels(qrels, config.QRELS)
        print(f"qrels.tsv now has {len(qrels)} queries")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool"); p.add_argument("--split", default="test"); p.add_argument("--runs", nargs="+", required=True); p.add_argument("--depth", type=int, default=20)
    p.add_argument("--source", default="livemcpbench", help="livemcpbench | toolbench | all")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("sheet"); p.add_argument("--split", default="test"); p.add_argument("--n", type=int, default=20); p.add_argument("--out", required=True)
    p = sub.add_parser("kappa"); p.add_argument("files", nargs=2)
    p = sub.add_parser("merge"); p.add_argument("--human", nargs="+", required=True)
    p.add_argument("--update-qrels", action="store_true", help="also add new positives to data/qrels.tsv")
    a = ap.parse_args()
    {"pool": pool, "sheet": sheet, "kappa": kappa, "merge": merge}[a.cmd](a)
