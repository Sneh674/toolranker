import json
from collections import defaultdict
from pathlib import Path
from .schemas import Tool, Query


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_tools(path) -> list[Tool]:
    return [Tool(**r) for r in read_jsonl(path)]


def load_queries(path, split=None) -> list[Query]:
    qs = [Query(**r) for r in read_jsonl(path)]
    return [q for q in qs if split is None or q.split == split]


def load_qrels(path) -> dict[str, dict[str, int]]:
    """TREC qrels: qid 0 tool_id grade  ->  {qid: {tool_id: grade}}"""
    qrels = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        if line.strip():
            qid, _, tid, g = line.split()
            qrels[qid][tid] = int(g)
    return dict(qrels)


def write_qrels(qrels, path):
    with open(path, "w") as f:
        for qid, d in qrels.items():
            for tid, g in d.items():
                f.write(f"{qid} 0 {tid} {g}\n")


def write_run(run: dict[str, list[tuple[str, float]]], path, method: str):
    """TREC run: qid Q0 tool_id rank score method  (the universal hand-off format)"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid, ranked in run.items():
            for r, (tid, s) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {tid} {r} {s:.6f} {method}\n")


def load_run(path) -> dict[str, list[str]]:
    run = defaultdict(list)
    for line in open(path):
        qid, _, tid, rank, score, _ = line.split()
        run[qid].append((int(rank), tid))
    return {q: [t for _, t in sorted(v)] for q, v in run.items()}


# ---------- three-state labels: judged positive / judged 0 / unknown ----------
def load_judgments(path=None) -> dict[str, dict[str, int]]:
    """{qid: {tool_id: grade}} INCLUDING grade-0 entries. A (qid, tool) pair that is absent is UNKNOWN,
    which is not the same as judged-not-relevant. Defaults to data/qrels_graded.tsv, falling back to the
    annotation qrels (positives only) if the graded file has not been built yet."""
    from . import config
    path = path or (config.QRELS_GRADED if config.QRELS_GRADED.exists() else config.QRELS)
    return load_qrels(path)


def merge_judgments(annotation, llm=None, human=None):
    """Combine label sources pair by pair. Priority: annotation (benchmark labels) > agreed human > LLM.
    Grade-0 entries are kept, so the result distinguishes "judged 0" from "unknown"."""
    out = {q: dict(d) for q, d in (llm or {}).items()}
    for src in (human or {}), annotation:
        for q, d in src.items():
            out.setdefault(q, {}).update(d)
    return out


def qrels_path(variant="annotation"):
    """Evaluation qrels: 'annotation' (data/qrels.tsv, default, comparable to old numbers) or
    'graded' (annotation + LLM grades, data/qrels_graded.tsv)."""
    from . import config
    return {"annotation": config.QRELS, "graded": config.QRELS_GRADED}[variant]


def first_gold(rel: dict[str, int]):
    """The query's 'first' gold tool: highest grade, ties broken by tool_id (deterministic)."""
    pos = [(-g, t) for t, g in rel.items() if g > 0]
    return min(pos)[1] if pos else None
