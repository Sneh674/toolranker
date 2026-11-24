"""Member A. Standard IR metrics. A tool is relevant if grade >= 1."""
import math


def recall_at_k(ranked, rel, k):
    R = {t for t, g in rel.items() if g > 0}
    return len(R & set(ranked[:k])) / len(R) if R else 0.0


def all_found_at_k(ranked, rel, k):
    """1 if every required (grade 2) tool is in the top k: a missing tool = a failed task."""
    R = {t for t, g in rel.items() if g >= 2} or {t for t, g in rel.items() if g > 0}
    return float(R <= set(ranked[:k]))


def ndcg_at_k(ranked, rel, k):
    dcg = sum((2 ** rel.get(t, 0) - 1) / math.log2(i + 2) for i, t in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked, rel, k=100):
    for i, t in enumerate(ranked[:k]):
        if rel.get(t, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


METRICS = {
    "R@5": lambda r, q: recall_at_k(r, q, 5),
    "R@10": lambda r, q: recall_at_k(r, q, 10),
    "AllFound@5": lambda r, q: all_found_at_k(r, q, 5),
    "nDCG@10": lambda r, q: ndcg_at_k(r, q, 10),
    "MRR": lambda r, q: mrr(r, q),
}


def per_query(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]):
    """Return {metric: {qid: value}}. Queries missing from the run score 0."""
    out = {m: {} for m in METRICS}
    for qid, rel in qrels.items():
        ranked = run.get(qid, [])
        for m, f in METRICS.items():
            out[m][qid] = f(ranked, rel)
    return out
