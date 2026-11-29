"""Build data/qrels_graded.tsv: annotation labels + LLM-judge grades, keeping grade 0.

python scripts/merge_qrels.py            # uses data/qrels.tsv and data/qrels_llm.tsv

Annotation labels (data/qrels.tsv) win; LLM grades (data/qrels_llm.tsv) fill the pairs the annotations do
not cover, INCLUDING grade 0, so a pair judged not relevant differs from a pair nobody judged (unknown).
data/qrels.tsv itself is not changed.
"""
import sys
from collections import Counter
sys.path.insert(0, ".")
from toolscout import config
from toolscout.io import load_qrels, write_qrels, merge_judgments


def main():
    ann = load_qrels(config.QRELS)
    llm = load_qrels(config.QRELS_LLM) if config.QRELS_LLM.exists() else {}
    merged = merge_judgments(ann, llm)
    write_qrels(merged, config.QRELS_GRADED)
    pairs = [(q, t) for q, d in merged.items() for t in d]
    src = Counter("annotation" if t in ann.get(q, {}) else "llm" for q, t in pairs)
    grades = Counter(g for d in merged.values() for g in d.values())
    filled = sum(1 for q, d in llm.items() for t, g in d.items() if g > 0 and t not in ann.get(q, {}))
    print(f"{config.QRELS_GRADED.name}: {len(merged)} queries, {len(pairs)} judged pairs {dict(src)}, "
          f"grades {dict(sorted(grades.items()))}; {filled} LLM positives added that annotations lack")


if __name__ == "__main__":
    main()
