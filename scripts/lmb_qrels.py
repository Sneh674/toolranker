"""Member A. Qrels for LiveMCPBench tasks from the benchmark's own annotations (plan section 2, step 1).

python scripts/lmb_qrels.py --ann data/raw/LiveMCPBench/annotated_data/all_annotations.json

Each task lists the tools its annotators used ("Annotator Metadata" -> "Tools"). A tool name that matches
exactly one catalog tool gets grade 2 (required). A name shared by several servers gets grade 1 for each
match (any of them would do). Names not in the catalog are reported and skipped.
Merges into data/qrels.tsv, keeping existing labels for other queries (e.g. ToolBench).
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from toolscout import config
from toolscout.io import load_qrels, load_tools, write_qrels


def slug(s):  # same as build_catalog.slug
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    by_name = defaultdict(list)
    for t in load_tools(config.TOOLS):
        by_name[t.name.lower()].append(t.tool_id)
    qrels = load_qrels(config.QRELS) if config.QRELS.exists() else {}
    missing, n_names, per_task = Counter(), 0, []
    for task in json.load(open(a.ann, encoding="utf-8")):
        qid = "lmb_" + slug(task.get("task_id"))
        raw = (task.get("Annotator Metadata") or {}).get("Tools", "")
        names = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip().strip("`") for l in raw.splitlines() if l.strip()]
        rel = {}
        for nm in names:
            n_names += 1
            ids = by_name.get(nm.lower(), [])
            if not ids:
                missing[nm] += 1
            for tid in ids:
                rel[tid] = max(rel.get(tid, 0), 2 if len(ids) == 1 else 1)
        if rel:
            qrels[qid] = rel
        per_task.append(len(rel))
    write_qrels(qrels, config.QRELS)
    print(f"{len(per_task)} tasks, {n_names} annotated tool names, {sum(missing.values())} not in catalog: {dict(missing)}")
    print(f"labelled tasks: {sum(1 for k in per_task if k)}; relevant tools per task: "
          f"min {min(per_task)}, mean {sum(per_task) / len(per_task):.1f}, max {max(per_task)}")
    print(f"qrels.tsv now has {len(qrels)} queries")


if __name__ == "__main__":
    main()
