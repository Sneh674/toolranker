"""Turn agent trajectories into judgments: usable (successful) calls = grade 2, everything else unknown.

python scripts/traj_labels.py data/trajectories_toolscout.jsonl [more.jsonl ...] --out data/qrels_traj.tsv

Record format: {"qid", "success", "calls": [tool_id, ...], optionally "call_ok": [bool, ...]}.
A call counts when call_ok is true; if call_ok is missing, all calls of a successful run count.
The output holds positives only (absent = unknown). Merge it into graded labels with io.merge_judgments.
"""
import argparse
import sys
sys.path.insert(0, ".")
from toolscout.io import read_jsonl, write_qrels
from toolscout.graph.cousage import trajectory_judgments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    trajs = [t for f in a.files for t in read_jsonl(f)]
    j = trajectory_judgments(trajs)
    write_qrels(j, a.out)
    print(f"{len(trajs)} trajectories -> {sum(len(d) for d in j.values())} grade-2 pairs for {len(j)} queries -> {a.out}")


if __name__ == "__main__":
    main()
