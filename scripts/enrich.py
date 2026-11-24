"""Member A. Document expansion: an LLM writes example user tasks for every tool (resumable).

python scripts/enrich.py --workers 16            # fills the "enriched" field in data/tools.jsonl
python scripts/enrich.py --fallback              # no LLM: enriched = param names (Day 1 stand-in)
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
sys.path.insert(0, ".")
from toolscout.io import read_jsonl, write_jsonl

PROMPT = """You are documenting a tool that an AI agent can call.
Tool name: {name}
Server: {server}
Description: {description}
Parameters: {params}

Write 8 short, concrete, varied requests a user might give an assistant that would need this tool.
Use everyday wording, not the tool's name. One per line, no numbering, no extra text."""


def enrich_one(t):
    from llm import chat
    params = ", ".join(f"{k}: {v}" for k, v in t["params"].items())[:600]
    out = chat(PROMPT.format(name=t["name"], server=t["server"], description=t["description"][:1200], params=params))
    lines = [l.strip(" -•\t") for l in out.splitlines() if len(l.strip()) > 5][:10]
    return "; ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/tools.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--limit", type=int, help="only N tools (try the prompt first!)")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(__file__))
    tools = read_jsonl(a.path)
    todo = [t for t in tools if not t.get("enriched")][: a.limit]
    print(f"{len(todo)} of {len(tools)} tools need enrichment")
    if a.fallback:
        for t in todo:
            t["enriched"] = " ".join(k.replace("_", " ") for k in t["params"])
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (t, e) in enumerate(tqdm(zip(todo, ex.map(_safe, todo)), total=len(todo))):
                t["enriched"] = e
                if i % 100 == 99:            # checkpoint so a crash does not lose work
                    write_jsonl(tools, a.path)
    write_jsonl(tools, a.path)
    print("example:", next(t for t in tools if t.get("enriched"))["enriched"][:300])


def _safe(t):
    try:
        return enrich_one(t)
    except Exception as e:
        print("fail", t["tool_id"], e)
        return ""


if __name__ == "__main__":
    main()
