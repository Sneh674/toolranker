"""Member A. Build data/tools.jsonl, data/queries.jsonl, data/qrels.tsv from LiveMCPBench + ToolBench.

python scripts/build_catalog.py \
    --lmb-tools data/raw/LiveMCPBench/<tools json or dir> \
    --lmb-tasks data/raw/LiveMCPBench/<tasks json> \
    --toolbench data/raw/ToolBench/data --target 2000

The LiveMCPBench parser is deliberately tolerant (it walks the JSON for tool-like objects) because
field names differ between releases: ALWAYS check the printed samples, and adjust TEXT_KEYS / ID_KEYS.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter
sys.path.insert(0, ".")
from toolscout.io import write_jsonl, write_qrels

random.seed(13)
TEXT_KEYS = ["Question", "question", "task", "query", "prompt", "instruction"]
ID_KEYS = ["task_id", "id", "qid", "file_name"]
GENERIC_KEYS = {"tools", "data", "servers", "items", "list", "result", "mcpservers", "mcp_servers", "config"}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:60]


def load_json_any(path):
    files = [path] if os.path.isfile(path) else glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
    for f in files:
        try:
            yield f, json.load(open(f, encoding="utf-8"))
        except Exception as e:
            print("skip", f, e)


# ---------------- LiveMCPBench ----------------
def walk_tools(obj, server=None):
    """Yield (server, tool_dict) for every dict that looks like an MCP tool definition."""
    if isinstance(obj, dict):
        if "name" in obj and "description" in obj and any(k in obj for k in ("inputSchema", "input_schema", "parameters")):
            yield server, obj
            return
        explicit = obj.get("server_name") or obj.get("server")
        explicit = explicit if isinstance(explicit, str) else None
        for k, v in obj.items():
            child = explicit or (server if k.lower() in GENERIC_KEYS else k)
            yield from walk_tools(v, child)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_tools(v, server)


def livemcpbench_tools(path):
    tools = {}
    for f, data in load_json_any(path):
        for server, t in walk_tools(data, os.path.splitext(os.path.basename(f))[0]):
            schema = t.get("inputSchema") or t.get("input_schema") or t.get("parameters") or {}
            props = schema.get("properties", {}) if isinstance(schema, dict) else {}
            tid = f"{slug(server)}.{slug(t['name'])}"
            tools[tid] = dict(tool_id=tid, server=slug(server), name=t["name"], description=(t["description"] or "")[:1500],
                              params={k: (v.get("description", "") if isinstance(v, dict) else "")[:200] for k, v in props.items()},
                              source="livemcpbench", enriched="")
    return list(tools.values())


def livemcpbench_tasks(path):
    out = []
    for _, data in load_json_any(path):
        items = data if isinstance(data, list) else data.get("data", list(data.values()))
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            text = next((it[k] for k in TEXT_KEYS if k in it), None)
            if text:
                qid = "lmb_" + slug(next((it[k] for k in ID_KEYS if k in it), i))
                out.append(dict(qid=qid, text=text.strip(), history=[], split="test", source="livemcpbench",
                                category=it.get("Category") or it.get("category", "")))
    return out


# ---------------- ToolBench ----------------
def toolbench(root, n_target, rng=random):
    """Sample queries first, then add their relevant + candidate APIs until n_target tools."""
    apis = {}
    for f in glob.glob(os.path.join(root, "toolenv", "tools", "*", "*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        cat = os.path.basename(os.path.dirname(f))
        for a in d.get("api_list", []):
            tid = f"{slug(d.get('tool_name', ''))}.{slug(a.get('name', ''))}"
            params = {p["name"]: p.get("description", "")[:200]
                      for p in a.get("required_parameters", []) + a.get("optional_parameters", []) if "name" in p}
            desc = (a.get("description") or "").strip() or (d.get("tool_description") or "")
            apis[tid] = dict(tool_id=tid, server=slug(d.get("tool_name", "")), name=a.get("name", ""),
                             description=desc[:1500], params=params, source=f"toolbench:{cat}", enriched="")
    queries = []
    for g in ("G1", "G2", "G3"):
        for f in glob.glob(os.path.join(root, "instruction", f"{g}_query.json")):
            for q in json.load(open(f, encoding="utf-8")):
                rel = [f"{slug(t)}.{slug(a)}" for t, a in q.get("relevant APIs", [])]
                cand = [f"{slug(x['tool_name'])}.{slug(x['api_name'])}" for x in q.get("api_list", [])]
                if rel and all(r in apis for r in rel):
                    queries.append(dict(qid=f"tb_{g}_{q['query_id']}", text=q["query"], rel=rel, cand=cand))
    rng.shuffle(queries)
    chosen, kept = set(), []
    for q in queries:
        if len(chosen) >= n_target:
            break
        chosen.update(q["rel"]); chosen.update(c for c in q["cand"] if c in apis)
        kept.append(q)
    return [apis[t] for t in chosen], kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmb-tools", required=True)
    ap.add_argument("--lmb-tasks", required=True)
    ap.add_argument("--toolbench")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--n-dev-lmb", type=int, default=30)
    a = ap.parse_args()

    tools = livemcpbench_tools(a.lmb_tools)
    tasks = livemcpbench_tasks(a.lmb_tasks)
    print(f"LiveMCPBench: {len(tools)} tools, {len(tasks)} tasks. Sample tool:\n{json.dumps(tools[0], indent=1)[:600]}\nSample task: {tasks[0]}")

    # 30 dev / rest test, stratified by category
    by_cat = {}
    for t in tasks:
        by_cat.setdefault(t["category"], []).append(t)
    dev_ids = set()
    a.n_dev_lmb = min(a.n_dev_lmb, len(tasks) // 3)
    while len(dev_ids) < a.n_dev_lmb:
        for c in by_cat.values():
            pool = [t for t in c if t["qid"] not in dev_ids]
            if pool and len(dev_ids) < a.n_dev_lmb:
                dev_ids.add(random.choice(pool)["qid"])
    for t in tasks:
        t["split"] = "dev" if t["qid"] in dev_ids else "test"
        t.pop("category", None)

    qrels = {}
    queries = list(tasks)
    if a.toolbench:
        tb_tools, tb_q = toolbench(a.toolbench, max(a.target - len(tools), 0))
        ids = {t["tool_id"] for t in tools}
        tools += [t for t in tb_tools if t["tool_id"] not in ids]
        for i, q in enumerate(tb_q):
            split = "dev" if i % 20 == 0 else "train"          # 5% ToolBench dev
            queries.append(dict(qid=q["qid"], text=q["text"], history=[], split=split, source="toolbench"))
            qrels[q["qid"]] = {r: 2 for r in q["rel"]}
        print(f"ToolBench: +{len(tb_tools)} tools, {len(tb_q)} labelled queries")

    write_jsonl(tools, "data/tools.jsonl")
    write_jsonl(queries, "data/queries.jsonl")
    write_qrels(qrels, "data/qrels.tsv")      # LiveMCPBench qrels are added by scripts/judge.py
    print("splits:", Counter(q["split"] + "/" + q["source"] for q in queries))
    print("tools by source:", Counter(t["source"].split(":")[0] for t in tools))


if __name__ == "__main__":
    main()
