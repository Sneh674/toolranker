"""Run an LLM agent on held-out LiveMCPBench tasks with three tool settings, in SIMULATED mode.

python scripts/run_agent.py --split test --settings all static toolscout --k 5 [--n 3] [--dry-run]

Settings (what the agent is offered as function-calling tools):
  all        every LiveMCPBench tool (--all-scope livemcpbench, 525) or the whole catalog (--all-scope catalog)
  static     a fixed subset: the k tools most often labelled relevant on LiveMCPBench DEV tasks (never test)
  toolscout  ToolScout find_tools(task, k)

Simulated mode: real MCP servers are not run. The agent chooses tools through function calling with the
tool schemas; each call is logged and answered with a canned "ok" result (or an error when the tool is
not offered or its arguments are not valid JSON). Task success is scored by an LLM judge that reads the
task and the logged calls. Per task we record tokens, latency, the tools offered and called, and whether
all labelled required tools (grade 2 in data/qrels.tsv) were offered / called.

Outputs: data/trajectories_<setting>.jsonl (record format of graph/cousage.py: qid, success, calls,
call_ok, plus extras) and runs/<ds>/agent/summary.{csv,md}.
LLM config is shared with scripts/llm.py: LLM_BASE_URL, LLM_MODEL, LLM_API_KEY. For Ollama:
  $env:LLM_BASE_URL='http://localhost:11434/v1'; $env:LLM_MODEL='qwen3:4b-instruct'; $env:LLM_API_KEY='ollama'
Note: Ollama's default context window (4,096 tokens) is far smaller than the ~71k tokens of the 525 LiveMCPBench
schemas, so Ollama rejects the "all" setting; such tasks are recorded with `error` / `context_exceeded`
and count as failures. Use a server with a long context (e.g. vLLM on HPC) for that setting.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, os.path.dirname(__file__))
from toolscout import config
from toolscout.io import load_queries, load_qrels, load_tools, write_jsonl, read_jsonl

SYSTEM = ("You are an agent that completes the user's task by calling the provided tools. Call the tools you "
          "need, one step at a time, with concrete arguments. Tool results are simulated: assume each call "
          "returns what you need. When every step is done, reply with a short final answer and no tool call.")
JUDGE = """A tool-using agent was given this task.
Task: {task}

It made these tool calls (results were simulated, so judge only the choice of tools and arguments):
{calls}

Final answer: {final}

If these calls were executed and returned correct results, would the task be fully accomplished?
Answer with only YES or NO."""


def fn_name(tool_id, used):
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_id)[:60]
    name, i = base, 1
    while name in used:
        name, i = f"{base[:57]}_{i}", i + 1
    used.add(name)
    return name


def schemas(tools, compact=False):
    """OpenAI function-calling schemas. Returns (schemas, {function name: tool_id}).
    compact: description cut to 60 characters plus the parameter names, empty parameter schema (a weaker
    "all tools" baseline than the full schemas, but small enough for a ~32k context)."""
    used, out, back = set(), [], {}
    for t in tools:
        n = fn_name(t.tool_id, used)
        back[n] = t.tool_id
        params = t.params.items() if isinstance(t.params, dict) else []
        if compact:     # parameter names go in the description; the schema itself stays empty
            names = ",".join(p for p, _ in params)
            out.append({"type": "function", "function": {
                "name": n, "description": t.description[:60] + (f" ({names})" if names else ""),
                "parameters": {"type": "object", "properties": {}}}})
            continue
        props = {p: {"type": "string", "description": str(d)[:150]} for p, d in params}
        out.append({"type": "function", "function": {
            "name": n, "description": f"[{t.server}] {t.description[:400]}",
            "parameters": {"type": "object", "properties": props}}})
    return out, back


def required(rel):
    req = {t for t, g in rel.items() if g >= 2}
    return req or {t for t, g in rel.items() if g > 0}


def static_subset(k):
    """k tools most often relevant on LiveMCPBench dev tasks (ties by tool_id). Test labels are not used."""
    qrels = load_qrels(config.QRELS)
    dev = {q.qid for q in load_queries(config.QUERIES, "dev") if q.source == "livemcpbench"}
    cnt = Counter(t for q in dev for t, g in qrels.get(q, {}).items() if g > 0)
    return [t for t, _ in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:k]]


class ToolSets:
    def __init__(self, a, by_id):
        self.a, self.by_id = a, by_id
        self.static = static_subset(a.k)
        self.ts = None
        if "toolscout" in a.settings:
            from toolscout.pipeline import get_toolscout
            self.ts = get_toolscout()
        scope = [t for t in by_id.values() if a.all_scope == "catalog" or t.source == "livemcpbench"]
        self.all = schemas(scope, compact=a.compact)

    def get(self, setting, task):
        if setting == "all":
            return self.all
        ids = self.static if setting == "static" else [r["tool_id"] for r in self.ts.find_tools(task, k=self.a.k, disabled=frozenset(self.a.disable))["results"]]
        return schemas([self.by_id[t] for t in ids], compact=self.a.compact)


def run_task(client, model, q, sch, back, a):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q.text}]
    calls, ok, args, final = [], [], [], ""
    tok_p = tok_c = 0
    t0 = time.time()
    for _ in range(a.max_turns):
        r = client.chat.completions.create(model=model, messages=msgs, tools=sch, temperature=0,
                                           max_tokens=a.max_tokens)
        if r.usage:
            tok_p += r.usage.prompt_tokens or 0
            tok_c += r.usage.completion_tokens or 0
        m = r.choices[0].message
        if not m.tool_calls:
            final = (m.content or "").strip()
            break
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [{"id": tc.id, "type": "function",
                                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                    for tc in m.tool_calls]})
        for tc in m.tool_calls:
            tid = back.get(tc.function.name, tc.function.name)
            try:
                parsed, good = json.loads(tc.function.arguments or "{}"), tc.function.name in back
            except json.JSONDecodeError:
                parsed, good = tc.function.arguments, False
            calls.append(tid); ok.append(bool(good)); args.append(parsed)
            res = ({"status": "ok", "note": f"simulated result of {tid}: assume it returned what the task needs"}
                   if good else {"status": "error", "note": "unknown tool or invalid JSON arguments"})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res)})
    return dict(calls=calls, call_ok=ok, args=args, final=final, tokens_prompt=tok_p, tokens_completion=tok_c,
                latency_s=round(time.time() - t0, 2))


def judge(client, model, q, rec):
    calls = "\n".join(f"{i + 1}. {c}({json.dumps(x)[:300]}){'' if o else '  [failed]'}"
                      for i, (c, x, o) in enumerate(zip(rec["calls"], rec["args"], rec["call_ok"]))) or "(none)"
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=5, messages=[
        {"role": "user", "content": JUDGE.format(task=q.text[:2000], calls=calls, final=rec["final"][:800] or "(none)")}])
    out = (r.choices[0].message.content or "").upper()
    return "YES" in out, (r.usage.total_tokens if r.usage else 0)


def summarize(recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    if "model" not in df:
        df["model"] = ""
    df["model"] = df["model"].fillna("")
    g = df.groupby("setting", sort=False)
    s = pd.DataFrame({
        "model": g.model.first(), "n": g.size(), "success": g.success.mean(), "required_offered": g.required_offered.mean(),
        "required_called": g.required_called.mean(), "tools_offered": g.n_offered.mean(),
        "calls": g.calls.apply(lambda x: sum(map(len, x)) / len(x)),
        "call_ok": g.call_ok.apply(lambda x: sum(map(sum, x)) / max(sum(map(len, x)), 1)),
        "prompt_tokens": g.tokens_prompt.mean(), "completion_tokens": g.tokens_completion.mean(),
        "latency_s": g.latency_s.mean(), "schema_tokens_est": g.schema_tokens_est.mean(),
        "context_exceeded": g.context_exceeded.mean(),
        "errors": g.error.apply(lambda x: int((x != "").sum()))}).reset_index()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--settings", nargs="+", default=["all", "static", "toolscout"],
                    choices=["all", "static", "toolscout"])
    ap.add_argument("--k", type=int, default=config.AGENT_K)
    ap.add_argument("--n", type=int, help="first n tasks only (smoke test)")
    ap.add_argument("--all-scope", default="livemcpbench", choices=["livemcpbench", "catalog"])
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--disable", nargs="*", default=[], help="ToolScout components to switch off, e.g. graph")
    ap.add_argument("--compact", action="store_true", help="short schemas (60-char descriptions + parameter names)")
    ap.add_argument("--dry-run", action="store_true", help="build tool sets and prompts, no LLM calls")
    ap.add_argument("--resume", action="store_true", help="skip tasks already in the trajectory file")
    ap.add_argument("--traj-dir", default=str(config.DATA))
    ap.add_argument("--out", default=str(config.RUNS / "agent"))
    a = ap.parse_args()
    by_id = {t.tool_id: t for t in load_tools(config.TOOLS)}
    qrels = load_qrels(config.QRELS)
    tasks = [q for q in load_queries(config.QUERIES, a.split) if q.source == "livemcpbench" and q.qid in qrels]
    tasks = tasks[: a.n] if a.n else tasks
    sets = ToolSets(a, by_id)
    print(f"{len(tasks)} {a.split} tasks; static subset: {sets.static}")
    if a.dry_run:
        for s in a.settings:
            for q in tasks[:3]:
                sch, back = sets.get(s, q.text)
                req = required(qrels[q.qid])
                print(f"[dry-run] {s:<9} {q.qid}: {len(sch)} tools, ~{len(json.dumps(sch)) // 4} schema tokens, "
                      f"required offered {req <= set(back.values())}")
        return
    sys.path.insert(0, os.path.dirname(__file__))
    from llm import client, MODEL
    import openai
    tdir = Path(a.traj_dir); tdir.mkdir(parents=True, exist_ok=True)
    for s in a.settings:
        path = tdir / f"trajectories_{s}{'_compact' if a.compact else ''}.jsonl"
        done = set()
        if a.resume and path.exists():
            done = {r["qid"] for r in read_jsonl(path)}
            print(f"{s}: resuming, {len(done)} tasks already done")
        elif path.exists():
            path.unlink()
        for i, q in enumerate(tasks):
            if q.qid in done:
                continue
            sch, back = sets.get(s, q.text)
            try:
                rec = run_task(client, MODEL, q, sch, back, a)
                rec["success"], rec["judge_tokens"] = judge(client, MODEL, q, rec)
                rec["error"] = ""
            except (openai.BadRequestError, openai.InternalServerError) as e:
                # 400: e.g. the prompt is larger than the server's context window.
                # 500 "invalid tool call arguments": the model emitted malformed tool-call JSON (a model
                # failure, counted against the task). Other 500s are server trouble: stop, retry with --resume.
                if isinstance(e, openai.InternalServerError) and "tool call" not in str(e):
                    raise
                rec = dict(calls=[], call_ok=[], args=[], final="", tokens_prompt=0, tokens_completion=0,
                           latency_s=0.0, success=False, judge_tokens=0, error=f"{type(e).__name__}: {str(e)[:300]}")
            # connection errors / timeouts are NOT recorded: the run stops and --resume retries the task
            req, offered = required(qrels[q.qid]), set(back.values())
            est = len(json.dumps(sch)) // 4
            rec.update(qid=q.qid, setting=s + ("_compact" if a.compact else ""), model=MODEL, n_offered=len(offered),
                       offered=sorted(offered) if len(offered) <= 50 else [],
                       required=sorted(req), required_offered=req <= offered,
                       required_called=req <= {c for c, o in zip(rec["calls"], rec["call_ok"]) if o},
                       schema_tokens_est=est, context_exceeded="context" in rec["error"].lower())
            with open(path, "a", encoding="utf-8") as f:     # one line per task: safe to interrupt
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{s:<9} {i + 1}/{len(tasks)} {q.qid[:20]} success={rec['success']} calls={rec['calls']} {rec['error']} "
                  f"tokens={rec['tokens_prompt']}+{rec['tokens_completion']} {rec['latency_s']}s", flush=True)
    # the summary covers every trajectories_*.jsonl in --traj-dir (also settings from earlier invocations)
    recs = [r for f in sorted(tdir.glob("trajectories_*.jsonl")) for r in read_jsonl(f)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = summarize(recs)
    s.to_csv(out / "summary.csv", index=False)
    head = "| " + " | ".join(s.columns) + " |\n|" + "---|" * len(s.columns) + "\n"
    rows = "".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n" for r in s.values)
    (out / "summary.md").write_text(
        f"# Agent runs (simulated execution), split={a.split}, k={a.k} (model per setting: see the model column)\n\n{head}{rows}\n"
        "success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; "
        "context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context "
        "window; errors = tasks that failed with a server error (counted as failures).\n", encoding="utf-8")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
