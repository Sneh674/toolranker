# ToolScout: step-by-step execution guide

This guide goes with [toolscout-7day-build-plan.md](toolscout-7day-build-plan.md). The plan says **what** happens on each day. This guide says **how**: the GitHub setup, the code, the commands to run each model, how to read the results, and how to iterate.

**Starter repository:** `/mnt/project-files/toolscout-starter/` (also `toolscout-starter.zip`). It is working code, not pseudocode. It was run end to end on the bundled mock data:
- the 6 tests pass;
- the index, LambdaMART training and the full ablation table run;
- the Gradio demo serves;
- an MCP client called `find_tools` successfully.

Two things were **not** run, because the build machine had no access to Hugging Face or a GPU:
- the real bge encoder and reranker. The tests use a TF-IDF stand-in, which is switched on with `TS_ENCODER=tfidf`.
- the LLM scripts (`enrich.py` and `judge.py pool`).

The parser for the real LiveMCPBench and ToolBench files was tested only on small synthetic files in their layout. Check the samples it prints the first time you run it (Step A2).

---

## Contents
0. [One-time setup (Day 0, about 45 min)](#0-one-time-setup-day-0-about-45-min)
1. [How the team works in Git](#1-how-the-team-works-in-git)
2. [Code map: what each file does](#2-code-map-what-each-file-does)
3. [Member A: step by step](#3-member-a-data-and-evaluation)
4. [Member B: step by step](#4-member-b-retrieval-and-ranking)
5. [Member C: step by step](#5-member-c-graph-serving-and-demo)
6. [Running different models](#6-running-different-models)
7. [Checking results](#7-checking-results)
8. [The iteration loop](#8-the-iteration-loop)
9. [Integration checkpoints and freeze](#9-integration-checkpoints-and-freeze)
10. [Stretch work (only after the Day 4 freeze)](#10-stretch-work-only-after-the-day-4-freeze)
11. [Troubleshooting](#11-troubleshooting)

---

## 0. One-time setup (Day 0, about 45 min)

### 0.1 Create the repository (one person, call them the "repo owner")

1. Download `toolscout-starter.zip` from the project files and unzip it.
2. Install the GitHub CLI (`brew install gh` or see cli.github.com), then:
```bash
cd toolscout-starter
git init -b main
git add .
git commit -m "Starter: contracts, mock data, pipeline skeleton"
gh auth login                                   # once
gh repo create toolscout --private --source=. --push
```
3. Fill in the real GitHub usernames in `.github/CODEOWNERS` (replace `@memberA`, `@memberB` and `@memberC`), then commit and push.

### 0.2 Give the other two members access
```bash
# repo owner runs this once per teammate; permission=push = can push branches and merge PRs
gh api -X PUT repos/<OWNER>/toolscout/collaborators/<TEAMMATE_USERNAME> -f permission=push
```
(Or use the web: **Settings → Collaborators → Add people → Write**.) Each teammate accepts the email invitation.

### 0.3 Protect `main` (web: Settings → Branches → Add branch ruleset, target `main`)
- Require a pull request before merging. Set **required approvals to 0** so nobody waits on a reviewer during a 7-day sprint; reviews are still requested automatically through CODEOWNERS.
- Require status checks to pass, and pick **tests** (the GitHub Actions job in `.github/workflows/ci.yml`; it appears after the first PR runs).
- Block force pushes.

### 0.4 Task board (5 min)
Create a GitHub Project (board view) with columns *Todo / Doing / Done*. Make one issue per row of the plan's day tables. This command creates the labels:
```bash
for l in track-A track-B track-C day-1 day-2 day-3 day-4 day-5 day-6 day-7 blocker; do gh label create $l; done
gh issue create -t "A: parse LiveMCPBench into tools.jsonl" -l track-A,day-1 -a <A_USERNAME>
# ...one per task in the plan
```
Use the `blocker` label when you are waiting on someone, and say so at stand-up.

### 0.5 Everyone: local environment (each member, about 15 min)
```bash
git clone https://github.com/<OWNER>/toolscout.git && cd toolscout
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                             # torch CPU wheel is fine
make test                                                   # 6 passed, offline, on mock data
make index ltr ablation                                     # whole pipeline on mock data (~1 min, downloads bge models once)
make demo                                                   # http://127.0.0.1:7860
```
If `make index` fails while downloading models, you're offline or behind a proxy. Run `export TS_ENCODER=tfidf TS_RERANKER=none` and continue; you can download the models later.

### 0.6 Shared non-Git storage
Create one shared Google Drive (or OneDrive) folder for things that don't belong in Git: raw datasets, `artifacts/` (embeddings), the demo video and slide exports. Git holds code, `data/*.jsonl`, `data/*.tsv` and `runs/**/results.md`.

### 0.7 HPC (Member A, start the access request on Day 0)
Make sure you can `ssh` into TAMU HPC and that your account has GPU hours. `hpc/vllm_serve.slurm` serves Qwen3-8B with an OpenAI-compatible API. Check the partition and GPU names against your cluster's documentation before you submit it.

---

## 1. How the team works in Git

### 1.1 Branch names and ownership
| Member | Owns these paths | Branch names |
|---|---|---|
| A | `scripts/`, `toolscout/eval/`, `data/` | `a/<topic>` e.g. `a/catalog`, `a/qrels` |
| B | `toolscout/retrieval/`, `toolscout/ltr/`, `toolscout/pipeline.py` | `b/<topic>` e.g. `b/rerank` |
| C | `toolscout/graph/`, `toolscout/serve/`, `toolscout/demo/` | `c/<topic>` e.g. `c/demo-toggles` |
| All | `toolscout/schemas.py`, `toolscout/config.py` | Change only after telling the other two |

Because everybody edits different folders, merge conflicts are rare.

### 1.2 The daily loop (every member, every day)
```bash
git switch main && git pull                      # start of the day
git switch -c b/rerank                           # one branch per task
# ...code...
make test                                        # must pass before pushing
git add -A && git commit -m "Cross-encoder rerank on top 20"
git push -u origin b/rerank
gh pr create --fill                              # PR template asks: track, how checked, contract changes
```
- CI runs `pytest` on mock data. Once it's green, **merge the PR yourself** ("Squash and merge"). A teammate can comment later, so nobody waits.
- If your branch is behind `main`, run `git pull --rebase origin main` and then `git push --force-with-lease`. Only do this on your own branch.
- Merge at least once a day, before the stand-up, so the others build on your latest work.
- Keep PRs small: one task, under ~300 lines.

### 1.3 What gets committed
| Commit | Don't commit (in `.gitignore`) |
|---|---|
| Code, tests, `data/tools.jsonl`, `data/queries.jsonl`, `data/qrels*.tsv` (a few MB) | `data/raw/` (LiveMCPBench / ToolBench downloads) |
| `runs/<dataset>/<split>/results.md`, `results.csv`, `per_query.csv`, `*.run` | `artifacts/` (embeddings, graph pickle, feature tables): rebuilt by `make index` |
| `EXPERIMENTS.md` (the experiment log, §8) | `models/`, except the final model at the freeze (`git add -f`, §9) |

---

## 2. Code map: what each file does

```
toolscout/
  schemas.py        Tool, Query, Candidate, FEATURES, COMPONENTS, Retriever/GraphSignals protocols  (frozen)
  config.py         paths per dataset (TS_DATASET=mock|real), model names, pipeline sizes
  io.py             jsonl / TREC qrels / TREC run readers and writers
  retrieval/
    text.py         tokenizer (lowercase, stopwords, light stemming)
    bm25.py         BM25 over tool text (rank_bm25)                                  -> full score vector
    dense.py        bi-encoder (bge-small), cached embeddings; TS_ENCODER=tfidf offline stand-in
    fusion.py       Reciprocal Rank Fusion + top_k
    rerank.py       cross-encoder (bge-reranker-base); TS_RERANKER=none disables it
  graph/cousage.py  co-usage graph from TRAIN labels + trajectories, PageRank, item-CF, next_tools, ZeroGraphSignals
  pipeline.py       ToolScout: candidates() -> features -> rank() (LambdaMART or linear) -> find_tools()
  ltr/features.py   (query, candidate, features, label) tables; out-of-fold graph for train
  ltr/train_lambdamart.py  LightGBM lambdarank, grid search on dev, feature importance
  experiments.py    ablation configs -> run files -> results.md with Wilcoxon tests
  eval/metrics.py   R@5, R@10, AllFound@5, nDCG@10, MRR
  eval/run_eval.py  evaluate any run files against qrels
  build_index.py    rebuild graph + embedding cache after data changes
  demo/app.py       Gradio UI
  serve/mcp_server.py  MCP server exposing find_tools / describe_tool
scripts/
  make_mock_data.py  30 mock tools, 14 queries, qrels, trajectories (Day 1 stand-in)
  build_catalog.py   LiveMCPBench + ToolBench -> data/tools.jsonl, queries.jsonl, qrels.tsv
  llm.py             OpenAI-compatible client for vLLM
  enrich.py          LLM document expansion (resumable)
  judge.py           pooling + LLM judge + human sheets + kappa + merge
  stats.py           dataset statistics for the Data slide
hpc/vllm_serve.slurm  serve Qwen3-8B on a GPU node
```

**How a query flows** (`pipeline.py`):
1. BM25 and dense retrieval each score **all** tools. Each uses the enriched text unless `enrich` is switched off.
2. RRF fuses their top 100, and the top 50 become candidates. The graph also adds tools that often follow the tools in `history`.
3. Each candidate gets the features `bm25`, `bm25_enriched`, `dense`, `dense_enriched` and `rrf`. The cross-encoder adds `ce`, but only for the top 20, to keep CPU latency low.
4. The graph adds `pagerank`, `cf_hist` (similarity to the tools already called) and `cousage_top1` (co-usage with the current top result).
5. LambdaMART scores the feature vector. If there's no trained model, or `ltr` is off, a hand-weighted z-score sum (`LINEAR_WEIGHTS`) is used instead.
6. `find_tools()` returns the top k with each tool's score breakdown, plus `next_tools` from item-CF.

**Switching components off:** `disabled` is any subset of `bm25, dense, enrich, ce, graph, ltr`. The demo checkboxes and the ablation configs both use this. A switched-off component's features are set to 0.

**Environment variables:**
| Variable | Values | Default |
|---|---|---|
| `TS_DATASET` | `mock` (data/mock_*), `real` (data/tools.jsonl, …) | `mock` |
| `TS_ENCODER` | any sentence-transformers model, or `tfidf` | `BAAI/bge-small-en-v1.5` |
| `TS_RERANKER` | any cross-encoder model, or `none` | `BAAI/bge-reranker-base` |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | vLLM endpoint for enrich/judge | `http://localhost:8000/v1`, `Qwen/Qwen3-8B`, `EMPTY` |

---

## 3. Member A: data and evaluation

### A1 (Day 1, morning): mock data is already there
The starter already includes `data/mock_*.jsonl`. If you want to add more mock tools or queries, edit `scripts/make_mock_data.py`, then run `python scripts/make_mock_data.py` and push **before noon**, so B and C work on the same data.

### A2 (Day 1): download the raw data
```bash
mkdir -p data/raw && cd data/raw
git clone https://github.com/icip-cas/LiveMCPBench.git        # check this is the official repo linked from the paper (arXiv 2508.01780)
git clone https://github.com/OpenBMB/ToolBench.git            # code only; the data is a separate download:
# follow ToolBench README -> "Data" -> download data.zip; unzip so that you have
#   data/raw/ToolBench/data/toolenv/tools/<Category>/<tool>.json
#   data/raw/ToolBench/data/instruction/G1_query.json (G2, G3)
cd ../..
```
Find the LiveMCPBench files that hold the **tool definitions** (name, description, inputSchema) and the **95 tasks**. Look in the repo's README and its data or annotation folders.

### A3 (Day 1–2): build the real catalog
```bash
python scripts/build_catalog.py \
  --lmb-tools data/raw/LiveMCPBench/<path to tools json or folder> \
  --lmb-tasks data/raw/LiveMCPBench/<path to tasks json> \
  --toolbench data/raw/ToolBench/data --target 2000
```
**Check the printed samples:**
- The sample tool must have a sensible `server` and `name`. If the server comes out as a filename or a generic word, add that key to `GENERIC_KEYS`.
- The sample task's `text` must be the actual task. If it isn't, fix `TEXT_KEYS` or `ID_KEYS` at the top of the script.
- You need about 95 LiveMCPBench tasks (30 dev and 65 test) and about 2,000 tools in total.

How ToolBench sampling works: the script picks queries first, then adds their relevant APIs and candidate APIs until it reaches `--target` tools. That way every ToolBench training query has its labels inside the catalog. 5% of the ToolBench queries go to dev.

If ToolBench is stuck at noon on Day 2, run the script without `--toolbench`. You get the 527 LiveMCPBench tools, and you can add ToolBench later. Without ToolBench there is no train split, so B cannot train LambdaMART yet (the linear ranker still works).

Then run these, commit, and open a PR:
```bash
python scripts/enrich.py --fallback      # stand-in "enriched" text so B can index immediately
git add data/tools.jsonl data/queries.jsonl data/qrels.tsv && git commit -m "Real catalog v1"
```

### A4 (Day 2): LLM enrichment on HPC
```bash
# on the HPC login node
sbatch hpc/vllm_serve.slurm          # note the node name printed in vllm_<jobid>.log
# from your laptop (or the login node), tunnel the port
ssh -N -L 8000:<gpu-node>:8000 <netid>@<hpc-login-host> &
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen3-8B
```
Enrichment only fills tools whose `enriched` field is empty, so first clear the stand-in text:
```bash
python - <<'E'
import json
rows = [json.loads(l) for l in open("data/tools.jsonl")]
for r in rows:
    r["enriched"] = ""
open("data/tools.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
E
python scripts/enrich.py --limit 5           # READ these 5 outputs; adjust PROMPT if they are vague
python scripts/enrich.py --workers 16        # ~2,000 tools, roughly 20–40 min on one A100; resumable
```
**Check:** open 10 random tools and confirm the example tasks are specific and use different wording from the description. Commit `data/tools.jsonl`.

### A5 (Day 1–2): evaluation harness
This is already in `toolscout/eval/`. To evaluate any run files:
```bash
python -m toolscout.eval.run_eval runs/real/dev/*.run --split dev --baseline rrf --out runs/real/dev/my_eval.csv
```
Add a metric by adding a line to `METRICS` in `metrics.py` and a test to `tests/test_metrics.py`.

### A6 (Day 2–3): labels for LiveMCPBench tasks
Before pooling, check whether the LiveMCPBench release already lists the tools each task needs. If it does, write those to `data/qrels.tsv` (format `qid 0 tool_id 2`) and skip pooling.

Otherwise:
```bash
TS_DATASET=real python -m toolscout.experiments --split test --only bm25_enriched dense_enriched rrf rrf_ce   # B's runs
TS_DATASET=real python -m toolscout.experiments --split dev  --only bm25_enriched dense_enriched rrf rrf_ce
TS_DATASET=real python scripts/judge.py pool --split test --runs bm25_enriched dense_enriched rrf rrf_ce --depth 20
TS_DATASET=real python scripts/judge.py pool --split dev  --runs bm25_enriched dense_enriched rrf rrf_ce --depth 20
TS_DATASET=real python scripts/judge.py sheet --split test --n 20 --out data/human_A.csv
cp data/human_A.csv data/human_B.csv          # second labeller gets a blank copy
# both fill the human_grade column (0/1/2) independently, without looking at each other's sheet
TS_DATASET=real python scripts/judge.py kappa data/human_A.csv data/human_B.csv
TS_DATASET=real python scripts/judge.py merge --human data/human_A.csv data/human_B.csv
```
A linear-weighted kappa of **0.6 or more** is fine to report. If human vs LLM agreement is below 0.4, tighten the judge prompt (add 2 worked examples) and re-run `pool`.

**Important:** after labels change, every number must be re-run (`make ablation DATASET=real`).

### A7 (Day 3–5): stats, ablation, charts
```bash
TS_DATASET=real python scripts/stats.py                 # -> runs/real/data_stats.md (Data slide)
make ablation DATASET=real                              # -> runs/real/{dev,test}/results.md
```
Charts for the slides (matplotlib, in a notebook): a bar chart of nDCG@10 per config from `results.csv`, the feature importance from `runs/real/feature_importance.csv`, and a before/after enrichment example.

---

## 4. Member B: retrieval and ranking

### B1 (Day 1): run the retrievers on mock data
```bash
make index                                   # TS_DATASET=mock
python -m toolscout.experiments --split test --only bm25_raw dense_raw rrf
```
You should see a results table. Read `pipeline.py` top to bottom; it is the file you own.

### B2 (Day 2): real catalog
```bash
git pull                                     # A's data/tools.jsonl
make index DATASET=real                      # first run encodes ~2,000 tools x 2 texts (~2–4 min CPU), then cached
make ablation DATASET=real                   # only stage-1 configs are meaningful until test qrels exist
```
**Check:** `python -c "from toolscout.pipeline import find_tools; print(find_tools('send an email to my boss'))"` with `TS_DATASET=real` returns email tools.

### B3 (Day 2–3): cross-encoder
This is on by default (`TS_RERANKER=BAAI/bge-reranker-base`). To measure it:
```bash
TS_DATASET=real python -m toolscout.experiments --split dev --only rrf rrf_ce
```
Check `ms/query`: it should be under 1,500 ms on a laptop. If it's slower, set `K_RERANK = 10` in `config.py`, or try `TS_RERANKER=BAAI/bge-reranker-v2-m3` on GPU, or the smaller `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### B4 (Day 3): LambdaMART v1
```bash
make ltr DATASET=real         # builds features for train/dev, grid search, saves models/real/lambdamart.txt
TS_DATASET=real python -m toolscout.ltr.train_lambdamart --reuse      # re-train without recomputing features
TS_DATASET=real python -m toolscout.experiments --split dev --only rrf rrf_ce rrf_ce_graph full_ltr
```
Here is what the training script does:
- It builds feature tables. The train table uses an **out-of-fold graph**: each fold's graph features come from a graph built without that fold, so the labels don't leak into the features.
- It drops queries that have no relevant tool among their candidates.
- It grid-searches `num_leaves`, `learning_rate` and `n_estimators`, picking by dev nDCG@10.
- It saves the best model and prints feature importance (gain).

Until C's graph is real, the graph features are close to zero. That's fine: re-run `make ltr` after C merges.

### B5 (Day 4): v2 and latency
- After C's graph merges, re-run `make index ltr ablation DATASET=real`.
- If `full_ltr` is not better than `rrf_ce` on dev, go to §8 ("When LambdaMART doesn't win").
- To profile latency, print `find_tools(...)["latency_ms"]` for 20 queries. The target is under 1.5 s on the demo laptop.

---

## 5. Member C: graph, serving and demo

### C1 (Day 1): demo and MCP server on mocks
```bash
TS_MOCK_API=1 python -m toolscout.demo.app     # UI against a fixed JSON response, works before anything else
make demo                                      # UI against the real pipeline on mock data
make mcp                                       # MCP server on stdio
npx @modelcontextprotocol/inspector python -m toolscout.serve.mcp_server   # test it in a browser UI
```
In MCP Inspector, open **Tools**, then call `find_tools` with `{"task": "email the meeting notes to Priya"}`. Note that the MCP server must print **nothing** to stdout, because stdout carries the protocol. The starter logs to stderr; keep it that way.

To use it from an MCP client such as Claude Desktop, add this to the client's MCP config:
```json
{"mcpServers": {"toolscout": {"command": "/abs/path/toolscout/.venv/bin/python",
  "args": ["-m", "toolscout.serve.mcp_server"], "cwd": "/abs/path/toolscout",
  "env": {"TS_DATASET": "real"}}}}
```

### C2 (Day 2): co-usage graph
The graph code is in `graph/cousage.py`:
- **Edges come from:** (a) the relevant tools of each **train** query (all pairs), and (b) consecutive calls in successful agent trajectories (`data/trajectories.jsonl`, optional).
- **PageRank:** NetworkX, weighted, damping 0.85. It's scaled so that 1.0 means an average tool.
- **Item-CF similarity:** `co(a,b) / sqrt(freq(a)·freq(b))`, plus a boost for directed "b follows a" transitions.

```bash
make index DATASET=real            # prints {'nodes': ..., 'edges': ..., 'directed_transitions': ...}
TS_DATASET=real python -c "
from toolscout.graph.cousage import load_or_build
g = load_or_build()
for t in ['<a common tool id>']: print(t, g.neighbors(t, 8))
print(sorted(g.pr.items(), key=lambda x: -x[1])[:10])"
```
**Check:** the neighbours should make sense (e.g. a contacts lookup near send-email). If the graph is tiny (fewer than about 300 nodes), ToolBench queries are missing; ask A.

**Test tasks must never enter the graph.** `build()` only reads `split == "train"`; don't change that.

### C3 (Day 3): signals in the UI
- Show `cf_hist`, `cousage_top1` and `pagerank` in the breakdown table (the demo already shows all non-zero features).
- Optional: a bar chart per result with `gr.BarPlot`.
- Check that unticking **graph** or **ce** changes the ranking for at least one of your demo queries.

### C4 (Day 4): pick the 3 demo queries
Run this to find the queries where the full system beats plain retrieval:
```python
import pandas as pd
pq = pd.read_csv("runs/real/test/per_query.csv", index_col=0)
gain = pq["full_ltr:nDCG@10"] - pq["rrf:nDCG@10"]
print(gain.sort_values(ascending=False).head(15))
```
Pick 3 queries from that list:
1. A clear "look-alike tools" case, where the cross-encoder or LTR fixes the order.
2. A query with `history` set, so next-tool recommendations show.
3. A query where switching off a component visibly changes the ranking.

Put them in `EXAMPLES` in `demo/app.py`.

### C5 (Day 5): offline demo and fallback video
- The demo laptop needs `.venv`, `artifacts/real/` (the embeddings) and `models/real/` copied over, plus the Hugging Face model cache (`~/.cache/huggingface`). Then switch Wi-Fi off and run `make demo DATASET=real` to confirm it still works.
- Record the 3-query demo with OBS or QuickTime (about 3 minutes) and put it in the shared drive and in `slides/`.

---

## 6. Running different models

Every model swap is an environment variable, a config line, or an entry in `CONFIGS`. Nothing else changes.

| What | How | Notes |
|---|---|---|
| Different bi-encoder | `TS_ENCODER=BAAI/bge-base-en-v1.5 make index ablation DATASET=real` | bge models use the query prefix in `config.QUERY_PREFIX`. For **e5** set the prefix to `"query: "` and add `"passage: "` to tool texts. For **all-MiniLM-L6-v2** set the prefix to `""`. |
| Different reranker | `TS_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2 ...` | `none` switches stage 2 off |
| BM25 parameters | `BM25(texts, k1=..., b=...)` in `pipeline.py` | Try k1 ∈ {0.9, 1.2, 1.5}, b ∈ {0.4, 0.75}. Tool texts are short, so a lower b often helps. |
| Candidate depth / rerank depth | `K_CANDIDATES`, `K_RERANK`, `K_FIRST` in `config.py` | Larger = better recall, slower |
| Linear weights (no LTR) | `LINEAR_WEIGHTS` in `pipeline.py` | Tune on dev only |
| LambdaMART grid | `grid` in `train_lambdamart.py` | Keep it small; dev is small |
| A new ablation row | add `"name": {components off}` to `CONFIGS` in `experiments.py` | |
| A new feature | add a name to `FEATURES` in `schemas.py` (tell the team), compute it in `pipeline.candidates()`, then run `make ltr` | The old model breaks until you re-train |
| The LLM for enrich/judge | `LLM_MODEL=Qwen/Qwen3-14B` + change the model in `vllm_serve.slurm` | Re-run enrichment and re-index everything afterwards |

**Cache rule:** embeddings are cached by a hash of the texts plus the model name, so a new model or new texts re-encode automatically. The **graph pickle is not** keyed that way. After any change to `data/`, run `make index DATASET=real`.

---

## 7. Checking results

### 7.1 The results table (`runs/real/<split>/results.md`)
| Column | Meaning | Why it matters |
|---|---|---|
| R@5, R@10 | Share of relevant tools in the top 5 / 10 | The agent only loads the top k |
| AllFound@5 | Every **required** tool in the top 5 (1/0) | A missing tool = a failed task; this is the headline number |
| nDCG@10 | Graded ranking quality | Main metric for tuning |
| MRR | 1/rank of the first relevant tool | |
| `*` | p < 0.05, Wilcoxon signed-rank vs the baseline (`rrf`) | Say "significant" only with a star |
| ms/query | Mean latency | Must be under 1,500 ms for the demo |

**What to expect:** enriched text should beat raw text, RRF should beat either retriever alone, and the cross-encoder should improve nDCG@10 and MRR. Graph and LTR gains are likely to be smaller on 65 test tasks. That's an honest result if you report it properly.

### 7.2 Error analysis (do this every time a number moves)
```python
import pandas as pd, json
from toolscout.io import load_qrels, load_run, load_queries
qrels, run = load_qrels("data/qrels.tsv"), load_run("runs/real/dev/full_ltr.run")
pq = pd.read_csv("runs/real/dev/per_query.csv", index_col=0)
text = {q.qid: q.text for q in load_queries("data/queries.jsonl")}
for qid in pq["full_ltr:R@5"].sort_values().index[:10]:            # 10 worst queries
    print(f"\n{text[qid]}\n  relevant: {qrels[qid]}\n  top5:     {run[qid][:5]}")
```
For each failure, decide which of these it is:
1. Bad label: fix the qrels.
2. Vague tool description: fix with enrichment.
3. Look-alike tools: fix with the reranker or LTR.
4. Missing multi-step tool: fix with the graph.

Write the counts in `EXPERIMENTS.md`. This is also great material for the slides.

### 7.3 Eyeball check in the demo
Type 5 of your own tasks into the demo every day. Numbers can hide broken behaviour, such as the same tool coming first for every query.

---

## 8. The iteration loop

```
hypothesis  ->  change ONE thing on a branch  ->  run on DEV  ->  compare with rrf / previous best
   ^                                                                     |
   └──── log it in EXPERIMENTS.md  <-  keep if better (and not slower than 1.5 s)  <-┘
```
```bash
TS_DATASET=real python -m toolscout.experiments --split dev --only rrf rrf_ce full_ltr   # 1–3 min
```
Rules:
- **Tune only on dev.** Run test at only two points: the Day 4 freeze and the final numbers on Day 5. Tuning on test inflates the numbers, and the instructor will ask.
- One change per run. Name run files after the change. To keep an old run, copy it, e.g. `cp runs/real/dev/full_ltr.run runs/real/dev/full_ltr_k1-0.9.run`.
- Log every run in `EXPERIMENTS.md`:

| date | who | change | dev nDCG@10 | dev AllFound@5 | ms/q | keep? |
|---|---|---|---|---|---|---|
| Nov 23 | B | bge-reranker-base on top 20 | 0.61 → 0.66 | 0.42 → 0.47 | 640 | yes |

**Ideas in priority order (best gain per hour):**
1. Enrichment prompt quality (A). Re-enrich 50 tools whose queries fail, then compare.
2. `K_RERANK` and the reranker model (B).
3. BM25 `k1`/`b` (B).
4. Graph edge weights: trajectory boost and minimum co-occurrence count (C).
5. LambdaMART grid, and dropping noisy features (B).

**When LambdaMART doesn't win:**
- Check the train/dev feature distributions. Do the train queries look like the LiveMCPBench tasks?
- Add more ToolBench queries (`--target 3000`).
- Add LLM-generated training queries for LiveMCPBench tools. Use a *different* prompt from enrichment, and only for train.
- Try `objective="rank_xendcg"`.
- If it still loses, present `rrf_ce_graph` as the final system and LTR as a finding. "A learned ranker needs more in-domain labels" is a valid conclusion.

---

## 9. Integration checkpoints and freeze

| When | Command (anyone, on a fresh `git pull` of main) | Pass if |
|---|---|---|
| Day 1 evening | `make test && make index ablation && TS_MOCK_API=1 make demo` | All green on mock data |
| Day 2 evening | `make index DATASET=real && make demo DATASET=real` | A real task returns sensible real tools in the UI. **The minimum demo is met.** |
| Day 3 evening | `make ltr ablation DATASET=real` | `full_ltr` row exists for dev |
| Day 4 evening (**freeze**) | `make index ltr ablation DATASET=real` | Final dev + test tables; demo queries chosen |

**Freeze steps (Day 4 evening, B runs them):**
```bash
git add -f models/real/lambdamart.txt models/real/features.json
git commit -m "Freeze: final model and results" && git push
git tag v1.0-freeze && git push --tags
```
After the freeze, `main` takes bug fixes only. Stretch work stays on `stretch/*` branches.

On Day 7, tag `v1.0-presentation`. The numbers on the slides must match `runs/real/test/results.md` at that tag.

---

## 10. Stretch work (only after the Day 4 freeze)

### 10.1 Fine-tuned embeddings with hard negatives (B, about 3 h)
```python
# scripts/finetune_encoder.py
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from toolscout import config
from toolscout.io import load_tools, load_queries, load_qrels
from toolscout.pipeline import ToolScout

ts = ToolScout(reranker=None, ltr=None)
tools = {t.tool_id: t.enriched_text() for t in ts.tools}
qrels = load_qrels(config.QRELS)
ex = []
for q in load_queries(config.QUERIES, "train"):
    pos = [t for t, g in qrels.get(q.qid, {}).items() if g > 0]
    # hard negatives: top-ranked tools that are not relevant
    negs = [c.tool_id for c in ts.search(q.text, k=20, disabled={"ce", "graph", "ltr"}) if c.tool_id not in pos][:3]
    for p in pos:
        for n in negs:
            ex.append(InputExample(texts=[config.QUERY_PREFIX + q.text, tools[p], tools[n]]))

m = SentenceTransformer(config.ENCODER)
m.fit([(DataLoader(ex, shuffle=True, batch_size=32), losses.MultipleNegativesRankingLoss(m))],
      epochs=1, warmup_steps=50)
m.save("models/real/bge-small-ft")
```
Run it on the GPU, then evaluate with `TS_ENCODER=models/real/bge-small-ft make index ablation DATASET=real`. Add it to the table as its own row.

### 10.2 LLM listwise reranker baseline (B or A, about 2 h)
Give Qwen3 the task and the top 20 tools (id + description), ask it for the ids in order, and write a run file. Compare `llm_rerank` with `full_ltr` on nDCG@10 and ms/query. This answers "does the learned ranker beat just asking an LLM?".

### 10.3 Agent side-by-side (C, time-boxed to 4 h)
Use the LiveMCPBench agent code with Qwen3 on HPC. Run the same 3 demo tasks twice: once with all tools in the prompt, and once with only `find_tools` top-5. Log tool calls, tokens and success. In class, **replay the logged runs**; don't run them live. If it doesn't work by the time-box, it goes on the "Unfinished → Dec 5" slide.

### 10.4 After the presentation (by Dec 5)
- SASRec on logged trajectories (RecBole).
- Personalized PageRank seeded with `history` (`nx.pagerank(G, personalization={h: 1 for h in history})`).
- A scaling curve: success vs catalog size (500 / 1,000 / 2,000 tools).
- The full agent evaluation on all 65 test tasks.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `OSError: ... huggingface.co` | Offline or blocked: `export TS_ENCODER=tfidf TS_RERANKER=none` for now; download models on another network (`python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5')"`) |
| Numbers didn't change after new data | The graph pickle is stale: `make index DATASET=real` |
| `skip full_ltr: no LambdaMART model yet` | Run `make ltr DATASET=real` |
| LightGBM error about feature count | `FEATURES` changed since training: run `make ltr` again |
| MCP Inspector shows "Connection closed" | Something printed to stdout, or `TS_DATASET` isn't set in the client's `env` |
| `ImportError: mcp.server.fastmcp` | You have MCP SDK v2: `pip install "mcp>=1.2,<2"` (pinned in `requirements.txt`) |
| vLLM job pending for hours | Ask for a smaller GPU or a shorter `--time`; or run `Qwen/Qwen3-4B` on Colab with `vllm serve` and an ngrok tunnel |
| Git: "rejected, non-fast-forward" on your branch | `git pull --rebase origin main && git push --force-with-lease` |
| Git conflict in `schemas.py` | Stop, call the other two, and agree on the field list together |
