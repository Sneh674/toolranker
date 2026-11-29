# Changes after the professor's feedback (branch `prof-feedback`, 2026-11-28)

All new outputs are in `runs/real/feedback/`. The earlier `runs/real/dev` and `runs/real/test` results were not changed, and the test split was not run.

## What changed

1. **Labels have three states: judged positive, judged 0, unknown.**
   - `data/qrels.tsv` is unchanged. It holds the annotation labels and is still the default for evaluation.
   - `scripts/merge_qrels.py` builds `data/qrels_graded.tsv`. Annotation labels win. LLM-judge grades from `data/qrels_llm.tsv` fill the pairs the annotations do not cover, and grade 0 is kept.
   - The result covers 439 queries and 3,351 judged pairs, of which 1,617 are grade 0. It adds 692 LLM positives that the annotations lack. All LLM grades are for the 65 test tasks.
   - `judge.py merge` no longer drops zeros: it writes the graded file. It also no longer replaces a query's whole annotation dict. Adding positives to `qrels.tsv` is now opt-in (`--update-qrels`).
   - `io.load_judgments()` returns `{qid: {tool: grade}}`. A missing pair means unknown.
   - Evaluation takes `--qrels annotation|graded`.
2. **Training uses a `judged` column and sample weights.**
   - `features.py` writes `label` and `judged`. `judged` is not a model feature, because on train it would leak the label.
   - LambdaMART is fit with `sample_weight`: judged pairs get 1.0 and unknown candidates get `config.UNKNOWN_WEIGHT` (0.3).
   - `--judged-only` is available, but on the current data it stops with a message. Train judgments are ToolBench positives only, so no training query has judged pairs with different grades.
   - ToolBench check: in `G1_query.json`, `api_list` holds every API of the sampled tool (4.8 per query on average, 2.2 relevant). The non-relevant ones were never judged, so they stay unknown, as before.
3. **Trajectory labels.**
   - `cousage.build()` adds a call to the graph when `call_ok` is true. If `call_ok` is missing, it adds every call of a successful run. Calls that worked are added even when the task failed.
   - Unused tools and failed runs add nothing and never become negatives.
   - `scripts/traj_labels.py` (`cousage.trajectory_judgments`) turns usable calls into grade 2 and leaves everything else unknown.
   - The mock trajectories now include a failed run with `call_ok` and a failed run without it.
4. **Agent runner: `scripts/run_agent.py`.** It runs on LiveMCPBench test tasks in simulated mode with three tool sets:
   - **all**: the 525 LiveMCPBench tools, or the whole catalog with `--all-scope catalog`.
   - **static**: the 5 tools most often labelled on LiveMCPBench dev.
   - **toolscout**: `find_tools(k=5)`.

   The agent picks tools by function calling. Each call is logged and answered with a canned result, and an LLM judge scores success. The runner records tokens, latency, the tools offered and called, and whether all required tools were offered and called. It writes `data/trajectories_<setting>.jsonl` (the change 3 format) and `runs/<ds>/agent/summary.{csv,md}`. See the smoke test below.
5. **Evaluation.**
   - Tables now lead with R@5 and AllFound@5; nDCG@10 comes after them. `config.AGENT_K = 5` sets the k.
   - Each table adds a paired bootstrap 95% CI of the difference from the baseline (1,000 resamples, seed 0) next to the Wilcoxon p-value.
   - `--source livemcpbench` filters to LiveMCPBench queries. By default, `experiments.py` writes both a mixed table and a LiveMCPBench-only table into `results_<qrels>.md`.
6. **Co-usage graph that includes LiveMCPBench.** `GraphProvider("crossfit")` adds the LiveMCPBench dev and test task labels with 5-fold cross-fitting (folds from the crc32 of the qid). A query in fold f is scored with the graph built from train plus every LiveMCPBench task outside fold f, so it never sees its own labels. `features.py` uses the same out-of-fold graphs. The old train-only graph is still available as `--graph train` (the default).
7. **New ablations.**
   - `rrf_graph`: RRF plus graph signals, with the cross-encoder and LTR off.
   - `--history first_gold`: each query gets its first gold tool (highest grade, ties broken by tool_id) as history. That tool is removed from the qrels and from the ranked list, so `cf_hist` is used. Queries with a single relevant tool drop out (48 → 44 on dev).
   - Linear combination: **pagerank was removed from `LINEAR_WEIGHTS`.** It is a query-independent popularity prior, and with the train-only graph it is non-zero only for ToolBench tools, so on LiveMCPBench it pushed irrelevant tools up. The graph now enters the linear score only through query-dependent co-usage (`cf_hist`, `cousage_top1`). LambdaMART still sees pagerank as a feature.
   - The removal raised dev `rrf_ce_graph` nDCG@10 from 0.539 to 0.552.
8. No SASRec and no new model.

One LambdaMART model was trained for each (graph, history) setting: `models/real/lambdamart[_<graph>_<history>].txt`. The model behind the old numbers was saved as `lambdamart_pre_feedback.txt`.

```powershell
$env:TS_DATASET='real'
python scripts/merge_qrels.py
python -m toolscout.ltr.train_lambdamart --graph crossfit --history first_gold --out-dir runs/real/feedback
python -m toolscout.experiments --split dev --graph crossfit --history first_gold --out runs/real/feedback/dev_crossfit_first_gold
```

## Dev results

Cells show the value, then in parentheses the difference from `rrf` with its 95% bootstrap CI. `*` means Wilcoxon p < 0.05 against `rrf`; no difference reached it.

The tables use the annotation qrels. **The graded qrels give identical dev numbers**, because LLM grades exist only for test tasks (see `results_graded.md` in each folder). The graded variant only matters on test, which was not run.

Dev LambdaMART (selected on nDCG@10), dev nDCG@10 / R@5 by setting:

| Setting | nDCG@10 | R@5 |
|---|---|---|
| train / none | 0.554 | 0.555 |
| train / first_gold | 0.520 | 0.536 |
| crossfit / none | 0.525 | 0.519 |
| crossfit / first_gold | 0.516 | 0.539 |

`cf_hist` gets gain only in the first_gold models (241 for train, 626 for crossfit). Without history it is always 0.

**Findings (dev, small n: 30 LiveMCPBench queries, so every CI is wide)**
- No difference from `rrf` is significant. On the LiveMCPBench R@5 and AllFound@5, most CIs include 0.
- **Train-only graph, no history:** `rrf_graph` equals `rrf` exactly on LiveMCPBench. The graph has no LiveMCPBench tools and pagerank is out of the linear score, so the graph changes nothing there.
- **Cross-fitted graph, no history:** `rrf_graph` improves slightly on LiveMCPBench (R@5 0.444 → 0.456), and `rrf_ce_graph` matches `rrf_ce` on nDCG@10 and beats it on R@5.
  - `full_ltr` gets worse on LiveMCPBench (R@5 0.397). The model is trained on ToolBench queries, where graph features for LiveMCPBench tools never occur with a positive label, so it does not transfer.
- **With first_gold history:** the graph matters most here. With the cross-fitted graph, `full_minus_graph` reaches 0.317 R@5 on LiveMCPBench, against 0.396 for `full_ltr` and 0.410 for `rrf` (difference from `rrf` -0.093, CI [-0.198, +0.000]). With the cross-fitted graph, `rrf_graph` and `rrf_ce_graph` gain on AllFound@5 (+0.037 on LiveMCPBench, +0.045 / +0.068 on all queries). With the train-only graph, `rrf_graph` again equals `rrf` on LiveMCPBench.
- `full_ltr` has the best mixed-set R@5 in three of the four settings (0.536 to 0.555; 0.519 with crossfit and no history). On LiveMCPBench it beats `rrf` only with the train-only graph and no history (R@5 0.471 against 0.444).

**LiveMCPBench dev only: graph=train, history=none** (n=30)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.444 | 0.300 | 0.454 |
| rrf_graph | 0.444 (+0.000 [+0.000, +0.000]) | 0.300 (+0.000 [+0.000, +0.000]) | 0.454 (+0.000 [+0.000, +0.000]) |
| rrf_ce | 0.444 (+0.000 [-0.050, +0.050]) | 0.300 (+0.000 [-0.100, +0.100]) | 0.474 (+0.021 [+0.003, +0.045]) |
| rrf_ce_graph | 0.444 (+0.000 [-0.050, +0.050]) | 0.300 (+0.000 [-0.100, +0.100]) | 0.469 (+0.015 [-0.001, +0.038]) |
| full_ltr | 0.471 (+0.027 [-0.029, +0.088]) | 0.367 (+0.067 [+0.000, +0.167]) | 0.463 (+0.009 [-0.023, +0.042]) |
| full_minus_graph | 0.460 (+0.016 [-0.036, +0.071]) | 0.333 (+0.033 [+0.000, +0.100]) | 0.442 (-0.012 [-0.043, +0.022]) |

**LiveMCPBench dev only: graph=crossfit, history=none** (n=30)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.444 | 0.300 | 0.454 |
| rrf_graph | 0.456 (+0.011 [+0.000, +0.033]) | 0.300 (+0.000 [+0.000, +0.000]) | 0.459 (+0.005 [+0.000, +0.014]) |
| rrf_ce | 0.444 (+0.000 [-0.050, +0.050]) | 0.300 (+0.000 [-0.100, +0.100]) | 0.474 (+0.021 [+0.003, +0.045]) |
| rrf_ce_graph | 0.456 (+0.011 [-0.039, +0.061]) | 0.300 (+0.000 [-0.100, +0.100]) | 0.473 (+0.019 [+0.002, +0.042]) |
| full_ltr | 0.397 (-0.047 [-0.108, +0.006]) | 0.267 (-0.033 [-0.133, +0.067]) | 0.417 (-0.037 [-0.095, +0.018]) |
| full_minus_graph | 0.455 (+0.010 [-0.039, +0.054]) | 0.333 (+0.033 [+0.000, +0.100]) | 0.449 (-0.005 [-0.052, +0.043]) |

**LiveMCPBench dev only: graph=train, history=first_gold** (n=27)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.410 | 0.296 | 0.390 |
| rrf_graph | 0.410 (+0.000 [+0.000, +0.000]) | 0.296 (+0.000 [+0.000, +0.000]) | 0.390 (+0.000 [+0.000, +0.000]) |
| rrf_ce | 0.410 (+0.000 [+0.000, +0.000]) | 0.296 (+0.000 [+0.000, +0.000]) | 0.402 (+0.012 [-0.018, +0.047]) |
| rrf_ce_graph | 0.410 (+0.000 [+0.000, +0.000]) | 0.296 (+0.000 [+0.000, +0.000]) | 0.402 (+0.012 [-0.018, +0.047]) |
| full_ltr | 0.391 (-0.019 [-0.123, +0.086]) | 0.296 (+0.000 [-0.111, +0.111]) | 0.396 (+0.006 [-0.047, +0.063]) |
| full_minus_graph | 0.354 (-0.056 [-0.136, +0.006]) | 0.259 (-0.037 [-0.111, +0.000]) | 0.375 (-0.015 [-0.083, +0.053]) |

**LiveMCPBench dev only: graph=crossfit, history=first_gold** (n=27)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.410 | 0.296 | 0.390 |
| rrf_graph | 0.428 (+0.019 [-0.025, +0.068]) | 0.333 (+0.037 [+0.000, +0.111]) | 0.386 (-0.004 [-0.057, +0.046]) |
| rrf_ce | 0.410 (+0.000 [+0.000, +0.000]) | 0.296 (+0.000 [+0.000, +0.000]) | 0.402 (+0.012 [-0.018, +0.047]) |
| rrf_ce_graph | 0.428 (+0.019 [+0.000, +0.056]) | 0.333 (+0.037 [+0.000, +0.111]) | 0.376 (-0.014 [-0.073, +0.041]) |
| full_ltr | 0.396 (-0.014 [-0.193, +0.165]) | 0.333 (+0.037 [-0.111, +0.185]) | 0.353 (-0.037 [-0.204, +0.136]) |
| full_minus_graph | 0.317 (-0.093 [-0.198, +0.000]) | 0.222 (-0.074 [-0.185, +0.000]) | 0.340 (-0.050 [-0.132, +0.027]) |

**All dev queries (30 LiveMCPBench + 18 ToolBench): graph=train, history=none** (n=48)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.529 | 0.354 | 0.531 |
| rrf_graph | 0.529 (+0.000 [+0.000, +0.000]) | 0.354 (+0.000 [+0.000, +0.000]) | 0.531 (+0.000 [+0.000, +0.000]) |
| rrf_ce | 0.541 (+0.011 [-0.025, +0.048]) | 0.375 (+0.021 [-0.042, +0.083]) | 0.556 (+0.025 [+0.001, +0.049]) |
| rrf_ce_graph | 0.541 (+0.011 [-0.025, +0.048]) | 0.375 (+0.021 [-0.042, +0.083]) | 0.552 (+0.021 [-0.002, +0.045]) |
| full_ltr | 0.555 (+0.026 [-0.030, +0.078]) | 0.417 (+0.062 [-0.021, +0.146]) | 0.554 (+0.023 [-0.015, +0.057]) |
| full_minus_graph | 0.538 (+0.009 [-0.049, +0.064]) | 0.375 (+0.021 [-0.062, +0.104]) | 0.534 (+0.003 [-0.030, +0.034]) |

**All dev queries (30 LiveMCPBench + 18 ToolBench): graph=crossfit, history=none** (n=48)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.529 | 0.354 | 0.531 |
| rrf_graph | 0.536 (+0.007 [+0.000, +0.021]) | 0.354 (+0.000 [+0.000, +0.000]) | 0.533 (+0.003 [+0.000, +0.009]) |
| rrf_ce | 0.541 (+0.011 [-0.025, +0.048]) | 0.375 (+0.021 [-0.042, +0.083]) | 0.556 (+0.025 [+0.001, +0.049]) |
| rrf_ce_graph | 0.548 (+0.018 [-0.020, +0.057]) | 0.375 (+0.021 [-0.042, +0.083]) | 0.555 (+0.024 [+0.001, +0.049]) |
| full_ltr | 0.519 (-0.010 [-0.068, +0.043]) | 0.375 (+0.021 [-0.062, +0.104]) | 0.525 (-0.006 [-0.055, +0.040]) |
| full_minus_graph | 0.524 (-0.005 [-0.067, +0.050]) | 0.375 (+0.021 [-0.062, +0.104]) | 0.537 (+0.007 [-0.035, +0.047]) |

**All dev queries (30 LiveMCPBench + 18 ToolBench): graph=train, history=first_gold** (n=44)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.488 | 0.386 | 0.461 |
| rrf_graph | 0.511 (+0.023 [+0.000, +0.068]) | 0.409 (+0.023 [+0.000, +0.068]) | 0.484 (+0.023 [+0.000, +0.068]) |
| rrf_ce | 0.519 (+0.030 [+0.000, +0.083]) | 0.432 (+0.045 [+0.000, +0.114]) | 0.487 (+0.026 [-0.012, +0.069]) |
| rrf_ce_graph | 0.519 (+0.030 [+0.000, +0.083]) | 0.432 (+0.045 [+0.000, +0.114]) | 0.494 (+0.034 [-0.006, +0.079]) |
| full_ltr | 0.536 (+0.047 [-0.038, +0.142]) | 0.455 (+0.068 [-0.023, +0.159]) | 0.520 (+0.059 [-0.007, +0.131]) |
| full_minus_graph | 0.467 (-0.021 [-0.106, +0.057]) | 0.386 (+0.000 [-0.091, +0.091]) | 0.472 (+0.011 [-0.050, +0.068]) |

**All dev queries (30 LiveMCPBench + 18 ToolBench): graph=crossfit, history=first_gold** (n=44)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.488 | 0.386 | 0.461 |
| rrf_graph | 0.522 (+0.034 [-0.008, +0.098]) | 0.432 (+0.045 [+0.000, +0.114]) | 0.481 (+0.021 [-0.031, +0.085]) |
| rrf_ce | 0.519 (+0.030 [+0.000, +0.083]) | 0.432 (+0.045 [+0.000, +0.114]) | 0.487 (+0.026 [-0.012, +0.069]) |
| rrf_ce_graph | 0.530 (+0.042 [+0.000, +0.098]) | 0.455 (+0.068 [+0.000, +0.159]) | 0.478 (+0.018 [-0.036, +0.070]) |
| full_ltr | 0.539 (+0.050 [-0.078, +0.182]) | 0.477 (+0.091 [-0.023, +0.227]) | 0.512 (+0.051 [-0.073, +0.176]) |
| full_minus_graph | 0.445 (-0.044 [-0.150, +0.047]) | 0.364 (-0.023 [-0.136, +0.091]) | 0.448 (-0.012 [-0.081, +0.052]) |

## Agent smoke test

I ran `scripts/run_agent.py --n 3` against Ollama (`qwen3:4b-instruct`, 4,096-token context) on the first 3 LiveMCPBench test tasks. The output is in `runs/real/agent/smoke/`: `summary.md` and `trajectories_<setting>.jsonl`. Three tasks only show that the runner works; they are not a result.

| setting | success (judge) | required tools offered | required tools called | tools offered | prompt tokens | latency (s) |
|---|---|---|---|---|---|---|
| static (top-5 dev tools) | 0/3 | 0/3 | 0/3 | 5 | 2,520 | 4.1 |
| toolscout (k=5) | 1/3 | 1/3 | 1/3 | 5 | 3,634 | 10.1 |
| all (525 LiveMCPBench tools) | 0/3 | 3/3 | 0/3 | 525 | rejected | - |

- **all**: Ollama rejects the request. It is about 65k tokens against a 4,096-token context window. The runner now records this per task (`error`, `context_exceeded`) and counts it as a failure. A fair "all tools" run needs a long-context server (for example vLLM on HPC), not the laptop.
- **Judge noise**: the LLM judge gave a different verdict on the same toolscout trajectory in two runs (task 1: NO, then YES), even at temperature 0. A full run should use a stronger judge or several votes.

## Not done / limits

- The test split was not run, as instructed. The agent runner was only smoke-tested on 3 tasks.
- There are no real agent trajectories yet, so the trajectory code paths are covered only by mock tests.
- `--judged-only` cannot train on the current data (see change 2). It becomes useful once judged negatives exist for training queries, for example LLM grades for train or dev.
- Simulated execution: success is an LLM judge's opinion of the chosen calls. No real MCP server runs.
