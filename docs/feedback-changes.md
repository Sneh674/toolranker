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

## Follow-up: filling the gaps (2026-11-28, later)

### 1. Judged negatives for training: LLM judge on the train candidates
- `judge.py pool` takes `--source toolbench|livemcpbench|all` and `--workers`. It also skips pairs that are already judged, so it can be resumed.
- Candidate lists come from `python -m toolscout.experiments --split train --only rrf rrf_ce --out runs/real/train`. On train, rrf reaches R@5 0.762 and rrf_ce 0.798.
- `python scripts/judge.py pool --split train --source toolbench --runs rrf rrf_ce --depth 10 --workers 4` graded 3,370 pairs on Ollama `qwen3:4b-instruct`: 1,513 got grade 0, 646 grade 1 and 1,211 grade 2.
- `scripts/merge_qrels.py` then rebuilt `data/qrels_graded.tsv`: 6,092 judged pairs, 3,069 of them grade 0.
- **The LLM disagrees with "unknown = 0".** It graded the train candidates that ToolBench never labelled (2,741 pairs) as follows: 1,452 got 0 and 1,289 got 1 or 2 (795 of them grade 2). It also gave 61 of the 629 ToolBench positives a 0. Many ToolBench APIs are near-duplicates, and the 4B judge is lenient, so treat these grades as noisy.
- **Note:** `train_lambdamart` reads its labels from `load_judgments()`, which is the graded file. From now on, retraining uses these LLM train labels unless the graded file is rebuilt without them. Annotation labels still win where both exist.

LambdaMART retrained on them (train graph, no history). Dev, annotation qrels; cells give the value and the difference from `rrf` with its bootstrap CI:

| model | dev subset | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|---|
| annotation-only labels (`lambdamart.txt`) | all (48) | 0.555 (+0.026 [-0.030, +0.078]) | 0.417 (+0.062 [-0.021, +0.146]) | 0.554 (+0.023 [-0.015, +0.057]) |
| + LLM train labels, weighted (`_llmtrain`) | all (48) | **0.570** (+0.041 [+0.005, +0.084]) | 0.417 (+0.062 [+0.000, +0.125]) | **0.567*** (+0.036 [+0.003, +0.068]) |
| + LLM train labels, judged-only (`_llmtrain_judgedonly`) | all (48) | 0.124* | 0.021* | 0.149* |
| annotation-only labels | LiveMCPBench (30) | 0.471 (+0.027 [-0.029, +0.088]) | 0.367 (+0.067 [+0.000, +0.167]) | 0.463 (+0.009 [-0.023, +0.042]) |
| + LLM train labels, weighted | LiveMCPBench (30) | 0.469 (+0.024 [-0.015, +0.071]) | 0.333 (+0.033 [+0.000, +0.100]) | 0.485 (+0.031 [-0.011, +0.081]) |
| + LLM train labels, judged-only | LiveMCPBench (30) | 0.033* | 0.000* | 0.055* |

- The weighted model trained with LLM labels is the first configuration to beat `rrf` significantly on the mixed dev set: nDCG@10 p = 0.03, and the R@5 CI excludes 0. On LiveMCPBench alone the gain is not significant.
- With this model, `full_minus_graph` scores the same as `full_ltr`, so the graph adds nothing to it.
- **Judged-only training collapses.** Only each query's top 10 were judged, so the model learns from a biased slice of the candidates: most likely, inside the top 10 a low RRF score does not hurt much, so the model stops relying on it. At test time it ranks all 50 candidates and pulls up the tail. Keep the weighted setting; judged-only would need judgments over the full candidate list.

### 2. Real (simulated) agent trajectories
`scripts/run_agent.py --split dev --settings toolscout static` ran on the 30 LiveMCPBench dev tasks. Outputs are `data/agent_dev/`, `runs/real/agent/dev/summary.md` and `runs/real/agent/dev/run.log` (not committed: logs are ignored).

| setting | success (judge) | required offered | required called | prompt tokens | latency (s) |
|---|---|---|---|---|---|
| toolscout (k=5) | 5/30 (0.167) | 0.367 | 0.233 | 3,211 | 16.5 |
| static top-5 | 0/30 | 0.000 | 0.000 | 1,666 | 5.7 |

The static subset is built from dev labels, so it is in-sample here; even so, it never covers a task.

- **Graph input.** `data/trajectories.jsonl` holds the 30 ToolScout dev trajectories without `call_ok`, so only the 5 runs the judge marked successful count.
  - In simulated mode `call_ok` only means the call was well-formed, not that it returned something usable, so it was dropped.
  - The cross-fitted graph now has 8 directed transitions (before: 0). The train-only graph does not use these trajectories, because dev tasks are not in its pool.
- **Effect on dev.** Rerunning the crossfit dev experiments gives exactly the same numbers (`runs/real/feedback/dev_crossfit_*_traj/`). Cross-fitting keeps each run out of its own query's graph, and the 4 successful queries share few tools with other queries. Trajectories need many more runs before they matter.
- **Trajectory labels.** `scripts/traj_labels.py data/trajectories.jsonl --out data/qrels_traj.tsv` gives 12 grade-2 pairs for 4 queries. Only 4 of them are also annotation positives, so these are weak labels and are not merged into the graded file.

### 3. "All tools" agent setting
- `run_agent.py --compact` shortens each schema to a 60-character description plus the parameter names, with an empty parameter schema. That brings the 525 LiveMCPBench tools from about 71k to about 30k tokens.
- Ollama's OpenAI endpoint cannot set the context size, so I created a model variant: `ollama create qwen3-4b-instruct-32k` with `PARAMETER num_ctx 32768`. It shares the same weights; remove it with `ollama rm qwen3-4b-instruct-32k`.
- On the 3 smoke-test tasks (`runs/real/agent/compact_all/`), the agent picked tools from the right servers but never the exact required set. Results:
  - success: 0/3
  - about 103k prompt tokens per task (about 30k per turn), against about 3.2k with ToolScout
  - 168 s per task, against 16.5 s for ToolScout on dev

  Even this weaker "all tools" baseline costs about 30 times more tokens and 10 times more time than ToolScout.
- A full run on all tasks takes about 3 minutes per task, so roughly 3 hours for the 65 test tasks.

## Test split (2026-11-30, run once; nothing was tuned on it)

These are the 65 LiveMCPBench test tasks. The annotation qrels cover 64 of them, the graded qrels all 65. With `first_gold`, queries that have a single relevant tool drop out, leaving 52 under the annotation qrels.

- All models were fixed before this run.
- The LambdaMART models are the ones from the first feedback round, plus `_llmtrain`, which was the best on dev.
- Outputs are in `runs/real/feedback/test_*/`. The old `runs/real/test` is unchanged.
- Cells give the value, then the difference from `rrf` with its paired-bootstrap 95% CI. `*` means Wilcoxon p < 0.05.
- With very small differences, Wilcoxon can give p < 0.05 while the CI still includes 0 (for example rrf_ce nDCG@10 on graded). Read those as "consistent but tiny".

**Findings**
- **Annotation qrels, default setting (train graph, no history):**
  - `full_ltr` has the best nDCG@10: 0.450 against 0.404, a difference of +0.046 with CI [+0.011, +0.079], p < 0.05. Before the feedback it was 0.437.
  - Its R@5 (0.396) and AllFound@5 (0.312) are not better than `rrf`'s.
  - `rrf_ce` gives the best R@5 / AllFound@5 (0.422 / 0.344).
- **Cross-fitted graph:**
  - It helps the linear rankers a little (`rrf_graph` AllFound@5 +0.016).
  - It hurts `full_ltr` (R@5 0.351, -0.063*), as on dev.
- **first_gold history:**
  - With the cross-fitted graph, the graph helps: `rrf_ce_graph` nDCG@10 is +0.035*, and `rrf_graph` reaches R@5 0.359 against 0.337.
  - Removing the graph from LTR hurts (`full_minus_graph` R@5 -0.056*).
  - With the train-only graph and history, both LTR models are significantly worse than `rrf`.
- **LLM train labels (`_llmtrain`):**
  - On the annotation qrels: nDCG@10 0.425, up from 0.404 for `rrf` (+0.021, CI includes 0). This is lower than the annotation-only `full_ltr`'s 0.450.
  - On the graded qrels it is the best nDCG@10: 0.618, a difference of +0.033 with CI [+0.008, +0.059]*.
  - So the dev gain only partly carries over.
- **The graded qrels change the picture:**
  - R@5 falls to about 0.29, because there are more relevant tools per task.
  - AllFound@5 collapses to about 0.03, because the LLM marks many extra tools as grade 2, so "all required tools in the top 5" almost never holds.
  - nDCG@10 rises to about 0.59.
  - AllFound@5 is not meaningful with these labels. Use it with the annotation qrels only.

#### qrels = annotation

**graph=train, history=none** (n=64)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.414 | 0.312 | 0.404 |
| rrf_graph | 0.414 (+0.000 [+0.000, +0.000]) | 0.312 (+0.000 [+0.000, +0.000]) | 0.404 (+0.000 [+0.000, +0.000]) |
| rrf_ce | 0.422 (+0.008 [+0.000, +0.018]) | 0.344 (+0.031 [+0.000, +0.078]) | 0.415 (+0.011 [-0.007, +0.028]) |
| rrf_ce_graph | 0.422 (+0.008 [+0.000, +0.018]) | 0.344 (+0.031 [+0.000, +0.078]) | 0.415 (+0.011 [-0.007, +0.028]) |
| full_ltr | 0.396 (-0.018 [-0.061, +0.018]) | 0.312 (+0.000 [-0.062, +0.062]) | 0.450 (+0.046 [+0.011, +0.079])* |
| full_minus_graph | 0.377 (-0.037 [-0.080, -0.004]) | 0.312 (+0.000 [-0.062, +0.062]) | 0.434 (+0.030 [-0.002, +0.065]) |

**graph=crossfit, history=none** (n=64)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.414 | 0.312 | 0.404 |
| rrf_graph | 0.418 (+0.004 [+0.000, +0.012]) | 0.328 (+0.016 [+0.000, +0.047]) | 0.408 (+0.004 [-0.015, +0.025]) |
| rrf_ce | 0.422 (+0.008 [+0.000, +0.018]) | 0.344 (+0.031 [+0.000, +0.078]) | 0.415 (+0.011 [-0.007, +0.028]) |
| rrf_ce_graph | 0.422 (+0.008 [+0.000, +0.018]) | 0.344 (+0.031 [+0.000, +0.078]) | 0.415 (+0.011 [-0.012, +0.032]) |
| full_ltr | 0.351 (-0.063 [-0.114, -0.022])* | 0.281 (-0.031 [-0.109, +0.031]) | 0.414 (+0.010 [-0.033, +0.054]) |
| full_minus_graph | 0.383 (-0.031 [-0.075, +0.003]) | 0.312 (+0.000 [-0.062, +0.062]) | 0.420 (+0.016 [-0.019, +0.051]) |

**graph=train, history=first_gold** (n=52)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.337 | 0.327 | 0.325 |
| rrf_graph | 0.337 (+0.000 [+0.000, +0.000]) | 0.327 (+0.000 [+0.000, +0.000]) | 0.325 (+0.000 [+0.000, +0.000]) |
| rrf_ce | 0.340 (+0.003 [+0.000, +0.010]) | 0.327 (+0.000 [+0.000, +0.000]) | 0.342 (+0.016 [-0.009, +0.041]) |
| rrf_ce_graph | 0.340 (+0.003 [+0.000, +0.010]) | 0.327 (+0.000 [+0.000, +0.000]) | 0.342 (+0.016 [-0.009, +0.041]) |
| full_ltr | 0.276 (-0.061 [-0.125, -0.005])* | 0.250 (-0.077 [-0.154, -0.019])* | 0.276 (-0.049 [-0.105, -0.001]) |
| full_minus_graph | 0.256 (-0.080 [-0.141, -0.029])* | 0.250 (-0.077 [-0.154, -0.019])* | 0.257 (-0.068 [-0.135, -0.013]) |

**graph=crossfit, history=first_gold** (n=52)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.337 | 0.327 | 0.325 |
| rrf_graph | 0.359 (+0.022 [-0.026, +0.080]) | 0.346 (+0.019 [+0.000, +0.058]) | 0.349 (+0.023 [-0.008, +0.057]) |
| rrf_ce | 0.340 (+0.003 [+0.000, +0.010]) | 0.327 (+0.000 [+0.000, +0.000]) | 0.342 (+0.016 [-0.009, +0.041]) |
| rrf_ce_graph | 0.333 (-0.003 [-0.035, +0.029]) | 0.327 (+0.000 [+0.000, +0.000]) | 0.360 (+0.035 [+0.001, +0.068])* |
| full_ltr | 0.356 (+0.019 [-0.077, +0.133]) | 0.327 (+0.000 [-0.115, +0.135]) | 0.369 (+0.043 [-0.051, +0.152]) |
| full_minus_graph | 0.280 (-0.056 [-0.120, -0.003])* | 0.269 (-0.058 [-0.135, +0.019]) | 0.280 (-0.046 [-0.105, +0.002]) |

**graph=train, history=none, LambdaMART with LLM train labels (`_llmtrain`, chosen on dev)** (n=64)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.414 | 0.312 | 0.404 |
| rrf_ce | 0.422 (+0.008 [+0.000, +0.018]) | 0.344 (+0.031 [+0.000, +0.078]) | 0.415 (+0.011 [-0.007, +0.028]) |
| full_ltr | 0.413 (-0.001 [-0.033, +0.031]) | 0.328 (+0.016 [-0.031, +0.062]) | 0.425 (+0.021 [-0.007, +0.053]) |
| full_minus_graph | 0.406 (-0.008 [-0.047, +0.024]) | 0.328 (+0.016 [-0.031, +0.062]) | 0.424 (+0.020 [-0.007, +0.053]) |

#### qrels = graded

**graph=train, history=none** (n=65)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.289 | 0.031 | 0.585 |
| rrf_graph | 0.289 (+0.000 [+0.000, +0.000]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.585 (+0.000 [-0.004, +0.005]) |
| rrf_ce | 0.295 (+0.005 [+0.001, +0.011]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.589 (+0.004 [-0.002, +0.011])* |
| rrf_ce_graph | 0.295 (+0.005 [+0.001, +0.011]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.590 (+0.004 [-0.003, +0.012])* |
| full_ltr | 0.286 (-0.003 [-0.026, +0.023]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.600 (+0.015 [-0.016, +0.047]) |
| full_minus_graph | 0.291 (+0.001 [-0.024, +0.029]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.598 (+0.013 [-0.015, +0.041]) |

**graph=crossfit, history=none** (n=65)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.289 | 0.031 | 0.585 |
| rrf_graph | 0.292 (+0.003 [-0.002, +0.012]) | 0.046 (+0.015 [+0.000, +0.046]) | 0.591 (+0.006 [-0.007, +0.024]) |
| rrf_ce | 0.295 (+0.005 [+0.001, +0.011]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.589 (+0.004 [-0.002, +0.011])* |
| rrf_ce_graph | 0.294 (+0.005 [-0.000, +0.011]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.592 (+0.007 [-0.005, +0.020]) |
| full_ltr | 0.274 (-0.015 [-0.045, +0.017]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.576 (-0.009 [-0.046, +0.030]) |
| full_minus_graph | 0.280 (-0.009 [-0.036, +0.020]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.582 (-0.003 [-0.041, +0.038]) |

**graph=train, history=first_gold** (n=65)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.275 | 0.046 | 0.558 |
| rrf_graph | 0.275 (+0.000 [+0.000, +0.000]) | 0.046 (+0.000 [+0.000, +0.000]) | 0.558 (+0.000 [-0.005, +0.005]) |
| rrf_ce | 0.283 (+0.008 [+0.001, +0.016])* | 0.046 (+0.000 [+0.000, +0.000]) | 0.562 (+0.004 [-0.003, +0.010])* |
| rrf_ce_graph | 0.283 (+0.008 [+0.001, +0.016])* | 0.046 (+0.000 [+0.000, +0.000]) | 0.562 (+0.004 [-0.004, +0.012]) |
| full_ltr | 0.260 (-0.015 [-0.046, +0.018]) | 0.046 (+0.000 [+0.000, +0.000]) | 0.502 (-0.056 [-0.103, -0.009])* |
| full_minus_graph | 0.276 (+0.001 [-0.031, +0.037]) | 0.046 (+0.000 [+0.000, +0.000]) | 0.517 (-0.040 [-0.083, +0.007])* |

**graph=crossfit, history=first_gold** (n=65)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.275 | 0.046 | 0.558 |
| rrf_graph | 0.278 (+0.003 [-0.003, +0.010]) | 0.046 (+0.000 [+0.000, +0.000]) | 0.554 (-0.004 [-0.023, +0.016]) |
| rrf_ce | 0.283 (+0.008 [+0.001, +0.016])* | 0.046 (+0.000 [+0.000, +0.000]) | 0.562 (+0.004 [-0.003, +0.010])* |
| rrf_ce_graph | 0.286 (+0.012 [+0.003, +0.021])* | 0.046 (+0.000 [+0.000, +0.000]) | 0.564 (+0.006 [-0.009, +0.024]) |
| full_ltr | 0.232 (-0.043 [-0.080, -0.005])* | 0.031 (-0.015 [-0.046, +0.000]) | 0.474 (-0.084 [-0.132, -0.035])* |
| full_minus_graph | 0.265 (-0.010 [-0.038, +0.021]) | 0.046 (+0.000 [+0.000, +0.000]) | 0.531 (-0.027 [-0.072, +0.022])* |

**graph=train, history=none, LambdaMART with LLM train labels (`_llmtrain`, chosen on dev)** (n=65)

| method | R@5 | AllFound@5 | nDCG@10 |
|---|---|---|---|
| rrf | 0.289 | 0.031 | 0.585 |
| rrf_ce | 0.295 (+0.005 [+0.001, +0.011]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.589 (+0.004 [-0.002, +0.011])* |
| full_ltr | 0.294 (+0.005 [-0.008, +0.017]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.618 (+0.033 [+0.008, +0.059])* |
| full_minus_graph | 0.296 (+0.007 [-0.007, +0.021]) | 0.031 (+0.000 [+0.000, +0.000]) | 0.616 (+0.031 [+0.007, +0.058])* |

## Agent runs on the LiveMCPBench test tasks (2026-11-30)

`scripts/run_agent.py` ran on the 64 labelled test tasks with simulated execution; "success" is the LLM judge's verdict (qwen3:4b-instruct). Each setting ran once. Outputs:
- trajectories: `data/agent_test/trajectories_{toolscout,static,all_compact}.jsonl`
- summary: `runs/real/agent/test/summary.md`

| setting | model (context) | success | all required tools offered | all required tools called | prompt tokens / task | latency / task |
|---|---|---|---|---|---|---|
| **toolscout** (top 5) | qwen3:4b-instruct (4k) | **15/64 (23.4%)** | 31.2% | 23.4% | **2,676** | **5.6 s** |
| static (top 5 dev tools) | qwen3:4b-instruct (4k) | 0/64 (0%) | 1.6% | 0% | 1,273 | 3.3 s |
| all 525 tools, `--compact` | qwen3-4b-instruct-32k (32k) | 3/64 (4.7%) | 100% | 32.8% | 94,635 | 115 s |

- ToolScout's top 5 gives the highest judged success: 23.4%, against 4.7% when the agent sees all 525 tools. It uses about 35 times fewer prompt tokens and is about 20 times faster.
- With all tools offered, the agent calls the full required set more often (32.8% vs 23.4%). The judge still rarely accepts those runs. The model also tends to call many tools from the right server, and the 4B judge is noisy (it flipped on a repeated trajectory during the smoke test). Read the success column as indicative, not precise.
- The static subset almost never contains the needed tools (1 task of 64), so it fails everywhere.
- **Errors (counted as failures):**
  - 5 static tasks: malformed tool-call JSON from the model (Ollama 500).
  - 1 task each in toolscout and static: the multi-turn conversation outgrew the 4k context.
  - 1 all-tools task: its request (44.7k tokens) exceeded the 32k context.
- The all-tools run stalled once when the laptop slept (at 55/64) and was finished with `--resume`. Each task is saved as soon as it ends, so no work was lost.

## Final system: no co-usage graph (2026-12-01)

The co-usage graph holds none of the 525 LiveMCPBench tools, and tested in isolation (rrf + graph) it scored exactly the same as rrf on test (nDCG@10 0.404). So the final system drops it:

- `config.USE_GRAPH` (env `TS_USE_GRAPH`, default off): the pipeline runs with no graph. Experiments still pass a graph explicitly for ablations.
- LambdaMART retrained on the 6 search + reranker features only: `python -m toolscout.ltr.train_lambdamart --reuse --no-graph --labels annotation` (annotation labels, unknown candidates weighted 0.3). Settings picked on dev: 15 leaves, lr 0.05, 100 trees. The previous model is kept as `models/real/lambdamart_with_graph.txt`.
- Demo: no co-usage checkbox and no next-tools panel.

Test, 64 LiveMCPBench tasks (annotation labels; `runs/real/feedback/test_nograph/`):

| Configuration | R@5 | AllFound@5 | nDCG@10 | MRR |
|---|---|---|---|---|
| rrf | 0.414 | 0.312 | 0.404 | 0.455 |
| rrf_ce | 0.422 | 0.344 | 0.415 | 0.485 |
| **full_ltr, no graph (final)** | 0.389 | 0.328 | 0.426 | 0.518 |
| full_minus_ce | 0.335 | 0.250 | 0.388 | 0.454 |

Final vs rrf: nDCG@10 +0.022 [-0.015, +0.058], R@5 -0.026 [-0.060, +0.002]; not significant. Dev (48): final 0.542 nDCG@10 vs rrf_ce 0.556.

Agent, 64 test tasks, final system's top 5 (`runs/real/agent/test_nograph/summary.md`): 23.4% judged success (15/64), all required tools offered in 32.8%, 2,732 prompt tokens and 8.2 s per task. All 525 tools: 4.7%; fixed top 5: 0%.
