# ToolScout: status summary (2026-11-24)

The whole pipeline runs on real data. Across 2,008 tools, the full LambdaMART pipeline reaches **nDCG@10 = 0.437** on the 64 labelled LiveMCPBench test tasks. The RRF baseline reaches 0.404. LLM enrichment of the tool descriptions is the biggest single gain: it adds +0.12 nDCG@10 to RRF.

## 1. Setup (Windows laptop)

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop, 6 GB, driver 581.48 (CUDA 13.0) |
| Python | 3.11.9 in `.venv` |
| PyTorch | 2.11.0+cu128. Install it from `https://download.pytorch.org/whl/cu128` **before** `requirements.txt`, or pip installs the CPU build instead |
| Encoders | `BAAI/bge-small-en-v1.5` (dense), `BAAI/bge-reranker-base` (cross-encoder), both on `cuda:0` |
| Local LLM | Ollama 0.40 + `qwen3:4b-instruct` (Q4, 2.5 GB, runs entirely on the GPU) |

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
$env:TS_DATASET = 'real'      # or 'mock'
```

Windows has no `make`, so run the targets with `python -m ...` (see section 4).

## 2. Data

| Source | What we used | Size |
|---|---|---|
| LiveMCPBench ([icip-cas/LiveMCPBench](https://github.com/icip-cas/LiveMCPBench)) | `tools/LiveMCPTool/tools.json`, `annotated_data/all_annotations.json` | 525 tools (2 of 527 were duplicate IDs), 95 tasks |
| ToolBench, Hugging Face mirror `Adorg/ToolBench` | `instruction/G1_query.json`, `toolenv/tools/` | 1,483 sampled tools, 344 labelled queries |

The official ToolBench links (Google Drive, `data.zip`, Tsinghua Cloud) returned 404 on 2026-11-23, so we used the Hugging Face mirror. That mirror is not published by the ToolBench authors.

| Statistic | Value |
|---|---|
| Tools / servers | 2,008 / 377 |
| Queries | train 326 (ToolBench), dev 48 (30 LiveMCPBench + 18 ToolBench), test 65 (LiveMCPBench) |
| Labelled queries | 438. Test has 64, because one task's tools are not in the catalog |
| Relevant tools per query | mean 2.38, median 2, max 7 |
| Description length | 23.2 words raw, 106.9 words enriched |
| Co-usage graph (train only) | 666 nodes, 479 edges, 0 directed transitions (no trajectories) |
| LambdaMART training rows | 15,950 (319 train queries x ~50 candidates) |

**LiveMCPBench labels.** The benchmark lists the tools that each task uses. `scripts/lmb_qrels.py` (new) turns those lists into qrels, so the LLM judge is not needed:
- A tool name that matches exactly one catalog tool gets grade 2.
- A name that matches tools on several servers gets grade 1 for each match.
- 251 of the 256 annotated names matched a catalog tool.

**Enrichment.** `scripts/enrich.py` ran unchanged against Ollama on the laptop (`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen3:4b-instruct`). It took about 75 minutes for 2,008 tools at about 2.2 s per tool, with 0 failures. The plan used Qwen3-8B on HPC. The 4B model writes simpler, more repetitive requests, so 8B may add a little more.

## 3. Pipeline

```
task + history
  -> BM25 + dense (bge-small), on enriched text -> RRF -> top 50 candidates (+ up to 10 graph neighbours)
  -> cross-encoder (bge-reranker-base) on the top 20
  -> graph features (PageRank, item-CF on the history, co-usage with the top 1)
  -> LambdaMART (LightGBM lambdarank) over 9 features -> top k + "next tools"
served by the Gradio demo (toolscout/demo/app.py) and the MCP server (toolscout/serve/mcp_server.py)
```

Best LambdaMART setting, selected on dev: `num_leaves=31, learning_rate=0.05, n_estimators=100`, dev nDCG@10 0.552.

Feature importance (gain), from `runs/real/feature_importance.csv`:

| Feature | Gain |
|---|---|
| rrf | 21,952 |
| ce | 4,081 |
| dense | 1,790 |
| bm25 | 1,456 |
| dense_enriched | 1,326 |
| bm25_enriched | 1,108 |
| pagerank | 509 |
| cousage_top1 | 108 |
| cf_hist | 0 |

## 4. Results

Test: 64 LiveMCPBench tasks, 2,008-tool catalog. Each cell is the score before enrichment → after enrichment. `*` means p < 0.05 (Wilcoxon signed-rank test against `rrf`, within the same run).

| Method | R@10 | AllFound@5 | nDCG@10 | MRR |
|---|---|---|---|---|
| bm25_raw | 0.286 → 0.286 | 0.203 → 0.203 | 0.257 → 0.257 | 0.312 → 0.312 |
| bm25_enriched | 0.286 → 0.452 | 0.203 → 0.281 | 0.257 → 0.371 | 0.312 → 0.420 |
| dense_enriched | 0.305 → 0.401 | 0.156 → 0.250 | 0.265 → 0.363 | 0.336 → 0.437 |
| rrf | 0.326 → 0.486 | 0.203 → 0.312 | 0.285 → 0.404 | 0.356 → 0.455 |
| rrf_ce | 0.339 → 0.486 | 0.234 → 0.344 | 0.290 → 0.415 | 0.362 → 0.485 |
| rrf_ce_graph | 0.323 → 0.482 | 0.219 → 0.344 | 0.284 → 0.409 | 0.358 → 0.476 |
| **full_ltr** | 0.418* → **0.487** | 0.297* → 0.312 | 0.352* → **0.437** | 0.401 → **0.538*** |
| full_minus_ce | 0.342 → 0.448 | 0.172 → 0.266 | 0.249 → 0.411 | 0.291 → 0.517 |
| full_minus_graph | 0.378 → 0.479 | 0.266 → 0.297 | 0.328 → 0.414 | 0.381 → 0.489 |

Dev, after enrichment (48 queries): rrf 0.531, rrf_ce 0.556, full_ltr 0.552 nDCG@10.

Latency on the laptop is about 60 ms per query without the cross-encoder and about 290 ms with it.

**Findings**
1. Enrichment helps every text-based method. RRF goes from 0.285 to 0.404 nDCG@10 (+42%). BM25 goes from 0.257 to 0.371 (+44%).
2. Before enrichment, LambdaMART beat RRF significantly on nDCG@10. After enrichment it is still the best method, but its lead on nDCG@10 is no longer significant. Its MRR lead (0.538 against 0.455) is significant.
3. The cross-encoder matters inside LambdaMART. The graph adds a little (0.414 → 0.437 nDCG@10).
4. Mock-data results (30 tools) only show that the pipeline runs. Do not use them in the presentation.

Full tables:
- After enrichment: `runs/real/{dev,test}/results.md`
- Before enrichment: `runs/real/before_enrichment/`
- Dataset statistics: `runs/real/data_stats.md`

## 5. How to reproduce (real data)

```powershell
$env:TS_DATASET = 'real'
git clone --depth 1 https://github.com/icip-cas/LiveMCPBench.git data/raw/LiveMCPBench
python -c "from huggingface_hub import snapshot_download as s; s('Adorg/ToolBench', repo_type='dataset', local_dir='data/raw/ToolBench/data', allow_patterns=['instruction/G1_query.json','toolenv/tools/**'])"
python scripts/build_catalog.py --lmb-tools data/raw/LiveMCPBench/tools/LiveMCPTool/tools.json --lmb-tasks data/raw/LiveMCPBench/annotated_data/all_annotations.json --toolbench data/raw/ToolBench/data --target 2000
python scripts/lmb_qrels.py --ann data/raw/LiveMCPBench/annotated_data/all_annotations.json   # always after build_catalog
$env:LLM_BASE_URL='http://localhost:11434/v1'; $env:LLM_MODEL='qwen3:4b-instruct'; $env:LLM_API_KEY='ollama'
python scripts/enrich.py --workers 4          # resumable; ~75 min on an RTX 4050
python -m toolscout.build_index
python -m toolscout.ltr.train_lambdamart
python -m toolscout.experiments --split dev
python -m toolscout.experiments --split test
python -m toolscout.demo.app                  # http://127.0.0.1:7860
```

The `data/tools.jsonl`, `data/queries.jsonl` and `data/qrels.tsv` committed here already contain the enriched catalog and all labels. To reuse them, skip the download, `build_catalog`, `lmb_qrels` and `enrich` steps.

## 6. Next steps

- Optional: rerun enrichment with Qwen3-8B on HPC (`hpc/vllm_serve.slurm`) and compare with these 4B results.
- Look into why the cross-encoder adds little on its own (rrf 0.404 → rrf_ce 0.415).
- Add agent trajectories, so that the graph has directed "next tool" edges (it has 0 now).
- Hand-check about 20 test tasks to confirm the annotation-based labels, and report kappa as the plan asks.
- Fill in the real GitHub usernames in `.github/CODEOWNERS`.

## 7. Professor feedback changes (branch `prof-feedback`, 2026-11-28)

Details, commands and full dev tables: [`docs/feedback-changes.md`](docs/feedback-changes.md). New outputs are in `runs/real/feedback/`. The test split was not re-run.

- Labels now have three states: judged positive, judged 0, unknown. `data/qrels_graded.tsv` holds the annotation labels plus LLM grades, with grade 0 kept. Evaluation takes `--qrels annotation|graded`; annotation stays the default.
- LambdaMART is trained with sample weights: 1.0 for judged pairs, 0.3 for unknown candidates.
- The co-usage graph uses per-call trajectory outcomes. A cross-fitted graph (`--graph crossfit`) adds the LiveMCPBench task labels without leaking a query's own labels into its graph.
- Tables now lead with R@5 and AllFound@5, with paired bootstrap 95% CIs next to the Wilcoxon p-value. Each run writes a mixed table and a LiveMCPBench-only table.
- New ablations: `rrf_graph` and `--history first_gold`. Pagerank was removed from the hand-weighted linear score.
- `scripts/run_agent.py` runs a simulated agent with all, static and ToolScout tool sets. It was smoke-tested on 3 tasks.

Dev, LiveMCPBench only (n=30, annotation qrels), R@5 / AllFound@5 / nDCG@10:

| method | train graph | crossfit graph |
|---|---|---|
| rrf | 0.444 / 0.300 / 0.454 | 0.444 / 0.300 / 0.454 |
| rrf_graph | 0.444 / 0.300 / 0.454 | 0.456 / 0.300 / 0.459 |
| rrf_ce | 0.444 / 0.300 / 0.474 | 0.444 / 0.300 / 0.474 |
| rrf_ce_graph | 0.444 / 0.300 / 0.469 | 0.456 / 0.300 / 0.473 |
| full_ltr | 0.471 / 0.367 / 0.463 | 0.397 / 0.267 / 0.417 |
| full_minus_graph | 0.460 / 0.333 / 0.442 | 0.455 / 0.333 / 0.449 |

None of these differences from `rrf` is significant (Wilcoxon p ≥ 0.05). With `--history first_gold`, the graph matters most: with the cross-fitted graph, `full_minus_graph` reaches 0.317 R@5 on LiveMCPBench, against 0.396 for `full_ltr` and 0.410 for `rrf`.

Follow-up (see `docs/feedback-changes.md`, "Follow-up"):
- The LLM judge graded the top 10 train candidates (3,370 pairs). Retraining LambdaMART on these labels with weighting gives dev (mixed, n=48) R@5 0.570 and nDCG@10 0.567. This is the first significant gain over `rrf` (p = 0.03); on the LiveMCPBench subset alone the gain is not significant. Judged-only training collapses.
- 30 dev agent runs: ToolScout succeeds on 5/30 (LLM judge) and the static top-5 on 0/30.
- With compact schemas, the all-525-tools agent costs about 30 times more tokens per task than ToolScout.
- Test split (65 LiveMCPBench tasks; 64 have annotation labels):
  - Default LambdaMART: nDCG@10 0.450 against 0.404 for `rrf` (significant). Its R@5 is not better than `rrf`'s; `rrf_ce` has the best R@5 / AllFound@5 (0.422 / 0.344).
  - Agent on the 64 labelled test tasks, judged success: ToolScout top 5 23.4% (2.7k tokens, 5.6 s per task), all 525 tools 4.7% (94.6k tokens, 115 s), static top 5 0%.
