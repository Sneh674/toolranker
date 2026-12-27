# ToolScout

Search + recommendation engine that picks the right MCP tools for an agent task.
Full plan: `docs/toolscout-7day-build-plan.md` · step-by-step guide: `docs/toolscout-execution-guide.md`.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
make test                      # offline smoke tests on mock data
make index ltr ablation demo   # DATASET=mock by default; add DATASET=real once data/ is built
```

| Folder | Owner |
|---|---|
| `scripts/`, `toolscout/eval/` | Member A (data, evaluation) |
| `toolscout/retrieval/`, `toolscout/ltr/`, `toolscout/pipeline.py` | Member B (retrieval, ranking) |
| `toolscout/graph/`, `toolscout/serve/`, `toolscout/demo/` | Member C (graph, serving, demo) |
| `toolscout/schemas.py` | Everyone (frozen contract) |

Current results and status: [`SUMMARY.md`](SUMMARY.md).

## Quick start for team members (real data, about 10 minutes)

The repo already includes the enriched 2,008-tool catalog, the queries and the labels (`data/tools.jsonl`, `data/queries.jsonl`, `data/qrels.tsv`). You do **not** need to download LiveMCPBench or ToolBench, or to run the enrichment again. The models (bge-small, bge-reranker-base) download on the first run, about 1.2 GB.

**Windows (PowerShell), Python 3.11:**
```powershell
git clone https://github.com/dharaneepatel15/toolscout.git
cd toolscout
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# NVIDIA GPU: install CUDA torch first (pick the wheel for your driver). Without a GPU, skip this line.
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest -q                                   # 6 tests on mock data must pass
$env:TS_DATASET = 'real'
python -m toolscout.build_index             # co-usage graph + embedding cache -> artifacts/real/
python -m toolscout.ltr.train_lambdamart    # LambdaMART -> models/real/lambdamart.txt (a few minutes)
python -m toolscout.experiments --split dev
python -m toolscout.experiments --split test   # results -> runs/real/test/results.md
python -m toolscout.demo.app                # open http://127.0.0.1:7860
```

**macOS / Linux:** do the same steps with `python3.11 -m venv .venv && source .venv/bin/activate` and `export TS_DATASET=real`.

Notes:
- `artifacts/` and `models/` are not in git. Each member builds them with the two commands above.
- Windows has no `make`. The `python -m ...` commands above are the same as the Makefile targets.
- Only needed to rebuild the data from scratch (raw downloads, enrichment with a local Ollama model): see "How to reproduce" in `SUMMARY.md`.

## Team status and remaining steps (2026-11-24)

The core pipeline is complete on real data: 2,008 tools, test nDCG@10 0.437 for full LambdaMART against 0.404 for RRF. See `SUMMARY.md` for the numbers. The remaining work is mostly labelling, charts, demo scripting, slides and rehearsal. Do the quick start above first. All commands below assume the activated venv and `$env:TS_DATASET = 'real'`.

### Member A: data and evaluation

| Done | Remaining |
|---|---|
| Mock data; LiveMCPBench + ToolBench catalog (2,008 tools), splits; enrichment (Qwen3-4B, local); test labels from LiveMCPBench annotations (`scripts/lmb_qrels.py`); `stats.py`; metrics + eval harness; full test ablation with Wilcoxon tests | Hand-label 20 test tasks + kappa; latency table for each stage; 2 result charts in `slides/assets/`; slides 2–4 |

**Steps**
1. **Pool candidates and get LLM labels** (needs a local LLM; Ollama with `qwen3:4b-instruct` works):
    ```powershell
    $env:LLM_BASE_URL='http://localhost:11434/v1'; $env:LLM_MODEL='qwen3:4b-instruct'; $env:LLM_API_KEY='ollama'
    python -m toolscout.experiments --split test     # makes the .run files that pooling reads
    python scripts/judge.py pool --split test --runs bm25_enriched dense_enriched rrf rrf_ce --depth 20
    ```
2. **Make two labelling sheets.** Give one to A and one to another member. Each person fills `human_grade` (2 required, 1 useful, 0 not relevant) alone:
    ```powershell
    python scripts/judge.py sheet --split test --n 20 --out data/human_A.csv
    python scripts/judge.py sheet --split test --n 20 --out data/human_B.csv
    ```
3. **Compute agreement** and put both kappa values on the Data slide: `python scripts/judge.py kappa data/human_A.csv data/human_B.csv`.
4. **Do not run `judge.py merge` without a team decision.** It replaces the annotation-based test labels with LLM and human labels, and that changes every test number. If the team does merge, rerun `experiments --split test` and update `SUMMARY.md`.
5. **Latency table:** use the `ms/query` column of `runs/real/test/results.md` (bm25 ≈ 57 ms, rrf ≈ 56 ms, rrf_ce ≈ 287 ms, full_ltr ≈ 305 ms on an RTX 4050). B adds the CPU-only numbers (see B, step 3).
6. **Charts** (save both as PNG in `slides/assets/`):
    - nDCG@10 for each configuration: a bar chart from `runs/real/test/results.csv`.
    - Before vs after enrichment: `runs/real/before_enrichment/test_results.md` against `runs/real/test/results.md`.
7. **Slides 2–4:** use `runs/real/data_stats.md` and the Data section of `SUMMARY.md`. State the leakage rule: test tasks are never used in the graph or in LambdaMART training.

### Member B: retrieval and ranking

| Done | Remaining |
|---|---|
| BM25, dense (bge-small), RRF, cross-encoder (bge-reranker-base), feature pipeline, LambdaMART tuned on dev (best: 31 leaves, lr 0.05, 100 trees) | Feature-importance plot; pipeline diagram; CPU-only latency check (target < 1.5 s/query); slides 5–7 and 9; optional LLM reranker baseline |

**Steps**
1. **Train the model locally:** `python -m toolscout.ltr.train_lambdamart`. `models/` is git-ignored, so each member trains their own copy. If the team wants one shared model file, remove `models/` from `.gitignore` and commit `models/real/`.
2. **Feature-importance plot:** a horizontal bar chart from `runs/real/feature_importance.csv`. Save it as `slides/assets/feature_importance.png`. `rrf` and `ce` dominate, and `cf_hist` is 0.
3. **CPU-only latency check** (to match the presenting laptop):
    ```powershell
    $env:CUDA_VISIBLE_DEVICES=''
    python -m toolscout.experiments --split test --only rrf rrf_ce full_ltr
    ```
    Read `ms/query`. If `full_ltr` is over 1500 ms, lower `K_RERANK` in `toolscout/config.py` (20 → 10) and run again.
4. **Pipeline diagram** for slide 5: use the diagram in section 3 of `SUMMARY.md`.
5. **Slides 5–7, 9:** algorithm, resources, results (use A's charts), unfinished parts and the Dec 5 plan. Use the Next steps in `SUMMARY.md`.
6. **Optional** (only after the freeze, on a separate branch): an LLM listwise reranker baseline through the same `LLM_BASE_URL`.

### Member C: graph, serving and demo

| Done | Remaining |
|---|---|
| Co-usage graph (666 nodes, 479 edges), PageRank, item-CF, next-tool recommendations, Gradio demo with component toggles, MCP server code | Test the MCP server from an MCP client; score-breakdown bar chart in the demo; choose and test 3 scripted demo queries; 3-minute fallback video; demo slides |

Note: "next tools" come only from co-occurrence in the training queries. There are no agent trajectories, so there are no directed next-tool edges.

**Steps**
1. **Test the MCP server** (needs Node.js):
    ```powershell
    npx @modelcontextprotocol/inspector python -m toolscout.serve.mcp_server
    ```
    In Inspector, call `find_tools` with a real task and `describe_tool` with one of the returned IDs. Take a screenshot for the slides.
2. **Score-breakdown chart:** in `toolscout/demo/app.py`, add a `gr.BarPlot` under the ranked table. It shows the `breakdown` values of the top result. Run `pytest -q` after the change.
3. **Choose the 3 demo queries.** Find tasks where the full system clearly beats RRF:
    ```powershell
    python -c "import pandas as p; d=p.read_csv('runs/real/test/per_query.csv',index_col=0); d['gain']=d['full_ltr:nDCG@10']-d['rrf:nDCG@10']; print(d.sort_values('gain',ascending=False).head(10)[['rrf:nDCG@10','full_ltr:nDCG@10','gain']])"
    ```
    Look up the task text in `data/queries.jsonl` by `qid`. You need 3 queries: one where the cross-encoder fixes a look-alike tool, one with `history` that shows next tools, and one where a toggle changes the result. Test each one in the demo.
4. **Fallback video:** start `python -m toolscout.demo.app`, record the 3 queries (about 3 minutes) with the Windows Snipping Tool or OBS, and save the video outside git (shared drive).
5. **Offline check:** run the demo once with Wi-Fi turned off. The models must already be in the Hugging Face cache.

## Deploy a public demo (free Render service)

The Gradio app needs a Python web service, not a static-site host. This repo includes a Render Blueprint and a
small dependency set for a lightweight preview. It uses the mock catalog and TF-IDF retrieval, not the full
downloaded embedding/reranker models or live MCP servers.

1. Push this project to a **private GitHub repository** if you do not want its source and datasets to be public.
2. In Render, choose **New > Blueprint**, connect that repo, and deploy the `toolscout-demo` service from `render.yaml`.
   The site itself will be public at its `onrender.com` URL.
3. Render's free web service sleeps after 15 minutes without traffic; waking it can take about a minute. Free
   instances also have limited monthly hours, so this is suitable for a preview rather than production.

See [Render's free-service limits](https://render.com/docs/free) for current details.
