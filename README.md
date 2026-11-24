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
