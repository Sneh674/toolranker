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
