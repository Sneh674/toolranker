# ToolScout (Tool Router): 7-day build and presentation plan

**Window:** Day 1 = Sat Nov 21 → Day 7 = Fri Nov 27, 2026 (Central time). Thu Nov 26 is Thanksgiving, so it is planned as a light day.
**Presentation:** 8–10 min including a 3–4 min live demo (slots Nov 23, Nov 30, Dec 1, Dec 2). This plan assumes your slot is Nov 30 or later. **Final report:** Dec 5.
**Team:** Member A (Data and Evaluation), Member B (Retrieval and Ranking), Member C (Graph, Serving and Demo). Assign names to letters at the Day 1 kickoff.

---

## 1. What we are building (scope for 7 days)

Given a natural-language task (and optionally the tools already called), ToolScout returns the top-k tools from a catalog of ~2,000 MCP/API tools, with a score breakdown and "recommended next tools". It is exposed as an MCP tool `find_tools(task, history, k)` and shown in a Gradio demo.

| Tier | Components | Status at presentation |
|---|---|---|
| **Must-have (core)** | Catalog of LiveMCPBench + ToolBench tools; BM25; dense retrieval; RRF fusion; cross-encoder reranker; co-usage graph + PageRank; item-based CF next-tool recommender; LambdaMART over all features; evaluation table (Recall@k, nDCG@10, MRR, ablation, significance); Gradio demo with component toggles; MCP server | Done and demoed |
| **Strong add** | LLM document expansion (doc2query-style "enriched descriptions") | Done (it runs as a batch job, so it fits) |
| **Stretch (time-boxed)** | Agent side-by-side (all tools vs ToolScout), fine-tuned embeddings with hard negatives, LLM listwise reranker baseline | Attempt only after the Day 4 freeze; otherwise presented as "finishing before Dec 5" |
| **After presentation** | SASRec next-tool model, personalized PageRank, scaling curve, full agent evaluation | "Unfinished parts" slide, done by Dec 5 |

**Simplifications from the proposal, so we finish on time** (say this on the Resources slide):
- `bm25s` or `rank_bm25` in pure Python instead of Pyserini (no Java setup). Pyserini is optional later.
- An in-memory NumPy/FAISS index instead of Qdrant. 2,000 vectors fit in memory, and search is under 5 ms.
- The demo runs on a laptop CPU with precomputed embeddings (bge-small + bge-reranker-base over the top 20). No GPU or internet is needed during class.
- The GPU (TAMU HPC, vLLM + Qwen3) is used only offline for enrichment, the LLM judge, and the stretch agent runs.

---

## 2. Data plan (feeds the Data slide)

| Source | What we take | Use |
|---|---|---|
| **LiveMCPBench** (70 servers, 527 tools, 95 tasks) | Tool name, description, input schema, server; tasks | Catalog core; **test set** (real agent tasks) |
| **ToolBench / RapidAPI** | Sample of APIs to reach ≥2,000 tools total; G1/G2/G3 queries with their "relevant APIs" lists | Catalog scale-up; **training queries + labels**; **co-usage pairs** (APIs that are relevant to the same query) |
| **LLM-generated** (Qwen3 via vLLM) | 5–10 example tasks per tool (enrichment); relevance judgments for pooled candidates | Enriched descriptions; LiveMCPBench qrels |

**Labeling LiveMCPBench tasks (the annotation process):**
1. If the LiveMCPBench release has per-task tool annotations, use them directly and skip to step 4.
2. Otherwise use **pooling**: for each task, union the top 20 tools from BM25, dense and RRF (about 30–40 candidates).
3. The LLM judge labels each (task, tool) pair as 2 = required, 1 = useful, or 0 = not relevant.
4. Two members independently hand-label 20 tasks. Report **Cohen's kappa** for human vs human and human vs LLM, and correct the LLM labels where humans agree.

**Splits:** LiveMCPBench 95 tasks → 30 dev / 65 test (stratified by server category). ToolBench queries → train (most) / dev. **Test tasks never enter the co-usage graph or LambdaMART training.** This is the leakage rule. Say it on the slide.

**Stats to report:** number of tools and servers, average description length before and after enrichment, number of queries per split, relevant tools per query (distribution), graph nodes, edges and density, and annotation agreement.

---

## 3. Architecture and frozen interfaces (agree in the first hour of Day 1)

```
                       ┌─────────── offline (A) ───────────┐
LiveMCPBench + ToolBench → tools.jsonl → LLM enrichment → tools_enriched.jsonl
                         queries.jsonl / qrels.tsv (train/dev/test)

query, history ──► Stage 1 (B): BM25 top-100 ┐
                               Dense top-100 ┴─► RRF → top-50 candidates
                                   + graph candidates (C): CF neighbors of history
               ──► Stage 2 (B): cross-encoder on top-20/30
               ──► Signals (C): PageRank, item-CF score, co-usage with history
               ──► Stage 3 (B): LambdaMART over feature vector → top-k
               ──► Next tools (C): item-CF over (history + top-1)
               ──► find_tools JSON ──► MCP server (C) / Gradio demo (C) / eval harness (A)
```

### 3.1 Repository layout and ownership

The starter repo (`/mnt/project-files/toolscout-starter/`) is the authoritative layout: `data/` and `scripts/` sit at the repo root, and BM25 uses `rank_bm25`. See [toolscout-execution-guide.md](toolscout-execution-guide.md) §2.

```
toolscout/
  schemas.py            # ALL – frozen Day 1; changes need a quick message to the other two
  data/                 # A – tools*.jsonl, queries.jsonl, qrels.tsv, mock_*.jsonl
  scripts/build_catalog.py, enrich.py, judge.py, stats.py   # A
  eval/metrics.py, run_eval.py, significance.py             # A
  retrieval/bm25.py, dense.py, fusion.py, rerank.py         # B
  ltr/features.py, train_lambdamart.py                      # B
  graph/cousage.py, pagerank.py, itemcf.py, signals.py      # C
  pipeline.py           # B owns; C adds graph hooks
  serve/mcp_server.py   # C
  demo/app.py           # C
  runs/                 # everyone writes run files here
  slides/               # everyone
```
Each member works on their own branch and merges to `main` at least once a day after `pytest` passes. Nobody edits another member's folder without asking.

### 3.2 File contracts

- `tools.jsonl`: `{"tool_id": "gmail.send_email", "server": "gmail", "name": "send_email", "description": "...", "params": {...}, "source": "livemcpbench|toolbench", "enriched": "..."}`
- `queries.jsonl`: `{"qid": "lmb_017", "text": "...", "history": [], "split": "train|dev|test", "source": "..."}`
- `qrels.tsv` (TREC format): `qid  0  tool_id  grade`
- **Run file** (TREC format, the universal hand-off): `qid  Q0  tool_id  rank  score  method_name`
- `cousage_edges.csv`: `tool_a,tool_b,weight` (built from train split only)

### 3.3 Code contracts (`schemas.py`)

```python
@dataclass
class Candidate:
    tool_id: str
    features: dict[str, float]   # keys below; missing = 0.0
    final_score: float = 0.0

FEATURES = ["bm25", "dense", "rrf", "ce", "pagerank", "cf_hist", "cousage_top1", "bm25_enriched", "dense_enriched"]

class Retriever(Protocol):          # B
    def retrieve(self, query: str, k: int) -> list[tuple[str, float]]: ...

class GraphSignals(Protocol):       # C
    def score(self, candidates: list[str], history: list[str]) -> dict[str, dict[str, float]]: ...
    def next_tools(self, history: list[str], k: int) -> list[tuple[str, float]]: ...

def find_tools(task: str, history: list[str] = [], k: int = 5,
               disabled: set[str] = frozenset()) -> dict: ...
# returns {"results": [{"tool_id","name","description","final_score","breakdown":{feature: value}}],
#          "next_tools": [{"tool_id","score","reason"}], "latency_ms": float}
```

### 3.4 Mocks that remove blocking (all pushed by noon on Day 1)

| Who waits on what | Mock that unblocks them | Owner |
|---|---|---|
| B and C need data | `mock_tools.jsonl` (30 hand-written tools incl. email/contacts/calendar/file) + `mock_queries.jsonl` (10) + `mock_qrels.tsv` | A |
| C's demo needs the pipeline | `find_tools_mock()` returning fixed JSON in the exact contract format | C (from the contract) |
| B's LambdaMART needs graph features | `ZeroGraphSignals` returns 0.0 for all graph features; swapped for real on Day 3 | C |
| A's eval needs runs | Any run file works; A tests the harness on a hand-written run | A |
| Everyone needs the LLM | Enrichment fallback: tool name + description + param names (no LLM) so indexing proceeds; LLM output replaces it on Day 3 | A |

---

## 4. Member tracks (summary)

| | **Member A: Data and Evaluation** | **Member B: Retrieval and Ranking** | **Member C: Graph, Serving and Demo** |
|---|---|---|---|
| Builds | Catalog, splits, qrels, enrichment, eval harness, ablation, significance tests, stats and charts | BM25, dense, RRF, cross-encoder, feature pipeline, LambdaMART, latency | Co-usage graph, PageRank, item-CF, next-tool, MCP server, Gradio demo, fallback video, stretch agent demo |
| Produces | `data/*`, `runs/*_eval.csv`, results table | `pipeline.py`, `runs/*.run`, model file | `demo/app.py`, `serve/`, graph pickle |
| Presents (≈ 3 min each) | Function and motivation; Existing systems; Data | Implementation (core algorithm, resources); Results; Unfinished parts and Dec 5 plan | Live demo; closing |

---

## 5. Day-by-day plan

Daily routine: a **15-minute stand-up at the same time each day** (what's merged, what's next, any contract change), and merge to `main` before you sleep. Each day ends with an integration checkpoint, and if a checkpoint fails, the fallback column says what we do instead of waiting.

### Day 0: Fri Nov 20 (tonight, 20 min)
- Pick A/B/C. Create the GitHub repo and `requirements.txt` (already in the starter repo; Python 3.11: `rank_bm25`, `sentence-transformers`, `faiss-cpu`, `lightgbm`, `networkx`, `scipy`, `gradio`, `mcp`, `pandas`, `pytest`).
- Request TAMU HPC GPU time for Sat/Sun (enrichment + judge jobs).

### Day 1: Sat Nov 21 (contracts, mocks, raw data)
**All, first hour:** kickoff call. Freeze `schemas.py` and the file formats in §3. Create the repo skeleton.

| Member | Tasks | Done when |
|---|---|---|
| A | Push mock data by noon. Download LiveMCPBench, parse its 527 tools + 95 tasks into `tools.jsonl` / `queries.jsonl`. Start the ToolBench download and write the sampling script (choose categories that overlap LiveMCPBench: email, files, search, calendar, finance, maps…). Write `metrics.py` (Recall@k, nDCG@k, MRR) + `run_eval.py` with unit tests on a toy example. | `python -m toolscout.eval.run_eval runs/x.run data/mock_qrels.tsv` prints a table |
| B | `bm25.py` and `dense.py` (bge-small-en-v1.5, embeddings cached to `.npy`) on mock data; `fusion.py` (RRF, k=60). Write run files. | Mock run evaluated by A's harness |
| C | `find_tools_mock()`; Gradio skeleton: task box, history box, k slider, component checkboxes, results table with per-feature breakdown, "next tools" panel. `serve/mcp_server.py` with FastMCP exposing `find_tools` (mock). `ZeroGraphSignals`. | `python -m toolscout.demo.app` shows mock results; the MCP server lists `find_tools` in MCP Inspector |

**Checkpoint:** all three run on `main` with mocks.

### Day 2: Sun Nov 22 (real data end to end; minimum demo achieved)

| Member | Tasks | Done when |
|---|---|---|
| A | Final catalog: LiveMCPBench + ToolBench sample to ≥2,000 tools, dedupe and normalize IDs. ToolBench training queries + relevant-API labels, restricted to sampled tools. Splits. **Launch the enrichment job on HPC** (prompt: "list 8 concrete user tasks this tool solves"). Pooling + LLM judge for LiveMCPBench qrels (after B's first runs). `stats.py` → dataset numbers. | `data/` has the real catalog, train/dev queries and draft test qrels |
| B | BM25 + dense + RRF on the real catalog. First real numbers on dev. Cross-encoder (`BAAI/bge-reranker-base`) reranking top-30; measure CPU latency. Send BM25/dense top-20 per test task to A for pooling. | `runs/{bm25,dense,rrf,ce}.run` exist with dev metrics |
| C | `cousage.py`: graph from ToolBench train queries (tools relevant to the same query = an edge, weighted by count) + LiveMCPBench dev. `pagerank.py` (NetworkX, damping 0.85). `itemcf.py` (cosine over co-occurrence). Wire the demo to B's real `pipeline.py`. | Typing a real task in the demo returns real ranked tools |

**Checkpoint:** a real query gives real ranked tools in the UI. **This already meets the rubric's minimum demo requirement**, so everything after this improves quality rather than rescuing the demo.
**Fallback:** if ToolBench download/sampling is stuck by noon, continue with LiveMCPBench only (527 tools) and add ToolBench on Day 3. Nothing else changes.

### Day 3: Mon Nov 23 (enrichment, graph signals, LambdaMART v1)
(Nov 23 is a presentation day, so attend class and watch other teams' timing and demos.)

| Member | Tasks | Done when |
|---|---|---|
| A | Merge enriched descriptions into `tools_enriched.jsonl`. Hand-label 20 test tasks (A + one other member, about 1 hour each), compute kappa, finalize test qrels. Run the baseline table v1 (raw vs enriched for BM25 and dense). | Results table v1 committed; qrels final |
| B | `features.py`: feature vector per (query, candidate) for train/dev/test, using `GraphSignals` (zeros until C swaps in real). `train_lambdamart.py`: LightGBM `lambdarank`, tune `num_leaves`, `learning_rate`, `n_estimators` on dev. Add enriched-text features. | LambdaMART v1 run beats RRF on dev (or we know why not) |
| C | Real `GraphSignals` (PageRank, `cf_hist`, `cousage_top1`). `next_tools()`. Component toggles in `find_tools(disabled=...)`. Score-breakdown bar chart per result. Test the MCP server from an MCP client. | Toggling "reranker" or "graph" visibly changes rankings in the demo |

### Day 4: Tue Nov 24 (full pipeline, ablation, FEATURE FREEZE)

| Member | Tasks | Done when |
|---|---|---|
| A | Ablation on test (one component added at a time: BM25 → +dense (RRF) → +enrichment → +CE → +graph → LambdaMART). Wilcoxon signed-rank (per-query nDCG@10) vs RRF. Latency per stage. Charts. Help C pick demo queries where the full system clearly helps. | Final results table + 2 charts in `slides/assets/` |
| B | LambdaMART v2 with real graph features; feature-importance plot; latency tuning (CE only on top 20, cached embeddings, target < 1.5 s/query on a laptop CPU). Write the pipeline diagram for slides. | Final model file committed; `find_tools` < 1.5 s on CPU |
| C | Demo polish. Choose **3 scripted queries**: (1) the "email the meeting notes to Priya"-style task with a look-alike tool problem fixed by CE; (2) a query with `history` showing next-tool recommendations; (3) a query where turning off a component changes the result. Stretch, time-boxed to 4 h: agent side-by-side using pre-logged runs. | Demo runs all 3 scripted queries offline |

**End of Day 4: core feature freeze.** After this, only bug fixes go into the core. Stretch work happens on separate branches and is merged only if it's stable by Day 5 evening.

### Day 5: Wed Nov 25 (slides, fallback, first rehearsal)

| Member | Tasks |
|---|---|
| A | Slides 2–4 (motivation, existing systems, data). Final numbers into the results slide. |
| B | Slides 5–7 (core algorithm, resources, results), slide 9 (unfinished parts + Dec 5 plan). Stretch, time-boxed: LLM listwise reranker baseline or fine-tuned embeddings on dev. |
| C | Demo script with exact queries and talking points. `make demo` one-command launch with no internet. **Record a 3-min fallback video** of the full demo. Test on the presenting laptop and projector resolution. |

**Evening:** first full timed run-through together (target ≤ 9:30). Note every overrun.

### Day 6: Thu Nov 26 (Thanksgiving, light day)
- Each member rehearses their own part alone twice with a timer.
- One 45-minute call: second full run-through, fix slide issues found on Day 5.
- No new features.

### Day 7: Fri Nov 27 (dress rehearsal and freeze)
- Two full dress rehearsals, including one where the live demo "fails" and C switches to the video in under 15 seconds.
- Tag `v1.0-presentation`. Put slides (PDF + PPTX), the fallback video and screenshots in a shared drive and on a USB stick.
- Pre-flight checklist (below) done.

### After Day 7 → Dec 5 report
Run the stretch items not done (SASRec, personalized PageRank, scaling curve, agent side-by-side on all 65 test tasks), then write the report from the slides + results tables. Split: A writes Data + Evaluation, B writes Method, C writes Demo/System + agent results.

---

## 6. Presentation mapped to the rubric (8–10 min; target ≤ 9:30)

| # | Slide | Rubric item (weight) | Content | Built by (day) | Presenter | Time |
|---|---|---|---|---|---|---|
| 1 | Title | — | ToolScout, names | A (D5) | A | 0:10 |
| 2 | What ToolScout does and why | **Function and motivation (1%)** | Agents face thousands of MCP tools → wasted tokens, wrong tools. LiveMCPBench: retrieval errors ≈ half of failures, most models 30–50% success. One-line function: task → top-5 tools + next tools. Who benefits. | A (D5) | A | 1:00 |
| 3 | Existing systems | **Existing systems and limits (1%)** | Built-in tool search in commercial agents (closed, similarity only, no public eval); LiveMCPBench's retrieval baseline agent; ToolLLM's API retriever (dense only); Gorilla (retrieval-aware API calls). Gap: no co-usage/sequence signals, no learned ranking, no open ablation. | A (D5) | A | 0:50 |
| 4 | Data | **Data (1%)** | Stats table (tools, servers, queries per split, relevant tools/query), before/after enrichment example, annotation process (pooling + LLM judge + human check, kappa), leakage rule. | A (D2–D5) | A | 1:00 |
| 5 | Core algorithm | **Implementation (2%)** | Pipeline diagram (§3), what each stage adds, LambdaMART features, worked example "email the meeting notes to Priya". | B (D4–D5) | B | 1:30 |
| 6 | Resources used | **Implementation (2%)** | LiveMCPBench, ToolBench, bge-small / bge-reranker, bm25s, FAISS, LightGBM, NetworkX, MCP SDK, Gradio, Qwen3 + vLLM on TAMU HPC. | B (D5) | B | 0:20 |
| 7 | Results | Implementation (supports) | Ablation table (Recall@5, nDCG@10, MRR, latency) + significance; feature-importance chart. | A numbers, B slide (D4–D5) | B | 0:40 |
| 8 | **Live demo** | **Live demo (3%)** | Query 1: type task → ranked tools + score breakdown (meets the minimum requirement in the first 30 s). Query 2: turn off reranker/graph → ranking changes. Query 3: add history → next-tool recommendations. Optional: agent side-by-side replay; MCP server call. | C (D2–D5) | C | 3:10 |
| 9 | Unfinished parts → Dec 5 | **Implementation: unfinished parts (red bullet)** | For each unfinished item: what it is, how we will do it, by when (e.g., "SASRec on logged trajectories via RecBole, Dec 1"; "agent side-by-side on all 65 test tasks with Qwen3 on HPC, Dec 3"). | B (D5) | B | 0:30 |
| 10 | Summary | — | 3 takeaways + one headline number. | C (D5) | C | 0:15 |
| | | **Time (1%)** | Total ≈ 9:25 with hand-offs; buffer to the 10:00 limit. Cut slide 6 to 10 s if over. | All (D5–D7) | | |

**Demo rules:** the first query must show the minimum requirement (sample input → ranked output) within 30 seconds. Use pre-tested queries only. Keep the app already running and the browser tab open before you start. If anything hangs for more than 10 seconds, switch to the video without apologizing at length.

---

## 7. Dependency and no-blocking map

| If this is late... | Who would be blocked | What they do instead |
|---|---|---|
| Real catalog (A) | B, C | Keep working on `mock_tools.jsonl`; swap the file path when ready |
| LLM enrichment (A) | B | Index the non-LLM fallback text; add enriched features when ready |
| Test qrels (A) | Everyone's numbers | Use dev qrels (ToolBench) for tuning; test numbers on Day 4 |
| Graph signals (C) | B's LambdaMART | Train with `ZeroGraphSignals`, retrain in 10 minutes once real |
| LambdaMART (B) | C's demo, A's table | Pipeline falls back to RRF + CE ordering (a config flag) |
| HPC/GPU access | Enrichment, judge, agent | Run a small model (Qwen3-4B/8B) locally or on Colab; the agent demo becomes a slide with pre-logged runs |
| Live demo machine | Demo | Fallback video + screenshots in the slides |

---

## 8. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| ToolBench data is large or awkward to download | Medium | Sample only the needed categories; fallback to LiveMCPBench-only catalog (still 527 tools) |
| LambdaMART doesn't beat RRF + CE on 65 test tasks | Medium | Report honestly with the significance test; show feature importance; train on more ToolBench queries; it's still a valid finding |
| LLM judge labels are noisy | Medium | Human check on 20 tasks with kappa; use graded labels; report it on the Data slide |
| Agent side-by-side doesn't run in time | High | Already stretch; present as an unfinished part with a Dec 5 plan |
| Demo is slow on a laptop | Low | Precompute embeddings, CE on top 20 only, warm up the models before the talk |
| Thanksgiving availability | Medium | All core work is done by Day 4; Day 6 needs only one 45-min call |

---

## 9. Pre-flight checklist (Day 7 and presentation day)
- [ ] `make demo` launches offline on the presenting laptop in < 30 s; models warmed up
- [ ] 3 scripted queries tested that morning; outputs match the slide screenshots
- [ ] Fallback video opens in one click; slides as PDF and PPTX on laptop + USB + cloud
- [ ] Timed run-through ≤ 9:30
- [ ] Each presenter knows their hand-off line
- [ ] Results numbers in slides match `runs/final_eval.csv` at tag `v1.0-presentation`
