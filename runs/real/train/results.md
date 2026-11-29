# train: graph=train, history=none, qrels=annotation

## all queries (n=326)

| method | n | R@5 | ΔR@5 [95% CI] | AllFound@5 | ΔAllFound@5 [95% CI] | nDCG@10 | ΔnDCG@10 [95% CI] | R@10 | MRR | ms/query |
|---|---|---|---|---|---|---|---|---|---|---|
| rrf | 326 | 0.762 |  | 0.592 |  | 0.766 |  | 0.868 | 0.820 | 157.7 |
| rrf_ce | 326 | 0.798* | +0.036 [+0.020, +0.054] | 0.656* | +0.064 [+0.037, +0.095] | 0.791* | +0.026 [+0.015, +0.037] | 0.878* | 0.842 | 1711.1 |

* = p < 0.05, Wilcoxon signed-rank vs rrf. Δ = mean per-query difference vs rrf, 95% CI from a paired bootstrap over queries (1000 resamples, seed 0).
