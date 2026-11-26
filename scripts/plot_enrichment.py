"""Member A. Slide chart: test nDCG@10 before vs after enrichment, for each configuration.

python scripts/plot_enrichment.py      # -> slides/assets/enrichment_ndcg.png
Reads runs/real/before_enrichment/test_results.md and runs/real/test/results.md.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("runs/real")
OUT = Path("slides/assets/enrichment_ndcg.png")
CONFIGS = [("bm25_enriched", "BM25"), ("dense_enriched", "Dense"), ("rrf", "RRF"),
           ("rrf_ce", "RRF + cross-encoder"), ("full_ltr", "Full (LambdaMART)")]
METRIC = "nDCG@10"
BEFORE, AFTER = "#9c9c9c", "#257de0"          # muted context vs. reference palette slot 1
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def read_md(path):
    rows = [l.strip().strip("|").split("|") for l in path.read_text().splitlines() if l.startswith("|")]
    head = [h.strip() for h in rows[0]]
    return {r[0].strip(): {h: c.strip().rstrip("*") for h, c in zip(head, r)} for r in rows[2:]}


def main():
    before = read_md(RUNS / "before_enrichment" / "test_results.md")
    after = read_md(RUNS / "test" / "results.md")
    missing = [c for c, _ in CONFIGS if c not in before or c not in after]
    if missing:
        sys.exit(f"missing configs: {missing}")
    b = [float(before[c][METRIC]) for c, _ in CONFIGS]
    a = [float(after[c][METRIC]) for c, _ in CONFIGS]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    n, h = len(CONFIGS), 0.34
    ys = list(range(n))[::-1]
    for y, vb, va in zip(ys, b, a):
        ax.barh(y + h / 2 + 0.02, vb, h, color=BEFORE)
        ax.barh(y - h / 2 - 0.02, va, h, color=AFTER)
        ax.text(vb + 0.006, y + h / 2 + 0.02, f"{vb:.3f}", va="center", color=INK2, fontsize=9.5)
        ax.text(va + 0.006, y - h / 2 - 0.02, f"{va:.3f}  (+{(va - vb) / vb:.0%})", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(ys, [lbl for _, lbl in CONFIGS], color=INK)
    ax.set_xlim(0, 0.55)
    ax.set_xlabel(f"Test {METRIC} (64 LiveMCPBench tasks)", color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title("Enrichment raises every configuration", loc="left", color=INK, fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.02, "8 LLM-written example requests per tool (Qwen3-4B) added to the indexed text",
            transform=ax.transAxes, color=INK2, fontsize=10)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BEFORE), plt.Rectangle((0, 0), 1, 1, color=AFTER)],
              labels=["Before enrichment", "After enrichment"], loc="lower left", bbox_to_anchor=(-0.01, -0.28), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
