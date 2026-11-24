"""Rebuild everything derived from data/: co-usage graph + embeddings cache. Run after data changes."""
import pickle
from . import config
from .graph.cousage import build


def main():
    g = build("train")
    pickle.dump(g, open(config.ART / "cousage.pkl", "wb"))
    print("[graph]", g.stats())
    from .pipeline import ToolScout       # warms BM25 + dense embedding cache
    ToolScout(reranker=None, ltr=None)


if __name__ == "__main__":
    main()
