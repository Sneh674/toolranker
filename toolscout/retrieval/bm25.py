"""Member B. BM25 over tool text (rank_bm25; Pyserini is an optional swap-in later)."""
import numpy as np
from rank_bm25 import BM25Okapi
from .text import tokenize


class BM25:
    def __init__(self, texts: list[str], k1=1.2, b=0.75):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts], k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
