"""Member B. Reciprocal Rank Fusion."""
import numpy as np
from .. import config


def top_k(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


def rrf(score_lists: list[np.ndarray], k_each=config.K_FIRST, k_rrf=config.RRF_K) -> np.ndarray:
    """score_lists: full score vectors from each retriever. Returns an RRF score per tool."""
    n = len(score_lists[0])
    out = np.zeros(n, dtype=np.float32)
    for s in score_lists:
        for rank, i in enumerate(top_k(s, k_each), 1):
            if s[i] > 0 or len(score_lists) == 1:
                out[i] += 1.0 / (k_rrf + rank)
    return out
