import numpy as np
from toolscout.retrieval.fusion import rrf, top_k

def test_rrf_prefers_agreement():
    a = np.array([3.0, 2.0, 1.0]); b = np.array([1.0, 3.0, 2.0])
    f = rrf([a, b], k_each=3)
    assert top_k(f, 1) == [1]      # item 1 is ranked 2nd and 1st -> best combined
