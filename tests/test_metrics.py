from toolscout.eval.metrics import recall_at_k, ndcg_at_k, mrr, all_found_at_k

REL = {"a": 2, "b": 1}

def test_recall():
    assert recall_at_k(["a", "x", "b"], REL, 2) == 0.5
    assert recall_at_k(["a", "x", "b"], REL, 3) == 1.0

def test_ndcg_perfect():
    assert abs(ndcg_at_k(["a", "b"], REL, 10) - 1.0) < 1e-9
    assert ndcg_at_k(["b", "a"], REL, 10) < 1.0

def test_mrr_and_allfound():
    assert mrr(["x", "b"], REL) == 0.5
    assert all_found_at_k(["b", "x"], REL, 5) == 0.0   # required tool "a" missing
