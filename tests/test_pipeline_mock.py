"""End-to-end smoke test on mock data (offline: TF-IDF encoder, no reranker)."""
import os
os.environ.setdefault("TS_DATASET", "mock"); os.environ.setdefault("TS_ENCODER", "tfidf")
os.environ.setdefault("TS_RERANKER", "none")
from toolscout.pipeline import ToolScout
from toolscout.graph.cousage import build


def test_contract_and_quality():
    ts = ToolScout(graph=build("train"), ltr=None)
    r = ts.find_tools("email the meeting notes to Priya", k=5)
    assert set(r) == {"results", "next_tools", "latency_ms"}
    ids = [x["tool_id"] for x in r["results"]]
    assert "gmail.send_email" in ids and len(ids) == 5
    assert {"bm25", "rrf", "pagerank"} <= set(r["results"][0]["breakdown"])


def test_toggle_changes_features():
    ts = ToolScout(graph=build("train"), ltr=None)
    r = ts.find_tools("send an email", k=3, disabled={"bm25"})
    assert all(x["breakdown"]["bm25"] == 0 for x in r["results"])
