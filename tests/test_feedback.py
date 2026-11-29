"""Labels with three states, trajectory outcomes, cross-fitted graphs, bootstrap CIs (mock data, offline)."""
import os
os.environ.setdefault("TS_DATASET", "mock"); os.environ.setdefault("TS_ENCODER", "tfidf")
os.environ.setdefault("TS_RERANKER", "none")
import numpy as np
from toolscout import config
from toolscout.io import merge_judgments, first_gold, load_qrels
from toolscout.graph.cousage import build, usable_calls, trajectory_judgments, GraphProvider, fold_of
from toolscout.eval.run_eval import bootstrap_ci, evaluate
from toolscout.eval.metrics import METRICS


def test_merge_keeps_zeros_and_annotation_wins():
    ann = {"q": {"a": 2}}
    llm = {"q": {"a": 0, "b": 0, "c": 1}, "r": {"x": 0}}
    m = merge_judgments(ann, llm)
    assert m["q"] == {"a": 2, "b": 0, "c": 1}           # annotation wins, LLM fills, zeros kept
    assert m["r"] == {"x": 0} and "y" not in m["r"]      # judged 0 vs unknown (absent)


def test_first_gold_deterministic():
    assert first_gold({"b": 2, "a": 2, "c": 1}) == "a"
    assert first_gold({"z": 2, "a": 1}) == "z"
    assert first_gold({"a": 0}) is None


def test_usable_calls():
    assert usable_calls({"success": True, "calls": ["a", "b"]}) == ["a", "b"]
    assert usable_calls({"success": False, "calls": ["a", "b"]}) == []
    assert usable_calls({"success": False, "calls": ["a", "b"], "call_ok": [True, False]}) == ["a"]


def test_graph_uses_ok_calls_of_failed_runs():
    trajs = [{"qid": "m10", "success": False, "calls": ["x.ok", "x.bad"], "call_ok": [True, False]},
             {"qid": "m12", "success": False, "calls": ["y.failed_run"]},
             {"qid": "m07", "success": True, "calls": ["z.a", "z.b"]}]
    g = build("train", qrels={}, trajectories=trajs)
    assert g.freq["x.ok"] == 1 and "x.bad" not in g.freq and "y.failed_run" not in g.freq
    assert g.trans[("z.a", "z.b")] == 1


def test_mock_trajectories_follow_outcomes():
    g = build("train")
    # m10's chart call failed, but generate_chart is still in m10's qrels; its read_range call worked
    assert g.freq["sheets.read_range"] >= 2
    assert ("sheets.read_range", "images.generate_chart") not in g.trans
    assert g.freq["maps.geocode"] == 1                   # failed m12 run adds nothing beyond qrels


def test_trajectory_judgments_only_positives():
    j = trajectory_judgments([{"qid": "q", "success": False, "calls": ["a", "b"], "call_ok": [True, False]},
                              {"qid": "r", "success": False, "calls": ["c"]}])
    assert j == {"q": {"a": 2}}                          # failed call and failed run stay unknown


def test_graph_provider_out_of_fold():
    gp = GraphProvider("train")
    qrels = load_qrels(config.QRELS)
    full = gp.full()
    for q in gp.pool:
        g = gp.graph_for(q)
        for t, gr in qrels[q].items():
            if gr > 0:                                   # the query's own label is not in its graph
                assert g.freq.get(t, 0) <= full.freq[t] - 1
    assert gp.graph_for("not_in_pool") is full
    assert fold_of("abc") == fold_of("abc")


def test_feature_table_judged_column():
    from toolscout.pipeline import ToolScout
    from toolscout.ltr.features import feature_table
    ts = ToolScout(graph=build("train"), ltr=None)
    judg = {"m04": {"calendar.create_event": 2, "gmail.send_email": 0}}
    df = feature_table(ts, "dev", GraphProvider("train"), judgments=judg)
    assert {"judged", "label"} <= set(df.columns) and set(df.qid) == {"m04"}
    row = df[df.tool_id == "gmail.send_email"]
    if len(row):
        assert int(row.judged.iloc[0]) == 1 and int(row.label.iloc[0]) == 0   # judged negative
    unk = df[~df.tool_id.isin(judg["m04"])]
    assert (unk.judged == 0).all() and (unk.label == 0).all()


def test_feature_table_first_gold_history():
    from toolscout.pipeline import ToolScout
    from toolscout.ltr.features import feature_table
    ts = ToolScout(graph=build("train"), ltr=None)
    df = feature_table(ts, "dev", GraphProvider("train"), history="first_gold")
    assert "calendar.create_event" not in set(df[df.qid == "m04"].tool_id)   # history tool removed


def test_bootstrap_ci_and_metric_order():
    d = np.array([0.1, 0.2, 0.0, 0.3, 0.1])
    lo, hi = bootstrap_ci(d)
    assert lo <= d.mean() <= hi and (lo, hi) == bootstrap_ci(d)      # fixed seed
    assert list(METRICS)[:3] == ["R@5", "AllFound@5", "nDCG@10"]


def test_evaluate_with_runs_and_source():
    qrels = {"m04": {"calendar.create_event": 2}, "m05": {"finance.currency_convert": 2, "x": 0}}
    runs = {"rrf": {"m04": ["calendar.create_event"], "m05": ["y"]},
            "other": {"m04": ["calendar.create_event"], "m05": ["finance.currency_convert"]}}
    df, _ = evaluate(split="dev", baseline="rrf", runs=runs, qrels=qrels)
    o = df.set_index("method").loc["other"]
    assert o["R@5"] == 1.0 and o["R@5_d"] == 0.5 and o["R@5_lo"] <= 0.5 <= o["R@5_hi"]
    df2, _ = evaluate(split="dev", baseline="rrf", runs=runs, qrels=qrels, source="livemcpbench")
    assert df2.n.iloc[0] == 0                            # no LiveMCPBench queries in mock


def test_run_agent_schemas():
    import sys
    sys.path.insert(0, "scripts")
    from run_agent import schemas
    from toolscout.io import load_tools
    sch, back = schemas(load_tools(config.TOOLS)[:3])
    assert len(sch) == 3 and all(set(back) >= {s["function"]["name"]} for s in sch)
    assert all("." not in s["function"]["name"] for s in sch)
