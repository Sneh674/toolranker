"""Member C. Gradio demo: task -> ranked tools with score breakdown, component toggles, next tools.

python -m toolscout.demo.app           (then open http://127.0.0.1:7860; TS_DEMO_PORT changes the port)
TS_MOCK_API=1 python -m toolscout.demo.app   # UI against the fixed mock response
"""
import inspect
import os
import gradio as gr
import pandas as pd
from ..schemas import COMPONENTS

MOCK = {"results": [{"tool_id": "gmail.send_email", "name": "send_email", "server": "gmail",
                     "description": "Send an email message.", "final_score": 2.1,
                     "breakdown": {"bm25": 7.2, "dense": 0.71, "rrf": 0.033, "ce": 5.1, "pagerank": 1.4, "cf_hist": 0.0}}],
        "next_tools": [{"tool_id": "contacts.contacts_lookup", "score": 0.8, "reason": "often used with gmail.send_email"}],
        "latency_ms": 12.0}

# Pre-tested demo tasks (held-out LiveMCPBench test tasks); kept for reference, not shown in the UI
EXAMPLES = [
    ["Get deepwiki for vercel/ai and convert its structure to mindmap", "", 5],
    ["What files are in my /root/music folder?", "", 5],
    ["Extract the key points of this TED talk in https://www.youtube.com/watch?v=arj7oStGLkU, organize them "
     "into a mind map, and tell me what the main content of the lecture is.", "", 5],
]

# Plain-language names for the components the demo can switch off (values stay the pipeline's names)
LABELS = {"bm25": "Keyword search (BM25)", "dense": "Semantic search (dense)", "enrich": "LLM-enriched tool text",
          "ce": "Cross-encoder rerank", "graph": "Co-usage graph", "ltr": "Learned ranker (LambdaMART)"}
SHOWN = [c for c in COMPONENTS if c != "graph"]      # the co-usage graph is not part of the final system
CHOICES = [(LABELS.get(c, c), c) for c in SHOWN]

CSS = """
.gradio-container {max-width: 1400px !important; margin: auto; font-size: 18px;}
#title h1 {font-size: 2.4rem; margin-bottom: 0;}
#title p {font-size: 1.15rem; color: #5a5f6e; margin-top: 4px;}
#task textarea {font-size: 1.2rem !important;}
#status {font-size: 1.05rem;}
#ranked table, #breakdown table {font-size: 1.0rem;}
footer {display: none !important;}
"""

STYLE = {"theme": gr.themes.Soft(primary_hue="indigo", text_size="lg"), "css": CSS}
if {"theme", "css"}.issubset(inspect.signature(gr.Blocks.launch).parameters):
    BLOCKS_STYLE, LAUNCH_STYLE = {}, STYLE
else:
    BLOCKS_STYLE, LAUNCH_STYLE = STYLE, {}


# signal columns shown next to the final score (the features LambdaMART combines)
SIGNALS = {"bm25": "BM25", "bm25_enriched": "BM25 (enriched)", "dense": "Dense", "dense_enriched": "Dense (enriched)",
           "rrf": "RRF", "ce": "Cross-encoder"}


def short(text, n=140):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def run(task, k, components, history=""):
    disabled = set(COMPONENTS) - set(components)
    hist = [h.strip() for h in history.split(",") if h.strip()]
    if not task.strip():
        return pd.DataFrame(), "Type a task first."
    if os.environ.get("TS_MOCK_API"):
        r = MOCK
    else:
        from ..pipeline import find_tools
        r = find_tools(task, hist, int(k), disabled)
    # one table: the ranked tools with the final score and every signal score that fed it
    ranked = pd.DataFrame([{"#": i + 1, "Tool": x["tool_id"], "What it does": short(x["description"], 90),
                            "Final score": round(x["final_score"], 3),
                            **{SIGNALS[f]: round(x["breakdown"].get(f, 0.0), 3) for f in SIGNALS}}
                           for i, x in enumerate(r["results"])])
    off = ", ".join(LABELS.get(c, c) for c in sorted(set(SHOWN) - set(components))) or "none"
    status = f"**{len(ranked)} tools** from the catalog in **{r['latency_ms']:.0f} ms** · switched off: {off}"
    return ranked, status


with gr.Blocks(title="ToolScout", **BLOCKS_STYLE) as demo:
    gr.Markdown("# ToolScout\nFind the right tools for an AI agent's task, from a large catalog of MCP tools and APIs.",
                elem_id="title")
    if os.environ.get("TS_DEMO_MODE") == "lightweight":
        gr.Markdown("Hosted preview: searches a small sample catalog with TF-IDF; it does not connect to live MCP servers.")
    with gr.Row(equal_height=True):
        task = gr.Textbox(label="Task", value="", lines=2, scale=5, elem_id="task",
                          placeholder="Describe what the agent should do…")
        with gr.Column(scale=2, min_width=280):
            k = gr.Slider(1, 20, value=5, step=1, label="How many tools to return (k)")
    btn = gr.Button("Find tools", variant="primary", size="lg")
    with gr.Accordion("Pipeline components (untick to switch one off and compare)", open=True):
        comps = gr.CheckboxGroup(CHOICES, value=SHOWN, show_label=False)
    status = gr.Markdown(elem_id="status")
    gr.Markdown("### Ranked tools and their scores")
    table = gr.Dataframe(wrap=True, interactive=False, elem_id="ranked")
    outs = [table, status]
    for trig in (btn.click, task.submit, comps.change):
        trig(run, [task, k, comps], outs)

if __name__ == "__main__":
    if not os.environ.get("TS_MOCK_API"):
        from ..pipeline import get_toolscout
        get_toolscout()            # load models before the first click (warm-up)
    demo.launch(server_name=os.environ.get("TS_DEMO_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", os.environ.get("TS_DEMO_PORT", 7860))),
                **LAUNCH_STYLE)
