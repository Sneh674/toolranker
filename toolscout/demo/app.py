"""Member C. Gradio demo: task -> ranked tools with score breakdown, component toggles, next tools.

python -m toolscout.demo.app           (then open http://127.0.0.1:7860; TS_DEMO_PORT changes the port)
TS_MOCK_API=1 python -m toolscout.demo.app   # UI against the fixed mock response
"""
import os
import gradio as gr
import pandas as pd
from ..schemas import COMPONENTS

MOCK = {"results": [{"tool_id": "gmail.send_email", "name": "send_email", "server": "gmail",
                     "description": "Send an email message.", "final_score": 2.1,
                     "breakdown": {"bm25": 7.2, "dense": 0.71, "rrf": 0.033, "ce": 5.1, "pagerank": 1.4, "cf_hist": 0.0}}],
        "next_tools": [{"tool_id": "contacts.contacts_lookup", "score": 0.8, "reason": "often used with gmail.send_email"}],
        "latency_ms": 12.0}

# Pre-tested demo tasks (held-out LiveMCPBench test tasks; the right tools land in the top 5)
EXAMPLES = [
    ["Get deepwiki for vercel/ai and convert its structure to mindmap", "", 5],
    ["What files are in my /root/music folder?", "", 5],
    ["Extract the key points of this TED talk in https://www.youtube.com/watch?v=arj7oStGLkU, organize them "
     "into a mind map, and tell me what the main content of the lecture is.", "", 5],
]

# Plain-language names for the components the demo can switch off (values stay the pipeline's names)
LABELS = {"bm25": "Keyword search (BM25)", "dense": "Semantic search (dense)", "enrich": "LLM-enriched tool text",
          "ce": "Cross-encoder rerank", "graph": "Co-usage graph", "ltr": "Learned ranker (LambdaMART)"}
CHOICES = [(LABELS.get(c, c), c) for c in COMPONENTS]

CSS = """
.gradio-container {max-width: 1400px !important; margin: auto; font-size: 18px;}
#title h1 {font-size: 2.4rem; margin-bottom: 0;}
#title p {font-size: 1.15rem; color: #5a5f6e; margin-top: 4px;}
#task textarea {font-size: 1.2rem !important;}
#status {font-size: 1.05rem;}
#ranked table, #breakdown table {font-size: 1.0rem;}
"""


def short(text, n=140):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def run(task, history, k, components):
    disabled = set(COMPONENTS) - set(components)
    hist = [h.strip() for h in history.split(",") if h.strip()]
    if not task.strip():
        empty = pd.DataFrame()
        return empty, empty, "Type a task first.", gr.update(visible=False), "Type a task to see suggestions."
    if os.environ.get("TS_MOCK_API"):
        r = MOCK
    else:
        from ..pipeline import find_tools
        r = find_tools(task, hist, int(k), disabled)
    ranked = pd.DataFrame([{"#": i + 1, "Tool": x["tool_id"], "Server": x["server"],
                            "What it does": short(x["description"]), "Score": round(x["final_score"], 3)}
                           for i, x in enumerate(r["results"])])
    breakdown = pd.DataFrame([{"#": i + 1, "Tool": x["tool_id"],
                               **{f: round(v, 3) for f, v in x["breakdown"].items() if v}}
                              for i, x in enumerate(r["results"])]).fillna(0)
    off = ", ".join(LABELS.get(c, c) for c in sorted(disabled)) or "none"
    status = f"**{len(ranked)} tools** from the catalog in **{r['latency_ms']:.0f} ms** · switched off: {off}"
    if r["next_tools"]:
        nxt = pd.DataFrame([{"Tool": n["tool_id"], "Score": n["score"], "Why": n["reason"]} for n in r["next_tools"]])
        return ranked, breakdown, status, gr.update(value=nxt, visible=True), ""
    note = ("No next-tool suggestion for this task: suggestions come from tools that were used together "
            "in logged runs, and this task's tools have little such history yet.")
    return ranked, breakdown, status, gr.update(visible=False), note


with gr.Blocks(title="ToolScout") as demo:
    gr.Markdown("# ToolScout\nFind the right tools for an AI agent's task, from a large catalog of MCP tools and APIs.",
                elem_id="title")
    with gr.Row(equal_height=True):
        task = gr.Textbox(label="Task", value=EXAMPLES[0][0], lines=2, scale=5, elem_id="task",
                          placeholder="Describe what the agent should do…")
        with gr.Column(scale=2, min_width=280):
            hist = gr.Textbox(label="Tools already called (optional, comma-separated)")
            k = gr.Slider(1, 20, value=5, step=1, label="How many tools to return (k)")
    btn = gr.Button("Find tools", variant="primary", size="lg")
    gr.Examples(EXAMPLES, [task, hist, k], label="Demo tasks (click to load)")
    with gr.Accordion("Pipeline components (untick to switch one off and compare)", open=True):
        comps = gr.CheckboxGroup(CHOICES, value=COMPONENTS, show_label=False)
    status = gr.Markdown(elem_id="status")
    gr.Markdown("### Ranked tools")
    table = gr.Dataframe(wrap=True, interactive=False, elem_id="ranked")
    with gr.Accordion("Score breakdown per signal", open=False):
        breakdown = gr.Dataframe(wrap=True, interactive=False, elem_id="breakdown")
    gr.Markdown("### Tools usually needed next")
    nxt = gr.Dataframe(interactive=False, visible=False)
    nxt_note = gr.Markdown()
    outs = [table, breakdown, status, nxt, nxt_note]
    for trig in (btn.click, task.submit, comps.change):
        trig(run, [task, hist, k, comps], outs)

if __name__ == "__main__":
    if not os.environ.get("TS_MOCK_API"):
        from ..pipeline import get_toolscout
        get_toolscout()            # load models before the first click (warm-up)
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("TS_DEMO_PORT", 7860)),
                theme=gr.themes.Soft(primary_hue="indigo", text_size="lg"), css=CSS)
