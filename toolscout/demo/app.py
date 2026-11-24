"""Member C. Gradio demo: task -> ranked tools with score breakdown, component toggles, next tools.

python -m toolscout.demo.app           (then open http://127.0.0.1:7860)
TS_MOCK_API=1 python -m toolscout.demo.app   # Day 1: UI against the fixed mock response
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

EXAMPLES = [  # replace with the 3 pre-tested demo queries on Day 4
    ["email the meeting notes to Priya", "", 5],
    ["save the text of this pdf to a file", "pdf.pdf_to_text", 5],
    ["convert 250 USD to EUR and add it to my expense sheet", "", 5],
]


def run(task, history, k, components):
    disabled = set(COMPONENTS) - set(components)
    hist = [h.strip() for h in history.split(",") if h.strip()]
    if os.environ.get("TS_MOCK_API"):
        r = MOCK
    else:
        from ..pipeline import find_tools
        r = find_tools(task, hist, int(k), disabled)
    rows = [{"rank": i + 1, "tool": x["tool_id"], "description": x["description"],
             "final": x["final_score"], **{f: round(v, 3) for f, v in x["breakdown"].items() if v}}
            for i, x in enumerate(r["results"])]
    nxt = pd.DataFrame(r["next_tools"]) if r["next_tools"] else pd.DataFrame({"info": ["(no co-usage signal)"]})
    return pd.DataFrame(rows), nxt, f"{len(rows)} tools in {r['latency_ms']} ms · disabled: {sorted(disabled) or 'none'}"


with gr.Blocks(title="ToolScout") as demo:
    gr.Markdown("# ToolScout: find the right tools for an agent task")
    with gr.Row():
        task = gr.Textbox(label="Task", value=EXAMPLES[0][0], scale=4)
        hist = gr.Textbox(label="Tools already called (comma-separated)", scale=2)
        k = gr.Slider(1, 20, value=5, step=1, label="k")
    comps = gr.CheckboxGroup(COMPONENTS, value=COMPONENTS, label="Components (untick to switch off)")
    btn = gr.Button("Find tools", variant="primary")
    status = gr.Markdown()
    gr.Markdown("### Ranked tools (score breakdown)")
    table = gr.Dataframe(wrap=True)
    gr.Markdown("### Recommended next tools (co-usage graph)")
    nxt = gr.Dataframe()
    gr.Examples(EXAMPLES, [task, hist, k])
    for trig in (btn.click, task.submit, comps.change):
        trig(run, [task, hist, k, comps], [table, nxt, status])

if __name__ == "__main__":
    if not os.environ.get("TS_MOCK_API"):
        from ..pipeline import get_toolscout
        get_toolscout()            # load models before the first click (warm-up)
    demo.launch(server_name="127.0.0.1", server_port=7860)
