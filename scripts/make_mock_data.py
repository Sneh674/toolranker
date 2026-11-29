"""Member A, Day 1 morning: hand-written mock data so B and C can start immediately."""
import json, sys
sys.path.insert(0, ".")
from toolscout.io import write_jsonl, write_qrels

T = [  # (server, name, description, params, enriched)
 ("gmail", "send_email", "Send an email message to one or more recipients.", ["to", "subject", "body"], "email my notes to a colleague; mail the report to the team"),
 ("gmail", "search_email", "Search messages in the mailbox.", ["query"], "find the email from my manager; look up last invoice mail"),
 ("outlook", "send_mail", "Send a mail using an Outlook account.", ["recipient", "subject", "content"], "send an outlook email"),
 ("smtp", "smtp_send", "Low-level SMTP message delivery.", ["host", "from", "to", "data"], "deliver raw smtp message via server"),
 ("contacts", "contacts_lookup", "Find a person's contact details such as email and phone.", ["name"], "get Priya's email address; phone number of a coworker"),
 ("slack", "send_message", "Post a message to a Slack channel or user.", ["channel", "text"], "message the team on slack; notify a coworker"),
 ("calendar", "create_event", "Create a calendar event with attendees.", ["title", "start", "end", "attendees"], "schedule a meeting; book a call on Friday"),
 ("calendar", "list_events", "List upcoming calendar events.", ["start", "end"], "what meetings do I have tomorrow"),
 ("notes", "get_note", "Read a note from the notes app.", ["title"], "open my meeting notes; read the notes from standup"),
 ("notes", "create_note", "Create a new note.", ["title", "content"], "write down meeting minutes; save a note"),
 ("filesystem", "read_file", "Read the contents of a file on disk.", ["path"], "open a local document; load a csv file"),
 ("filesystem", "write_file", "Write text to a file on disk.", ["path", "content"], "save results to disk; store output in a file"),
 ("filesystem", "list_directory", "List files in a directory.", ["path"], "what files are in my downloads folder"),
 ("pdf", "pdf_to_text", "Extract text from a PDF document.", ["path"], "read a pdf paper; get text from an invoice pdf"),
 ("web", "web_search", "Search the web for pages matching a query.", ["query"], "google something; find recent news about a topic"),
 ("web", "fetch_url", "Download the content of a web page.", ["url"], "read a web page; get html of a url"),
 ("weather", "get_forecast", "Get the weather forecast for a location.", ["city", "days"], "will it rain tomorrow in Austin"),
 ("maps", "geocode", "Convert an address into coordinates.", ["address"], "latitude longitude of an address"),
 ("maps", "directions", "Get driving or walking directions between places.", ["origin", "destination", "mode"], "how do I get to the airport"),
 ("finance", "stock_quote", "Get the latest stock price for a ticker.", ["symbol"], "what is Apple stock price"),
 ("finance", "currency_convert", "Convert an amount between currencies.", ["amount", "from", "to"], "convert 100 dollars to euros"),
 ("github", "create_issue", "Open an issue in a GitHub repository.", ["repo", "title", "body"], "report a bug on github"),
 ("github", "search_code", "Search code across GitHub repositories.", ["query"], "find where a function is defined on github"),
 ("sheets", "append_row", "Append a row to a spreadsheet.", ["sheet_id", "values"], "add an expense to my spreadsheet"),
 ("sheets", "read_range", "Read cells from a spreadsheet.", ["sheet_id", "range"], "get the totals from my budget sheet"),
 ("translate", "translate_text", "Translate text into another language.", ["text", "target_lang"], "translate this paragraph to Spanish"),
 ("python", "run_code", "Execute a Python snippet and return its output.", ["code"], "compute a statistic; run a script"),
 ("images", "generate_chart", "Render a chart image from data.", ["data", "type"], "plot sales by month"),
 ("todo", "add_task", "Add an item to the to-do list.", ["title", "due"], "remind me to call mom"),
 ("news", "top_headlines", "Get top news headlines for a category.", ["category"], "latest tech news"),
]
tools = [dict(tool_id=f"{s}.{n}", server=s, name=n, description=d, params={p: "string" for p in ps},
              source="mock", enriched=e) for s, n, d, ps, e in T]
Q = [  # (qid, text, history, split, {tool: grade})
 ("m01", "email the meeting notes to Priya", [], "test", {"notes.get_note": 2, "contacts.contacts_lookup": 2, "gmail.send_email": 2}),
 ("m02", "what's the weather in Austin this weekend", [], "test", {"weather.get_forecast": 2}),
 ("m03", "save the text of this pdf to a file", ["pdf.pdf_to_text"], "test", {"filesystem.write_file": 2, "pdf.pdf_to_text": 1}),
 ("m04", "schedule a meeting with Sam and send him an invite email", [], "dev", {"calendar.create_event": 2, "contacts.contacts_lookup": 1, "gmail.send_email": 1}),
 ("m05", "convert 250 USD to EUR and add it to my expense sheet", [], "dev", {"finance.currency_convert": 2, "sheets.append_row": 2}),
 ("m06", "find news about AI and post a summary to slack", [], "dev", {"news.top_headlines": 2, "web.web_search": 1, "slack.send_message": 2}),
 ("m07", "mail the quarterly report to my manager", [], "train", {"contacts.contacts_lookup": 1, "gmail.send_email": 2, "filesystem.read_file": 1}),
 ("m08", "look up Raj's email and send him the slides", [], "train", {"contacts.contacts_lookup": 2, "gmail.send_email": 2}),
 ("m09", "read my standup notes and post them in slack", [], "train", {"notes.get_note": 2, "slack.send_message": 2}),
 ("m10", "plot my budget spreadsheet totals", [], "train", {"sheets.read_range": 2, "images.generate_chart": 2}),
 ("m11", "download a web page and save it to disk", [], "train", {"web.fetch_url": 2, "filesystem.write_file": 2}),
 ("m12", "how do I drive to 500 Main St", [], "train", {"maps.geocode": 1, "maps.directions": 2}),
 ("m13", "extract text from the invoice pdf and translate it to Spanish", [], "train", {"pdf.pdf_to_text": 2, "translate.translate_text": 2}),
 ("m14", "search github for the bug and open an issue", [], "train", {"github.search_code": 1, "github.create_issue": 2}),
]
queries = [dict(qid=q, text=t, history=h, split=s, source="mock") for q, t, h, s, _ in Q]
qrels = {q: g for q, _, _, _, g in Q}
# mock agent trajectories (ordered tool calls) for next-tool signals. call_ok = per-call outcome:
# m10 failed as a task, but its read_range call worked, so read_range still enters the graph;
# m12 failed with no per-call outcomes, so it adds nothing (and nothing becomes a negative).
traj = [
 {"qid": "m07", "success": True, "calls": ["filesystem.read_file", "contacts.contacts_lookup", "gmail.send_email"]},
 {"qid": "m08", "success": True, "calls": ["contacts.contacts_lookup", "gmail.send_email"]},
 {"qid": "m09", "success": True, "calls": ["notes.get_note", "slack.send_message"]},
 {"qid": "m11", "success": True, "calls": ["web.fetch_url", "filesystem.write_file"]},
 {"qid": "m13", "success": True, "calls": ["pdf.pdf_to_text", "translate.translate_text"]},
 {"qid": "m10", "success": False, "calls": ["sheets.read_range", "images.generate_chart"], "call_ok": [True, False]},
 {"qid": "m12", "success": False, "calls": ["maps.geocode"]},
]
write_jsonl(tools, "data/mock_tools.jsonl")
write_jsonl(queries, "data/mock_queries.jsonl")
write_qrels(qrels, "data/mock_qrels.tsv")
write_jsonl(traj, "data/mock_trajectories.jsonl")
print(len(tools), "tools,", len(queries), "queries")
