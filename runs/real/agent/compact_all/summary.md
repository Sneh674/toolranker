# Agent runs (simulated execution), split=test, k=5, model=qwen3-4b-instruct-32k, compact=True

| setting | n | success | required_offered | required_called | tools_offered | calls | call_ok | prompt_tokens | completion_tokens | latency_s | schema_tokens_est | context_exceeded | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 3 | 0.000 | 1.000 | 0.000 | 525.000 | 4.667 | 1.000 | 103127.000 | 237.000 | 168.053 | 31996.000 | 0.000 | 0 |

success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context window; errors = tasks that failed with a server error (counted as failures).
