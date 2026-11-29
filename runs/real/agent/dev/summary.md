# Agent runs (simulated execution), split=dev, k=5, model=qwen3:4b-instruct, compact=False

| setting | n | success | required_offered | required_called | tools_offered | calls | call_ok | prompt_tokens | completion_tokens | latency_s | schema_tokens_est | context_exceeded | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toolscout | 30 | 0.167 | 0.367 | 0.233 | 5.000 | 2.700 | 1.000 | 3210.600 | 267.500 | 16.545 | 743.533 | 0.000 | 0 |
| static | 30 | 0.000 | 0.000 | 0.000 | 5.000 | 1.067 | 1.000 | 1666.067 | 192.500 | 5.704 | 712.000 | 0.000 | 0 |

success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context window; errors = tasks that failed with a server error (counted as failures).
