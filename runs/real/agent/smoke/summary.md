# Agent runs (simulated execution), split=test, k=5, model=qwen3:4b-instruct

| setting | n | success | required_offered | required_called | tools_offered | calls | call_ok | prompt_tokens | completion_tokens | latency_s | schema_tokens_est | context_exceeded | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static | 3 | 0.000 | 0.000 | 0.000 | 5.000 | 2.000 | 1.000 | 2519.667 | 126.667 | 4.070 | 712.000 | 0.000 | 0 |
| toolscout | 3 | 0.333 | 0.333 | 0.333 | 5.000 | 3.000 | 1.000 | 3634.000 | 401.000 | 10.097 | 1151.000 | 0.000 | 0 |
| all | 3 | 0.000 | 1.000 | 0.000 | 525.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 71057.000 | 1.000 | 3 |

success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context window; errors = tasks that failed with a server error (counted as failures).
