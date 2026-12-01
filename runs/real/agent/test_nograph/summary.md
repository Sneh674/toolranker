# Agent runs (simulated execution), split=test, k=5 (model per setting: see the model column)

| setting | model | n | success | required_offered | required_called | tools_offered | calls | call_ok | prompt_tokens | completion_tokens | latency_s | schema_tokens_est | context_exceeded | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toolscout | qwen3:4b-instruct | 64 | 0.234 | 0.328 | 0.266 | 5.000 | 2.344 | 1.000 | 2731.984 | 236.047 | 8.249 | 690.781 | 0.016 | 1 |

success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context window; errors = tasks that failed with a server error (counted as failures).
