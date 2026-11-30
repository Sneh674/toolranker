# Agent runs (simulated execution), split=test, k=5 (model per setting: see the model column)

| setting | model | n | success | required_offered | required_called | tools_offered | calls | call_ok | prompt_tokens | completion_tokens | latency_s | schema_tokens_est | context_exceeded | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_compact | qwen3-4b-instruct-32k | 64 | 0.047 | 1.000 | 0.328 | 525.000 | 2.875 | 1.000 | 94635.078 | 183.047 | 115.035 | 31996.000 | 0.016 | 1 |
| static | qwen3:4b-instruct | 64 | 0.000 | 0.016 | 0.000 | 5.000 | 0.656 | 1.000 | 1273.188 | 171.188 | 3.333 | 712.000 | 0.016 | 5 |
| toolscout | qwen3:4b-instruct | 64 | 0.234 | 0.312 | 0.234 | 5.000 | 2.438 | 1.000 | 2676.141 | 255.984 | 5.604 | 696.859 | 0.016 | 1 |

success = LLM judge; required_offered/called = all grade-2 tools offered / called successfully; context_exceeded = share of tasks the server rejected because the tool schemas did not fit its context window; errors = tasks that failed with a server error (counted as failures).
