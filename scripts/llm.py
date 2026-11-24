"""Shared LLM client for enrichment + judging. Talks to any OpenAI-compatible server (vLLM on HPC).

export LLM_BASE_URL=http://<gpu-node>:8000/v1  LLM_MODEL=Qwen/Qwen3-8B  LLM_API_KEY=EMPTY
"""
import os
import re
from openai import OpenAI

client = OpenAI(base_url=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
                api_key=os.environ.get("LLM_API_KEY", "EMPTY"))
MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen3-8B")


def chat(prompt, max_tokens=400, temperature=0.3):
    r = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens,
        temperature=temperature, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
