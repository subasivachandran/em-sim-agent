"""Small Ollama client. Only the explicit --llm mode uses this module."""

import os

import httpx


def chat(messages, tools=None):
    data = {
        "model": os.getenv("OLLAMA_MODEL", "qwen3:4b"),
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 500},
    }
    if tools:
        data["tools"] = tools
    try:
        # Fixed loopback endpoint. Never forward a prompt through an environment proxy.
        with httpx.Client(timeout=150, trust_env=False) as client:
            response = client.post("http://127.0.0.1:11434/api/chat", json=data)
            response.raise_for_status()
            return response.json()["message"]
    except (httpx.HTTPError, KeyError) as error:
        raise RuntimeError(
            "Check Ollama is running and the selected local model is installed. "
            "See the README for offline mode."
        ) from error
