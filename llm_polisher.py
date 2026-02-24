from __future__ import annotations

import json
from multiprocessing import Queue
from urllib import error, request

import config


def _build_prompt(markdown_chunk: str) -> str:
    return (
        "Polish this markdown while preserving structure and meaning. "
        "Fix capitalization, spacing, punctuation, and simple numbering issues. "
        "Do not add commentary.\n\n"
        f"{markdown_chunk}"
    )


def _call_ollama(markdown_chunk: str) -> str:
    payload = {
        "model": config.LLM_MODEL,
        "prompt": _build_prompt(markdown_chunk),
        "stream": False,
        "options": {"temperature": 0.1},
    }
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        config.LLM_OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=config.LLM_TIMEOUT_SECONDS) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data.get("response", "").strip()


def polish_markdown(markdown_chunk: str, ollama_enabled: bool) -> tuple[str, bool]:
    if not ollama_enabled:
        return markdown_chunk, False
    try:
        polished = _call_ollama(markdown_chunk)
        return polished or markdown_chunk, True
    except (error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"llm polish unavailable, falling back to raw markdown: {exc}", flush=True)
        return markdown_chunk, False


def run_llm_polisher(input_queue: Queue, output_path: str) -> None:
    ollama_enabled = config.LLM_PROVIDER == "ollama"
    with open(output_path, "a", encoding="utf-8") as handle:
        while True:
            payload = input_queue.get()
            if payload is None:
                break

            polished, ollama_enabled = polish_markdown(str(payload), ollama_enabled)
            if not polished:
                continue
            if not polished.endswith("\n"):
                polished += "\n"
            handle.write(polished)
            handle.flush()
