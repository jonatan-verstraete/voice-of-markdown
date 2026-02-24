from __future__ import annotations

import queue
import time
from multiprocessing import Queue

import config


def create_state() -> dict[str, object]:
    return {"in_list": False, "list_type": None, "list_index": 1}


def process_chunk(state: dict[str, object], chunk: str) -> str:
    text = chunk.strip()
    if not text:
        return ""

    lowered = text.lower()
    for rule in config.INTERPRETER_RULES:
        if _matches(lowered, rule):
            return _dispatch_rule(state, text, rule)

    if state["in_list"]:
        return _render_list_item(state, text)

    return f"{text}\n"


def _matches(lowered_text: str, rule: dict[str, str]) -> bool:
    trigger = rule["trigger"]
    if rule["match"] == "exact":
        return lowered_text == trigger
    if rule["match"] == "prefix":
        return lowered_text.startswith(trigger)
    return False


def _dispatch_rule(state: dict[str, object], text: str, rule: dict[str, str]) -> str:
    handler = rule["handler"]
    if handler == "header":
        return _handle_header(text, rule)
    if handler == "end_list":
        return _handle_end_list(state)
    if handler == "numbered_list":
        return _handle_numbered_list(state)
    if handler == "bullet_list":
        return _handle_bullet_list(state)
    return ""


def _handle_header(text: str, rule: dict[str, str]) -> str:
    trigger = rule["trigger"]
    body = text[len(trigger) :].strip()
    if not body:
        return ""

    tokens = body.split()
    level = 1
    if tokens and tokens[0].isdigit():
        candidate = int(tokens[0])
        if 1 <= candidate <= 5:
            level = candidate
            tokens = tokens[1:]

    content = " ".join(tokens).strip()
    if not content:
        return ""
    return f"{'#' * level} {content}\n"


def _handle_end_list(state: dict[str, object]) -> str:
    state["in_list"] = False
    state["list_type"] = None
    state["list_index"] = 1
    return ""


def _handle_numbered_list(state: dict[str, object]) -> str:
    state["in_list"] = True
    state["list_type"] = "ordered"
    state["list_index"] = 1
    return ""


def _handle_bullet_list(state: dict[str, object]) -> str:
    state["in_list"] = True
    state["list_type"] = "unordered"
    state["list_index"] = 1
    return ""


def _render_list_item(state: dict[str, object], text: str) -> str:
    if state["list_type"] == "ordered":
        line = f"{state['list_index']}. {text}\n"
        state["list_index"] = int(state["list_index"]) + 1
        return line
    if state["list_type"] == "unordered":
        return f"- {text}\n"
    return f"{text}\n"


def _flush_polish_buffer(buffer: list[str], polish_queue: Queue | None) -> None:
    if not polish_queue or not buffer:
        return
    payload = "".join(buffer)
    try:
        polish_queue.put_nowait(payload)
    except queue.Full:
        print("llm polish queue full; dropping buffered markdown", flush=True)


def _signal_polisher_stop(polish_queue: Queue | None) -> None:
    if not polish_queue:
        return
    for _ in range(40):
        try:
            polish_queue.put_nowait(None)
            return
        except queue.Full:
            time.sleep(0.05)


def run_interpreter(input_queue: Queue, output_path: str, polish_queue: Queue | None = None) -> None:
    state = create_state()
    polish_buffer: list[str] = []
    polish_chars = 0
    polish_chunks = 0

    with open(output_path, "a", encoding="utf-8") as handle:
        while True:
            chunk = input_queue.get()
            if chunk is None:
                break

            rendered = process_chunk(state, str(chunk))
            if not rendered:
                continue

            handle.write(rendered)
            handle.flush()

            if not polish_queue:
                continue
            if not config.LLM_POLISH_ENABLED:
                continue

            polish_buffer.append(rendered)
            polish_chars += len(rendered)
            polish_chunks += 1

            if polish_chars >= config.LLM_TRIGGER_CHARS or polish_chunks >= config.LLM_TRIGGER_CHUNKS:
                _flush_polish_buffer(polish_buffer, polish_queue)
                polish_buffer = []
                polish_chars = 0
                polish_chunks = 0

    if polish_queue and config.LLM_POLISH_ENABLED and polish_buffer:
        _flush_polish_buffer(polish_buffer, polish_queue)
    _signal_polisher_stop(polish_queue if config.LLM_POLISH_ENABLED else None)
