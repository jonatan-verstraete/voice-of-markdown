from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import os
import queue
import time

import config
from interpreter import run_interpreter
from llm_polisher import run_llm_polisher
from transcriber import install_model, run_transcriber


def _create_output_paths() -> tuple[str, str]:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base_path = os.path.join(config.RESULTS_DIR, f"result-{stamp}.md")

    if config.LLM_OUTPUT_TARGET == "same":
        polished_path = base_path
    else:
        polished_path = os.path.join(config.RESULTS_DIR, f"result-{stamp}-polished.md")

    return base_path, polished_path


def _queue_sentinel(target_queue: mp.Queue, value: object, retries: int = 40) -> None:
    for _ in range(retries):
        try:
            target_queue.put_nowait(value)
            return
        except queue.Full:
            time.sleep(0.05)


def main() -> None:
    output_path, polished_path = _create_output_paths()

    model_ref = install_model(config.WHISPER_MODEL)
    print("Whisper model preparation complete.", flush=True)

    text_queue: mp.Queue = mp.Queue(maxsize=config.TRANSCRIBER_TEXT_QUEUE_MAXSIZE)
    stop_event = mp.Event()

    polish_queue: mp.Queue | None = None
    polisher: mp.Process | None = None

    if config.LLM_POLISH_ENABLED:
        polish_queue = mp.Queue(maxsize=config.LLM_QUEUE_MAXSIZE)
        polisher = mp.Process(
            target=run_llm_polisher,
            kwargs={"input_queue": polish_queue, "output_path": polished_path},
            name="llm-polisher",
        )

    interpreter_kwargs = {"input_queue": text_queue, "output_path": output_path}
    if polish_queue is not None:
        interpreter_kwargs["polish_queue"] = polish_queue

    interpreter = mp.Process(
        target=run_interpreter,
        kwargs=interpreter_kwargs,
        name="interpreter",
    )
    transcriber = mp.Process(
        target=run_transcriber,
        kwargs={"output_queue": text_queue, "stop_event": stop_event, "model_ref": model_ref},
        name="transcriber",
    )

    if polisher is not None:
        polisher.start()
    interpreter.start()
    transcriber.start()

    print(f"Live markdown: {output_path}", flush=True)
    if config.LLM_POLISH_ENABLED:
        print(f"Polished markdown: {polished_path}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        while True:
            if not transcriber.is_alive():
                break
            if not interpreter.is_alive():
                break
            if polisher is not None and not polisher.is_alive():
                print("LLM polisher exited; transcription/interpreter continue.", flush=True)
                polisher = None
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        stop_event.set()

        transcriber.join(timeout=5)
        if transcriber.is_alive():
            transcriber.terminate()
            transcriber.join(timeout=1)

        _queue_sentinel(text_queue, None)

        interpreter.join(timeout=5)
        if interpreter.is_alive():
            interpreter.terminate()
            interpreter.join(timeout=1)

        if polish_queue is not None:
            _queue_sentinel(polish_queue, None)

        if polisher is not None:
            polisher.join(timeout=5)
            if polisher.is_alive():
                polisher.terminate()
                polisher.join(timeout=1)


if __name__ == "__main__":
    main()
