# Voice to Markdown POC

Minimal proof-of-concept for live macOS microphone input to Markdown.

## Architecture

- Process A (`transcriber.py`): microphone capture + Whisper transcription
- Process B (`interpreter.py`): chunk-by-chunk Markdown formatting + file append
- Process C (`llm_polisher.py`, optional): asynchronous Markdown polish from aggregated interpreter output

Runtime configuration is in `config.py`.

## Data Flow

```text
macOS microphone
    ↓
Process A: transcriber
    ↓ (small text chunks)
Queue1
    ↓
Process B: interpreter + writer
    ↓ append + flush
results/result-YYYYMMDD-HHMMSS.md

Interpreter aggregation buffer
    ↓ (every N chunks / chars, and on shutdown)
Queue2 (optional)
    ↓
Process C: llm polisher
    ↓ append + flush
results/result-YYYYMMDD-HHMMSS-polished.md
```

## State Handling

Interpreter state is owned only by Process B and persists across chunks:

- `in_list`
- `list_type`
- `list_index`

Interpreter only inspects each new chunk. No full transcript scan is done.

## Markdown Commands

- Headers:
  - `newline header apples` -> `# apples`
  - `newline header 3 apples` -> `### apples`
  - Supported levels: `1` to `5` (default `1`)
- Ordered list:
  - `numbered list` enters mode
  - `end list` exits mode
  - following chunks -> `1.`, `2.`, `3.`
- Unordered list:
  - `bullet list` enters mode
  - `end list` exits mode
  - following chunks -> `- item`

## LLM Polish (Optional)

Controlled by `config.py`:

- `LLM_POLISH_ENABLED`
- `LLM_MODEL` (default `gemma3:270m-it-qat`)
- `LLM_PROVIDER` (`ollama`)
- `LLM_TRIGGER_CHUNKS`
- `LLM_TRIGGER_CHARS`
- `LLM_OUTPUT_TARGET` (`secondary` or `same`)

Process C does not block transcription or interpreter.

## Performance Trade-offs

- Process A writes to Queue1 with `put_nowait`; transcription does not wait for interpreter.
- If Queue1 is full, text chunks are dropped.
- Process B writes and flushes each rendered chunk immediately.
- Queue2 is also non-blocking; LLM polish can lag or drop buffered payloads without affecting Process A or B.

## Known Limitations

- Trigger detection is phrase-based and sensitive to chunk boundaries.
- LLM polishing quality depends on local model/service availability.
- If Ollama is unavailable, optional polish falls back to raw markdown passthrough.

## How to Run

1. Install dependencies:

```bash
python3 -m pip install faster-whisper sounddevice numpy huggingface_hub
```

2. Start the pipeline:

```bash
python3 main.py
```

The program first prepares/downloads the Whisper model in the main process, and that output is shown in the terminal before worker processes start.

3. Run interpreter tests:

```bash
python3 test_pipeline.py
```
