WHISPER_MODEL = "large-v3-turbo"
WHISPER_FALLBACK_MODELS = ("large-v3", "medium")
WHISPER_COMPUTE_TYPES = ("float16", "int8")

SAMPLE_RATE = 16000
AUDIO_BLOCK_SECONDS = 0.25
TRANSCRIBE_SEGMENT_SECONDS = 1.5
TRANSCRIBER_AUDIO_QUEUE_MAXSIZE = 64
TRANSCRIBER_TEXT_QUEUE_MAXSIZE = 256

RESULTS_DIR = "results"

INTERPRETER_RULES = [
    {"trigger": "newline header", "match": "prefix", "handler": "header"},
    {"trigger": "end list", "match": "exact", "handler": "end_list"},
    {"trigger": "numbered list", "match": "exact", "handler": "numbered_list"},
    {"trigger": "bullet list", "match": "exact", "handler": "bullet_list"},
]

LLM_POLISH_ENABLED = False
LLM_QUEUE_MAXSIZE = 64
LLM_TRIGGER_CHUNKS = 8
LLM_TRIGGER_CHARS = 600
LLM_OUTPUT_TARGET = "secondary"  # "secondary" or "same"

LLM_PROVIDER = "ollama"  # currently: "ollama"
LLM_MODEL = "gemma3:270m-it-qat"
LLM_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
LLM_TIMEOUT_SECONDS = 45
