from __future__ import annotations

import queue
import sys
from multiprocessing import Event, Queue

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

import config


MODEL_REPO_IDS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "Systran/faster-whisper-large-v3-turbo",
}


def install_model(model_name: str) -> str:
    print(f"Preparing Whisper model '{model_name}'...", flush=True)
    repo_id = MODEL_REPO_IDS.get(model_name)
    if not repo_id:
        print("No explicit pre-download mapping for this model; loading will happen at runtime.", flush=True)
        return model_name

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"Could not import huggingface_hub ({exc}); using runtime model loading.", flush=True)
        return model_name

    try:
        model_path = snapshot_download(repo_id=repo_id)
    except Exception as exc:
        print(f"Model pre-download failed ({exc}); using runtime model loading.", flush=True)
        return model_name

    print(f"Model ready at: {model_path}", flush=True)
    return model_path


def _load_model(primary_ref: str) -> WhisperModel:
    candidates = [primary_ref, config.WHISPER_MODEL, *config.WHISPER_FALLBACK_MODELS]
    last_error: Exception | None = None

    for model_name in candidates:
        for compute_type in config.WHISPER_COMPUTE_TYPES:
            try:
                print(f"Loading Whisper model '{model_name}' with compute '{compute_type}'...", flush=True)
                return WhisperModel(model_name, device="auto", compute_type=compute_type)
            except Exception as exc:  # noqa: PERF203
                last_error = exc

    raise RuntimeError(f"Could not load a Whisper model: {last_error}")


def _emit_text(output_queue: Queue, text: str) -> None:
    clean = text.strip()
    if not clean:
        return

    print(f"[transcribed] {clean}", flush=True)
    try:
        output_queue.put_nowait(clean)
    except queue.Full:
        return


def run_transcriber(output_queue: Queue, stop_event: Event, model_ref: str) -> None:
    blocksize = max(1, int(config.SAMPLE_RATE * config.AUDIO_BLOCK_SECONDS))
    segment_samples = max(1, int(config.SAMPLE_RATE * config.TRANSCRIBE_SEGMENT_SECONDS))
    mic_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=config.TRANSCRIBER_AUDIO_QUEUE_MAXSIZE)

    model = _load_model(model_ref)

    def _audio_callback(indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
        del frames, time_info
        if status:
            print(f"audio callback warning: {status}", file=sys.stderr, flush=True)
        channel = indata[:, 0].copy()
        try:
            mic_queue.put_nowait(channel)
        except queue.Full:
            return

    audio_buffer: list[np.ndarray] = []
    buffered_samples = 0

    with sd.InputStream(
        samplerate=config.SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        callback=_audio_callback,
    ):
        while not stop_event.is_set():
            try:
                chunk = mic_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            audio_buffer.append(chunk)
            buffered_samples += len(chunk)
            if buffered_samples < segment_samples:
                continue

            audio = np.concatenate(audio_buffer, axis=0)
            audio_buffer = []
            buffered_samples = 0

            segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
            for segment in segments:
                _emit_text(output_queue, segment.text)

    if audio_buffer:
        audio = np.concatenate(audio_buffer, axis=0)
        segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
        for segment in segments:
            _emit_text(output_queue, segment.text)
