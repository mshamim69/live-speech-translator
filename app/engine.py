#!/usr/bin/env python3
"""English translation from a mono 16-bit 16 kHz PCM WAV.

Pipeline:
    Tk UI process
      -> Python-side Silero VAD capture/segmentation process
      -> bounded multiprocessing queue
      -> one synchronous whisper-server translation process

Design goals:
    * Silero, not RMS, decides speech regions.
    * No detected speech event is dropped because it is short.
    * Nearby Silero regions are merged only across a small gap.
    * Original PCM is preserved; no destructive noise suppression is applied.
    * Each separated utterance is sent as an independent Whisper request so a
      successful first utterance cannot hide a later short utterance.
    * Whisper non-speech tokens are suppressed with -sns.
    * Blank results are retried once with wider source padding.
    * Queues stay bounded and inference remains ordered and synchronous.

Required packages:
    python3 -m pip install --user "silero-vad[onnx-cpu]"
"""

from __future__ import annotations
from app.logging_utils import log_debug, log_error, log_info, log_warning, summary_log
from app.models import AudioItem, BatchRegion, ControlMessage, SummaryEntry, VadRegion

from array import array
from io import BytesIO
import json
import logging
import multiprocessing as mp
import os
import queue
import re
import signal
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, cast
import wave

import requests
import threading

from app.engine_constants import (
    APP_ROOT,
    BUILD_ROOT,
    AUDIO_FILE,
    AUDIO_QUEUE_SIZE,
    DEFAULT_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SUMMARY_PROMPT,
    WHISPER_HOST,
    WHISPER_PORT,
    WHISPER_GPU_BUILD_DIR,
    WHISPER_CPU_BUILD_DIR,
)

WHISPER_CPP_ROOT = f"{BUILD_ROOT}/whisper.cpp"
WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    f"{WHISPER_CPP_ROOT}/models/{DEFAULT_MODEL}",
)
WHISPER_BASE_URL = f"http://{WHISPER_HOST}:{WHISPER_PORT}"
WHISPER_INFERENCE_URL = f"{WHISPER_BASE_URL}/inference"
WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "4"))
WHISPER_START_TIMEOUT = float(os.getenv("WHISPER_START_TIMEOUT", "90"))
WHISPER_REQUEST_TIMEOUT = float(os.getenv("WHISPER_REQUEST_TIMEOUT", "120"))
WHISPER_SHUTDOWN_TIMEOUT = float(os.getenv("WHISPER_SHUTDOWN_TIMEOUT", "15"))
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "1"))
WHISPER_BEST_OF = int(os.getenv("WHISPER_BEST_OF", "1"))
WHISPER_MAX_CONTEXT = int(os.getenv("WHISPER_MAX_CONTEXT", "-1"))
WHISPER_FLASH_ATTENTION = os.getenv(
    "WHISPER_FLASH_ATTENTION", "1"
).lower() in {"1", "true", "yes", "on"}
WHISPER_NO_FALLBACK = os.getenv(
    "WHISPER_NO_FALLBACK", "1"
).lower() in {"1", "true", "yes", "on"}
WHISPER_SUPPRESS_NST = os.getenv(
    "WHISPER_SUPPRESS_NST", "0"
).lower() in {"1", "true", "yes", "on"}
HTTP_RETRIES = max(0, int(os.getenv("HTTP_RETRIES", "1")))
BLANK_RETRY_ENABLED = os.getenv(
    "BLANK_RETRY_ENABLED", "0"
).lower() in {"1", "true", "yes", "on"}
BLANK_RETRY_PADDING_MS = int(os.getenv("BLANK_RETRY_PADDING_MS", "800"))
BATCH_FALLBACK_ENABLED = os.getenv(
    "BATCH_FALLBACK_ENABLED", "1"
).lower() in {"1", "true", "yes", "on"}
GPU_ENABLED = os.getenv("GPU_ENABLED", "1").lower() in {
    "1", "true", "yes", "on"
}
VAD_ENABLED = os.getenv("VAD_ENABLED", "1").lower() in {
    "1", "true", "yes", "on"
}
RUNTIME_SETTINGS_FILE = os.getenv(
    "RUNTIME_SETTINGS_FILE",
    f"{APP_ROOT}/config/runtime_settings.json",
)
RUNTIME_SETTINGS_POLL_SECONDS = max(
    1.0,
    float(os.getenv("RUNTIME_SETTINGS_POLL_SECONDS", "15")),
)

INPUT_MODE = os.getenv("INPUT_MODE", "file").strip().lower()
REALTIME_WAV = os.getenv("REALTIME_WAV", "0").lower() in {"1", "true", "yes", "on"}
ARECORD_BIN = os.getenv("ARECORD_BIN", "arecord")
MICROPHONE_DEVICE = os.getenv("MICROPHONE_DEVICE", "plughw:CARD=Chat,DEV=0")
# Continuous microphone capture. File input keeps the existing whole-file path.
MICROPHONE_READ_CHUNK_MS = int(os.getenv("MICROPHONE_READ_CHUNK_MS", "250"))
MICROPHONE_ANALYSIS_INTERVAL_MS = int(os.getenv("MICROPHONE_ANALYSIS_INTERVAL_MS", "1000"))
MICROPHONE_TAIL_FLUSH_SECONDS = float(os.getenv("MICROPHONE_TAIL_FLUSH_SECONDS", "2.0"))
MICROPHONE_HARD_MAX_SECONDS = float(os.getenv("MICROPHONE_HARD_MAX_SECONDS", "28.0"))
MICROPHONE_CAPTURE_BUFFER_SECONDS = float(os.getenv("MICROPHONE_CAPTURE_BUFFER_SECONDS", "90"))
MICROPHONE_LONG_SILENCE_WARNING_SECONDS = max(
    1.0,
    float(
        os.getenv(
            "MICROPHONE_LONG_SILENCE_WARNING_SECONDS",
            "30",
        )
    ),
)

MICROPHONE_AUTO_STOP_SILENCE_SECONDS = max(
    MICROPHONE_LONG_SILENCE_WARNING_SECONDS + 1.0,
    float(
        os.getenv(
            "MICROPHONE_AUTO_STOP_SILENCE_SECONDS",
            "60",
        )
    ),
)

# Pause keeps ALSA open but discards microphone audio until Resume.
MICROPHONE_DISCARD_WHILE_PAUSED = True
REFERENCE_TRANSLATION = os.getenv("REFERENCE_TRANSLATION", "").strip()
SUMMARY_ENABLED = os.getenv("SUMMARY_ENABLED", "1").lower() in {
    "1", "true", "yes", "on"
}


OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
FRAME_BYTES = CHANNELS * SAMPLE_WIDTH

# Python-side Silero configuration. No minimum utterance duration is applied by
# the application. The Silero API requires a finite min_speech_duration_ms;
# 32 ms is one 16 kHz model frame and protects very short distinct events.
SILERO_USE_ONNX = os.getenv("SILERO_USE_ONNX", "1").lower() in {
    "1", "true", "yes", "on"
}
SILERO_THRESHOLD = float(os.getenv("SILERO_THRESHOLD", "0.55"))
SILERO_NEG_THRESHOLD = float(os.getenv("SILERO_NEG_THRESHOLD", "0.40"))
SILERO_MIN_SPEECH_MS = int(os.getenv("SILERO_MIN_SPEECH_MS", "32"))
SILERO_MIN_SILENCE_MS = int(os.getenv("SILERO_MIN_SILENCE_MS", "300"))
SILERO_SPEECH_PAD_MS = int(os.getenv("SILERO_SPEECH_PAD_MS", "400"))
SILERO_MAX_SPEECH_SECONDS = float(
    os.getenv("SILERO_MAX_SPEECH_SECONDS", "30")
)

# Regions closer than this are one utterance. Larger gaps produce independent
# requests, protecting later short phrases from early decoder termination.
REGION_MERGE_GAP_MS = int(os.getenv("REGION_MERGE_GAP_MS", "1600"))
REGION_EXTRA_PAD_MS = int(os.getenv("REGION_EXTRA_PAD_MS", "150"))
REGION_MAX_SECONDS = float(os.getenv("REGION_MAX_SECONDS", "30"))
REGION_MIN_SECONDS = float(os.getenv("REGION_MIN_SECONDS", "0"))

# Global look-ahead batching. Long silence is compressed by pause class, while
# enough pause is retained for natural phrasing and punctuation.
WHISPER_CONSOLIDATE_BATCHES = os.getenv("WHISPER_CONSOLIDATE_BATCHES", "1").lower() in {"1", "true", "yes", "on"}
WHISPER_BATCH_PREFERRED_MIN_SECONDS = float(os.getenv("WHISPER_BATCH_PREFERRED_MIN_SECONDS", "12.0"))
WHISPER_BATCH_TARGET_SECONDS = float(os.getenv("WHISPER_BATCH_TARGET_SECONDS", "23.0"))
WHISPER_BATCH_PREFERRED_MAX_SECONDS = float(os.getenv("WHISPER_BATCH_PREFERRED_MAX_SECONDS", "26.0"))
WHISPER_BATCH_HARD_MAX_SECONDS = float(os.getenv("WHISPER_BATCH_HARD_MAX_SECONDS", "29.8"))
WHISPER_GAP_PRESERVE_LIMIT = float(os.getenv("WHISPER_GAP_PRESERVE_LIMIT", "0.80"))
WHISPER_SENTENCE_GAP_SECONDS = float(os.getenv("WHISPER_SENTENCE_GAP_SECONDS", "0.95"))
WHISPER_LONG_GAP_SECONDS = float(os.getenv("WHISPER_LONG_GAP_SECONDS", "1.20"))
WHISPER_PARAGRAPH_GAP_SECONDS = float(os.getenv("WHISPER_PARAGRAPH_GAP_SECONDS", "1.40"))
WHISPER_FULL_STOP_GAP_SECONDS = float(os.getenv("WHISPER_FULL_STOP_GAP_SECONDS", "1.20"))

CONTROL_QUEUE_SIZE = int(os.getenv("CONTROL_QUEUE_SIZE", "256"))
QUEUE_BLOCK_WARNING_SECONDS = float(
    os.getenv("QUEUE_BLOCK_WARNING_SECONDS", "1.0")
)
CLOSE_GRACE_SECONDS = float(os.getenv("CLOSE_GRACE_SECONDS", "1"))
WORKER_GRACE_SECONDS = float(os.getenv("WORKER_GRACE_SECONDS", "5"))
WORKER_TERM_SECONDS = float(os.getenv("WORKER_TERM_SECONDS", "2"))
EOF_MARKER = "__AUDIO_EOF__"


CAPTION_MAX_LINES = 16
APP_BG = "#0866C6"
CAPTION_BG = "#36A0EC"
PANEL_BG = "#248DDC"
BORDER = "#D9EEFF"
TITLE_COLOR = "#00FF00"
CAPTION_COLOR = "#FFCF00"
YELLOW = "#FFE72E"
FONT = "DejaVu Sans"
SPACE_RE = re.compile(r"\s+")
ANNOTATION_RE = re.compile(r"^\s*[\[(].*[\])]\s*$")
















def validate_configuration() -> None:
    if not 0.0 < SILERO_THRESHOLD < 1.0:
        raise ValueError("SILERO_THRESHOLD must be between 0 and 1")
    if not 0.0 <= SILERO_NEG_THRESHOLD < SILERO_THRESHOLD:
        raise ValueError(
            "SILERO_NEG_THRESHOLD must be >= 0 and below SILERO_THRESHOLD"
        )
    if SILERO_MIN_SPEECH_MS < 0:
        raise ValueError("SILERO_MIN_SPEECH_MS cannot be negative")
    if SILERO_MIN_SILENCE_MS < 0 or SILERO_SPEECH_PAD_MS < 0:
        raise ValueError("Silero duration settings cannot be negative")
    if REGION_MERGE_GAP_MS < 0 or REGION_EXTRA_PAD_MS < 0:
        raise ValueError("Region gap/padding settings cannot be negative")
    if REGION_MAX_SECONDS <= 0:
        raise ValueError("REGION_MAX_SECONDS must be positive")
    if AUDIO_QUEUE_SIZE < 1:
        raise ValueError("AUDIO_QUEUE_SIZE must be at least 1")
    if not 1 <= WHISPER_BEAM_SIZE <= 5:
        raise ValueError("WHISPER_BEAM_SIZE must be between 1 and 5")
    if not 1 <= WHISPER_BEST_OF <= 5:
        raise ValueError("WHISPER_BEST_OF must be between 1 and 5")
    log_info(
        "CONFIG",
        f"validated input={INPUT_MODE} model={WHISPER_MODEL!r} "
        f"gpu={int(GPU_ENABLED)} "
        f"vad={int(VAD_ENABLED)} beam={WHISPER_BEAM_SIZE} "
        f"best_of={WHISPER_BEST_OF} region_max={REGION_MAX_SECONDS}s "
        f"audio_queue={AUDIO_QUEUE_SIZE}",
    )
    if INPUT_MODE not in {"file", "microphone"}:
        raise ValueError("INPUT_MODE must be 'file' or 'microphone'")
    if not 50 <= MICROPHONE_READ_CHUNK_MS <= 1000:
        raise ValueError("MICROPHONE_READ_CHUNK_MS must be between 50 and 1000")
    if not 250 <= MICROPHONE_ANALYSIS_INTERVAL_MS <= 5000:
        raise ValueError(
            "MICROPHONE_ANALYSIS_INTERVAL_MS must be between 250 and 5000"
        )
    if not 0.3 <= MICROPHONE_TAIL_FLUSH_SECONDS <= 10.0:
        raise ValueError(
            "MICROPHONE_TAIL_FLUSH_SECONDS must be between 0.3 and 10.0"
        )
    if not (
        WHISPER_BATCH_PREFERRED_MAX_SECONDS
        <= MICROPHONE_HARD_MAX_SECONDS
        < 30.0
    ):
        raise ValueError(
            "MICROPHONE_HARD_MAX_SECONDS must be >= preferred max and < 30"
        )
    if MICROPHONE_CAPTURE_BUFFER_SECONDS < MICROPHONE_HARD_MAX_SECONDS * 2:
        raise ValueError(
            "MICROPHONE_CAPTURE_BUFFER_SECONDS must be at least two hard-max batches"
        )
    if INPUT_MODE == "microphone" and shutil.which(ARECORD_BIN) is None:
        raise RuntimeError(f"Microphone recorder not found: {ARECORD_BIN}")
    if not (0 < WHISPER_BATCH_PREFERRED_MIN_SECONDS <= WHISPER_BATCH_TARGET_SECONDS <= WHISPER_BATCH_PREFERRED_MAX_SECONDS <= WHISPER_BATCH_HARD_MAX_SECONDS < 30):
        raise ValueError("Invalid look-ahead batching duration configuration")

    if MICROPHONE_LONG_SILENCE_WARNING_SECONDS <= 0:
        raise ValueError(
            "MICROPHONE_LONG_SILENCE_WARNING_SECONDS must be positive"
        )

    if (
        MICROPHONE_AUTO_STOP_SILENCE_SECONDS
        <= MICROPHONE_LONG_SILENCE_WARNING_SECONDS
    ):
        raise ValueError(
            "MICROPHONE_AUTO_STOP_SILENCE_SECONDS must be greater than "
            "MICROPHONE_LONG_SILENCE_WARNING_SECONDS"
        )

class RuntimeVadSettings:
    """Process-local, rate-limited reader for runtime Silero thresholds."""

    def __init__(self) -> None:
        self.threshold = SILERO_THRESHOLD
        self.neg_threshold = SILERO_NEG_THRESHOLD
        self.last_check = 0.0
        self.last_mtime_ns: int | None = None

    def current(self) -> tuple[float, float]:
        now = time.monotonic()
        if now - self.last_check < RUNTIME_SETTINGS_POLL_SECONDS:
            return self.threshold, self.neg_threshold
        self.last_check = now
        try:
            stat = os.stat(RUNTIME_SETTINGS_FILE)
            if stat.st_mtime_ns == self.last_mtime_ns:
                return self.threshold, self.neg_threshold
            with open(RUNTIME_SETTINGS_FILE, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            threshold = float(payload["silero_threshold"])
            neg_threshold = float(payload["silero_neg_threshold"])
            if not 0.0 < threshold < 1.0:
                raise ValueError("silero_threshold must be between 0 and 1")
            if not 0.0 <= neg_threshold < threshold:
                raise ValueError("silero_neg_threshold must be below silero_threshold")
            changed = (threshold, neg_threshold) != (self.threshold, self.neg_threshold)
            self.threshold = threshold
            self.neg_threshold = neg_threshold
            self.last_mtime_ns = stat.st_mtime_ns
            if changed:
                log_info(
                    "RUNTIME-CONFIG",
                    f"Silero threshold={threshold:.2f} neg_threshold={neg_threshold:.2f}",
                )
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            log_warning("RUNTIME-CONFIG", f"keeping last valid settings: {exc}")
        return self.threshold, self.neg_threshold


RUNTIME_VAD_SETTINGS = RuntimeVadSettings()


def make_wav(pcm: bytes) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm)
    return output.getvalue()


def normalize_words(text: str) -> list[str]:
    return re.findall(r"\w+(?:['’]\w+)?", text.lower(), flags=re.UNICODE)


def clean_caption(text: Any) -> str:
    clean = SPACE_RE.sub(" ", str(text or "")).strip()
    if clean in {"[BLANK_AUDIO]", "(BLANK_AUDIO)"}:
        return ""
    if ANNOTATION_RE.fullmatch(clean):
        return ""
    return clean


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    reference_words = normalize_words(reference)
    hypothesis_words = normalize_words(hypothesis)
    if not reference_words:
        return None
    previous = list(range(len(hypothesis_words) + 1))
    for reference_word in reference_words:
        current = [previous[0] + 1]
        for index, hypothesis_word in enumerate(hypothesis_words, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[index] + 1,
                    previous[index - 1] + (reference_word != hypothesis_word),
                )
            )
        previous = current
    return previous[-1] / len(reference_words)


def queue_depth(ipc_queue: Any) -> int:
    try:
        return max(0, int(ipc_queue.qsize()))
    except (AttributeError, NotImplementedError, OSError):
        return -1


def wait_active(cancel_event: Any, pause_event: Any) -> bool:
    while pause_event.is_set() and not cancel_event.is_set():
        cancel_event.wait(0.1)
    return not cancel_event.is_set()


def put_control(control_q: Any, message: ControlMessage) -> bool:
    attempts = 20 if message[0] in {"summary", "complete", "error"} else 2
    for _ in range(attempts):
        try:
            control_q.put(message, timeout=0.25)
            return True
        except queue.Full:
            continue
    log_error("IPC", f"control queue full; dropped kind={message[0]}")
    return False



def deliver_eof(
    eof_send_conn: Any,
    cancel_event: Any,
    translation_alive_event: Any,
    last_sequence: int,
) -> bool:
    if cancel_event.is_set() or not translation_alive_event.is_set():
        return False
    try:
        eof_send_conn.send({"kind": EOF_MARKER, "last_sequence": last_sequence})
        return True
    except (BrokenPipeError, EOFError, OSError) as exc:
        log_error("IPC", f"EOF delivery failed: {exc}")
        return False

def put_audio(
    audio_q: Any,
    value: AudioItem | str,
    cancel_event: Any,
    pause_event: Any,
    metrics: dict[str, Any],
) -> bool:
    started = time.monotonic()
    while wait_active(cancel_event, pause_event):
        try:
            audio_q.put(value, timeout=0.5)
            break
        except queue.Full:
            continue
    else:
        return False

    blocked = time.monotonic() - started
    depth = queue_depth(audio_q)
    with metrics["lock"]:
        if depth >= 0:
            metrics["max_queue"].value = max(
                metrics["max_queue"].value,
                depth,
            )
        if blocked >= QUEUE_BLOCK_WARNING_SECONDS:
            metrics["block_events"].value += 1
            metrics["blocked_seconds"].value += blocked
    if blocked >= QUEUE_BLOCK_WARNING_SECONDS:
        log_warning(
            "QUEUE",
            f"blocked={blocked:.3f}s depth={depth}/{AUDIO_QUEUE_SIZE}",
        )
    return True


def load_pcm_wav(path: str) -> tuple[bytes, int]:
    with wave.open(path, "rb") as wav_file:
        actual = (
            wav_file.getnchannels(),
            wav_file.getsampwidth(),
            wav_file.getframerate(),
            wav_file.getcomptype(),
        )
        if actual != (CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, "NONE"):
            raise RuntimeError("WAV must be mono 16-bit 16kHz PCM")
        frames = wav_file.getnframes()
        return wav_file.readframes(frames), frames


def pcm_to_float_tensor(pcm: bytes) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required by silero-vad. Install: "
            "python3 -m pip install --user 'silero-vad[onnx-cpu]'"
        ) from exc

    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    # torch.tensor avoids an optional NumPy dependency in this conversion path.
    return torch.tensor(samples, dtype=torch.float32).div_(32768.0)


def silero_detect(pcm: bytes) -> list[dict[str, int]]:
    threshold, neg_threshold = RUNTIME_VAD_SETTINGS.current()
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise RuntimeError(
            "silero-vad is missing. Install: "
            "python3 -m pip install --user 'silero-vad[onnx-cpu]'"
        ) from exc

    torch.set_num_threads(1)
    model = load_silero_vad(onnx=SILERO_USE_ONNX)
    waveform = pcm_to_float_tensor(pcm)

    started = time.monotonic()

    kwargs: dict[str, Any] = {
        "threshold": threshold,
        "sampling_rate": SAMPLE_RATE,
        "min_speech_duration_ms": SILERO_MIN_SPEECH_MS,
        "min_silence_duration_ms": SILERO_MIN_SILENCE_MS,
        "speech_pad_ms": SILERO_SPEECH_PAD_MS,
        "max_speech_duration_s": SILERO_MAX_SPEECH_SECONDS,
        "return_seconds": False,
    }

    # Newer silero-vad versions support neg_threshold. Preserve compatibility
    # with older installed versions by retrying without it only on TypeError.
    try:
        regions = get_speech_timestamps(
            waveform,
            model,
            neg_threshold=neg_threshold,
            **kwargs,
        )
    except TypeError:
        log_info(
            "SILERO",
            "installed silero-vad does not support neg_threshold; "
            "retrying without it",
        )
        regions = get_speech_timestamps(
            waveform,
            model,
            **kwargs,
        )

    elapsed = time.monotonic() - started

    audio_seconds = len(pcm) / FRAME_BYTES / SAMPLE_RATE

    log_debug(
        "SILERO",
        f"detected={len(regions)} "
        f"runtime={elapsed:.3f}s "
        f"audio={audio_seconds:.3f}s "
        f"onnx={SILERO_USE_ONNX} "
        f"threshold={threshold:.3f} "
        f"neg_threshold={neg_threshold:.3f}",
    )

    for index, region in enumerate(regions, start=1):
        start_sample = int(region["start"])
        end_sample = int(region["end"])

        start_sec = start_sample / SAMPLE_RATE
        end_sec = end_sample / SAMPLE_RATE
        length_sec = (end_sample - start_sample) / SAMPLE_RATE

        log_debug(
            "SILERO-REGION",
            f"#{index} "
            f"Start={start_sec:.3f}s "
            f"End={end_sec:.3f}s "
            f"Length={length_sec:.3f}s "
            f"samples={start_sample}:{end_sample}",
        )

    return [
        {
            "start": int(region["start"]),
            "end": int(region["end"]),
        }
        for region in regions
        if int(region["end"]) > int(region["start"])
    ]


def merge_vad_regions(
    raw_regions: list[dict[str, int]],
    total_samples: int,
) -> list[VadRegion]:
    if not raw_regions:
        return []

    extra_pad = round(REGION_EXTRA_PAD_MS * SAMPLE_RATE / 1000)
    merge_gap = round(REGION_MERGE_GAP_MS * SAMPLE_RATE / 1000)
    max_samples = round(REGION_MAX_SECONDS * SAMPLE_RATE)
    prepared: list[VadRegion] = []

    for raw in raw_regions:
        speech_start = max(0, min(total_samples, raw["start"]))
        speech_end = max(speech_start, min(total_samples, raw["end"]))
        start = max(0, speech_start - extra_pad)
        end = min(total_samples, speech_end + extra_pad)
        prepared.append(
            {
                "start_sample": start,
                "end_sample": end,
                "speech_samples": speech_end - speech_start,
                "member_count": 1,
            }
        )

    groups: list[VadRegion] = []
    current = prepared[0].copy()
    for region in prepared[1:]:
        gap = region["start_sample"] - current["end_sample"]
        combined = region["end_sample"] - current["start_sample"]
        if gap <= merge_gap and combined <= max_samples:
            current["end_sample"] = max(
                current["end_sample"],
                region["end_sample"],
            )
            current["speech_samples"] += region["speech_samples"]
            current["member_count"] += region["member_count"]
        else:
            groups.append(current)
            current = region.copy()
    groups.append(current)

    # Avoid discarding tiny detected events. REGION_MIN_SECONDS defaults to 0.
    minimum_samples = round(REGION_MIN_SECONDS * SAMPLE_RATE)
    if minimum_samples <= 0:
        return groups
    return [
        region
        for region in groups
        if region["speech_samples"] >= minimum_samples
    ]


def original_gap_seconds(previous: VadRegion, current: VadRegion) -> float:
    return max(0.0, (current["start_sample"] - previous["end_sample"]) / SAMPLE_RATE)


def compressed_gap_seconds(previous: VadRegion, current: VadRegion) -> float:
    gap = original_gap_seconds(previous, current)
    if gap <= WHISPER_GAP_PRESERVE_LIMIT:
        return gap
    if gap <= 1.5:
        return WHISPER_SENTENCE_GAP_SECONDS
    if gap <= 4.0:
        return WHISPER_LONG_GAP_SECONDS
    return WHISPER_PARAGRAPH_GAP_SECONDS


def packed_duration(groups: list[VadRegion]) -> float:
    if not groups:
        return 0.0
    result = sum((g["end_sample"] - g["start_sample"]) / SAMPLE_RATE for g in groups)
    return result + sum(compressed_gap_seconds(a, b) for a, b in zip(groups, groups[1:]))


def partition_cost(groups: list[VadRegion], boundary_gap: float, final: bool) -> float:
    duration = packed_duration(groups)
    effective_hard_max = min(WHISPER_BATCH_HARD_MAX_SECONDS, REGION_MAX_SECONDS)
    if duration > effective_hard_max and len(groups) > 1:
        return float("inf")
    cost = ((duration - WHISPER_BATCH_TARGET_SECONDS) / 4.0) ** 2
    if duration < WHISPER_BATCH_PREFERRED_MIN_SECONDS:
        shortage = WHISPER_BATCH_PREFERRED_MIN_SECONDS - duration
        cost += (8.0 if final else 40.0) + shortage * shortage
    if duration > WHISPER_BATCH_PREFERRED_MAX_SECONDS:
        excess = duration - WHISPER_BATCH_PREFERRED_MAX_SECONDS
        cost += 2.0 * excess * excess
    if duration > WHISPER_BATCH_HARD_MAX_SECONDS:
        excess = duration - WHISPER_BATCH_HARD_MAX_SECONDS
        cost += 25.0 + excess * excess
    if boundary_gap >= 1.5:
        cost -= 3.0
    elif boundary_gap >= 0.8:
        cost -= 1.0
    return cost


def consolidate_whisper_batches(groups: list[VadRegion]) -> list[BatchRegion]:
    if not groups:
        return []
    effective_hard_max = min(WHISPER_BATCH_HARD_MAX_SECONDS, REGION_MAX_SECONDS)
    if not WHISPER_CONSOLIDATE_BATCHES:
        return [{"start_sample": g["start_sample"], "end_sample": g["end_sample"],
                 "speech_samples": g["speech_samples"], "member_count": g["member_count"],
                 "packed_samples": g["end_sample"]-g["start_sample"],
                 "boundary_gap_seconds": 0.0 if i == 0 else original_gap_seconds(groups[i-1], g),
                 "parts": [g]} for i, g in enumerate(groups)]

    n = len(groups)
    best = [float("inf")] * (n + 1)
    previous_cut = [-1] * (n + 1)
    best[0] = 0.0
    for start in range(n):
        if best[start] == float("inf"):
            continue
        for end in range(start + 1, n + 1):
            candidate = groups[start:end]
            candidate_duration = packed_duration(candidate)
            if candidate_duration > effective_hard_max and len(candidate) > 1:
                break
            if candidate_duration > effective_hard_max:
                log_warning(
                    "BATCHING",
                    f"single group duration={candidate_duration:.3f}s exceeds "
                    f"hard_max={effective_hard_max:.3f}s; allowing unchanged",
                )
            gap_after = original_gap_seconds(groups[end-1], groups[end]) if end < n else 0.0
            score = best[start] + partition_cost(candidate, gap_after, end == n)
            if score < best[end]:
                best[end] = score
                previous_cut[end] = start
    if previous_cut[n] < 0:
        raise RuntimeError("No valid Whisper batch partition")

    spans: list[tuple[int, int]] = []
    cursor = n
    while cursor:
        start = previous_cut[cursor]
        spans.append((start, cursor))
        cursor = start
    spans.reverse()

    result: list[BatchRegion] = []
    for start, end in spans:
        parts = groups[start:end]
        result.append({
            "start_sample": parts[0]["start_sample"],
            "end_sample": parts[-1]["end_sample"],
            "speech_samples": sum(p["speech_samples"] for p in parts),
            "member_count": sum(p["member_count"] for p in parts),
            "packed_samples": round(packed_duration(parts) * SAMPLE_RATE),
            "boundary_gap_seconds": 0.0 if start == 0 else original_gap_seconds(groups[start-1], groups[start]),
            "parts": list(parts),
        })
    return result


def build_batch_pcm(pcm: bytes, batch: BatchRegion) -> bytes:
    pieces: list[bytes] = []
    for index, part in enumerate(batch["parts"]):
        pieces.append(pcm[part["start_sample"]*FRAME_BYTES:part["end_sample"]*FRAME_BYTES])
        if index + 1 < len(batch["parts"]):
            gap = compressed_gap_seconds(part, batch["parts"][index+1])
            pieces.append(b"\x00" * round(gap * SAMPLE_RATE) * FRAME_BYTES)
    result = b"".join(pieces)
    if abs(len(result)//FRAME_BYTES - batch["packed_samples"]) > 1:
        raise RuntimeError("Adaptive batch PCM length mismatch")
    return result


def apply_boundary_full_stop(previous: str, current: str, source_gap: float) -> tuple[str, str]:
    """Conservative sentence restoration only. No overlap or text deduplication."""
    previous = previous.rstrip()
    current = current.lstrip()
    if not previous or not current or source_gap < WHISPER_FULL_STOP_GAP_SECONDS:
        return previous, current
    if previous.endswith((".", "?", "!", "…")):
        return previous, current
    if previous.endswith((",", ";", ":")):
        previous = previous[:-1].rstrip()
    return previous + ".", current


def split_blank_batch_pcm(pcm: bytes, batch: BatchRegion) -> tuple[bytes, bytes] | None:
    """Split a large blank batch at its strongest internal Silero pause."""
    parts = batch["parts"]
    if len(parts) < 2:
        return None
    total = packed_duration(parts)
    if total < 18.0:
        return None
    best_index = -1
    best_score = float("-inf")
    for index in range(1, len(parts)):
        left = parts[:index]
        right = parts[index:]
        left_d = packed_duration(left)
        right_d = packed_duration(right)
        if left_d < 4.0 or right_d < 4.0:
            continue
        gap = original_gap_seconds(parts[index-1], parts[index])
        balance = abs(left_d - right_d)
        score = gap * 4.0 - balance * 0.20
        if score > best_score:
            best_score = score
            best_index = index
    if best_index < 0:
        return None
    def wav_for(subparts: list[VadRegion]) -> bytes:
        sub: BatchRegion = {
            "start_sample": subparts[0]["start_sample"], "end_sample": subparts[-1]["end_sample"],
            "speech_samples": sum(x["speech_samples"] for x in subparts),
            "member_count": len(subparts), "packed_samples": round(packed_duration(subparts)*SAMPLE_RATE),
            "boundary_gap_seconds": 0.0, "parts": subparts,
        }
        return make_wav(build_batch_pcm(pcm, sub))
    return wav_for(parts[:best_index]), wav_for(parts[best_index:])


def expanded_retry_pcm(
    pcm: bytes,
    region: VadRegion,
    total_samples: int,
) -> bytes:
    pad = round(BLANK_RETRY_PADDING_MS * SAMPLE_RATE / 1000)
    start = max(0, region["start_sample"] - pad)
    end = min(total_samples, region["end_sample"] + pad)
    return pcm[start * FRAME_BYTES:end * FRAME_BYTES]


def _microphone_atoms(
    raw_regions: list[dict[str, int]],
    total_samples: int,
    stable_cutoff: int,
) -> list[VadRegion]:
    """Build finalized optimizer atoms in the current rolling-buffer coordinates."""
    extra_pad = round(REGION_EXTRA_PAD_MS * SAMPLE_RATE / 1000)
    atoms: list[VadRegion] = []
    previous_end = 0
    for raw in raw_regions:
        speech_start = max(0, min(total_samples, int(raw["start"])))
        speech_end = max(speech_start, min(total_samples, int(raw["end"])))
        if speech_end > stable_cutoff:
            continue
        start = max(0, speech_start - extra_pad)
        end = min(total_samples, speech_end + extra_pad)
        if atoms and start < previous_end:
            midpoint = max(
                atoms[-1]["start_sample"] + 1,
                (start + previous_end) // 2,
            )
            atoms[-1]["end_sample"] = midpoint
            start = midpoint
        if end <= start:
            continue
        atoms.append(
            {
                "start_sample": start,
                "end_sample": end,
                "speech_samples": speech_end - speech_start,
                "member_count": 1,
            }
        )
        previous_end = end
    return atoms


def _microphone_commit_prefix(
    atoms: list[VadRegion],
    total_samples: int,
    force_flush: bool,
) -> list[VadRegion]:
    """Choose one stable prefix; unselected atoms remain for later microphone audio."""
    if not atoms:
        return []
    eligible: list[tuple[int, float]] = []
    for end in range(1, len(atoms) + 1):
        duration = packed_duration(atoms[:end])
        if duration <= MICROPHONE_HARD_MAX_SECONDS:
            eligible.append((end, duration))
        else:
            break
    if not eligible:
        return []
    at_or_above_target = [
        pair for pair in eligible
        if pair[1] >= WHISPER_BATCH_TARGET_SECONDS
    ]
    if at_or_above_target:
        end, _ = min(
            at_or_above_target,
            key=lambda pair: abs(pair[1] - WHISPER_BATCH_TARGET_SECONDS),
        )
        return atoms[:end]
    preferred = [
        pair for pair in eligible
        if pair[1] >= WHISPER_BATCH_PREFERRED_MIN_SECONDS
    ]
    if preferred and (
        force_flush
        or preferred[-1][1] >= WHISPER_BATCH_PREFERRED_MAX_SECONDS
    ):
        return atoms[:preferred[-1][0]]
    if force_flush:
        return atoms[:eligible[-1][0]]
    return []


def _microphone_audio_item(
    rolling_pcm: bytes,
    parts: list[VadRegion],
    rolling_start_sample: int,
    sequence: int,
    boundary_gap_seconds: float,
) -> AudioItem:
    batch: BatchRegion = {
        "start_sample": parts[0]["start_sample"],
        "end_sample": parts[-1]["end_sample"],
        "speech_samples": sum(part["speech_samples"] for part in parts),
        "member_count": sum(part["member_count"] for part in parts),
        "packed_samples": round(packed_duration(parts) * SAMPLE_RATE),
        "boundary_gap_seconds": boundary_gap_seconds,
        "parts": list(parts),
    }
    batch_pcm = build_batch_pcm(rolling_pcm, batch)
    retry_pcm = batch_pcm
    if len(parts) == 1:
        retry_pcm = expanded_retry_pcm(
            rolling_pcm,
            parts[0],
            len(rolling_pcm) // FRAME_BYTES,
        )
    source_start_sample = rolling_start_sample + batch["start_sample"]
    source_end_sample = rolling_start_sample + batch["end_sample"]
    now = time.monotonic()
    return {
        "n": sequence,
        "pcm": make_wav(batch_pcm),
        "retry_pcm": make_wav(retry_pcm),
        "source_start": source_start_sample / SAMPLE_RATE,
        "source_end": source_end_sample / SAMPLE_RATE,
        "duration": batch["packed_samples"] / SAMPLE_RATE,
        "speech_duration": batch["speech_samples"] / SAMPLE_RATE,
        "member_count": batch["member_count"],
        "boundary_gap_seconds": boundary_gap_seconds,
        "split_pcm": split_blank_batch_pcm(rolling_pcm, batch),
        "created_at": now,
        "source_ready_at": now,
    }


def process_continuous_microphone(
    audio_q: Any,
    eof_send_conn: Any,
    control_q: Any,
    cancel_event: Any,
    stop_event: Any,
    pause_event: Any,
    metrics: dict[str, Any],
    translation_alive_event: Any,
) -> None:
    """Continuously capture ALSA PCM and carry each uncommitted tail forward."""
    chunk_samples = max(
        512,
        round(SAMPLE_RATE * MICROPHONE_READ_CHUNK_MS / 1000),
    )
    chunk_bytes = chunk_samples * FRAME_BYTES
    analysis_samples = max(
        chunk_samples,
        round(SAMPLE_RATE * MICROPHONE_ANALYSIS_INTERVAL_MS / 1000),
    )
    silence_samples = round(
        SAMPLE_RATE * max(
            SILERO_MIN_SILENCE_MS / 1000,
            MICROPHONE_TAIL_FLUSH_SECONDS,
        )
    )
    maximum_buffer_bytes = round(
        MICROPHONE_CAPTURE_BUFFER_SECONDS * SAMPLE_RATE * FRAME_BYTES
    )
    command = [
        ARECORD_BIN,
        "-q",
        "-D",
        MICROPHONE_DEVICE,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-c",
        str(CHANNELS),
        "-r",
        str(SAMPLE_RATE),
        "-",
    ]
    log_debug(
        "MICROPHONE",
        f"continuous device={MICROPHONE_DEVICE!r} "
        f"read_chunk={MICROPHONE_READ_CHUNK_MS}ms "
        f"analysis={MICROPHONE_ANALYSIS_INTERVAL_MS}ms "
        f"target={WHISPER_BATCH_TARGET_SECONDS:.1f}s "
        f"hard_max={MICROPHONE_HARD_MAX_SECONDS:.1f}s",
    )
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    assert process.stdout is not None
    capture_q: queue.Queue[bytes | None] = queue.Queue(
        maxsize=max(
            8,
            round(
                MICROPHONE_CAPTURE_BUFFER_SECONDS
                * 1000
                / MICROPHONE_READ_CHUNK_MS
            ),
        )
    )
    reader_error: list[BaseException] = []
    paused_audio_seen = threading.Event()

    def read_pcm() -> None:
        try:
            while not cancel_event.is_set():
                chunk = process.stdout.read(chunk_bytes)
                if not chunk:
                    break
                chunk = chunk[:len(chunk) - (len(chunk) % FRAME_BYTES)]
                if not chunk:
                    continue
                if MICROPHONE_DISCARD_WHILE_PAUSED and pause_event.is_set():
                    paused_audio_seen.set()
                    continue
                while not cancel_event.is_set():
                    try:
                        capture_q.put(chunk, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            reader_error.append(exc)
        finally:
            while not cancel_event.is_set():
                try:
                    capture_q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    continue

    reader = threading.Thread(
        target=read_pcm,
        daemon=True,
        name="continuous-microphone-reader",
    )
    reader.start()
    rolling_pcm = bytearray()
    rolling_start_sample = 0
    samples_since_analysis = 0
    sequence = 1
    previous_source_end: int | None = None

    last_speech_at = time.monotonic()
    last_detected_speech_sample = 0
    long_silence_warned = False
    auto_stop_requested = False

    def enqueue_parts(parts: list[VadRegion]) -> int:
        nonlocal sequence, previous_source_end
        if not parts:
            return 0
        absolute_start = rolling_start_sample + parts[0]["start_sample"]
        gap = 0.0
        if previous_source_end is not None:
            gap = max(0.0, (absolute_start - previous_source_end) / SAMPLE_RATE)
        item = _microphone_audio_item(
            bytes(rolling_pcm),
            parts,
            rolling_start_sample,
            sequence,
            gap,
        )
        if not put_audio(
            audio_q,
            item,
            cancel_event,
            pause_event,
            metrics,
        ):
            return 0
        committed_end = parts[-1]["end_sample"]
        previous_source_end = rolling_start_sample + committed_end
        log_info(
            "MICROPHONE-BATCH",
            f"queued={sequence:03d} "
            f"source={item['source_start']:.3f}-{item['source_end']:.3f}s "
            f"packed={item['duration']:.3f}s "
            f"speech={item['speech_duration']:.3f}s "
            f"atoms={len(parts)} remainder_carries_forward=True",
        )
        sequence += 1
        return committed_end


    def analyze_and_commit(final: bool) -> None:
        nonlocal rolling_pcm
        nonlocal rolling_start_sample
        nonlocal samples_since_analysis
        nonlocal last_speech_at
        nonlocal last_detected_speech_sample
        nonlocal long_silence_warned
        nonlocal auto_stop_requested

        while rolling_pcm and not cancel_event.is_set():
            total_samples = len(rolling_pcm) // FRAME_BYTES

            if VAD_ENABLED:
                raw_regions = silero_detect(bytes(rolling_pcm))
            else:
                raw_regions = [
                    {
                        "start": 0,
                        "end": total_samples,
                    }
                ]

            now = time.monotonic()

            # Reset the inactivity timer only when Silero detects a new
            # absolute speech endpoint. Old speech can remain in the rolling
            # buffer, so raw_regions being non-empty is not sufficient.
            if raw_regions:
                latest_region_end = max(
                    int(region["end"])
                    for region in raw_regions
                )

                absolute_speech_end = (
                    rolling_start_sample + latest_region_end
                )

                if absolute_speech_end > last_detected_speech_sample:
                    last_detected_speech_sample = absolute_speech_end
                    last_speech_at = now
                    long_silence_warned = False

            silent_for = now - last_speech_at

            # Do not warn during the final shutdown flush.
            if (
                not final
                and silent_for
                >= MICROPHONE_LONG_SILENCE_WARNING_SECONDS
                and not long_silence_warned
            ):
                long_silence_warned = True

                log_warning(
                    "MICROPHONE",
                    "Long silence detected "
                    f"({silent_for:.0f}s). "
                    "Press Pause to continue later, or Stop to finish "
                    "and view the summary.",
                )
                
                put_control(
                    control_q,
                    (
                        "warning",
                        "WARNING: Long silence detected. Press Pause to continue "
                        "later, or Stop to finish session and view the summary.",
                    ),
                )

            # Perform a graceful automatic Stop after prolonged silence.
            # Do not set cancel_event because cancellation can prevent EOF
            # and summary finalization.
            if (
                not final
                and silent_for
                >= MICROPHONE_AUTO_STOP_SILENCE_SECONDS
            ):
                log_warning(
                    "MICROPHONE",
                    "WARNING: Long silence reached "
                    f"{silent_for:.0f}s. "
                    "Automatically stopping the translation session.",
                )

                put_control(
                    control_q,
                    (
                        "warning",
                        "WARNING: Long silence reached "
                        f"{silent_for:.0f}s. "
                        "Automatically stopping the current session. "
                        "Press Start to continue after summary is generated.",
                    ),
                )

                auto_stop_requested = True
                return

            stable_cutoff = (
                total_samples
                if final
                else max(
                    0,
                    total_samples - silence_samples,
                )
            )

            atoms = _microphone_atoms(
                raw_regions,
                total_samples,
                stable_cutoff,
            )

            trailing_silence = 0.0

            if raw_regions:
                trailing_silence = max(
                    0.0,
                    (
                        total_samples
                        - int(raw_regions[-1]["end"])
                    )
                    / SAMPLE_RATE,
                )

            force_flush = (
                final
                or trailing_silence
                >= MICROPHONE_TAIL_FLUSH_SECONDS
            )

            parts = _microphone_commit_prefix(
                atoms,
                total_samples,
                force_flush,
            )

            if not parts:
                # No finalized boundary during long continuous speech.
                # Force a safe sub-30-second cut and carry every later
                # sample forward.
                open_region = (
                    raw_regions[0]
                    if raw_regions
                    else None
                )

                if open_region is not None:
                    start = max(
                        0,
                        int(open_region["start"]),
                    )

                    available = total_samples - start

                    hard_samples = round(
                        MICROPHONE_HARD_MAX_SECONDS
                        * SAMPLE_RATE
                    )

                    if available >= hard_samples:
                        end = start + hard_samples

                        parts = [
                            {
                                "start_sample": start,
                                "end_sample": end,
                                "speech_samples": hard_samples,
                                "member_count": 1,
                            }
                        ]

                        log_warning(
                            "MICROPHONE-BATCH",
                            "continuous speech reached hard maximum; "
                            "forcing cut",
                        )

            committed_end = enqueue_parts(parts)

            if committed_end <= 0:
                # Do not retain unlimited leading silence. Keep one
                # analysis interval so Silero retains context for the
                # next possible speech start.
                keep_samples = analysis_samples
                trim_samples = 0

                if (
                    not raw_regions
                    and total_samples > keep_samples
                ):
                    trim_samples = (
                        total_samples - keep_samples
                    )

                elif raw_regions:
                    first_start = max(
                        0,
                        int(raw_regions[0]["start"]),
                    )

                    trim_samples = max(
                        0,
                        first_start - keep_samples,
                    )

                if trim_samples > 0:
                    del rolling_pcm[
                        :trim_samples * FRAME_BYTES
                    ]

                    rolling_start_sample += trim_samples

                break

            del rolling_pcm[
                :committed_end * FRAME_BYTES
            ]

            rolling_start_sample += committed_end
            samples_since_analysis = 0

            # During normal capture, enqueue no more than one batch per
            # analysis call. During finalization, continue until every
            # remaining finalized batch has been handled.
            if not final:
                break

    intentional_arecord_stop = False

    try:
        was_paused = False

        while not cancel_event.is_set() and not stop_event.is_set():
            is_paused = pause_event.is_set()

            if is_paused or paused_audio_seen.is_set():
                if reader_error:
                    raise RuntimeError(
                        f"microphone reader failed: {reader_error[0]}"
                    )

                if process.poll() is not None:
                    break

                if (
                    not was_paused
                    or rolling_pcm
                    or not capture_q.empty()
                ):
                    rolling_pcm.clear()
                    samples_since_analysis = 0

                    while True:
                        try:
                            capture_q.get_nowait()
                        except queue.Empty:
                            break

                    paused_audio_seen.clear()

                    log_info(
                        "MICROPHONE",
                        "paused: ALSA remains open; paused audio and "
                        "pending tail discarded",
                    )

                was_paused = True
                time.sleep(0.05)
                continue

            if was_paused:
                was_paused = False

                rolling_start_sample = (
                    previous_source_end
                    if previous_source_end is not None
                    else rolling_start_sample
                )

                # Paused time must not count as microphone silence.
                last_speech_at = time.monotonic()
                last_detected_speech_sample = rolling_start_sample
                long_silence_warned = False
                auto_stop_requested = False

                log_info(
                    "MICROPHONE",
                    "resumed with clean VAD, rolling-buffer, "
                    "and silence-timer state",
                )

            try:
                chunk = capture_q.get(timeout=0.2)
            except queue.Empty:
                if stop_event.is_set():
                    break
                if reader_error:
                    raise RuntimeError(
                        f"microphone reader failed: {reader_error[0]}"
                    )

                if process.poll() is not None:
                    break

                continue

            if chunk is None:
                break

            rolling_pcm.extend(chunk)
            samples_since_analysis += (
                len(chunk) // FRAME_BYTES
            )

            if len(rolling_pcm) > maximum_buffer_bytes:
                raise RuntimeError(
                    "continuous microphone buffer exceeded "
                    f"{MICROPHONE_CAPTURE_BUFFER_SECONDS:.0f}s; "
                    "translation is not keeping up"
                )

            if samples_since_analysis >= analysis_samples:
                analyze_and_commit(final=False)
                samples_since_analysis = 0

                if auto_stop_requested:
                    log_info(
                        "MICROPHONE",
                        "automatic graceful stop requested after prolonged silence",
                    )

                    # Use the same graceful-stop state as the UI Stop button. Do not set
                    # cancel_event because cancellation suppresses EOF and summary creation.
                    stop_event.set()
                    break

        if reader_error:
            raise RuntimeError(
                f"microphone reader failed: {reader_error[0]}"
            )

    finally:
        if process.poll() is None:
            intentional_arecord_stop = True

            try:
                os.killpg(
                    process.pid,
                    signal.SIGTERM,
                )
            except ProcessLookupError:
                pass

            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(
                        process.pid,
                        signal.SIGKILL,
                    )
                except ProcessLookupError:
                    pass

                process.wait(timeout=3)

        reader.join(timeout=1.0)
        while True:
            try:
                chunk = capture_q.get_nowait()
            except queue.Empty:
                break
            if chunk is not None:
                rolling_pcm.extend(chunk)
        if rolling_pcm and not cancel_event.is_set():
            analyze_and_commit(final=True)

        if (
            process.returncode not in {
                0,
                -signal.SIGTERM,
                -signal.SIGKILL,
            }
            and not intentional_arecord_stop
            and not cancel_event.is_set()
        ):
            raise RuntimeError(
                f"arecord exit={process.returncode}"
            )

        if intentional_arecord_stop:
            log_info(
                "MICROPHONE",
                f"arecord stopped intentionally "
                f"exit={process.returncode}",
            )

        if not cancel_event.is_set():
            if not deliver_eof(
                eof_send_conn,
                cancel_event,
                translation_alive_event,
                max(0, sequence - 1),
            ):
                raise RuntimeError("could not deliver microphone EOF")

def process_pcm_capture(
    audio_q: Any,
    eof_send_conn: Any,
    control_q: Any,
    cancel_event: Any,
    stop_event: Any,
    pause_event: Any,
    ready_event: Any,
    metrics: dict[str, Any],
    translation_alive_event: Any,
    pcm: bytes,
    total_samples: int,
    source_offset: float,
    sequence_offset: int,
    send_eof: bool,
) -> int:
    try:
        source_duration = total_samples / SAMPLE_RATE
        capture_origin = time.monotonic()
        log_info(
            "CAPTURE",
            f"started source={source_duration:.3f}s mode=python-silero "
            f"threshold={SILERO_THRESHOLD:.2f} "
            f"neg_threshold={SILERO_NEG_THRESHOLD:.2f} "
            f"merge_gap={REGION_MERGE_GAP_MS}ms",
        )

        if VAD_ENABLED:
            raw_regions = silero_detect(pcm)
        else:
            chunk_samples = max(1, round(
                min(REGION_MAX_SECONDS, WHISPER_BATCH_HARD_MAX_SECONDS)
                * SAMPLE_RATE
            ))
            raw_regions = [
                {"start": start, "end": min(total_samples, start + chunk_samples)}
                for start in range(0, total_samples, chunk_samples)
            ]
            log_info(
                "SILERO",
                f"VAD disabled; split source into {len(raw_regions)} bounded region(s)",
            )
        # Batch directly from raw Silero events. Do not pre-merge them into large,
        # indivisible regions; the global optimizer needs the original boundaries.
        extra_pad = round(REGION_EXTRA_PAD_MS * SAMPLE_RATE / 1000)
        silero_groups: list[VadRegion] = []
        previous_end = 0
        for raw in raw_regions:
            speech_start = max(0, min(total_samples, raw["start"]))
            speech_end = max(speech_start, min(total_samples, raw["end"]))
            start = max(0, speech_start - extra_pad)
            end = min(total_samples, speech_end + extra_pad)
            # Padding may overlap adjacent events. Divide overlap at its midpoint so
            # no PCM sample is fed to two different optimizer atoms.
            if silero_groups and start < previous_end:
                midpoint = max(silero_groups[-1]["start_sample"] + 1, (start + previous_end) // 2)
                silero_groups[-1]["end_sample"] = midpoint
                start = midpoint
            if end <= start:
                continue
            silero_groups.append({
                "start_sample": start, "end_sample": end,
                "speech_samples": speech_end - speech_start, "member_count": 1,
            })
            previous_end = end
        groups = consolidate_whisper_batches(silero_groups)
        log_info("BATCHING", f"raw_silero_atoms={len(silero_groups)} whisper_batches={len(groups)} lookahead=True preferred_min={WHISPER_BATCH_PREFERRED_MIN_SECONDS:.1f}s target={WHISPER_BATCH_TARGET_SECONDS:.1f}s preferred_max={WHISPER_BATCH_PREFERRED_MAX_SECONDS:.1f}s hard_max={WHISPER_BATCH_HARD_MAX_SECONDS:.1f}s")
        if not groups:
            log_warning("SILERO", "no speech regions detected")

        raw_speech = sum(
            max(0, region["end"] - region["start"])
            for region in raw_regions
        ) / SAMPLE_RATE
        grouped_audio = sum(region["packed_samples"] for region in groups) / SAMPLE_RATE
        summary_log(
            "SEGMENTATION",
            f"RAW REGIONS={len(raw_regions)} | GROUPS={len(groups)} | "
            f"SOURCE={source_duration:.3f}s | "
            f"SILERO SPEECH={raw_speech:.3f}s | "
            f"GROUPED AUDIO={grouped_audio:.3f}s | "
            f"REDUCTION="
            f"{(1.0 - grouped_audio / source_duration if source_duration else 0.0):.3f}",
        )

        queued_groups = 0
        last_queued_sequence = sequence_offset - 1
        for index, region in enumerate(groups, start=sequence_offset):
            if stop_event.is_set():
                log_info("CAPTURE", "graceful stop: no additional file batches will be queued")
                break
            if not wait_active(cancel_event, pause_event):
                return sequence_offset + queued_groups
            source_start = source_offset + region["start_sample"] / SAMPLE_RATE
            source_end = source_offset + region["end_sample"] / SAMPLE_RATE
            source_span = source_end - source_start
            duration = region["packed_samples"] / SAMPLE_RATE
            speech_duration = region["speech_samples"] / SAMPLE_RATE

            if INPUT_MODE == "file" and REALTIME_WAV:
                ready_at = capture_origin + (source_end - source_offset)
                while not cancel_event.is_set() and not stop_event.is_set():
                    remaining = ready_at - time.monotonic()
                    if remaining <= 0:
                        break
                    cancel_event.wait(min(remaining, 0.2))
                if cancel_event.is_set():
                    return sequence_offset + queued_groups
                if stop_event.is_set():
                    break
            else:
                ready_at = time.monotonic()

            region_pcm = build_batch_pcm(pcm, region)
            retry_pcm = region_pcm
            if len(region["parts"]) == 1:
                retry_pcm = expanded_retry_pcm(pcm, region["parts"][0], total_samples)
            item: AudioItem = {
                "n": index,
                "pcm": make_wav(region_pcm),
                "retry_pcm": make_wav(retry_pcm),
                "source_start": source_start,
                "source_end": source_end,
                "duration": duration,
                "speech_duration": speech_duration,
                "member_count": region["member_count"],
                "boundary_gap_seconds": region["boundary_gap_seconds"],
                "split_pcm": split_blank_batch_pcm(pcm, region),
                "created_at": time.monotonic(),
                "source_ready_at": ready_at,
            }
            if not put_audio(
                audio_q,
                item,
                cancel_event,
                pause_event,
                metrics,
            ):
                return
            queued_groups += 1
            last_queued_sequence = item["n"]
            log_info(
                "REGION",
                f"queued_batch={index:03d} source={source_start:.3f}-{source_end:.3f}s "
                f"source_span={source_span:.3f}s packed={duration:.3f}s speech={speech_duration:.3f}s "
                f"groups={len(region['parts'])} members={region['member_count']} "
                f"boundary_gap={region['boundary_gap_seconds']:.3f}s",
            )

        if send_eof and not cancel_event.is_set():
            if not deliver_eof(
                eof_send_conn,
                cancel_event,
                translation_alive_event,
                last_queued_sequence,
            ):
                raise RuntimeError("could not deliver file EOF")
            log_info(
                "CAPTURE",
                f"completed queued_groups={queued_groups} source={source_duration:.3f}s",
            )
        return sequence_offset + queued_groups
    except Exception as exc:
        log_error("CAPTURE", traceback.format_exc())
        put_control(control_q, ("error", f"Capture: {exc}"))
        cancel_event.set()
        return sequence_offset


def capture_worker(
    audio_q: Any,
    eof_send_conn: Any,
    control_q: Any,
    cancel_event: Any,
    stop_event: Any,
    pause_event: Any,
    ready_event: Any,
    translation_alive_event: Any,
    metrics: dict[str, Any],
) -> None:
    while (
        not cancel_event.is_set()
        and not stop_event.is_set()
        and not ready_event.wait(0.2)
    ):
        pass
    if cancel_event.is_set():
        return
    if stop_event.is_set():
        log_info(
            "CAPTURE",
            "graceful stop requested before capture started; delivering empty EOF",
        )

        if not deliver_eof(
            eof_send_conn,
            cancel_event,
            translation_alive_event,
            0,
        ):
            log_warning(
                "CAPTURE",
                "could not deliver pre-capture EOF because translation "
                "worker is no longer available",
            )

        return
    if INPUT_MODE == "file":
        pcm, samples = load_pcm_wav(AUDIO_FILE)
        process_pcm_capture(audio_q, eof_send_conn, control_q, cancel_event, stop_event, pause_event, ready_event, metrics, translation_alive_event, pcm, samples, 0.0, 1, True)
        return
    try:
        process_continuous_microphone(
            audio_q,
            eof_send_conn,
            control_q,
            cancel_event,
            stop_event,
            pause_event,
            metrics,
            translation_alive_event,
        )
    except Exception as exc:
        log_error("CAPTURE", traceback.format_exc())
        put_control(control_q, ("error", f"Capture: {exc}"))
        cancel_event.set()
    finally:
        try:
            eof_send_conn.close()
        except OSError:
            pass


def probe_server(session: requests.Session) -> bool:
    try:
        return session.get(WHISPER_BASE_URL, timeout=0.5).status_code < 500
    except requests.RequestException:
        return False

def start_server(
    session: requests.Session,
    cancel_event: Any,
    server_pgid: Any,
    language_code: str,
) -> subprocess.Popen[Any]:
    server: subprocess.Popen[Any] | None = None

    WHISPER_BUILD_DIR = ""
    if GPU_ENABLED:
        WHISPER_BUILD_DIR = WHISPER_GPU_BUILD_DIR
    else:
        WHISPER_BUILD_DIR = WHISPER_CPU_BUILD_DIR

    WHISPER_SERVER = f"{WHISPER_BUILD_DIR}/bin/whisper-server"

    try:
        required = [(WHISPER_SERVER, "server"), (WHISPER_MODEL, "model")]
        if INPUT_MODE == "file":
            required.append((AUDIO_FILE, "audio"))
        for path, label in required:
            if not os.path.isfile(path):
                raise RuntimeError(f"Missing {label}: {path}")
        if probe_server(session):
            raise RuntimeError(f"Port {WHISPER_PORT} already has a server")

        env = os.environ.copy()
        openvino_libs = f"{WHISPER_CPP_ROOT}/.venv-openvino-convert/lib/python3.14/site-packages/openvino/libs"
        library_paths = [os.path.dirname(WHISPER_SERVER)]
        if GPU_ENABLED:
            library_paths.append(openvino_libs)
        library_paths.append(env.get("LD_LIBRARY_PATH", ""))
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, library_paths))

        command = [
            WHISPER_SERVER,
            "--model", WHISPER_MODEL,
            "--host", WHISPER_HOST,
            "--port", str(WHISPER_PORT),
            "--threads", str(WHISPER_THREADS),
            "--processors", "1",
            "--language", language_code,
            "--translate",
            "-bs", str(WHISPER_BEAM_SIZE),
            "-bo", str(WHISPER_BEST_OF),
            "-mc", "0",
            "-et", "2.6",
            #"-nt", # Affects transcription (at chunk boundary) in whisper decoder
        ]
        if GPU_ENABLED:
            command.extend(["-oved", "GPU"])
        if WHISPER_SUPPRESS_NST:
            command.append("-sns")
        if WHISPER_FLASH_ATTENTION:
            command.append("-fa")
        if WHISPER_NO_FALLBACK:
            command.append("-nf")
        if WHISPER_MAX_CONTEXT >= 0:
            command.extend(["-mc", str(WHISPER_MAX_CONTEXT)])

        log_info("SERVER", "command=" + " ".join(command))

        server = subprocess.Popen(
            command,
            cwd=WHISPER_BUILD_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )

        server_pgid.value = server.pid
        log_info("SERVER", f"started pid={server.pid} pgid={server.pid}")

        server_state = {
            "blas": False,
            "openvino_gpu": False,
            "openvino_ready": False,
            "openvino_failed": False,
        }

        def trace_server_output(proc: subprocess.Popen[Any]) -> None:
            assert proc.stdout is not None

            for raw_line in iter(proc.stdout.readline, ""):
                line = raw_line.rstrip()

                if not line:
                    continue

                # Full raw server output only at DEBUG level.
                logging.debug("[SERVER-TRACE] %s", line)

                if "using BLAS backend" in line:
                    server_state["blas"] = True
                    log_info("SERVER-BACKEND", "BLAS=ACTIVE")

                if "whisper_openvino_init:" in line:
                    log_info("SERVER-OPENVINO", "initialization started")

                if "device = GPU" in line:
                    server_state["openvino_gpu"] = True
                    log_info("SERVER-OPENVINO", "DEVICE=GPU")

                if "OpenVINO model loaded" in line:
                    server_state["openvino_ready"] = True
                    log_info("SERVER-OPENVINO", "READY=TRUE")

                if "failed to init OpenVINO encoder" in line:
                    server_state["openvino_failed"] = True
                    logging.error(
                        "[SERVER-OPENVINO] READY=FALSE line=%s",
                        line,
                    )

                if "permission denied" in line.lower():
                    logging.error(
                        "[SERVER-PERMISSION] %s",
                        line,
                    )

                if "exception:" in line.lower():
                    logging.error(
                        "[SERVER-ERROR] %s",
                        line,
                    )

        server_trace_thread = threading.Thread(
            target=trace_server_output,
            args=(server,),
            daemon=True,
            name="whisper-server-trace",
        )
        server_trace_thread.start()

        deadline = time.monotonic() + WHISPER_START_TIMEOUT
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                raise RuntimeError("server startup cancelled")
            if server.poll() is not None:
                raise RuntimeError(f"server exited {server.returncode}")
            if probe_server(session):
                log_info(
                    "SERVER-ACCEL",
                    (
                        f"blas={server_state['blas']} "
                        f"openvino_gpu={server_state['openvino_gpu']} "
                        f"openvino_ready={server_state['openvino_ready']} "
                        f"openvino_failed={server_state['openvino_failed']}"
                    ),
                )

                if GPU_ENABLED and server_state["openvino_failed"]:
                    raise RuntimeError(
                        "Whisper server HTTP-ready but OpenVINO initialization failed"
                    )

                if GPU_ENABLED and not server_state["openvino_ready"]:
                    cancel_event.wait(0.25)
                    continue

                log_info("SERVER", f"ready pid={server.pid}")
                return server
            cancel_event.wait(0.5)
        raise RuntimeError("server startup timeout")
    except Exception:
        if server is not None:
            stop_server(server, server_pgid)
        raise


def _process_group_exists(pgid: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_process_group_exit(pgid: int, timeout: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if not _process_group_exists(pgid):
            return True
        time.sleep(0.05)
    return not _process_group_exists(pgid)


def stop_server(
    server: subprocess.Popen[Any] | None,
    server_pgid: Any,
) -> None:
    shared_pgid = int(server_pgid.value) if server_pgid is not None else 0
    pgid = shared_pgid if shared_pgid > 0 else (server.pid if server is not None else 0)
    try:
        if pgid > 0 and _process_group_exists(pgid):
            log_info("SERVER", f"stopping process group pgid={pgid}")
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if not _wait_process_group_exit(pgid, WHISPER_SHUTDOWN_TIMEOUT):
                log_warning("SERVER", f"pgid={pgid} ignored SIGTERM; sending SIGKILL")
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _wait_process_group_exit(pgid, 5.0)
        if server is not None:
            try:
                server.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                if server.poll() is None:
                    server.kill()
                    try:
                        server.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        log_error("SERVER", f"could not reap server pid={server.pid}")
            log_info("SERVER", f"stopped pid={server.pid} exit={server.returncode}")
    finally:
        if server_pgid is not None:
            server_pgid.value = 0


def infer_wav(
    session: requests.Session,
    wav_bytes: bytes,
    sequence: int,
    label: str,
) -> tuple[str, float]:
    last_error: Exception | None = None
    for attempt in range(HTTP_RETRIES + 1):
        started = time.monotonic()
        try:
            request_started = time.perf_counter()

            response = session.post(
                WHISPER_INFERENCE_URL,
                files={"file": (f"region-{sequence:03d}.wav", wav_bytes, "audio/wav")},
                data={"response_format": "json", "temperature": "0.0"},
                timeout=(5, WHISPER_REQUEST_TIMEOUT),
            )

            http_elapsed = time.perf_counter() - request_started

            if not response.ok:
                log_error(
                    "WHISPER",
                    f"region={sequence:03d} label={label} "
                    f"HTTP={response.status_code} body={response.text!r}",
                )
                response.raise_for_status()
            result = response.json()
            text = result.get("text") or result.get("translation") or ""
            if isinstance(text, dict):
                text = text.get("text", "")
            return clean_caption(text), http_elapsed
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            if attempt < HTTP_RETRIES:
                log_warning(
                    "WHISPER",
                    f"region={sequence:03d} label={label} "
                    f"retry={attempt + 1} error={type(exc).__name__}",
                )
                continue
            raise
    raise last_error or RuntimeError("Whisper request failed")



def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("summary response did not contain a JSON object")
    value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("summary response JSON must be an object")
    return value


def generate_session_summary(caption_text: str) -> dict[str, Any]:
    clean_text = SPACE_RE.sub(" ", caption_text).strip()
    if not clean_text:
        raise ValueError("cannot summarize an empty translation")
    prompt = (
        SUMMARY_PROMPT
        + " Translation:\n"
        + clean_text
    )
    summary_log(
        "QWEN",
        f"request model={OLLAMA_MODEL!r} chars={len(clean_text)} "
        f"timeout={OLLAMA_TIMEOUT:.0f}s num_predict={OLLAMA_NUM_PREDICT}",
    )
    started = time.monotonic()
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": OLLAMA_NUM_PREDICT,
            },
        },
        timeout=(5, OLLAMA_TIMEOUT),
    )
    response.raise_for_status()
    envelope = response.json()
    result = _extract_json_object(str(envelope.get("response", "")))
    summary = SPACE_RE.sub(" ", str(result.get("summary", ""))).strip()
    sentiment = SPACE_RE.sub(" ", str(result.get("sentiment", ""))).strip()
    keywords_raw = result.get("keywords", [])
    references_raw = result.get("reference", [])
    keywords = [
        SPACE_RE.sub(" ", str(item)).strip()
        for item in keywords_raw
        if SPACE_RE.sub(" ", str(item)).strip()
    ] if isinstance(keywords_raw, list) else []
    references: list[dict[str, str]] = []
    if isinstance(references_raw, list):
        for item in references_raw:
            if not isinstance(item, dict):
                continue
            surah = SPACE_RE.sub(" ", str(item.get("surah", ""))).strip()
            ayat = SPACE_RE.sub(" ", str(item.get("ayat", ""))).strip()
            if surah and ayat:
                references.append({"surah": surah, "ayat": ayat})
    if not summary:
        raise ValueError("summary response omitted summary text")

    payload = {
        "summary": summary,
        "keywords": keywords,
        "sentiment": sentiment or "Not determined",
        "caption": clean_text,
    }
    summary_log(
        "QWEN",
        f"completed elapsed={time.monotonic() - started:.3f}s "
        f"keywords={len(keywords)} references={len(references)}",
    )
    summary_log("OUTPUT", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return payload

def print_final_summary(
    entries: list[SummaryEntry],
    captions: list[str],
    wall: float,
    metrics: dict[str, Any],
) -> None:
    text = SPACE_RE.sub(" ", " ".join(captions)).strip()
    if entries:
        audio = sum(entry["duration"] for entry in entries)
        latency = sum(entry["latency"] for entry in entries)
        rtf = latency / audio if audio else 0.0
        max_lag = max(entry["caption_lag"] for entry in entries)
        retries = sum(1 for entry in entries if entry["retried"])
        with metrics["lock"]:
            max_queue = metrics["max_queue"].value
            block_events = metrics["block_events"].value
            blocked_seconds = metrics["blocked_seconds"].value
        summary_log(
            "PERFORMANCE",
            f"REGIONS={len(entries)} | REGION AUDIO={audio:.3f}s | "
            f"LATENCY={latency:.3f}s | WEIGHTED RTF={rtf:.3f} | "
            f"WALL={wall:.3f}s | RETRIES={retries} | "
            f"MAX CAPTION LAG={max_lag:.3f}s | "
            f"MAX QUEUE={max_queue}/{AUDIO_QUEUE_SIZE} | "
            f"BLOCK EVENTS={block_events} | BLOCKED={blocked_seconds:.3f}s",
        )
    if REFERENCE_TRANSLATION:
        wer = word_error_rate(REFERENCE_TRANSLATION, text)
        summary_log(
            "QUALITY",
            "WER=UNAVAILABLE" if wer is None else f"WER={wer:.4f}",
        )
    #summary_log("CAPTION", f"CONCATENATED TRANSLATION={text!r}")


def translation_worker(
    audio_q: Any,
    eof_recv_conn: Any,
    terminal_send_conn: Any,
    control_q: Any,
    cancel_event: Any,
    pause_event: Any,
    ready_event: Any,
    translation_alive_event: Any,
    metrics: dict[str, Any],
    server_pgid: Any,
    language_code: str,
) -> None:
    translation_alive_event.set()
    session = requests.Session()
    session.trust_env = False
    session.mount(
        "http://",
        requests.adapters.HTTPAdapter(
            pool_connections=1,
            pool_maxsize=1,
            max_retries=0,
            pool_block=True,
        ),
    )
    server: subprocess.Popen[Any] | None = None
    entries: list[SummaryEntry] = []
    captions: list[str] = []
    completed = False
    failed = False
    started: float | None = None
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)

    def request_worker_shutdown(signum: int, _frame: Any) -> None:
        log_warning("PROCESS", f"translation worker received signal={signum}")
        cancel_event.set()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, request_worker_shutdown)
    signal.signal(signal.SIGINT, request_worker_shutdown)
    try:
        server = start_server(
            session,
            cancel_event,
            server_pgid,
            language_code,
        )
        started = time.monotonic()
        ready_event.set()
        put_control(control_q, ("ready", None))
        log_info(
            "PARALLELISM",
            f"capture_process=1 translation_process=1 "
            f"in_flight_requests=1 whisper_threads={WHISPER_THREADS} "
            f"python_silero={int(VAD_ENABLED)} server_vad=0 gpu={int(GPU_ENABLED)}",
        )

        eof_last_sequence: int | None = None
        last_consumed_sequence = 0
        expected_sequence = 1
        while not cancel_event.is_set():
            if not wait_active(cancel_event, pause_event):
                break
            if eof_recv_conn.poll():
                eof_message = eof_recv_conn.recv()
                if not isinstance(eof_message, dict):
                    raise RuntimeError("Malformed EOF message")
                if eof_message.get("kind") != EOF_MARKER:
                    raise RuntimeError("Invalid EOF kind")
                last_sequence = eof_message.get("last_sequence")
                if (
                    not isinstance(last_sequence, int)
                    or isinstance(last_sequence, bool)
                    or last_sequence < 0
                ):
                    raise RuntimeError("Invalid EOF last_sequence")
                if (
                    eof_last_sequence is not None
                    and eof_last_sequence != last_sequence
                ):
                    raise RuntimeError("Conflicting EOF last_sequence")
                eof_last_sequence = last_sequence
                put_control(control_q, ("status", "finalizing:draining"))
            if eof_last_sequence is not None and last_consumed_sequence >= eof_last_sequence:
                completed = True
                break
            try:
                value = audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            item = cast(AudioItem, value)
            item_sequence = int(item["n"])
            if item_sequence != expected_sequence:
                raise RuntimeError(
                    "Audio sequence mismatch: "
                    f"expected {expected_sequence}, got {item_sequence}"
                )
            last_consumed_sequence = item_sequence
            expected_sequence += 1
            queue_wait = max(0.0, time.monotonic() - item["created_at"])
            text, latency = infer_wav(
                session,
                item["pcm"],
                item["n"],
                "primary",
            )
            retried = False
            if (
                not text
                and BATCH_FALLBACK_ENABLED
                and item["split_pcm"] is not None
            ):
                retried = True
                left_pcm, right_pcm = item["split_pcm"]
                log_warning("WHISPER", f"region={item['n']:03d} large blank batch; splitting at strongest internal pause")
                left_text, left_latency = infer_wav(session, left_pcm, item["n"], "blank-split-left")
                right_text, right_latency = infer_wav(session, right_pcm, item["n"], "blank-split-right")
                latency += left_latency + right_latency
                text = " ".join(part for part in (left_text.strip(), right_text.strip()) if part).strip()
            elif not text and BLANK_RETRY_ENABLED:
                retried = True
                log_warning("WHISPER", f"region={item['n']:03d} blank primary result; retrying with {BLANK_RETRY_PADDING_MS}ms extra padding")
                retry_text, retry_latency = infer_wav(session, item["retry_pcm"], item["n"], "blank-retry")
                latency += retry_latency
                text = retry_text

            completed_at = time.monotonic()
            caption_lag = max(0.0, completed_at - item["source_ready_at"])
            words = len(normalize_words(text))
            rtf = latency / item["duration"] if item["duration"] else 0.0
            entries.append(
                {
                    "duration": item["duration"],
                    "latency": latency,
                    "queue_wait": queue_wait,
                    "caption_lag": caption_lag,
                    "words": words,
                    "retried": retried,
                }
            )
            summary_log(
                "REGION",
                f"REGION={item['n']:03d} | "
                f"SOURCE={item['source_start']:.3f}-{item['source_end']:.3f}s | "
                f"DURATION={item['duration']:.3f}s | "
                f"SILERO SPEECH={item['speech_duration']:.3f}s | "
                f"MEMBERS={item['member_count']} | WORDS={words} | "
                f"RETRIED={retried} | RTF={rtf:.3f} | "
                f"LATENCY={latency:.3f}s | QUEUE WAIT={queue_wait:.3f}s | "
                f"CAPTION LAG={caption_lag:.3f}s",
            )
            if text:
                if captions:
                    captions[-1], text = apply_boundary_full_stop(
                        captions[-1], text, item["boundary_gap_seconds"]
                    )
                captions.append(text)
                put_control(control_q, ("caption", text))
            else:
                state = "remained blank after retry" if retried else "returned blank"
                log_warning("WHISPER", f"region={item['n']:03d} {state}")
    except Exception as exc:
        failed = True
        log_error("PROCESS", traceback.format_exc())
        put_control(control_q, ("error", f"Translation: {exc}"))
        cancel_event.set()
    finally:
        ready_event.set()
        try:
            stop_server(server, server_pgid)
            print_final_summary(
                entries,
                captions,
                time.monotonic() - started if started else 0.0,
                metrics,
            )
            if not failed and completed and not cancel_event.is_set():
                caption_text = SPACE_RE.sub(" ", " ".join(captions)).strip()
                summary_payload: dict[str, Any] | None = None
                if SUMMARY_ENABLED and caption_text:
                    put_control(control_q, ("status", "finalizing:summary"))
                    try:
                        summary_payload = generate_session_summary(caption_text)
                    except Exception as exc:
                        log_error("QWEN", f"summary failed: {exc}")
                        summary_log("OUTPUT", f"ERROR={type(exc).__name__}: {exc}")
                        summary_payload = {"error": str(exc), "caption": caption_text}
                elif not SUMMARY_ENABLED:
                    summary_log("QWEN", "summary disabled by configuration")
                terminal_payload = {
                    "protocol": 1,
                    "kind": "complete",
                    "summary": summary_payload,
                    "caption": caption_text,
                }
                try:
                    terminal_send_conn.send(terminal_payload)

                    # Notify the UI immediately that normal worker finalization completed.
                    #
                    # The terminal pipe remains the authoritative delivery mechanism for the
                    # complete payload. This control message wakes the UI and tells it to run
                    # its normal completion handling without requiring a Stop-button click.
                    if not put_control(
                        control_q,
                        (
                            "complete",
                            {
                                "protocol": 1,
                                "kind": "complete",
                                "caption": caption_text,
                                "has_summary": summary_payload is not None,
                            },
                        ),
                    ):
                        raise RuntimeError(
                            "Terminal result was delivered, but the UI completion "
                            "notification could not be queued"
                        )

                    log_info(
                        "PROCESS",
                        "translation completed; terminal result delivered and "
                        "UI completion notification queued",
                    )
                except (BrokenPipeError, EOFError, OSError) as exc:
                    failed = True
                    message = f"Terminal result delivery failed: {exc}"
                    log_error("IPC", message)
                    put_control(control_q, ("error", message))
                    raise RuntimeError(message) from exc

        finally:
            session.close()
            signal.signal(signal.SIGTERM, previous_sigterm)
            signal.signal(signal.SIGINT, previous_sigint)
            translation_alive_event.clear()
            try:
                eof_recv_conn.close()
            except OSError:
                pass
            try:
                terminal_send_conn.close()
            except OSError:
                pass



# Make this module importable by the separately maintained UI when executed as a script.
sys.modules.setdefault("translator_main", sys.modules[__name__])

if __name__ == "__main__":
    mp.freeze_support()
    validate_configuration()
    from app.ui import TranslatorApp
    TranslatorApp().run()
