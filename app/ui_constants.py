"""Shared UI appearance and deployment defaults."""
import os
from app.engine import AUDIO_QUEUE_SIZE

ROOT_BG = "#075883"
CAPTION_BG = "#237fb4"
CAPTION_FG = "#f7f2df"
DOCK_BG = "#06466b"

MUTED_FG = "#a7cbe0"
STATUS_FG = "#d8edf7"
TITLE_FG = "#b7e8c8"
BORDER = "#d9eeff"
ORANGE = "#ff9f1c"
DARK_ORANGE="#FF8F2E"
CYAN = "#00A3A3"
SUMMARY_BG = "#123f2d"
SUMMARY_PANEL_BG = "#174f39"

START_BG = "#15805a"
START_ACTIVE_BG = "#1b9468"

PAUSE_BG = "#5b6674"
PAUSE_ACTIVE_BG = "#6d7785"

STOP_BG = "#5C4033"
STOP_ACTIVE_BG = "#f39c34"

CLOSE_BG = "#9f3448"
CLOSE_ACTIVE_BG = "#b84056"

BROWSE_BG = "#315f78"
BROWSE_ACTIVE_BG = "#3d718a"

APP_ROOT = "/opt/live-captions-git"
BUILD_ROOT = "/opt/live-captions"

DEFAULT_BROWSE_DIR = f"{BUILD_ROOT}/audio"
DEFAULT_SETTINGS_DIR = f"{APP_ROOT}/config"
USER_SETTINGS_DIR = os.path.join(
    os.path.expanduser("~"), ".config", "live-captions-git"
)
SETTINGS_DIR = os.getenv(
    "LIVE_CAPTIONS_CONFIG_DIR",
    DEFAULT_SETTINGS_DIR if os.access(f"{APP_ROOT}", os.W_OK) else USER_SETTINGS_DIR,
)
SETTINGS_FILE = os.path.join(
    SETTINGS_DIR, "ui_settings.json"
)
RUNTIME_SETTINGS_FILE = os.path.join(SETTINGS_DIR, "runtime_settings.json")
MODEL_ROOT = f"{BUILD_ROOT}/whisper.cpp/models"
MODEL_FILES = {
    "medium": f"{MODEL_ROOT}/ggml-medium-q8_0.bin",
    "large-v2": f"{MODEL_ROOT}/ggml-large-v2-q5_0.bin",
    "large-v3": f"{MODEL_ROOT}/ggml-large-v3-q5_0.bin",
}
OPENVINO_SERVER = os.getenv(
    "WHISPER_SERVER",
    f"{BUILD_ROOT}/whisper.cpp/whisper-build-gpu/bin/whisper-server",
)
GPU_SERVER = OPENVINO_SERVER
CPU_SERVER = os.getenv(
    "WHISPER_CPU_FALLBACK_SERVER",
    f"{BUILD_ROOT}/whisper.cpp/whisper-build-cpu/bin/whisper-server",
)

DEFAULT_SETTINGS = {
    "whisper_model": "large-v3",
    "vad_enabled": True,
    "silero_threshold": 0.35,
    "silero_neg_threshold": 0.20,
    "whisper_beam_size": 1,
    "whisper_best_of": 1,
    "region_max_seconds": 30,
    "blank_retry_enabled": False,
    "batch_fallback_enabled": False,
    "audio_queue_size": AUDIO_QUEUE_SIZE,
    "whisper_suppress_nst": False,
    "whisper_flash_attention": True,
    "gpu_enabled": True,
    "summary_enabled": True,
}

# Switch to stacked layout when the display is portrait or too narrow.
NARROW_LAYOUT_WIDTH = 1050