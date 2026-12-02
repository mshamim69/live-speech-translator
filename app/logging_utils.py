"""Process-safe application logging helpers."""
from datetime import datetime
import logging
import os

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_LEVEL_VALUE = getattr(logging, LOG_LEVEL, logging.INFO)
DEBUG_LOG_ENABLED = os.getenv("DEBUG_LOG_ENABLED", "0") == "1"
SUMMARY_LOG_ENABLED = os.getenv("SUMMARY_LOG_ENABLED", "1") == "1"

def emit_log(level: int, component: str, message: str) -> None:
    if level < LOG_LEVEL_VALUE:
        return
    if level == logging.DEBUG and not DEBUG_LOG_ENABLED:
        return
    stamp = f"{datetime.now():%Y-%m-%d %H:%M:%S.%f}"[:-3]
    print(
        f"{stamp} [{logging.getLevelName(level)}] "
        f"[pid={os.getpid()}] [{component}] {message}",
        flush=True,
    )

def log_debug(component: str, message: str) -> None:
    emit_log(logging.DEBUG, component, message)

def log_info(component: str, message: str) -> None:
    emit_log(logging.INFO, component, message)

def log_warning(component: str, message: str) -> None:
    emit_log(logging.WARNING, component, message)

def log_error(component: str, message: str) -> None:
    emit_log(logging.ERROR, component, message)

def summary_log(component: str, message: str) -> None:
    if SUMMARY_LOG_ENABLED:
        stamp = f"{datetime.now():%Y-%m-%d %H:%M:%S.%f}"[:-3]
        print(
            f"{stamp} [SUMMARY] [pid={os.getpid()}] [{component}] {message}",
            flush=True,
        )

