#!/usr/bin/env python3
"""Caption-first Tkinter UI for the two-process English Translator.

Input, language, Whisper, VAD, recovery, and acceleration settings are managed
from a modal Settings dialog. Silero thresholds are published atomically for
runtime polling; other engine settings are exported before worker startup.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
import os
import queue
import signal
import time
from typing import Any

import tkinter as tk
from tkinter import ttk

from app.logging_utils import log_debug, log_error, log_info, log_warning

from app.languages import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    LANGUAGE_NAMES,
)

from app.engine import (
    AUDIO_FILE,
    AUDIO_QUEUE_SIZE,
    CAPTION_MAX_LINES,
    CONTROL_QUEUE_SIZE,
    FONT,
    MICROPHONE_DEVICE,
    SPACE_RE,
    capture_worker,
    mp,
    translation_worker,
)


from app.ui_constants import (
    BORDER,
    CAPTION_BG,
    CAPTION_FG,
    CLOSE_ACTIVE_BG,
    CLOSE_BG,
    CPU_SERVER,
    CYAN,
    DOCK_BG,
    GPU_SERVER,
    MODEL_FILES,
    MUTED_FG,
    NARROW_LAYOUT_WIDTH,
    ORANGE,
    PAUSE_ACTIVE_BG,
    PAUSE_BG,
    ROOT_BG,
    RUNTIME_SETTINGS_FILE,
    START_ACTIVE_BG,
    START_BG,
    STATUS_FG,
    STOP_ACTIVE_BG,
    STOP_BG,
    SUMMARY_BG,
    SUMMARY_PANEL_BG,
    TITLE_FG,
)
from app.ui_components import SettingsWindow, SummaryWindow


class TranslatorApp:
    """Responsive UI controller for the translator processes."""

    def __init__(self) -> None:
        self.ctx = mp.get_context("spawn")

        self.audio_q: Any | None = None
        self.control_q: Any | None = None
        self.eof_recv_conn: Any | None = None
        self.eof_send_conn: Any | None = None
        self.terminal_recv_conn: Any | None = None
        self.terminal_send_conn: Any | None = None

        self.cancel_event: Any | None = None
        self.stop_event: Any | None = None
        self.pause_event: Any | None = None
        self.ready_event: Any | None = None
        self.translation_alive_event: Any | None = None

        self.metrics: dict[str, Any] | None = None
        self.server_pgid: Any | None = None

        self.capture_process: Any | None = None
        self.translation_process: Any | None = None

        self.running = False
        self.paused = False
        self.stopping = False
        self.closing = False

        self.pending_result: tuple[str, str | None] | None = None
        self.summary_window: tk.Toplevel | None = None
        self.summary_payload: dict[str, Any] | None = None
        self.translation_complete_received = False
        self.translation_ready_received = False
        self.translation_exit_seen: float | None = None
        self.shutdown_phase = "idle"
        self.shutdown_deadline: float | None = None
        self.shutdown_errors: list[str] = []
        self.session_language = DEFAULT_LANGUAGE

        self.shutdown_started: float | None = None
        self.term_sent: float | None = None
        self.kill_sent: float | None = None

        self._layout_mode = ""

        self.root = tk.Tk()
        self.settings_view = SettingsWindow(self)
        self.summary_view = SummaryWindow(self)
        self.root.title("English Translator")
        self.root.configure(bg=ROOT_BG)

        screen_width = max(360, self.root.winfo_screenwidth())
        screen_height = max(480, self.root.winfo_screenheight())

        self.scale = max(
            0.62,
            min(
                1.0,
                screen_width / 1920,
                screen_height / 1080,
            ),
        )

        self.root.geometry(
            f"{screen_width}x{screen_height}+0+0"
        )
        self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", False)

        self.root.bind(
            "<Escape>",
            lambda _event: self.close(),
        )
        self.root.bind(
            "<Configure>",
            self._on_configure,
        )
        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close,
        )

        self.language = tk.StringVar(
            value=DEFAULT_LANGUAGE
        )

        # Microphone is the default unless INPUT_MODE explicitly overrides it.
        self.input_mode = tk.StringVar(
            value=os.getenv(
                "INPUT_MODE",
                "microphone",
            ).strip().lower()
        )

        if self.input_mode.get() not in {
            "file",
            "microphone",
        }:
            self.input_mode.set("microphone")

        self.file_path = tk.StringVar(
            value=os.getenv(
                "AUDIO_FILE",
                AUDIO_FILE,
            )
        )

        self.settings_data = self._load_settings_file()
        self.settings = self._validate_engine_settings(self.settings_data)
        if self.settings_data.get("language") in LANGUAGES:
            self.language.set(str(self.settings_data["language"]))
        if self.settings_data.get("input_mode") in {"file", "microphone"}:
            self.input_mode.set(str(self.settings_data["input_mode"]))
        self.session_language = self.language.get()
        self.settings_window: tk.Toplevel | None = None
        self.settings_message: tk.StringVar | None = None

        self.lines: deque[str] = deque(
            maxlen=CAPTION_MAX_LINES
        )

        self._configure_ttk()
        self.build_ui()

        self.root.after(
            100,
            self.poll_control,
        )
        self.root.after(
            500,
            self.monitor_processes,
        )
        self.root.after(60000, self._refresh_date)

    # -------------------------------------------------------------------------
    # Scaling and styling
    # -------------------------------------------------------------------------

    def scaled(
        self,
        value: float,
        minimum: int = 1,
    ) -> int:
        return max(
            minimum,
            round(value * self.scale),
        )

    def _configure_ttk(self) -> None:
        style = ttk.Style(self.root)

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Translator.TCombobox",
            fieldbackground="#052f49",
            background="#052f49",
            foreground="white",
            arrowcolor=MUTED_FG,
            bordercolor="#55768a",
            lightcolor="#55768a",
            darkcolor="#55768a",
            padding=4,
        )

        style.map(
            "Translator.TCombobox",
            fieldbackground=[
                ("readonly", "#052f49"),
            ],
            foreground=[
                ("readonly", "white"),
            ],
            selectbackground=[
                ("readonly", "#052f49"),
            ],
            selectforeground=[
                ("readonly", "white"),
            ],
        )

    # -------------------------------------------------------------------------
    # UI construction
    # -------------------------------------------------------------------------

    def build_ui(self) -> None:
        self.root.grid_columnconfigure(
            0,
            weight=1,
        )
        self.root.grid_rowconfigure(
            1,
            weight=1,
        )

        self._build_header()
        self._build_caption_area()
        self._build_control_dock()


        self._apply_responsive_layout(
            self.root.winfo_screenwidth(),
            self.root.winfo_screenheight(),
        )

    def _build_header(self) -> None:
        self.header = tk.Frame(
            self.root,
            bg=ROOT_BG,
        )
        self.header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=14,
            pady=7,
        )
        self.header.grid_columnconfigure(
            1,
            weight=1,
        )

        self.status = tk.Label(
            self.header,
            text="Ready",
            bg=ROOT_BG,
            fg=STATUS_FG,
            font=(
                FONT,
                self.scaled(13, 10),
                "bold",
            ),
        )
        self.status.grid(
            row=0,
            column=0,
            sticky="w",
        )

        self.title_label = tk.Label(
            self.header,
            text="English Translator",
            bg=ROOT_BG,
            fg=TITLE_FG,
            font=(
                FONT,
                self.scaled(27, 18),
                "bold",
            ),
        )
        self.title_label.grid(
            row=0,
            column=1,
        )

        self.date_label = tk.Label(
            self.header,
            text=datetime.now().strftime(
                "%a, %d %b %Y"
            ),
            bg=ROOT_BG,
            fg="#c5dce8",
            font=(
                FONT,
                self.scaled(11, 9),
            ),
        )
        self.date_label.grid(
            row=0,
            column=2,
            sticky="e",
        )

    def _build_caption_area(self) -> None:
        caption_frame = tk.Frame(
            self.root,
            bg=CAPTION_BG,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        caption_frame.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=12,
            pady=(8, 12),
        )
        caption_frame.grid_rowconfigure(
            0,
            weight=1,
        )
        caption_frame.grid_columnconfigure(
            0,
            weight=1,
        )

        self.caption = tk.Text(
            caption_frame,
            bg=CAPTION_BG,
            fg=CAPTION_FG,
            relief="flat",
            wrap="word",
            font=(
                FONT,
                self.scaled(25, 15),
                "bold",
            ),
            state="disabled",
            padx=self.scaled(28, 14),
            pady=self.scaled(22, 12),
        )
        self.caption.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        self.set_text(
            "Captions will appear here."
        )

    def _build_control_dock(self) -> None:
        self.dock = tk.Frame(self.root, bg=DOCK_BG)
        self.dock.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 14))
        self.dock.grid_columnconfigure(0, weight=1, uniform="side")
        self.dock.grid_columnconfigure(1, weight=0)
        self.dock.grid_columnconfigure(2, weight=1, uniform="side")

        self.settings_btn = tk.Button(
            self.dock,
            text="⚙  Settings",
            command=self.open_settings,
            bg=DOCK_BG,
            fg=STATUS_FG,
            activebackground=ROOT_BG,
            activeforeground="white",
            disabledforeground=MUTED_FG,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=(FONT, self.scaled(11, 9), "bold"),
            padx=10,
            pady=7,
        )
        self.settings_btn.grid(row=0, column=0, sticky="w", padx=12, pady=10)
        self._build_action_controls()
        self.action_frame.grid(row=0, column=1, pady=10)

        self.info_frame = tk.Frame(self.dock, bg=DOCK_BG)
        self.info_frame.grid(row=0, column=2, sticky="e", padx=20, pady=8)

        self.spoken_language = tk.Label(
            self.info_frame,
            text=self.language.get(),
            bg=DOCK_BG,
            fg=CYAN,
            font=(FONT, self.scaled(11, 9), "bold"),
        )
        self.spoken_language.pack(side="left")
        self.summary_btn = tk.Button(
            self.info_frame,
            text="Summary",
            command=self.open_summary,
            bg=SUMMARY_BG,
            fg=ORANGE,
            activebackground=SUMMARY_PANEL_BG,
            activeforeground=ORANGE,
            disabledforeground=MUTED_FG,
            relief="flat",
            bd=0,
            state="disabled",
            cursor="hand2",
            font=(FONT, self.scaled(10, 9), "bold"),
            padx=10,
            pady=6,
        )
        self.summary_btn.pack(side="left", padx=(12, 0))

    def _build_action_controls(self) -> None:
        self.action_frame = tk.Frame(
            self.dock,
            bg=DOCK_BG,
        )

        action_options = {
            "fg": "white",
            "font": (
                FONT,
                self.scaled(13, 10),
                "bold",
            ),
            "width": 10,
            "relief": "flat",
            "bd": 0,
        }

        self.start_btn = tk.Button(
            self.action_frame,
            text="Start",
            command=self.start,
            bg=START_BG,
            activebackground=START_ACTIVE_BG,
            activeforeground="white",
            **action_options,
        )
        self.start_btn.pack(
            side="left",
            padx=4,
        )

        self.pause_btn = tk.Button(
            self.action_frame,
            text="Pause",
            command=self.pause,
            bg=PAUSE_BG,
            activebackground=PAUSE_ACTIVE_BG,
            activeforeground="white",
            state="disabled",
            **action_options,
        )
        self.pause_btn.pack(
            side="left",
            padx=4,
        )

        self.stop_btn = tk.Button(
            self.action_frame,
            text="Stop",
            command=self.stop,
            bg=STOP_BG,
            activebackground=STOP_ACTIVE_BG,
            activeforeground="white",
            state="disabled",
            **action_options,
        )
        self.stop_btn.pack(
            side="left",
            padx=4,
        )

        self.close_btn = tk.Button(
            self.action_frame,
            text="Close",
            command=self.close,
            bg=CLOSE_BG,
            activebackground=CLOSE_ACTIVE_BG,
            activeforeground="white",
            **action_options,
        )
        self.close_btn.pack(
            side="left",
            padx=4,
        )

    def _on_configure(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self._apply_responsive_layout(event.width, event.height)

    def _apply_responsive_layout(self, width: int, height: int) -> None:
        mode = "stacked" if height > width or width < NARROW_LAYOUT_WIDTH else "landscape"
        if mode == self._layout_mode:
            return
        self._layout_mode = mode
        self.settings_btn.configure(text="⚙ Settings" if mode == "stacked" else "⚙  Settings")
        log_info("UI", f"layout={mode} size={width}x{height}")

    def _refresh_date(self) -> None:
        if self.closing:
            return
        self.date_label.configure(text=datetime.now().strftime("%a, %d %b %Y"))
        self.root.after(60000, self._refresh_date)

    def _load_settings_file(self) -> dict[str, Any]:
        return self.settings_view._load_settings_file()

    def _validate_engine_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        return self.settings_view._validate_engine_settings(values)

    def open_settings(self) -> None:
        self.settings_view.open_settings()

    def close_settings(self) -> None:
        self.settings_view.close_settings()

    def open_summary(self) -> None:
        self.summary_view.open_summary()

    def close_summary(self) -> None:
        self.summary_view.close_summary()

    # -------------------------------------------------------------------------
    # Caption display
    # -------------------------------------------------------------------------

    def set_text(
        self,
        text: str,
    ) -> None:
        self.caption.configure(
            state="normal"
        )
        self.caption.delete(
            "1.0",
            "end",
        )
        self.caption.insert(
            "1.0",
            text,
        )
        self.caption.configure(
            state="disabled"
        )
        self.caption.see("end")

    def append_caption(
        self,
        text: str,
    ) -> None:
        clean = SPACE_RE.sub(
            " ",
            text,
        ).strip()

        if not clean:
            return

        self.lines.append(clean)
        self.lines.append(" ")

        self.set_text(
            "\n".join(self.lines)
        )

    def controls(
        self,
        status: str,
        start_state: str,
        pause_state: str,
        stop_state: str | None = None,
    ) -> None:
        self.status.configure(text=status)
        self.start_btn.configure(state=start_state)
        self.pause_btn.configure(state=pause_state)
        if stop_state is None:
            stop_state = "normal" if self.running and not self.stopping else "disabled"
        self.stop_btn.configure(state=stop_state)
        self.close_btn.configure(state="normal")
        self.settings_btn.configure(
            state="disabled" if self.stopping else "normal"
        )


    # -------------------------------------------------------------------------
    # IPC and process startup
    # -------------------------------------------------------------------------

    def create_ipc(self) -> None:
        self.audio_q = self.ctx.Queue(
            int(self.settings["audio_queue_size"])
        )
        self.control_q = self.ctx.Queue(
            CONTROL_QUEUE_SIZE
        )
        self.eof_recv_conn, self.eof_send_conn = self.ctx.Pipe(duplex=False)
        self.terminal_recv_conn, self.terminal_send_conn = self.ctx.Pipe(duplex=False)

        self.cancel_event = self.ctx.Event()
        self.stop_event = self.ctx.Event()
        self.pause_event = self.ctx.Event()
        self.ready_event = self.ctx.Event()
        self.translation_alive_event = self.ctx.Event()

        self.metrics = {
            "max_queue": self.ctx.Value(
                "i",
                0,
            ),
            "block_events": self.ctx.Value(
                "i",
                0,
            ),
            "blocked_seconds": self.ctx.Value(
                "d",
                0.0,
            ),
            "lock": self.ctx.Lock(),
        }

        self.server_pgid = self.ctx.Value(
            "i",
            0,
        )

    def start(self) -> None:
        if self.stopping:
            return

        if self.running and self.paused:
            self._resume()
            return

        if self.running:
            return

        try:
            selected_language = (
                self.language.get()
            )

            if selected_language not in LANGUAGES:
                raise RuntimeError(
                    "Select a valid language."
                )

            language_code = LANGUAGES[
                selected_language
            ]

            mode = self.input_mode.get()

            if mode not in {
                "file",
                "microphone",
            }:
                raise RuntimeError(
                    "Select File or Microphone."
                )

            selected_file = (
                self.file_path.get().strip()
            )

            if (
                mode == "file"
                and not os.path.isfile(
                    selected_file
                )
            ):
                raise RuntimeError(
                    "Audio file not found: "
                    f"{selected_file}"
                )

            # multiprocessing spawn inherits these settings.
            os.environ["INPUT_MODE"] = mode
            os.environ["AUDIO_FILE"] = (
                selected_file
            )
            os.environ[
                "MICROPHONE_DEVICE"
            ] = MICROPHONE_DEVICE

            source_description = (
                selected_file
                if mode == "file"
                else MICROPHONE_DEVICE
            )

            log_info(
                "APP",
                (
                    f"input={mode!r} "
                    f"language={selected_language!r} "
                    f"code={language_code!r} "
                    f"source={source_description!r}"
                ),
            )

            model_path = MODEL_FILES[str(self.settings["whisper_model"])]
            server_path = GPU_SERVER if self.settings["gpu_enabled"] else CPU_SERVER
            if not os.path.isfile(model_path):
                raise RuntimeError(f"Whisper model is missing: {model_path}")
            if not os.path.isfile(server_path) or not os.access(server_path, os.X_OK):
                raise RuntimeError(f"Whisper server is missing or not executable: {server_path}")
            os.environ.update({
                "WHISPER_MODEL": model_path,
                "WHISPER_SERVER": server_path,
                "VAD_ENABLED": "ON" if self.settings["vad_enabled"] else "OFF",
                "SILERO_THRESHOLD": f"{self.settings['silero_threshold']:.2f}",
                "SILERO_NEG_THRESHOLD": f"{self.settings['silero_neg_threshold']:.2f}",
                "WHISPER_BEAM_SIZE": str(self.settings["whisper_beam_size"]),
                "WHISPER_BEST_OF": str(self.settings["whisper_best_of"]),
                "REGION_MAX_SECONDS": str(self.settings["region_max_seconds"]),
                "BLANK_RETRY_ENABLED": "ON" if self.settings["blank_retry_enabled"] else "OFF",
                "BATCH_FALLBACK_ENABLED": "ON" if self.settings["batch_fallback_enabled"] else "OFF",
                "AUDIO_QUEUE_SIZE": str(self.settings["audio_queue_size"]),
                "WHISPER_SUPPRESS_NST": "ON" if self.settings["whisper_suppress_nst"] else "OFF",
                "WHISPER_FLASH_ATTENTION": "ON" if self.settings["whisper_flash_attention"] else "OFF",
                "GPU_ENABLED": "ON" if self.settings["gpu_enabled"] else "OFF",
                "RUNTIME_SETTINGS_FILE": RUNTIME_SETTINGS_FILE,
                "SUMMARY_ENABLED": "ON" if self.settings["summary_enabled"] else "OFF",
            })
            log_info(
                "CONFIG",
                f"startup model={self.settings['whisper_model']} "
                f"gpu={int(self.settings['gpu_enabled'])} "
                f"vad={int(self.settings['vad_enabled'])} "
                f"queue={self.settings['audio_queue_size']}",
            )
            self.create_ipc()

            self.running = True
            self.paused = False
            self.stopping = False

            self.lines.clear()
            self.summary_payload = None
            self.translation_complete_received = False
            self.translation_ready_received = False
            self.translation_exit_seen = None
            self.shutdown_phase = "idle"
            self.shutdown_deadline = None
            self.shutdown_errors.clear()
            self.summary_btn.configure(state="disabled")
            self.close_summary()
            self.session_language = selected_language
            self.spoken_language.configure(text=selected_language)

            self.set_text(
                "Starting Server..."
            )
            self.controls(
                "Starting...",
                "disabled",
                "disabled",
            )

            self._completion_handled = False

            self.translation_process = (
                self.ctx.Process(
                    target=translation_worker,
                    args=(
                        self.audio_q,
                        self.eof_recv_conn,
                        self.terminal_send_conn,
                        self.control_q,
                        self.cancel_event,
                        self.pause_event,
                        self.ready_event,
                        self.translation_alive_event,
                        self.metrics,
                        self.server_pgid,
                        language_code,
                    ),
                    name="translation-process",
                )
            )

            self.capture_process = (
                self.ctx.Process(
                    target=capture_worker,
                    args=(
                        self.audio_q,
                        self.eof_send_conn,
                        self.control_q,
                        self.cancel_event,
                        self.stop_event,
                        self.pause_event,
                        self.ready_event,
                        self.translation_alive_event,
                        self.metrics,
                    ),
                    name="silero-capture-process",
                )
            )

            try:
                self.translation_process.start()
                self.capture_process.start()
            finally:
                for connection_name in (
                    "eof_recv_conn",
                    "eof_send_conn",
                    "terminal_send_conn",
                ):
                    connection = getattr(self, connection_name)
                    if connection is not None:
                        try:
                            connection.close()
                        except OSError:
                            pass
                        setattr(self, connection_name, None)

        except Exception as exc:
            log_error(
                "APP",
                f"startup failed: {exc}",
            )
            self.begin_shutdown(
                "error",
                str(exc),
            )

    def _resume(self) -> None:
        if self.pause_event is None:
            return

        self.paused = False
        self.pause_event.clear()

        self.controls(
            "Listening...",
            "disabled",
            "normal",
        )

        log_info(
            "APP",
            "resumed",
        )

    def pause(self) -> None:
        if (
            not self.running
            or self.paused
            or self.stopping
        ):
            return

        if self.pause_event is None:
            return

        self.paused = True
        self.pause_event.set()

        self.controls(
            "Paused",
            "normal",
            "disabled",
        )

        log_info(
            "APP",
            "paused",
        )

    def stop(self) -> None:
        """End this session; the next Start reloads the latest saved configuration."""
        if not self.running or self.stopping:
            return
        log_info("APP", "stop requested; ending current session")
        if self.pause_event is not None:
            self.pause_event.clear()
        if self.translation_ready_received:
            if self.stop_event is not None:
                self.stop_event.set()
            self.begin_shutdown("stop", cancel=False)
        else:
            if self.stop_event is not None:
                self.stop_event.set()
            self.begin_shutdown(
                "cancelled",
                "Stopped before translation became ready",
                cancel=True,
            )

    # -------------------------------------------------------------------------
    # Shutdown
    # -------------------------------------------------------------------------

    def begin_shutdown(
        self,
        reason: str,
        detail: str | None = None,
        cancel: bool = True,
    ) -> None:
        if self.stopping:
            current_reason = self.pending_result[0] if self.pending_result else "complete"
            priority = {"complete": 0, "stop": 1, "cancelled": 1, "error": 2, "close": 3}
            if reason == "error" and detail:
                self.shutdown_errors.append(detail)
                log_error("SHUTDOWN", detail)
            if priority.get(reason, 0) > priority.get(current_reason, 0):
                self.pending_result = (reason, detail)
            if reason in {"error", "close"} and self.cancel_event is not None:
                self.cancel_event.set()
            return

        self.stopping = True
        self.pending_result = (
            reason,
            detail,
        )
        self.shutdown_started = time.monotonic()
        if reason == "complete":
            # EOF was processed and the translation worker sent its terminal result.
            # Allow time for both workers to exit naturally.
            self.shutdown_phase = "waiting_for_exit"
            phase_timeout = 15.0

        elif reason == "stop" and self.translation_ready_received:
            self.shutdown_phase = "capture_finalizing"
            phase_timeout = 120.0

        elif reason == "stop":
            self.shutdown_phase = "waiting_for_ready"
            phase_timeout = 30.0

        else:
            self.shutdown_phase = "cancelling"
            phase_timeout = 5.0
        self.shutdown_deadline = self.shutdown_started + phase_timeout
        self.term_sent = None
        self.kill_sent = None

        if (
            cancel
            and self.cancel_event is not None
        ):
            self.cancel_event.set()

        if reason in {"stop", "complete"}:
            status_text = "Finalizing..."
        else:
            status_text = "Stopping..."

        self.controls(
            status_text,
            "disabled",
            "disabled",
            "disabled",
        )

        self.root.after(
            100,
            self.shutdown_step,
        )

    def shutdown_step(self) -> None:
        self.drain_terminal_result()
        forced = self.term_sent is not None or self.kill_sent is not None
        for process, label in (
            (self.capture_process, "capture"),
            (self.translation_process, "translation"),
        ):
            if process is None or process.is_alive() or process.exitcode is None:
                continue
            if process.exitcode != 0 and not forced:
                self.pending_result = (
                    "error",
                    f"{label} exited with code {process.exitcode} during finalization",
                )
                if self.cancel_event is not None:
                    self.cancel_event.set()
            if (
                label == "translation"
                and process.exitcode == 0
                and not self.translation_complete_received
                and not forced
            ):
                now = time.monotonic()
                if self.translation_exit_seen is None:
                    self.translation_exit_seen = now
                elif now - self.translation_exit_seen >= 1.0:
                    self.pending_result = (
                        "error",
                        "translation exited before delivering its terminal result",
                    )

        alive = [
            process
            for process in (
                self.capture_process,
                self.translation_process,
            )
            if (
                process is not None
                and process.is_alive()
            )
        ]

        if not alive:
            self.drain_terminal_result()
            waiting_for_terminal = (
                self.translation_process is not None
                and self.translation_process.exitcode == 0
                and not self.translation_complete_received
                and self.term_sent is None
                and self.kill_sent is None
                and self.translation_exit_seen is not None
                and time.monotonic() - self.translation_exit_seen < 1.0
            )
            if waiting_for_terminal:
                self.root.after(100, self.shutdown_step)
                return
            self.finish_shutdown()
            return

        now = time.monotonic()

        if (
            self.shutdown_deadline is not None
            and now >= self.shutdown_deadline
            and self.term_sent is None
        ):
            for process in alive:
                process.terminate()

            self.term_sent = now

            log_info(
                "APP",
                "worker terminate requested",
            )

        if (
            self.term_sent is not None
            and now - self.term_sent > 3
            and self.kill_sent is None
        ):
            for process in alive:
                if process.is_alive():
                    process.kill()

            self.kill_sent = now
            self._emergency_stop_server_group()

            log_error(
                "APP",
                "worker kill requested",
            )

        self.root.after(
            100,
            self.shutdown_step,
        )

    def _emergency_stop_server_group(self) -> None:
        if self.server_pgid is None:
            return
        pgid = int(self.server_pgid.value)
        if pgid <= 0:
            return
        try:
            os.killpg(pgid, signal.SIGKILL)
            log_error("APP", f"emergency server process-group kill pgid={pgid}")
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            log_error("APP", f"cannot kill server process group pgid={pgid} error={exc}")
        finally:
            self.server_pgid.value = 0

    def finish_shutdown(self) -> None:
        for process in (
            self.capture_process,
            self.translation_process,
        ):
            if process is not None:
                process.join(
                    timeout=0.2
                )

        self.drain_terminal_result()
        self.drain_control_queue()

        if self.pending_result is not None:
            reason, detail = self.pending_result
        elif (
            self.translation_complete_received
            and self.translation_process is not None
            and not self.translation_process.is_alive()
            and self.translation_process.exitcode == 0
        ):
            reason, detail = "complete", None
        elif self.closing:
            reason, detail = "close", None
        else:
            reason, detail = "error", "Session ended without a terminal result."

        self.running = False
        self.paused = False
        self.stopping = False

        self.capture_process = None
        self.translation_process = None

        for ipc_queue in (self.audio_q, self.control_q):
            if ipc_queue is None:
                continue
            try:
                ipc_queue.close()
            except (OSError, ValueError):
                pass
            try:
                ipc_queue.cancel_join_thread()
            except (OSError, ValueError):
                pass
        self.audio_q = None
        self.control_q = None
        if self.terminal_recv_conn is not None:
            try:
                self.terminal_recv_conn.close()
            except OSError:
                pass
        self.eof_recv_conn = None
        self.eof_send_conn = None
        self.terminal_recv_conn = None
        self.terminal_send_conn = None

        self.cancel_event = None
        self.stop_event = None
        self.pause_event = None
        self.ready_event = None
        self.translation_alive_event = None
        self.shutdown_phase = "idle"
        self.shutdown_deadline = None

        self.metrics = None
        self.server_pgid = None

        if reason == "cancelled":
            self.controls(
                "Stopped",
                "normal",
                "disabled",
                "disabled",
            )
            self.set_text(
                detail or "Stopped before translation became ready"
            )

        elif reason == "stop":
            self.controls(
                "Stopped",
                "normal",
                "disabled",
                "disabled",
            )

        elif reason == "complete":
            if self.input_mode.get() == "file":
                completed_status = "Audio Completed"
            else:
                completed_status = "Session Completed"

            self.controls(
                completed_status,
                "normal",
                "disabled",
                "disabled",
            )

        elif self.input_mode.get() == "file":
            self.controls(
                "Audio Completed",
                "normal",
                "disabled",
                "disabled",
            )

        else:
            self.controls(
                "Ready",
                "normal",
                "disabled",
                "disabled",
            )

        if reason == "error":
            self.set_text(
                "Error: "
                f"{detail or 'unknown error'}"
            )

        elif reason == "close":
            self.root.destroy()

        elif reason in {"complete", "stop"}:
            if self.summary_payload is not None:
                log_info(
                    "UI",
                    "opening completed session summary automatically",
                )
                self.root.after(
                    100,
                    self.open_summary,
                )
            else:
                log_info(
                    "UI",
                    "session completed without a summary payload",
                )

    # -------------------------------------------------------------------------
    # Control queue and worker monitoring
    # -------------------------------------------------------------------------

    def drain_terminal_result(self) -> None:
        if self.terminal_recv_conn is None:
            return
        try:
            while self.terminal_recv_conn.poll():
                data = self.terminal_recv_conn.recv()
                if not isinstance(data, dict):
                    self.begin_shutdown("error", "Terminal result is not an object")
                    continue
                if data.get("protocol") != 1 or data.get("kind") != "complete":
                    self.begin_shutdown("error", "Invalid terminal-result protocol")
                    continue
                payload = data.get("summary")
                caption = data.get("caption")
                if payload is not None and not isinstance(payload, dict):
                    self.begin_shutdown("error", "Invalid terminal summary")
                    continue
                if not isinstance(caption, str):
                    self.begin_shutdown("error", "Invalid terminal caption")
                    continue
                if self.translation_complete_received:
                    self.begin_shutdown("error", "Duplicate terminal result")
                    continue
                self.translation_complete_received = True
                self.shutdown_phase = "waiting_for_exit"
                self.shutdown_deadline = time.monotonic() + 10.0
                if isinstance(payload, dict):
                    self.summary_payload = payload
                    self.summary_btn.configure(state="normal")
        except (EOFError, OSError):
            pass

    def _handle_worker_completion(self) -> None:
        """Finalize a normally completed worker session without manual Stop."""

        if getattr(self, "_completion_handled", False):
            log_debug(
                "UI",
                "duplicate worker completion notification ignored",
            )
            return

        self._completion_handled = True

        # The translation worker sends the terminal pipe payload before placing
        # the completion notification on control_q. Read it immediately when
        # available. shutdown_step() will continue checking if pipe delivery is
        # still in progress.
        self.drain_terminal_result()

        log_info(
            "UI",
            "normal worker completion received; beginning graceful cleanup",
        )

        # Do not set cancel_event. The translation worker completed normally and
        # the capture worker should already have delivered EOF and exited.
        self.begin_shutdown(
            "complete",
            cancel=False,
        )

    def handle_control_message(self, message: Any) -> None:
        if not isinstance(message, tuple) or not message:
            return
        kind = message[0]
        data = message[1] if len(message) > 1 else None
        if kind == "ready":
            if self.stopping:
                log_debug("UI", "ignoring late ready during shutdown")
                return
            self.translation_ready_received = True
            if self.running and not self.paused:
                self.controls("Listening...", "disabled", "normal", "normal")
        elif kind == "caption":
            current_reason = self.pending_result[0] if self.pending_result else None
            if (
                isinstance(data, str)
                and (
                    not self.stopping
                    or current_reason in {"stop", "complete"}
                )
            ):
                self.append_caption(data)
            elif isinstance(data, str):
                log_debug("UI", f"discarding late caption during {current_reason}")
            if self.running and not self.paused and not self.stopping:
                self.controls("Listening...", "disabled", "normal")
        elif kind == "status":
            if isinstance(data, str):
                if data == "finalizing:draining":
                    self.shutdown_phase = "draining_audio"
                    self.shutdown_deadline = time.monotonic() + 120.0
                    self.status.configure(text="Finalizing audio...")
                elif data == "finalizing:summary":
                    self.shutdown_phase = "generating_summary"
                    self.shutdown_deadline = time.monotonic() + 120.0
                    self.status.configure(text="Generating summary...")
                else:
                    self.status.configure(text=data)
        elif kind == "cancelled":
            self.begin_shutdown("cancelled", str(data) if data else None, cancel=True)
        elif kind == "warning":
            if isinstance(data, str):
                self.status.configure(text=data)
                log_warning("UI", data)
        elif kind == "complete":
            log_info(
                "UI",
                "worker completion received; finalizing session automatically",
            )

            self._handle_worker_completion()
        elif kind == "error":
            self.begin_shutdown("error", str(data) if data is not None else "unknown error")

    def drain_control_queue(self) -> None:
        if self.control_q is None:
            return
        while True:
            try:
                message = self.control_q.get_nowait()
            except queue.Empty:
                return
            self.handle_control_message(message)

    def poll_control(self) -> None:
        self.drain_control_queue()
        if not self.closing:
            self.root.after(100, self.poll_control)


    def monitor_processes(self) -> None:
        if (
            self.running
            and not self.stopping
        ):
            for process, label in (
                (
                    self.capture_process,
                    "capture",
                ),
                (
                    self.translation_process,
                    "translation",
                ),
            ):
                if (
                    process is not None
                    and not process.is_alive()
                    and process.exitcode
                    not in (0, None)
                ):
                    self.begin_shutdown(
                        "error",
                        (
                            f"{label} exited with "
                            f"code {process.exitcode}"
                        ),
                    )
                    break

        if not self.closing:
            self.root.after(
                500,
                self.monitor_processes,
            )

    # -------------------------------------------------------------------------
    # Window lifecycle
    # -------------------------------------------------------------------------

    def close(self) -> None:
        if self.closing:
            return
        self.close_settings()
        self.closing = True
        if self.stopping:
            self.pending_result = ("close", None)
            if self.cancel_event is not None:
                self.cancel_event.set()
            self.controls("Closing...", "disabled", "disabled", "disabled")
        elif self.running:
            self.begin_shutdown("close")
        else:
            self.root.destroy()

    def run(self) -> None:
        log_info(
            "UI",
            (
                "responsive layout ready "
                f"screen="
                f"{self.root.winfo_screenwidth()}x"
                f"{self.root.winfo_screenheight()} "
                f"default_input="
                f"{self.input_mode.get()!r} "
                f"default_language="
                f"{self.language.get()!r}"
            ),
        )

        self.root.mainloop()