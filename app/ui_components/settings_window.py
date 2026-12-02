from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from app.engine import AUDIO_QUEUE_SIZE, FONT
from app.ui_components.base import AppComponent
from app.logging_utils import log_error, log_info
from app.languages import LANGUAGES, LANGUAGE_NAMES
from app.ui_constants import (
    BROWSE_BG,
    DEFAULT_BROWSE_DIR,
    DEFAULT_SETTINGS,
    DOCK_BG,
    MODEL_FILES,
    PAUSE_ACTIVE_BG,
    PAUSE_BG,
    ROOT_BG,
    RUNTIME_SETTINGS_FILE,
    SETTINGS_FILE,
    START_ACTIVE_BG,
    START_BG,
    TITLE_FG,
    MUTED_FG,
)



class SettingsWindow(AppComponent):
    """Own the settings dialog, validation, and persistence workflow."""

    def _load_settings_file(self) -> dict[str, Any]:
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as handle:
                value = json.load(handle)
            if isinstance(value, dict):
                return value
            log_error("CONFIG", f"ignored non-object settings file path={SETTINGS_FILE!r}")
        except FileNotFoundError:
            log_info("CONFIG", f"using defaults; settings file not found path={SETTINGS_FILE!r}")
        except (OSError, ValueError, TypeError) as exc:
            log_error("CONFIG", f"settings load failed path={SETTINGS_FILE!r} error={exc}")
        return {}


    def _validate_engine_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        clean = dict(DEFAULT_SETTINGS)
        model = str(values.get("whisper_model", clean["whisper_model"]))
        clean["whisper_model"] = model if model in MODEL_FILES else "medium"
        for name in (
            "vad_enabled", "blank_retry_enabled", "batch_fallback_enabled",
            "whisper_suppress_nst", "whisper_flash_attention", "gpu_enabled",
            "summary_enabled",
        ):
            clean[name] = bool(values.get(name, clean[name]))
        clean["silero_threshold"] = min(0.95, max(0.05, float(values.get("silero_threshold", 0.35))))
        clean["silero_neg_threshold"] = min(0.90, max(0.0, float(values.get("silero_neg_threshold", 0.20))))
        if clean["silero_neg_threshold"] >= clean["silero_threshold"]:
            clean["silero_neg_threshold"] = max(0.0, clean["silero_threshold"] - 0.05)
        clean["whisper_beam_size"] = min(5, max(1, int(values.get("whisper_beam_size", 1))))
        clean["whisper_best_of"] = min(5, max(1, int(values.get("whisper_best_of", 1))))
        clean["region_max_seconds"] = min(100, max(5, int(values.get("region_max_seconds", 30))))
        clean["audio_queue_size"] = min(10, max(2, int(values.get("audio_queue_size", AUDIO_QUEUE_SIZE))))
        return clean


    def _atomic_write_json(self, path: str, payload: dict[str, Any]) -> None:
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".config-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=4, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


    def _toggle(self, parent: tk.Widget, text: str, variable: tk.BooleanVar, row: int, column: int) -> None:
        frame = tk.Frame(parent, bg=ROOT_BG, padx=9, pady=7)
        frame.grid(row=row, column=column, sticky="ew", padx=5, pady=4)
        frame.grid_columnconfigure(0, weight=1)
        tk.Label(frame, text=text, bg=ROOT_BG, fg="white").grid(row=0, column=0, sticky="w")
        button = tk.Button(frame, width=7, relief="flat", bd=0, cursor="hand2")
        def refresh(*_args: Any) -> None:
            enabled = variable.get()
            button.configure(
                text="ON" if enabled else "OFF",
                bg=START_BG if enabled else PAUSE_BG,
                fg="white",
                activebackground=START_ACTIVE_BG if enabled else PAUSE_ACTIVE_BG,
                activeforeground="white",
            )
        variable.trace_add("write", refresh)
        button.configure(command=lambda: variable.set(not variable.get()))
        refresh()
        button.grid(row=0, column=1)


    def _field(self, parent: tk.Widget, label: str, variable: tk.Variable, row: int, column: int) -> None:
        frame = tk.Frame(parent, bg=DOCK_BG)
        frame.grid(row=row, column=column, sticky="ew", padx=5, pady=5)
        tk.Label(frame, text=label, bg=DOCK_BG, fg=MUTED_FG, anchor="w").pack(fill="x")
        tk.Entry(frame, textvariable=variable, bg="#052f49", fg="white", insertbackground="white", relief="flat").pack(fill="x", ipady=6)


    def _combo(self, parent: tk.Widget, label: str, variable: tk.Variable, values: Any, row: int, column: int) -> ttk.Combobox:
        frame = tk.Frame(parent, bg=DOCK_BG)
        frame.grid(row=row, column=column, sticky="ew", padx=5, pady=5)
        tk.Label(frame, text=label, bg=DOCK_BG, fg=MUTED_FG, anchor="w").pack(fill="x")
        combo = ttk.Combobox(frame, textvariable=variable, values=values, state="readonly", style="Translator.TCombobox")
        combo.pack(fill="x")
        return combo


    def _scale(self, parent: tk.Widget, label: str, variable: tk.Variable, minimum: float, maximum: float, resolution: float, row: int, column: int) -> None:
        frame = tk.Frame(parent, bg=DOCK_BG)
        frame.grid(row=row, column=column, sticky="ew", padx=5, pady=5)
        caption = tk.Label(frame, bg=DOCK_BG, fg=MUTED_FG, anchor="w")
        caption.pack(fill="x")
        def refresh(*_args: Any) -> None:
            value = float(variable.get())
            caption.configure(text=f"{label}: {value:.2f}" if resolution < 1 else f"{label}: {int(value)}")
        tk.Scale(frame, from_=minimum, to=maximum, resolution=resolution, orient="horizontal", variable=variable, showvalue=False, bg=DOCK_BG, troughcolor="#052f49", highlightthickness=0).pack(fill="x")
        variable.trace_add("write", refresh)
        refresh()

    def open_settings(self) -> None:
        if self.stopping:
            messagebox.showinfo(
                "Settings unavailable",
                "Wait for the current session to finish stopping.",
                parent=self.root,
            )
            return
        if self.settings_window is not None and self.settings_window.winfo_exists():
            self.settings_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.overrideredirect(False)
        window.resizable(True, True)
        self.settings_window = window

        window.title("Configuration")
        window.configure(bg=DOCK_BG)
        window.protocol("WM_DELETE_WINDOW", self.close_settings)
        window.bind("<Escape>", lambda _event: self.close_settings())
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width, height = min(760, sw - 40), min(820, sh - 40)
        window.geometry(f"{width}x{height}+{max(0, (sw-width)//2)}+{max(0, (sh-height)//2)}")
        window.minsize(min(600, width), min(560, height))

        v: dict[str, tk.Variable] = {
            "language": tk.StringVar(value=self.language.get()),
            "input_mode": tk.StringVar(value=self.input_mode.get()),
            "file_path": tk.StringVar(value=self.file_path.get()),
            "whisper_model": tk.StringVar(value=str(self.settings["whisper_model"])),
            "vad_enabled": tk.BooleanVar(value=bool(self.settings["vad_enabled"])),
            "silero_threshold": tk.DoubleVar(value=float(self.settings["silero_threshold"])),
            "silero_neg_threshold": tk.DoubleVar(value=float(self.settings["silero_neg_threshold"])),
            "whisper_beam_size": tk.IntVar(value=int(self.settings["whisper_beam_size"])),
            "whisper_best_of": tk.IntVar(value=int(self.settings["whisper_best_of"])),
            "region_max_seconds": tk.StringVar(value=str(self.settings["region_max_seconds"])),
            "audio_queue_size": tk.StringVar(value=str(self.settings["audio_queue_size"])),
            "blank_retry_enabled": tk.BooleanVar(value=bool(self.settings["blank_retry_enabled"])),
            "batch_fallback_enabled": tk.BooleanVar(value=bool(self.settings["batch_fallback_enabled"])),
            "whisper_suppress_nst": tk.BooleanVar(value=bool(self.settings["whisper_suppress_nst"])),
            "whisper_flash_attention": tk.BooleanVar(value=bool(self.settings["whisper_flash_attention"])),
            "gpu_enabled": tk.BooleanVar(value=bool(self.settings["gpu_enabled"])),
            "summary_enabled": tk.BooleanVar(value=bool(self.settings["summary_enabled"])),
        }
        self.setting_vars = v
        header = tk.Frame(
            window,
            bg=DOCK_BG,
            padx=16,
            pady=12,
            cursor="fleur",
        )
        header.pack(fill="x")
        settings_title = tk.Label(
            header,
            text="Configuration",
            bg=DOCK_BG,
            fg=TITLE_FG,
            font=(FONT, 18, "bold"),
            cursor="fleur",
        )
        settings_title.pack(anchor="w")
        self._make_window_draggable(window, header)
        self._make_window_draggable(window, settings_title)
        footer = tk.Frame(window, bg=DOCK_BG, padx=12, pady=10)
        footer.pack(side="bottom", fill="x")
        tk.Button(
            footer, text="Cancel", command=self.close_settings,
            bg=BROWSE_BG, fg="white", relief="flat", padx=14, pady=8,
        ).pack(side="right", padx=(8, 0))
        tk.Button(
            footer, text="Apply", command=self.apply_settings,
            bg=START_BG, fg="white", relief="flat", padx=14, pady=8,
        ).pack(side="right")

        scroll_container = tk.Frame(window, bg=DOCK_BG)
        scroll_container.pack(side="top", fill="both", expand=True, padx=(12, 0))
        scroll_container.grid_rowconfigure(0, weight=1)
        scroll_container.grid_columnconfigure(0, weight=1)
        canvas = tk.Canvas(
            scroll_container, bg=DOCK_BG, highlightthickness=0, borderwidth=0,
        )
        bar = ttk.Scrollbar(scroll_container, orient="vertical", command=canvas.yview)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        body = tk.Frame(canvas, bg=DOCK_BG)
        item = canvas.create_window((0, 0), window=body, anchor="nw")

        def update_scrollregion(_event: tk.Event | None = None) -> None:
            bounds = canvas.bbox("all")
            if bounds is not None:
                canvas.configure(scrollregion=bounds)

        def resize_body(event: tk.Event) -> None:
            canvas.itemconfigure(item, width=event.width)

        def scroll_settings(event: tk.Event) -> str:
            number = getattr(event, "num", None)
            delta = int(getattr(event, "delta", 0))
            if number == 4:
                units = -1
            elif number == 5:
                units = 1
            elif delta:
                units = int(-delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
            else:
                return "break"
            canvas.yview_scroll(units, "units")
            return "break"

        body.bind("<Configure>", update_scrollregion)
        canvas.bind("<Configure>", resize_body)
        for widget in (canvas, body):
            widget.bind("<MouseWheel>", scroll_settings)
            widget.bind("<Button-4>", scroll_settings)
            widget.bind("<Button-5>", scroll_settings)
        canvas.configure(yscrollcommand=bar.set)
        def section(title: str, note: str = "") -> tk.Frame:
            outer = tk.LabelFrame(body, text=title + (f" · {note}" if note else ""), bg=DOCK_BG, fg=TITLE_FG, padx=8, pady=8)
            outer.pack(fill="x", padx=5, pady=6)
            outer.grid_columnconfigure((0, 1), weight=1)
            return outer
        inp = section("Input & Language")
        first_combo = self._combo(inp, "Language", v["language"], LANGUAGE_NAMES, 0, 0)
        self._combo(inp, "Input Mode", v["input_mode"], ("microphone", "file"), 0, 1)
        file_row = tk.Frame(inp, bg=DOCK_BG)
        file_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
        file_row.grid_columnconfigure(0, weight=1)
        self.settings_file_entry = tk.Entry(file_row, textvariable=v["file_path"], bg="#052f49", fg="white", relief="flat")
        self.settings_file_entry.grid(row=0, column=0, sticky="ew", ipady=6, padx=(0, 8))
        self.settings_browse = tk.Button(file_row, text="Browse...", command=self.choose_settings_file, bg=BROWSE_BG, fg="white", relief="flat")
        self.settings_browse.grid(row=0, column=1)
        v["input_mode"].trace_add("write", self._refresh_file_controls)
        self._refresh_file_controls()
        whisper = section("Whisper", "next Start")
        self._combo(whisper, "Model", v["whisper_model"], tuple(MODEL_FILES), 0, 0)
        self._scale(whisper, "Beam Size", v["whisper_beam_size"], 1, 5, 1, 1, 0)
        self._scale(whisper, "Best Of", v["whisper_best_of"], 1, 5, 1, 1, 1)
        self._toggle(whisper, "Suppress NST", v["whisper_suppress_nst"], 2, 0)
        self._toggle(whisper, "Flash Attention", v["whisper_flash_attention"], 2, 1)
        self._toggle(whisper, "GPU Enabled", v["gpu_enabled"], 3, 0)
        vad = section("Voice Activity Detection")
        self._toggle(vad, "VAD Enabled", v["vad_enabled"], 0, 0)
        self._scale(vad, "Silero Threshold", v["silero_threshold"], 0.0, 1.0, 0.05, 1, 0)
        self._scale(vad, "Silero Negative Threshold", v["silero_neg_threshold"], 0.0, 1.0, 0.05, 1, 1)
        recovery = section("Audio & Recovery", "next Start")
        self._field(recovery, "Region Max Seconds (5–100)", v["region_max_seconds"], 0, 0)
        self._field(recovery, "Audio Queue Size (2–10)", v["audio_queue_size"], 0, 1)
        self._toggle(recovery, "Blank Retry", v["blank_retry_enabled"], 1, 0)
        self._toggle(recovery, "Batch Fallback", v["batch_fallback_enabled"], 1, 1)
        summary_section = section("Summary", "next Start")
        self._toggle(summary_section, "Summary Enabled", v["summary_enabled"], 0, 0)
        window.update_idletasks()
        update_scrollregion()
        window.after_idle(first_combo.focus_set)


    def _refresh_file_controls(self, *_args: Any) -> None:
        file_mode = self.setting_vars["input_mode"].get() == "file"
        state = "normal" if file_mode else "disabled"
        self.settings_file_entry.configure(state=state)
        self.settings_browse.configure(state=state)


    def choose_settings_file(self) -> None:
        initial = str(self.settings_data.get("last_audio_directory", DEFAULT_BROWSE_DIR))
        if not os.path.isdir(initial):
            initial = DEFAULT_BROWSE_DIR if os.path.isdir(DEFAULT_BROWSE_DIR) else os.getcwd()
        selected = filedialog.askopenfilename(parent=self.settings_window, title="Select WAV file", initialdir=initial, filetypes=[("WAV audio", "*.wav"), ("All files", "*")])
        if selected:
            self.setting_vars["file_path"].set(selected)


    def apply_settings(self) -> None:
        try:
            language = str(self.setting_vars["language"].get())
            mode = str(self.setting_vars["input_mode"].get())
            file_path = str(self.setting_vars["file_path"].get()).strip()
            if language not in LANGUAGES:
                raise ValueError("Select a valid language.")
            if mode not in {"file", "microphone"}:
                raise ValueError("Select File or Microphone input.")
            if mode == "file" and not os.path.isfile(file_path):
                raise ValueError("Select an existing WAV audio file.")
            engine = self._validate_engine_settings({k: value.get() for k, value in self.setting_vars.items() if k not in {"language", "input_mode", "file_path"}})
            persisted = dict(engine)
            persisted.update(
                language=language,
                input_mode=mode,
                file_path=file_path,
                last_audio_directory=(
                    os.path.dirname(file_path) if file_path else DEFAULT_BROWSE_DIR
                ),
            )
            self._atomic_write_json(SETTINGS_FILE, persisted)
            self._atomic_write_json(RUNTIME_SETTINGS_FILE, {"silero_threshold": engine["silero_threshold"], "silero_neg_threshold": engine["silero_neg_threshold"], "updated_at": time.time()})
            self.settings_data = persisted
            if self.running:
                self.settings["silero_threshold"] = engine["silero_threshold"]
                self.settings["silero_neg_threshold"] = engine["silero_neg_threshold"]
                log_info(
                    "CONFIG",
                    f"runtime VAD applied threshold={engine['silero_threshold']:.2f} "
                    f"neg_threshold={engine['silero_neg_threshold']:.2f}; "
                    "other changes saved for next Start",
                )
            else:
                self.settings = engine
                self.language.set(language)
                self.spoken_language.configure(text=language)
                self.input_mode.set(mode)
                self.file_path.set(file_path)
                log_info(
                    "CONFIG",
                    f"applied model={engine['whisper_model']} mode={mode} "
                    f"language={language} gpu={int(engine['gpu_enabled'])} "
                    f"vad={int(engine['vad_enabled'])}",
                )
            self.close_settings()
        except (OSError, ValueError, TypeError) as exc:
            log_error("CONFIG", f"apply failed error={exc}")
            if self.settings_message is not None:
                self.settings_message.set(str(exc))
            messagebox.showerror("Invalid configuration", str(exc), parent=self.settings_window)


    def close_settings(self) -> None:
        window = self.settings_window
        self.settings_window = None
        self.settings_message = None
        if window is None:
            return
        try:
            if window.grab_current() == window:
                window.grab_release()
        except tk.TclError:
            pass
        try:
            if window.winfo_exists():
                window.destroy()
        except tk.TclError:
            pass
