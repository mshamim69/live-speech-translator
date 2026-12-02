from __future__ import annotations

from typing import Any

import tkinter as tk
from tkinter import ttk

from app.engine import FONT
from app.ui_components.base import AppComponent
from app.ui_constants import (
    CAPTION_FG,
    CLOSE_BG,
    DARK_ORANGE,
    ORANGE,
    SUMMARY_BG,
    SUMMARY_PANEL_BG,
)

class SummaryWindow(AppComponent):
    """Own the session summary window and its presentation."""

    def close_summary(self) -> None:
        window = self.summary_window
        self.summary_window = None
        if window is not None:
            try:
                if window.winfo_exists():
                    window.destroy()
            except tk.TclError:
                pass


    def open_summary(self) -> None:
        if not self.summary_payload:
            return

        if self.summary_window is not None:
            try:
                if self.summary_window.winfo_exists():
                    self.summary_window.deiconify()
                    self.summary_window.lift()
                    self.summary_window.focus_force()
                    return
            except tk.TclError:
                self.summary_window = None

        window = tk.Toplevel(self.root)
        self.summary_window = window
        window.title("Translation Summary")
        window.configure(bg=SUMMARY_BG)
        window.overrideredirect(False)
        window.resizable(True, True)
        window.protocol("WM_DELETE_WINDOW", self.close_summary)
        window.bind("<Escape>", lambda _event: self.close_summary())

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        width = min(900, max(520, sw - 120))
        height = min(760, max(440, sh - 120))
        window.geometry(
            f"{width}x{height}+{max(0, (sw - width) // 2)}+{max(0, (sh - height) // 2)}"
        )
        window.minsize(min(520, width), min(440, height))

        header = tk.Frame(
            window,
            bg=SUMMARY_BG,
            padx=18,
            pady=14,
            cursor="fleur",
        )
        header.pack(fill="x")

        language_label = tk.Label(
            header,
            text="Language: ",
            bg=SUMMARY_BG,
            fg=CAPTION_FG,
            font=(FONT, 12, "bold"),
            cursor="fleur",
        )
        language_label.pack(side="left")

        language_value = tk.Label(
            header,
            text=self.session_language,
            bg=SUMMARY_BG,
            fg=DARK_ORANGE,
            font=(FONT, 12, "bold"),
            cursor="fleur",
        )
        language_value.pack(side="left")

        tk.Button(
            header,
            text="Close",
            command=self.close_summary,
            bg=CLOSE_BG,
            fg="white",
            relief="flat",
            padx=12,
            pady=6,
        ).pack(side="right")

        self._make_window_draggable(window, header)
        self._make_window_draggable(window, language_label)
        self._make_window_draggable(window, language_value)

        body = tk.Frame(window, bg=SUMMARY_BG, padx=18, pady=4)
        body.pack(fill="both", expand=True)
        canvas = tk.Canvas(body, bg=SUMMARY_BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
        content = tk.Frame(canvas, bg=SUMMARY_BG)
        content_id = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        content.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(content_id, width=event.width),
        )

        payload = self.summary_payload
        if "error" in payload:
            self._summary_section(content, "SUMMARY", f"Summary failed: {payload['error']}")
        else:
            self._summary_section(content, "SUMMARY", str(payload.get("summary", "")))
            keywords = payload.get("keywords", [])
            keyword_text = ", ".join(str(item) for item in keywords) if keywords else "None"
            self._summary_section(content, "KEYWORDS", keyword_text)
            self._summary_section(content, "SENTIMENT", str(payload.get("sentiment", "")))


        window.update_idletasks()
        window.lift()
        window.focus_force()


    def _summary_section(self, parent: tk.Widget, title: str, text: str) -> None:
        frame = tk.Frame(parent, bg=SUMMARY_PANEL_BG, padx=14, pady=12)
        frame.pack(fill="x", pady=(0, 12))
        tk.Label(
            frame,
            text=title,
            bg=SUMMARY_PANEL_BG,
            fg=ORANGE,
            font=(FONT, 14, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            frame,
            text=text,
            bg=SUMMARY_PANEL_BG,
            fg=CAPTION_FG,
            font=(FONT, 12),
            justify="left",
            anchor="nw",
            wraplength=800,
        ).pack(fill="x", pady=(8, 0))
