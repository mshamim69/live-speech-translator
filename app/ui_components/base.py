"""Shared state delegation for UI components."""

from typing import Any


class AppComponent:
    """Delegate shared application state without duplicating window state."""

    def __init__(self, app: Any) -> None:
        object.__setattr__(self, "app", app)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.app, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "app":
            object.__setattr__(self, name, value)
        else:
            setattr(self.app, name, value)

    def _make_window_draggable(self, window, drag_widget):
        drag_state = {
            "x": 0,
            "y": 0,
        }

        def start_drag(event):
            drag_state["x"] = event.x_root - window.winfo_x()
            drag_state["y"] = event.y_root - window.winfo_y()

        def do_drag(event):
            x = event.x_root - drag_state["x"]
            y = event.y_root - drag_state["y"]
            window.geometry(f"+{x}+{y}")

        drag_widget.bind("<ButtonPress-1>", start_drag)
        drag_widget.bind("<B1-Motion>", do_drag)
