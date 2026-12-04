from __future__ import annotations

from pathlib import Path


class FolderPickerUnavailableError(RuntimeError):
    pass


def select_photo_directory() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise FolderPickerUnavailableError(
            "The native folder picker is unavailable in this Python installation."
        ) from exc

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            parent=root,
            title="Select photo directory",
            mustexist=True,
        )
    except tk.TclError as exc:
        raise FolderPickerUnavailableError(
            f"The native folder picker could not be opened: {exc}"
        ) from exc
    finally:
        if root is not None:
            root.destroy()

    return Path(selected).resolve() if selected else None


__all__ = ["FolderPickerUnavailableError", "select_photo_directory"]
