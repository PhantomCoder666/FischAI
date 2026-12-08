"""Small Windows entry point for the FischAI visible-screen app."""

from __future__ import annotations

import traceback
import tkinter as tk
from tkinter import messagebox


def main() -> None:
    try:
        from real_game.screen import main as run_screen_watcher
        run_screen_watcher()
    except Exception as exc:  # show useful feedback in a windowed executable
        details = traceback.format_exc()
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "FischAI could not start",
                f"{exc}\n\nCheck that Fisch is visible and try again.\n\nDetails:\n{details[-2500:]}",
            )
            root.destroy()
        except Exception:
            raise


if __name__ == "__main__":
    main()
