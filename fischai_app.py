"""Windows entry point for FischAI's supervised live-learning app."""

from __future__ import annotations

import traceback
import tkinter as tk
from tkinter import messagebox


def main() -> None:
    try:
        from real_game.live_learning import main as run_live_learning
        run_live_learning()
    except Exception as exc:
        details = traceback.format_exc()
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "FischAI could not start",
                f"{exc}\\n\\nMake sure the game is visible and try again.\\n\\nDetails:\\n{details[-2500:]}",
            )
            root.destroy()
        except Exception:
            raise


if __name__ == "__main__":
    main()
