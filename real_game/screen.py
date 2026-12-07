"""Capture and inspect a user-selected region of the desktop.

This module only reads pixels from the visible desktop. It does not inspect
Roblox internals, read game memory, inject code, or send input to the game.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mss
import numpy as np


def capture_monitor(monitor_index: int = 1) -> np.ndarray:
    """Return a BGR screenshot of a monitor (1 is the primary monitor)."""
    with mss.mss() as grabber:
        if monitor_index < 1 or monitor_index >= len(grabber.monitors):
            raise ValueError(
                f"Monitor {monitor_index} is unavailable; choose 1..{len(grabber.monitors) - 1}."
            )
        shot = np.asarray(grabber.grab(grabber.monitors[monitor_index]))
        return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


def select_region(monitor_index: int = 1) -> tuple[int, int, int, int]:
    """Let the user draw a rectangle around the visible fishing UI."""
    frame = capture_monitor(monitor_index)
    print("Drag a rectangle around the fishing minigame, then press ENTER or SPACE.")
    print("Press C to cancel.")
    x, y, width, height = cv2.selectROI("Select Fisch UI region", frame, False, False)
    cv2.destroyWindow("Select Fisch UI region")
    if width <= 0 or height <= 0:
        raise RuntimeError("No screen region selected.")
    return int(x), int(y), int(width), int(height)


def inspect(monitor_index: int = 1, fps: int = 15) -> None:
    """Show a live, annotated preview of the selected visible screen region."""
    x, y, width, height = select_region(monitor_index)
    delay = max(1, int(1000 / max(1, fps)))
    previous_gray: np.ndarray | None = None
    print("Live preview started. Press Q in the preview window to quit.")
    try:
        while True:
            frame = capture_monitor(monitor_index)
            roi = frame[y:y + height, x:x + width].copy()
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            if previous_gray is not None:
                delta = cv2.absdiff(previous_gray, gray)
                motion = cv2.threshold(delta, 18, 255, cv2.THRESH_BINARY)[1]
                motion_pixels = int(cv2.countNonZero(motion))
                cv2.putText(roi, f"Changed pixels: {motion_pixels}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 40), 2)
            previous_gray = gray
            cv2.imshow("FischAI - visible screen analysis (Q to quit)", roi)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                break
            time.sleep(0.001)
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a visible game screen region with OpenCV")
    parser.add_argument("--monitor", type=int, default=1, help="mss monitor index (default: 1)")
    parser.add_argument("--fps", type=int, default=15, help="preview refresh rate")
    args = parser.parse_args()
    inspect(args.monitor, args.fps)


if __name__ == "__main__":
    main()
