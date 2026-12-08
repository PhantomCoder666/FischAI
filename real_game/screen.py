"""Capture and inspect a user-selected region of the desktop.

This module only reads pixels from the visible desktop. It does not inspect
Roblox internals, read game memory, inject code, or send input to the game.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mss
import numpy as np

from real_game.vision import annotate_objects, find_color_objects, hsv_mask, motion_mask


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


def inspect(monitor_index: int = 1, fps: int = 15, calibrate: bool = False,
            min_area: float = 25.0,
            threshold_file: Path = Path("config/vision_thresholds.json")) -> None:
    """Preview motion and colour candidates in a selected visible-screen region.

    Use --calibrate to adjust HSV trackbars. Press S to save the selected bounds.
    """
    x, y, width, height = select_region(monitor_index)
    delay = max(1, int(1000 / max(1, fps)))
    previous_gray: np.ndarray | None = None
    lower = [0, 80, 80]
    upper = [179, 255, 255]
    if threshold_file.exists():
        try:
            saved = json.loads(threshold_file.read_text(encoding="utf-8"))
            lower = [int(value) for value in saved["lower"]]
            upper = [int(value) for value in saved["upper"]]
        except (OSError, ValueError, KeyError, TypeError):
            print(f"Could not read {threshold_file}; using default HSV bounds.")

    window = "FischAI - visible screen analysis (Q to quit)"
    mask_window = "FischAI - calibrated colour mask"
    motion_window = "FischAI - motion mask"
    if calibrate:
        cv2.namedWindow("HSV calibration")
        cv2.createTrackbar("H low", "HSV calibration", lower[0], 179, lambda _: None)
        cv2.createTrackbar("H high", "HSV calibration", upper[0], 179, lambda _: None)
        cv2.createTrackbar("S low", "HSV calibration", lower[1], 255, lambda _: None)
        cv2.createTrackbar("S high", "HSV calibration", upper[1], 255, lambda _: None)
        cv2.createTrackbar("V low", "HSV calibration", lower[2], 255, lambda _: None)
        cv2.createTrackbar("V high", "HSV calibration", upper[2], 255, lambda _: None)

    print("Live preview: Q quits. The green boxes are generic colour candidates, not confirmed Fisch objects.")
    if calibrate:
        print("Adjust the HSV trackbars; press S to save the current colour bounds.")
    try:
        while True:
            frame = capture_monitor(monitor_index)
            roi = frame[y:y + height, x:x + width].copy()
            if calibrate:
                lower = [cv2.getTrackbarPos(name, "HSV calibration")
                         for name in ("H low", "S low", "V low")]
                upper = [cv2.getTrackbarPos(name, "HSV calibration")
                         for name in ("H high", "S high", "V high")]
                lower[1] = min(lower[1], upper[1])
                lower[2] = min(lower[2], upper[2])

            mask = hsv_mask(roi, lower, upper)
            objects = find_color_objects(mask, min_area=min_area)
            motion, motion_pixels, previous_gray = motion_mask(roi, previous_gray)
            preview = annotate_objects(roi, objects)
            cv2.putText(preview, f"Colour candidates: {len(objects)} | Changed pixels: {motion_pixels}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2)
            cv2.imshow(window, preview)
            cv2.imshow(mask_window, mask)
            cv2.imshow(motion_window, motion)
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and calibrate:
                threshold_file.parent.mkdir(parents=True, exist_ok=True)
                threshold_file.write_text(json.dumps({"lower": lower, "upper": upper}, indent=2),
                                          encoding="utf-8")
                print(f"Saved HSV bounds to {threshold_file}")
            time.sleep(0.001)
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a visible game screen region with OpenCV")
    parser.add_argument("--monitor", type=int, default=1, help="mss monitor index (default: 1)")
    parser.add_argument("--fps", type=int, default=15, help="preview refresh rate")
    parser.add_argument("--calibrate", action="store_true",
                        help="show HSV trackbars and save thresholds with S")
    parser.add_argument("--min-area", type=float, default=25.0,
                        help="minimum contour area for a colour candidate")
    parser.add_argument("--threshold-file", type=Path, default=Path("config/vision_thresholds.json"))
    args = parser.parse_args()
    inspect(args.monitor, args.fps, args.calibrate, args.min_area, args.threshold_file)


if __name__ == "__main__":
    main()
