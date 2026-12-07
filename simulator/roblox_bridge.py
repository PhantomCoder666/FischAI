"""Experimental screen-based bridge for the real Roblox Fisch minigame.

This uses ordinary desktop screenshots and mouse input; it does not inject into
Roblox, inspect game memory, or call private game remotes. The screen region and
HSV colors must be calibrated for the user's UI before enabling input.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import mss
import numpy as np
import pyautogui


@dataclass
class VisionConfig:
    x: int
    y: int
    width: int
    height: int
    # Fisch's minigame colors/UI can vary. Tune these HSV ranges from a screenshot.
    fish_lower: tuple[int, int, int] = (0, 0, 190)
    fish_upper: tuple[int, int, int] = (180, 75, 255)
    bar_lower: tuple[int, int, int] = (35, 45, 70)
    bar_upper: tuple[int, int, int] = (100, 255, 255)
    min_area: int = 5


def largest_center(mask: np.ndarray, min_area: int) -> float | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not candidates:
        return None
    contour = max(candidates, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if not moments["m00"]:
        return None
    return float(moments["m10"] / moments["m00"])


def detect(frame: np.ndarray, config: VisionConfig) -> tuple[float | None, float | None]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    fish_mask = cv2.inRange(hsv, np.array(config.fish_lower), np.array(config.fish_upper))
    bar_mask = cv2.inRange(hsv, np.array(config.bar_lower), np.array(config.bar_upper))
    # Remove isolated pixels; retain the largest connected visual feature.
    kernel = np.ones((3, 3), np.uint8)
    fish_mask = cv2.morphologyEx(fish_mask, cv2.MORPH_OPEN, kernel)
    bar_mask = cv2.morphologyEx(bar_mask, cv2.MORPH_OPEN, kernel)
    return largest_center(fish_mask, config.min_area), largest_center(bar_mask, config.min_area)


def run(args: argparse.Namespace) -> None:
    config = VisionConfig(args.x, args.y, args.width, args.height)
    print("FischAI Roblox screen bridge")
    print("Focus Roblox and open the fishing minigame.")
    print("Press Ctrl+C in this terminal to stop. Mouse input stays disabled unless --enable-input is supplied.")
    print("This is a calibration prototype: confirm the detected fish/bar positions before enabling input.")
    held = False
    previous_error = 0.0
    try:
        with mss.mss() as capture:
            monitor = {"left": config.x, "top": config.y, "width": config.width, "height": config.height}
            while True:
                shot = np.array(capture.grab(monitor))
                frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                fish_x, bar_x = detect(frame, config)
                if fish_x is None or bar_x is None:
                    if held and args.enable_input:
                        pyautogui.mouseUp()
                        held = False
                    print("No reliable fish/bar detection; input released. Check ROI and HSV colors.", end="\r", flush=True)
                    time.sleep(1.0 / args.fps)
                    continue

                error = fish_x - bar_x
                # Hold to move the bar toward the fish; release to let it move back.
                should_hold = error > args.deadzone
                if abs(error) <= args.deadzone:
                    should_hold = held
                if args.enable_input and should_hold != held:
                    if should_hold:
                        pyautogui.mouseDown(button="left")
                    else:
                        pyautogui.mouseUp(button="left")
                    held = should_hold

                print(
                    f"fish={fish_x:6.1f}px bar={bar_x:6.1f}px error={error:+6.1f}px "
                    f"action={'HOLD' if should_hold else 'RELEASE'} "
                    f"{'(DRY RUN)' if not args.enable_input else ''}",
                    end="\r", flush=True,
                )
                previous_error = error
                time.sleep(1.0 / args.fps)
    except KeyboardInterrupt:
        print("\nStopping bridge.")
    finally:
        # Always release the mouse button on exit, including Ctrl+C/errors.
        try:
            pyautogui.mouseUp(button="left")
        except Exception:
            pass
        print("Mouse button released.")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--x", type=int, required=True, help="left edge of minigame ROI in screen pixels")
    parser.add_argument("--y", type=int, required=True, help="top edge of minigame ROI in screen pixels")
    parser.add_argument("--width", type=int, required=True, help="ROI width in pixels")
    parser.add_argument("--height", type=int, required=True, help="ROI height in pixels")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--deadzone", type=float, default=5.0)
    parser.add_argument("--enable-input", action="store_true", help="actually hold/release the left mouse button")
