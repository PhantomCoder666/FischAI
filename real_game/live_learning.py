"""Watch visible Fisch UI and learn from left-mouse fishing actions.

Only the selected screen rectangle and left-button down/up events are recorded.
No keyboard hooks, arbitrary typing, or gameplay input injection are used.
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import time
from pathlib import Path

import cv2
import mss
from pynput import mouse

from real_game.demonstrations import LABEL_TO_ID, train
from real_game.screen import capture_monitor, select_region

SHORT_CLICK_SECONDS = 0.22
HOLD_SAMPLE_SECONDS = 0.45


def default_data_dir() -> Path:
    """Return a writable per-user data directory (not the app install folder)."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return root / "FischAI"
    return Path.home() / ".local" / "share" / "fischai"


def count_labels(csv_path: Path) -> dict[str, int]:
    counts = {label: 0 for label in LABEL_TO_ID}
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = str(row.get("label", "")).strip().upper()
            if label in counts:
                counts[label] += 1
    return counts


def run_live_learning(output: Path | None = None, monitor: int = 1, fps: int = 8) -> None:
    """Capture a selected screen region and label frames from left mouse actions."""
    dataset = output or (default_data_dir() / "dataset")
    model_path = (output or default_data_dir()) / "models" / "live_learning_knn.json"
    frames_dir = dataset / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset / "labels.csv"
    x, y, width, height = select_region(monitor)
    with mss.mss() as grabber:
        bounds = grabber.monitors[monitor]
        region_left = int(bounds["left"]) + x
        region_top = int(bounds["top"]) + y
    delay = max(1, int(1000 / max(1, fps)))
    counts = count_labels(csv_path)
    model_ready = False
    if sum(value > 0 for value in counts.values()) >= 2 and sum(counts.values()) >= 2:
        try:
            train(dataset, model_path)
            model_ready = True
        except (ValueError, OSError) as exc:
            print(f"Existing examples could not train the model yet: {exc}")

    events: queue.Queue[tuple[str, float]] = queue.Queue()
    mouse_down = False
    press_time = 0.0
    press_frame = None
    hold_started = False
    last_hold_sample = 0.0
    saved = 0
    new_file = not csv_path.exists()

    left_press_started_inside = False

    def on_click(px: int, py: int, button: mouse.Button, pressed: bool) -> None:
        # Whitelist only the left button. Once a press starts in the game ROI,
        # also observe its release even if the pointer moves outside the ROI.
        nonlocal left_press_started_inside
        if button != mouse.Button.left:
            return
        inside = region_left <= px < region_left + width and region_top <= py < region_top + height
        if pressed:
            left_press_started_inside = inside
            if inside:
                events.put(("down", time.monotonic()))
        elif left_press_started_inside:
            left_press_started_inside = False
            events.put(("up", time.monotonic()))

    def save_example(writer, handle, frame, label: str) -> None:
        nonlocal saved, model_ready
        if frame is None:
            return
        filename = f"frame_{int(time.time() * 1000)}_{saved:06d}.png"
        image_path = frames_dir / filename
        if not cv2.imwrite(str(image_path), frame):
            print("Could not save screenshot; check disk space and permissions.")
            return
        writer.writerow([f"frames/{filename}", label, time.time()])
        handle.flush()
        counts[label] += 1
        saved += 1
        print(f"Learned {label} example ({sum(counts.values())} total).")
        if sum(value > 0 for value in counts.values()) >= 2:
            try:
                train(dataset, model_path)
                model_ready = True
            except (ValueError, OSError) as exc:
                print(f"Model not ready yet: {exc}")

    print("FischAI Watch & Learn: play Fisch normally.")
    print("Only left mouse clicks inside the selected region are observed.")
    print("Quick click = TAP | hold = HOLD samples | release = RELEASE")
    print("Q or Escape in the preview quits. Other keys are not recorded.")
    print(f"Learning data is saved locally in: {dataset.resolve()}")

    listener = mouse.Listener(on_click=on_click)
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["image", "label", "timestamp"])
            handle.flush()
        listener.start()
        try:
            while True:
                frame = capture_monitor(monitor)
                roi = frame[y:y + height, x:x + width].copy()
                now = time.monotonic()

                # Drain only whitelisted left-button events.
                while True:
                    try:
                        event, event_time = events.get_nowait()
                    except queue.Empty:
                        break
                    if event == "down" and not mouse_down:
                        mouse_down = True
                        press_time = event_time
                        press_frame = roi.copy()
                        hold_started = False
                        last_hold_sample = event_time
                    elif event == "up" and mouse_down:
                        duration = event_time - press_time
                        if duration < SHORT_CLICK_SECONDS:
                            save_example(writer, handle, press_frame, "TAP")
                        else:
                            if not hold_started:
                                save_example(writer, handle, press_frame, "HOLD")
                            save_example(writer, handle, roi, "RELEASE")
                        mouse_down = False
                        press_frame = None
                        hold_started = False

                if mouse_down and not hold_started and now - press_time >= SHORT_CLICK_SECONDS:
                    hold_started = True
                    save_example(writer, handle, press_frame, "HOLD")
                    last_hold_sample = now
                elif mouse_down and hold_started and now - last_hold_sample >= HOLD_SAMPLE_SECONDS:
                    save_example(writer, handle, roi, "HOLD")
                    last_hold_sample = now

                total = sum(counts.values())
                status = "MODEL READY" if model_ready else "NEED 2 ACTION TYPES"
                action = "LEFT BUTTON HELD" if mouse_down else "WATCHING"
                preview = roi.copy()
                cv2.putText(preview, f"Left mouse only | {action} | Q quit",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 40), 1)
                cv2.putText(preview, f"Examples: {total}  H:{counts['HOLD']} T:{counts['TAP']} R:{counts['RELEASE']}  {status}",
                            (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 210, 255), 1)
                cv2.imshow("FischAI Watch & Learn - selected Fisch region", preview)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            listener.stop()
            listener.join(timeout=2.0)
            cv2.destroyAllWindows()

    print(f"Session complete. Added {saved} automatically labelled examples.")
    print(f"Dataset: {dataset.resolve()}")
    if model_ready:
        print(f"Updated model: {model_path.resolve()}")
    else:
        print("Keep playing and use at least two different mouse actions to build the first model.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn from visible Fisch UI and left mouse actions")
    parser.add_argument("--output", type=Path, default=None,
                        help="optional dataset directory (default: per-user FischAI data folder)")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    run_live_learning(args.output, args.monitor, args.fps)


if __name__ == "__main__":
    main()
