"""Live, manually supervised learning from a selected visible-screen region.

Only the user-selected rectangle is captured. Labels are supplied by the user;
the app never presses keys or controls the game.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import cv2

from real_game.demonstrations import LABEL_TO_ID, train
from real_game.screen import capture_monitor, select_region

KEY_LABELS = {
    ord("1"): "HOLD",
    ord("2"): "TAP",
    ord("3"): "RELEASE",
}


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
    """Preview a selected screen region and save user-labelled examples."""
    dataset = output or (default_data_dir() / "dataset")
    model_path = (output or default_data_dir()) / "models" / "live_learning_knn.json"
    frames_dir = dataset / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset / "labels.csv"
    x, y, width, height = select_region(monitor)
    delay = max(1, int(1000 / max(1, fps)))
    counts = count_labels(csv_path)
    model_ready = False
    if sum(value > 0 for value in counts.values()) >= 2 and sum(counts.values()) >= 2:
        try:
            train(dataset, model_path)
            model_ready = True
        except (ValueError, OSError) as exc:
            print(f\"Existing examples could not train the model yet: {exc}\")
    saved = 0
    new_file = not csv_path.exists()

    print("FischAI Live Learning: label the visible state in the preview.")
    print("1=HOLD | 2=TAP | 3=RELEASE | S=skip | Q=quit")
    print(f"Learning data is saved locally in: {dataset.resolve()}")
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["image", "label", "timestamp"])
            handle.flush()
        try:
            while True:
                frame = capture_monitor(monitor)
                roi = frame[y:y + height, x:x + width].copy()
                preview = roi.copy()
                total = sum(counts.values())
                status = "MODEL READY" if model_ready else "NEED 2 LABEL TYPES"
                cv2.putText(preview, f"1 HOLD | 2 TAP | 3 RELEASE | S skip | Q quit",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 40), 1)
                cv2.putText(preview, f"Examples: {total}  H:{counts['HOLD']} T:{counts['TAP']} R:{counts['RELEASE']}  {status}",
                            (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 210, 255), 1)
                cv2.imshow("FischAI Live Learning - selected screen only", preview)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    continue
                label = KEY_LABELS.get(key)
                if label:
                    filename = f"frame_{int(time.time() * 1000)}_{saved:06d}.png"
                    image_path = frames_dir / filename
                    if not cv2.imwrite(str(image_path), roi):
                        print("Could not save screenshot; check disk space and permissions.")
                        continue
                    writer.writerow([f"frames/{filename}", label, time.time()])
                    handle.flush()
                    counts[label] += 1
                    saved += 1
                    print(f"Saved {label} example ({sum(counts.values())} total).")
                    if sum(value > 0 for value in counts.values()) >= 2:
                        try:
                            train(dataset, model_path)
                            model_ready = True
                        except (ValueError, OSError) as exc:
                            print(f"Model not ready yet: {exc}")
        finally:
            cv2.destroyAllWindows()

    print(f"Session complete. Added {saved} labelled examples.")
    print(f"Dataset: {dataset.resolve()}")
    if model_ready:
        print(f"Updated model: {model_path.resolve()}")
    else:
        print("Add examples from at least two different labels to train the model.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised FischAI learning from visible screen pixels")
    parser.add_argument("--output", type=Path, default=None,
                        help="optional dataset directory (default: per-user FischAI data folder)")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    run_live_learning(args.output, args.monitor, args.fps)


if __name__ == "__main__":
    main()
