"""Record labelled screenshots from manually played sessions.

Focus the preview window and label the current visible state with:
  1 = HOLD, 2 = TAP, 3 = RELEASE, S = skip frame, Q = quit.
Labels are annotations only; this program never presses Roblox controls.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from real_game.screen import capture_monitor, select_region

LABELS = {ord("1"): "HOLD", ord("2"): "TAP", ord("3"): "RELEASE"}


def record(output: Path, monitor: int = 1, fps: int = 8) -> None:
    output.mkdir(parents=True, exist_ok=True)
    images = output / "frames"
    images.mkdir(exist_ok=True)
    csv_path = output / "labels.csv"
    x, y, width, height = select_region(monitor)
    delay = max(1, int(1000 / max(1, fps)))
    new_file = not csv_path.exists()
    count = 0
    print("Play Fisch manually. Focus this preview and label frames: 1 HOLD | 2 TAP | 3 RELEASE | S skip | Q quit")
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["image", "label", "timestamp"])
        try:
            while True:
                frame = capture_monitor(monitor)
                roi = frame[y:y + height, x:x + width]
                preview = roi.copy()
                cv2.putText(preview, "1 HOLD | 2 TAP | 3 RELEASE | S skip | Q quit",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 40), 1)
                cv2.imshow("FischAI demonstration recorder", preview)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
                label = LABELS.get(key)
                if label:
                    filename = f"frame_{int(time.time() * 1000)}_{count:06d}.png"
                    cv2.imwrite(str(images / filename), roi)
                    writer.writerow([f"frames/{filename}", label, time.time()])
                    handle.flush()
                    count += 1
                    print(f"Saved {count}: {label}")
        finally:
            cv2.destroyAllWindows()
    print(f"Saved {count} labelled frames to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record labelled visual demonstrations")
    parser.add_argument("--output", type=Path, default=Path("datasets/fisch_demos"))
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    record(args.output, args.monitor, args.fps)


if __name__ == "__main__":
    main()
