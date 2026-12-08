"""Record short visible-screen video clips around left-mouse fishing actions.

Only a user-selected screen rectangle and left-button down/up events are observed.
No keyboard hooks, gameplay input injection, or Roblox memory access are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import time
from collections import deque
from pathlib import Path

import cv2
import mss
import numpy as np

from real_game.screen import capture_monitor, select_region

SHORT_CLICK_SECONDS = 0.22
PRE_ROLL_SECONDS = 0.75
POST_ROLL_SECONDS = 0.75
SEQUENCE_FRAMES = 8


def default_data_dir() -> Path:
    """Return a writable per-user data directory (not the app install folder)."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return root / "FischAI"
    return Path.home() / ".local" / "share" / "fischai"


def _video_features(video_path: Path) -> np.ndarray | None:
    """Create a compact temporal feature vector from evenly sampled video frames."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 2:
        capture.release()
        return None
    indices = np.linspace(0, frame_count - 1, SEQUENCE_FRAMES).astype(int)
    frames: list[np.ndarray] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
        frames.append(small.astype(np.float32).reshape(-1) / 255.0)
    capture.release()
    if len(frames) < 2:
        return None
    temporal = [frames[0]]
    temporal.extend(np.abs(frames[i] - frames[i - 1]) for i in range(1, len(frames)))
    while len(temporal) < SEQUENCE_FRAMES:
        temporal.append(np.zeros(256, dtype=np.float32))
    return np.concatenate(temporal).astype(np.float32)


def train_video_model(dataset: Path, model_path: Path) -> bool:
    """Train from local clips plus examples already shared through GitHub."""
    manifest = dataset / "clips.csv"
    if not manifest.exists():
        return False
    labels = {"TAP": 0, "HOLD": 1}
    examples: dict[str, tuple[np.ndarray, int]] = {}

    # Keep previously learned examples so a second computer's knowledge is retained.
    if model_path.exists():
        try:
            previous = json.loads(model_path.read_text(encoding="utf-8"))
            for vector, target in zip(previous.get("samples", []), previous.get("targets", [])):
                array = np.asarray(vector, dtype=np.float32)
                if array.size == SEQUENCE_FRAMES * 256 and int(target) in (0, 1):
                    key = hashlib.sha256(array.tobytes() + bytes([int(target)])).hexdigest()
                    examples[key] = (array, int(target))
        except (OSError, ValueError, TypeError):
            pass

    counts = {name: 0 for name in labels}
    with manifest.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = str(row.get("label", "")).upper()
            if label not in labels:
                continue
            clip = dataset / str(row.get("video", ""))
            vector = _video_features(clip)
            if vector is None:
                continue
            target = labels[label]
            key = hashlib.sha256(vector.tobytes() + bytes([target])).hexdigest()
            examples[key] = (vector, target)

    # Bound model size while retaining a useful cross-computer sample set.
    entries = list(examples.values())[-300:]
    if len(entries) < 4 or len({target for _, target in entries}) < 2:
        return False
    matrix = np.vstack([vector for vector, _ in entries])
    targets = [target for _, target in entries]
    for target in targets:
        counts["TAP" if target == 0 else "HOLD"] += 1
    payload = {
        "format": 1,
        "algorithm": "temporal-video-knn-16x16",
        "labels": {"0": "TAP", "1": "HOLD"},
        "sample_count": len(entries),
        "neighbours": min(3, len(entries)),
        "feature_length": int(matrix.shape[1]),
        "class_counts": counts,
        "samples": matrix.tolist(),
        "targets": targets,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_name(model_path.name + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(model_path)
    print(f"Updated experimental video model using {len(entries)} examples: {counts}")
    return True

def run_live_learning(output: Path | None = None, monitor: int = 1, fps: int = 8) -> None:
    """Record one short MP4 clip per left-button action in the selected region."""
    root = output or default_data_dir()
    dataset = root / "dataset" if output is None else output
    clips_dir = dataset / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset / "clips.csv"
    model_path = root / "models" / "video_action_knn.json"
    # Pull shared examples before this session starts; videos are never uploaded.
    from real_game.github_model_sync import sync_model
    try:
        sync_status = sync_model(model_path, prompt=True)
    except Exception as exc:
        sync_status = "GITHUB SYNC FAILED - LOCAL ONLY"
        print(f"GitHub model sync unavailable: {exc}")
    # Import the desktop hook only when the GUI recorder is launched; this keeps
    # the video feature extractor importable in headless test/build environments.
    from pynput import mouse

    x, y, width, height = select_region(monitor)
    width -= width % 2
    height -= height % 2
    if width < 2 or height < 2:
        raise RuntimeError("Selected region is too small for MP4 recording.")
    with mss.mss() as grabber:
        bounds = grabber.monitors[monitor]
        region_left = int(bounds["left"]) + x
        region_top = int(bounds["top"]) + y

    fps = max(2, min(30, int(fps)))
    delay = max(1, int(1000 / fps))
    pre_roll = deque(maxlen=max(1, int(PRE_ROLL_SECONDS * fps)))
    events: queue.Queue[tuple[str, float]] = queue.Queue()
    left_press_started_inside = False
    clip_frames: list[np.ndarray] | None = None
    press_time = 0.0
    release_time: float | None = None
    saved = 0
    model_status = {"text": sync_status, "clips": 0, "tap": 0, "hold": 0}
    new_file = not csv_path.exists()

    def on_click(px: int, py: int, button: mouse.Button, pressed: bool) -> None:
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

    def save_clip(writer, handle, label: str, duration: float, frames: list[np.ndarray]) -> None:
        nonlocal saved
        if len(frames) < 2:
            return
        filename = f"clip_{int(time.time() * 1000)}_{saved:05d}.mp4"
        path = clips_dir / filename
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        video = cv2.VideoWriter(str(path), codec, fps, (width, height))
        if not video.isOpened():
            print("Could not create MP4 clip. Check disk space and folder permissions.")
            return
        for item in frames:
            video.write(item)
        video.release()
        writer.writerow([f"clips/{filename}", label, f"{duration:.4f}", len(frames), fps, time.time()])
        handle.flush()
        saved += 1
        print(f"Saved {label} video clip ({duration:.2f}s, {len(frames)} frames).")
        model_status["clips"] += 1
        model_status["tap"] += int(label == "TAP")
        model_status["hold"] += int(label == "HOLD")
        if train_video_model(dataset, model_path):
            try:
                model_status["text"] = sync_model(model_path)
            except Exception as exc:
                model_status["text"] = "GITHUB SYNC FAILED - LOCAL SAVED"
                print(f"GitHub sync failed; local model is safe: {exc}")
            print(f"Video model saved locally: {model_path}")
        elif model_path.exists():
            model_status["text"] = "COLLECTING MORE EXAMPLES"
        else:
            model_status["text"] = "NEEDS TAP + HOLD (4 CLIPS MIN)"

    print("FischAI Video Watch & Learn: play Fisch normally.")
    print("Select only the fishing minigame area; only left mouse actions inside it are recorded.")
    print(f"Recording at up to {fps} FPS with {PRE_ROLL_SECONDS:.2f}s before and {POST_ROLL_SECONDS:.2f}s after each action.")
    print("Quick click = TAP clip | sustained hold = HOLD clip (release is included).")
    print("Q or Escape in the preview quits. No keyboard input is recorded.")
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as existing:
            for row in csv.DictReader(existing):
                model_status["clips"] += 1
                model_status["tap"] += int(str(row.get("label", "")).upper() == "TAP")
                model_status["hold"] += int(str(row.get("label", "")).upper() == "HOLD")
    if model_path.exists():
        if sync_status.startswith("GITHUB SYNCED"):
            model_status["text"] = "GITHUB MODEL LOADED"
        elif sync_status.startswith("GITHUB NOT CONNECTED"):
            model_status["text"] = "LOCAL MODEL - GITHUB NOT CONNECTED"
        else:
            model_status["text"] = "MODEL LOADED - WILL UPDATE AS YOU FISH"
    else:
        model_status["text"] = sync_status if sync_status.startswith("GITHUB") else "WAITING FOR FIRST TRAINING"
    print(f"Videos and labels are stored locally in: {dataset.resolve()}")

    listener = mouse.Listener(on_click=on_click)
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["video", "label", "press_duration_seconds", "frame_count", "fps", "timestamp"])
            handle.flush()
        listener.start()
        try:
            while True:
                screen = capture_monitor(monitor)
                roi = screen[y:y + height, x:x + width].copy()
                now = time.monotonic()
                while True:
                    try:
                        event, event_time = events.get_nowait()
                    except queue.Empty:
                        break
                    if event == "down":
                        # Finish any prior post-roll before starting the next clip.
                        if clip_frames is not None and release_time is not None:
                            save_clip(writer, handle, current_label, current_duration, clip_frames)
                            clip_frames = None
                            release_time = None
                        if clip_frames is None:
                            clip_frames = [frame.copy() for frame in pre_roll]
                            clip_frames.append(roi.copy())
                            press_time = event_time
                            release_time = None
                    elif event == "up" and clip_frames is not None and release_time is None:
                        current_duration = max(0.0, event_time - press_time)
                        current_label = "TAP" if current_duration < SHORT_CLICK_SECONDS else "HOLD"
                        release_time = event_time

                if clip_frames is not None:
                    clip_frames.append(roi.copy())
                    if release_time is not None and now - release_time >= POST_ROLL_SECONDS:
                        save_clip(writer, handle, current_label, current_duration, clip_frames)
                        clip_frames = None
                        release_time = None
                else:
                    pre_roll.append(roi.copy())

                state = "RECORDING" if clip_frames is not None and release_time is None else (
                    "SAVING CLIP" if clip_frames is not None else "WATCHING"
                )
                preview = roi.copy()
                cv2.putText(preview, f"Video learning | {state} | Q quit",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 40), 1)
                cv2.putText(preview, f"Session clips: {saved} | Total: {model_status['clips']}",
                            (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 210, 255), 1)
                cv2.putText(preview, f"TAP: {model_status['tap']}  HOLD: {model_status['hold']}",
                            (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 220, 80), 1)
                cv2.putText(preview, f"AI: {model_status['text']}",
                            (8, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 255, 120), 1)
                cv2.imshow("FischAI Video Watch & Learn - selected Fisch region", preview)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            listener.stop()
            listener.join(timeout=2.0)
            cv2.destroyAllWindows()
            if clip_frames is not None:
                if release_time is None:
                    current_duration = max(0.0, time.monotonic() - press_time)
                    current_label = "TAP" if current_duration < SHORT_CLICK_SECONDS else "HOLD"
                save_clip(writer, handle, current_label, current_duration, clip_frames)

    print(f"Session complete. Saved {saved} video clips.")
    print(f"Dataset: {dataset.resolve()}")
    if model_path.exists():
        print(f"Latest experimental video model: {model_path.resolve()}")
    else:
        print("Collect a few TAP and HOLD clips; the first video model needs at least four clips across both action types.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn from short visible Fisch videos and left mouse actions")
    parser.add_argument("--output", type=Path, default=None,
                        help="optional dataset directory (default: per-user FischAI data folder)")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    run_live_learning(args.output, args.monitor, args.fps)


if __name__ == "__main__":
    main()
