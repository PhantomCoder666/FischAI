import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from real_game.live_learning import _video_features, train_video_model


class VideoLearningTests(unittest.TestCase):
    def _write_clip(self, path: Path, shift: int) -> None:
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (48, 48)
        )
        self.assertTrue(writer.isOpened(), "MP4 writer is unavailable in this test environment")
        for index in range(8):
            frame = np.zeros((48, 48, 3), dtype=np.uint8)
            x = min(30, max(0, index * 3 + shift))
            cv2.rectangle(frame, (x, 12), (x + 8, 24), (255, 255, 255), -1)
            writer.write(frame)
        writer.release()

    def test_video_features_include_temporal_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.mp4"
            self._write_clip(path, 0)
            features = _video_features(path)
            self.assertIsNotNone(features)
            self.assertEqual(features.shape, (8 * 256,))

    def test_model_trains_from_tap_and_hold_clips(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp) / "dataset"
            clips = dataset / "clips"
            clips.mkdir(parents=True)
            rows = []
            for index, label in enumerate(("TAP", "TAP", "HOLD", "HOLD")):
                name = f"clip_{index}.mp4"
                self._write_clip(clips / name, index if label == "TAP" else index + 5)
                rows.append([f"clips/{name}", label, "0.1", 8, 8, index])
            with (dataset / "clips.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["video", "label", "press_duration_seconds", "frame_count", "fps", "timestamp"])
                writer.writerows(rows)
            model = Path(temp) / "model.json"
            self.assertTrue(train_video_model(dataset, model))
            self.assertTrue(model.exists())


if __name__ == "__main__":
    unittest.main()
