import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from real_game.demonstrations import extract_features, predict, train


class DemonstrationLearningTests(unittest.TestCase):
    def test_feature_extractor_returns_finite_vector(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (80, 60), (0, 220, 255), -1)
        features = extract_features(frame)
        self.assertEqual(features.ndim, 1)
        self.assertGreater(features.size, 100)
        self.assertTrue(np.isfinite(features).all())

    def test_knn_trains_and_predicts_recorded_action(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames"
            frames.mkdir()
            rows = []
            patterns = {
                "HOLD": (20, 20, 60, 60, (0, 0, 255)),
                "TAP": (8, 8, 30, 30, (0, 255, 0)),
                "RELEASE": (20, 45, 60, 55, (255, 0, 0)),
            }
            for label, (x1, y1, x2, y2, colour) in patterns.items():
                for index in range(2):
                    frame = np.zeros((64, 64, 3), dtype=np.uint8)
                    cv2.rectangle(frame, (x1 + index, y1), (x2, y2), colour, -1)
                    name = f"{label.lower()}_{index}.png"
                    cv2.imwrite(str(frames / name), frame)
                    rows.append((f"frames/{name}", label, index))
            with (root / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image", "label", "timestamp"])
                writer.writerows(rows)

            model_path = root / "demo.json"
            self.assertEqual(train(root, model_path), 6)
            label, distance = predict(model_path, frames / "hold_0.png")
            self.assertEqual(label, "HOLD")
            self.assertGreaterEqual(distance, 0.0)


if __name__ == "__main__":
    unittest.main()
