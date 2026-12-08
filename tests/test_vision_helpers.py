import unittest

import cv2
import numpy as np

from real_game.vision import find_color_objects, hsv_mask, motion_mask


class VisionHelperTests(unittest.TestCase):
    def test_hsv_mask_finds_red_pixels_across_hue_wraparound(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (20, 20), (0, 0, 255), -1)
        mask = hsv_mask(frame, (170, 100, 100), (10, 255, 255))
        self.assertGreater(cv2.countNonZero(mask), 0)

    def test_colour_objects_reports_box_and_centroid(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (20, 20), (0, 0, 255), -1)
        objects = find_color_objects(hsv_mask(frame, (0, 100, 100), (10, 255, 255)))
        self.assertEqual(len(objects), 1)
        self.assertAlmostEqual(objects[0]["center_x"], 15.0, delta=1.0)
        self.assertAlmostEqual(objects[0]["center_y"], 15.0, delta=1.0)

    def test_hsv_mask_rejects_inverted_saturation_bounds(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            hsv_mask(frame, (0, 200, 100), (10, 100, 255))

    def test_motion_mask_handles_first_frame_and_detects_change(self):
        first = np.zeros((20, 20, 3), dtype=np.uint8)
        mask, changed, previous = motion_mask(first, None)
        self.assertEqual(changed, 0)
        second = first.copy()
        second[5:10, 5:10] = 255
        mask, changed, _ = motion_mask(second, previous)
        self.assertGreater(changed, 0)
        self.assertEqual(mask.shape, (20, 20))


if __name__ == "__main__":
    unittest.main()
