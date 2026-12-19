import unittest

import cv2
import numpy as np

from main import demo_image, load_colors
from vision.color_detector import detect_color_blocks


class TestColorDetector(unittest.TestCase):
    def setUp(self):
        self.colors = load_colors()

    def test_demo(self):
        objects = detect_color_blocks(demo_image(), self.colors)
        self.assertEqual([obj["label"] for obj in objects], ["merah", "hijau", "biru"])
        for obj, expected in zip(objects, [(110, 165), (320, 165), (530, 165)]):
            self.assertEqual(obj["center_px"], expected)

    def test_empty(self):
        frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        self.assertEqual(detect_color_blocks(frame, self.colors), [])

    def test_yellow_noise(self):
        frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        cv2.rectangle(frame, (60, 115), (160, 215), (0, 255, 255), -1)
        cv2.rectangle(frame, (200, 210), (207, 217), (0, 0, 255), -1)
        self.assertEqual(detect_color_blocks(frame, self.colors), [])

    def test_circle_rejected(self):
        frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        cv2.circle(frame, (200, 200), 50, (0, 0, 255), -1)
        self.assertEqual(detect_color_blocks(frame, self.colors), [])


if __name__ == "__main__":
    unittest.main()
