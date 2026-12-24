import json
import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from main import demo_image, load_colors
from vision.color_detector import DEFAULT_PARAMS, detect_color_blocks, load_profile, save_profile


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

    def test_bbox_and_center(self):
        objects = detect_color_blocks(demo_image(), self.colors)
        self.assertEqual(objects[0]["bbox"], (60, 115, 101, 101))

    def test_cube_silhouette_accepted(self):
        # oblique cube outline (6 vertices) was rejected by the old 4-vertex rule
        frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        hexagon = np.array([[100, 120], [160, 100], [210, 120], [210, 200], [150, 220], [100, 200]])
        cv2.fillPoly(frame, [hexagon.astype(np.int32)], (0, 0, 255))
        self.assertEqual([o["label"] for o in detect_color_blocks(frame, self.colors)], ["merah"])

    def test_rgb_input_is_misread(self):
        # detector expects BGR; an RGB frame swaps red and blue
        objects = detect_color_blocks(demo_image()[:, :, ::-1].copy(), self.colors)
        self.assertEqual([o["label"] for o in objects], ["biru", "hijau", "merah"])

    def test_roi_outside_and_edge_rejected(self):
        roi = [[0, 0], [300, 0], [300, 360], [0, 360]]
        rejected = []
        labels = [o["label"] for o in detect_color_blocks(demo_image(), self.colors, roi=roi,
                                                          rejected=rejected)]
        self.assertEqual(labels, ["merah"])  # blue is outside, green crosses the ROI edge
        self.assertEqual([(r["label"], r["reason"]) for r in rejected], [("hijau", "roi_edge")])

    def test_ambiguous_color_rejected(self):
        colors = dict(self.colors, merah2=self.colors["merah"])
        rejected = []
        labels = [o["label"] for o in detect_color_blocks(demo_image(), colors, rejected=rejected)]
        self.assertEqual(labels, ["hijau", "biru"])
        self.assertEqual(sorted(r["reason"] for r in rejected), ["ambiguous_color"] * 2)

    def test_too_large_and_invalid_input(self):
        rejected = []
        self.assertEqual(detect_color_blocks(demo_image(), self.colors, max_area=5000,
                                             rejected=rejected), [])
        self.assertEqual(set(r["reason"] for r in rejected), {"too_large"})
        with self.assertRaises(ValueError):
            detect_color_blocks(demo_image().astype(np.float32), self.colors)
        with self.assertRaises(ValueError):
            detect_color_blocks(demo_image(), self.colors, bogus=1)


class TestProfile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_legacy_and_roundtrip_with_backup(self):
        legacy = load_profile(os.path.join(os.path.dirname(__file__), "..", "config", "colors.json"))
        self.assertEqual(set(legacy["colors"]), {"merah", "hijau", "biru"})
        self.assertEqual(legacy["params"], DEFAULT_PARAMS)
        path = os.path.join(self.tmp, "p.json")
        prof = {"meta": {"profile_id": "t"}, "params": {"min_area": 900}, "colors": legacy["colors"]}
        self.assertIsNone(save_profile(path, prof))
        backup = save_profile(path, prof)
        self.assertTrue(os.path.isfile(backup))
        back = load_profile(path)
        self.assertEqual(back["params"]["min_area"], 900)
        self.assertEqual(back["colors"], legacy["colors"])

    def test_invalid_profile_rejected(self):
        bad = [{"merah": {"lower": [0, 200, 0], "upper": [255, 100, 255]}},
               {"merah": {"lower": [0, 0], "upper": [255, 255, 255]}},
               {"colors": {"merah": {"lower": [0, 0, 0], "upper": [255, 255, 300]}}},
               {"colors": {"merah": {"lower": [0, 0, 0], "upper": [9, 9, 9]}}, "params": {"x": 1}},
               {}]
        for i, data in enumerate(bad):
            path = os.path.join(self.tmp, "b%d.json" % i)
            with open(path, "w") as f:
                json.dump(data, f)
            with self.assertRaises(ValueError):
                load_profile(path)


if __name__ == "__main__":
    unittest.main()
