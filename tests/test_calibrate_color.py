"""Calibration tool tests on synthetic fixtures in a temp dir (not camera data)."""
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import calibrate_color as cc  # noqa: E402
from vision.color_detector import DEFAULT_PARAMS, detect_color_blocks  # noqa: E402

CMAP = {0: "biru", 1: "hijau", 2: "merah"}
BGR = {"biru": (200, 120, 40), "hijau": (60, 150, 40), "merah": (40, 40, 200)}


def write_sample(folder, stem, color, x, seed):
    """Noisy colored square on a grey background + matching polygon label."""
    rng = np.random.RandomState(seed)
    img = np.full((240, 320, 3), 190, np.uint8)
    cv2.rectangle(img, (x, 80), (x + 60, 140), BGR[color], -1)
    img = np.clip(img.astype(int) + rng.randint(-6, 7, img.shape), 0, 255).astype(np.uint8)
    os.makedirs(os.path.join(folder, "images"), exist_ok=True)
    os.makedirs(os.path.join(folder, "labels"), exist_ok=True)
    cv2.imwrite(os.path.join(folder, "images", stem + ".png"), img)
    cls = [k for k, v in CMAP.items() if v == color][0]
    pts = [(x, 80), (x + 60, 80), (x + 60, 140), (x, 140)]
    with open(os.path.join(folder, "labels", stem + ".txt"), "w") as f:
        f.write("%d %s\n" % (cls, " ".join("%.6f %.6f" % (a / 320.0, b / 240.0) for a, b in pts)))


class CalibrateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        for i in range(9):
            color = CMAP[(i // 3) % 3]
            write_sample(self.tmp, "s%02d" % i, color, 40 + 20 * i, i)
        self.images = cc.list_images(os.path.join(self.tmp, "images"))
        self.labels = os.path.join(self.tmp, "labels")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_split_holdout_deterministic_disjoint(self):
        fit, hold = cc.split_holdout(self.images, 3)
        self.assertEqual(len(fit), 6)
        self.assertEqual(len(hold), 3)
        self.assertFalse(set(fit) & set(hold))
        self.assertEqual(cc.split_holdout(self.images, 3), (fit, hold))
        self.assertEqual(cc.split_holdout(self.images, 0), (self.images, []))

    def test_fit_contains_true_color_and_eval_holdout(self):
        fit, hold = cc.split_holdout(self.images, 3)
        colors, stats = cc.fit_ranges(fit, self.labels, CMAP)
        for name, bgr in BGR.items():
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0]
            lo, hi = colors[name]["lower"], colors[name]["upper"]
            self.assertTrue(all(l <= v <= h for l, v, h in zip(lo, lab, hi)), name)
            self.assertGreater(stats[name]["pixels"], 0)
        profile = {"colors": colors, "params": dict(DEFAULT_PARAMS), "meta": {}}
        rep = cc.eval_polygons(hold, self.labels, CMAP, profile)
        self.assertEqual(rep["images"], 3)
        for name in BGR:
            self.assertEqual((rep["per_color"][name]["tp"], rep["per_color"][name]["fp"],
                              rep["per_color"][name]["fn"]), (1, 0, 0), name)
        # empty background yields nothing with the fitted ranges
        self.assertEqual(detect_color_blocks(np.full((240, 320, 3), 190, np.uint8), colors), [])

    def test_eval_counts_misses(self):
        colors, _ = cc.fit_ranges(self.images, self.labels, CMAP)
        colors["merah"] = {"lower": [0, 0, 0], "upper": [1, 1, 1]}  # cannot match
        rep = cc.eval_polygons(self.images, self.labels, CMAP,
                               {"colors": colors, "params": dict(DEFAULT_PARAMS)})
        self.assertEqual(rep["per_color"]["merah"]["fn"], 3)
        self.assertEqual(rep["per_color"]["merah"]["recall"], 0.0)

    def test_bad_label_and_missing_color(self):
        with open(os.path.join(self.labels, "s00.txt"), "w") as f:
            f.write("7 0.1 0.1 0.2 0.1 0.2 0.2\n")
        with self.assertRaises(ValueError):
            cc.fit_ranges(self.images, self.labels, CMAP)
        with self.assertRaises(ValueError):
            cc.fit_ranges(self.images[1:2], self.labels, CMAP)  # only one color present

    def test_eval_folders_image_level(self):
        root = os.path.join(self.tmp, "ds")
        for color in ("merah", "biru"):
            os.makedirs(os.path.join(root, color))
        for p in self.images:
            stem = os.path.splitext(os.path.basename(p))[0]
            color = CMAP[(int(stem[1:]) // 3) % 3]
            if color in ("merah", "biru"):
                shutil.copy(p, os.path.join(root, color))
        colors, _ = cc.fit_ranges(self.images, self.labels, CMAP)
        rep = cc.eval_folders(root, ["merah", "biru"],
                              {"colors": colors, "params": dict(DEFAULT_PARAMS)})
        self.assertEqual(rep["per_color"]["merah"]["exactly_one_correct"], 3)
        self.assertEqual(rep["per_color"]["biru"]["image_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
