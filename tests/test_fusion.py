"""Step 06: one automatic mode (LAB color + Waste Card), fusion, target selection. Stand-in art only."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import waste_dataset as wd  # noqa: E402
from main import load_colors  # noqa: E402
from test_waste_matcher import CARDS, CFG  # noqa: E402
from vision.color_detector import DEFAULT_PARAMS  # noqa: E402
from vision.live import Stabilizer, process, select_target  # noqa: E402
from vision.waste_matcher import WasteMatcher  # noqa: E402

PROFILE = {"colors": load_colors(), "params": dict(DEFAULT_PARAMS), "meta": {}}
ZONES = CFG["drop_zones"]


def red_print_card(item):
    card = CARDS[item].copy()
    cv2.rectangle(card, (45, 45), (105, 105), (0, 0, 255), -1)  # solid red print on the card face
    return card


def scene(card, seed=11, block=None):
    img, box, _ = wd.render_sample(card, "normal", seed, CFG["render"])
    if block:  # plain block far from the card
        x = 20 if box[0] > 200 else 560
        cv2.rectangle(img, (x, 20), (x + 60, 80), block, -1)
    return img


def run(img, matcher, mask=None, frames=1, stab=None):
    stab = stab or Stabilizer(min_hits=1)
    for i in range(frames):
        dets, rej = process(img, "OK", 0, i, PROFILE, mask, stab, matcher, ZONES)
    return dets, rej


class FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cards = dict(CARDS)
        cards["ketchup"] = red_print_card("ketchup")
        cls.cards = cards
        cls.m = WasteMatcher(cards, CFG["classes"])

    def test_mixed_scene_one_detection_per_object(self):
        dets, _ = run(scene(self.cards["plate"], block=(0, 0, 255)), self.m)
        got = sorted((d["detector"], d["class_id"], d["drop_zone"]) for d in dets)
        self.assertEqual(got, [("lab_color", "color_red", "DROP_COLOR_RED"),
                               ("waste_orb_ncc", "residual_waste", "DROP_WASTE_RESIDUAL")])
        for d in dets:
            self.assertEqual(len(d["bbox"]), 4)
            self.assertEqual(len(d["center_px"]), 2)
            self.assertFalse(d["valid"])

    def test_card_print_is_not_a_color_block(self):
        img = scene(self.cards["ketchup"])
        color_only, _ = process(img, "OK", 0, 0, PROFILE, None, Stabilizer(), None, ZONES)
        self.assertIn("color_red", [d["class_id"] for d in color_only])  # the trap exists
        dets, rej = run(img, self.m)
        self.assertEqual([d["item_id"] for d in dets], ["ketchup"])
        self.assertEqual(dets[0]["drop_zone"], "DROP_WASTE_FOOD")
        self.assertIn("duplicate_of_card", [r["reason"] for r in rej])

    def test_unreadable_card_print_rejected(self):
        cards = dict(self.cards)
        cards["umbrella"] = cards["ketchup"]  # identical art -> ambiguous card
        m = WasteMatcher(cards, CFG["classes"])
        dets, rej = run(scene(cards["ketchup"]), m)
        self.assertEqual(dets, [])
        reasons = [r["reason"] for r in rej]
        self.assertIn("ambiguous", reasons)
        self.assertIn("card_unreadable", reasons)

    def test_roi_exclusion_and_missing_zone(self):
        img = scene(self.cards["plate"], block=(0, 0, 255))
        self.assertEqual(run(img, self.m, mask=np.zeros(img.shape[:2], np.uint8))[0], [])
        zones = {k: v for k, v in ZONES.items() if k != "color_red"}
        dets, rej = process(img, "OK", 0, 0, PROFILE, None, Stabilizer(), self.m, zones)
        self.assertEqual([d["class_id"] for d in dets], ["residual_waste"])
        self.assertIn("no_drop_zone", [r["reason"] for r in rej])

    def test_stable_single_target(self):
        img = scene(self.cards["plate"], block=(0, 0, 255))
        stab = Stabilizer(min_hits=3)
        dets, _ = run(img, self.m, frames=2, stab=stab)
        self.assertIsNone(select_target(dets))  # not stable yet
        dets, _ = run(img, self.m, frames=1, stab=stab)
        t = select_target(dets)
        self.assertEqual(t["center_px"][1], min(d["center_px"][1] for d in dets))
        other = [d for d in dets if d is not t][0]
        self.assertIs(select_target(dets, other["track_id"]), other)  # keeps the current track
        self.assertEqual(process(img, "STALE", 0, 9, PROFILE, None, stab, self.m, ZONES), ([], []))


if __name__ == "__main__":
    unittest.main()
