import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import waste_dataset as wd  # noqa: E402
from vision.waste_matcher import WasteMatcher  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "waste_items.json")
CFG = wd.load_config(CONFIG)


def fake_card(seed, side=150):
    """Stand-in card art (not the vendor asset): random shapes on white."""
    rng = np.random.RandomState(seed)
    img = np.full((side, side, 3), 255, np.uint8)
    for _ in range(14):
        col = tuple(int(v) for v in rng.randint(0, 220, 3))
        p = tuple(int(v) for v in rng.randint(10, side - 10, 2))
        if rng.rand() < 0.5:
            cv2.circle(img, p, int(rng.randint(5, 25)), col, -1)
        else:
            q = tuple(int(v) for v in rng.randint(10, side - 10, 2))
            cv2.rectangle(img, p, q, col, -1)
    cv2.putText(img, "C%d" % seed, (20, side - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return img


CARDS = {c["item_id"]: fake_card(c["id"] + 1) for c in CFG["classes"]}


def render(item, seed=1, scenario="normal"):
    img, box, _ = wd.render_sample(CARDS[item], scenario, seed, CFG["render"])
    return img, box


class WasteMatcherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = WasteMatcher(CARDS, CFG["classes"])

    def test_all_12_items_and_category_mapping(self):
        cat = {c["item_id"]: c["category"] for c in CFG["classes"]}
        for c in CFG["classes"]:
            img, box = render(c["item_id"], seed=c["id"] + 7)
            dets = self.m.detect(img)
            self.assertEqual(len(dets), 1, c["item_id"])
            d = dets[0]
            self.assertEqual(d["item_id"], c["item_id"])
            self.assertEqual(d["class_id"], cat[c["item_id"]])
            self.assertEqual(d["yolo_id"], c["id"])
            cx, cy = d["center_px"]
            self.assertTrue(box[0] < cx < box[2] and box[1] < cy < box[3])
            self.assertGreater(d["infer_ms"], 0)
            self.assertFalse(d["valid"])  # never actionable before Step 07 calibration

    def test_dim_lighting(self):
        img, _ = render("plate", seed=3, scenario="dim")
        self.assertEqual([d["item_id"] for d in self.m.detect(img)], ["plate"])

    def test_empty_scene_unknown(self):
        bg = wd.make_background(np.random.RandomState(0), 640).astype(np.uint8)
        rej = []
        self.assertEqual(self.m.detect(bg, rejected=rej), [])
        self.assertEqual(rej[0]["reason"], "unknown")

    def test_card_without_template_is_rejected(self):
        m = WasteMatcher({k: v for k, v in CARDS.items() if k != "marker"}, CFG["classes"])
        img, _ = render("marker", seed=5)
        self.assertEqual(m.detect(img), [])

    def test_identical_templates_ambiguous(self):
        cards = dict(CARDS)
        cards["umbrella"] = cards["plastic_bottle"]
        m = WasteMatcher(cards, CFG["classes"])
        img, _ = render("plastic_bottle", seed=2)
        rej = []
        self.assertEqual(m.detect(img, rejected=rej), [])
        self.assertIn("ambiguous", [r["reason"] for r in rej])

    def test_roi_mask(self):
        img, box = render("ketchup", seed=4)
        mask = np.zeros(img.shape[:2], np.uint8)
        self.assertEqual(self.m.detect(img, roi=mask), [])
        mask[:] = 255  # ROI with an exclusion zone on the side away from the card
        if (box[0] + box[2]) / 2 > 320:
            mask[:, :100] = 0
        else:
            mask[:, -100:] = 0
        self.assertEqual([d["item_id"] for d in self.m.detect(img, roi=mask)], ["ketchup"])
        with self.assertRaises(ValueError):
            self.m.detect(img, roi=np.zeros((10, 10), np.uint8))

    def test_unknown_param_rejected(self):
        with self.assertRaises(ValueError):
            WasteMatcher(CARDS, CFG["classes"], min_ncc_typo=0.5)

    def test_preprocess_modes(self):
        img, _ = render("plate", seed=3, scenario="dim")
        for mode in ("equalize", "none"):
            m = WasteMatcher(CARDS, CFG["classes"], preprocess=mode)
            self.assertEqual([d["item_id"] for d in m.detect(img)], ["plate"], mode)
        with self.assertRaises(ValueError):
            WasteMatcher(CARDS, CFG["classes"], preprocess="sharpen")


class TuneLogicTest(unittest.TestCase):
    def test_split_disjoint(self):
        import tempfile
        import waste_recognition as wr
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "manifest.csv"), "w", encoding="utf-8") as f:
            f.write("image_id,item_id\n" + "".join("i%d,x\n" % i for i in range(20)))
        tune = {r["image_id"] for r in wr.load_rows(d, "tune")}
        ev = {r["image_id"] for r in wr.load_rows(d, "eval")}
        self.assertEqual(len(tune), 4)
        self.assertEqual(len(ev), 16)
        self.assertFalse(tune & ev)

    def test_sweep_rejects_unknown_and_ambiguous(self):
        import waste_recognition as wr
        c = lambda item, inl, ncc, margin, agree=True: {"item": item, "inl": inl, "geo_ok": True,
                                                       "ncc": ncc, "margin": margin, "agree": agree}
        raw = [("known", "a", [c("a", 40, 0.8, 0.4)]), ("known", "b", [c("b", 30, 0.6, 0.3)]),
               ("unknown", "a", [c("b", 14, 0.25, 0.02)]), ("negative", None, [c("a", 9, 0.2, 0.01)]),
               ("unknown", "b", [c("a", 30, 0.5, 0.1, agree=False)])]  # ORB/NCC disagree
        res = wr.sweep(raw, "orb_ncc")
        self.assertTrue(res["safe"])
        self.assertEqual(res["counts"]["correct"], 2)
        t = res["params"]
        self.assertTrue(0.25 < t[1] <= 0.6 and t[2] <= 0.3)
        self.assertFalse(wr.passes(raw[4][2][0], "orb_ncc", *t))
        self.assertFalse(wr.sweep(raw, "orb")["safe"])  # ORB alone accepts the disagreeing unknown


if __name__ == "__main__":
    unittest.main()
