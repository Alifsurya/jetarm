import copy
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import waste_dataset as wd  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "waste_items.json")


def load_cfg():
    return wd.load_config(CONFIG)


def fake_sheet(cfg):
    """Stand-in sheet (not the vendor asset): distinct pattern per crop cell."""
    w, h = cfg["source"]["size_wh"]
    sheet = np.zeros((h, w, 3), np.uint8)
    for c in cfg["classes"]:
        x, y, cw, ch = c["crop"]
        sheet[y:y + ch, x:x + cw] = 255
        cv2.putText(sheet, str(c["id"]), (x + 20, y + 90), cv2.FONT_HERSHEY_SIMPLEX, 2.5,
                    (c["id"] * 20, 80, 200), 5)
    return sheet


class MappingTest(unittest.TestCase):
    def test_config_contract(self):
        cfg = load_cfg()
        self.assertEqual([c["item_id"] for c in cfg["classes"]][:2], ["banana_peel", "broken_bones"])
        self.assertEqual(cfg["classes"][4]["item_id"], "oral_liquid_bottle")
        self.assertEqual(len(set(cfg["drop_zones"].values())), 7)

    def test_invalid_mappings_fail_closed(self):
        cfg = load_cfg()
        bad = copy.deepcopy(cfg)
        bad["classes"][1]["id"] = 0
        self.assertRaises(ValueError, wd.validate_mapping, bad)
        bad = copy.deepcopy(cfg)
        bad["classes"][0]["category"] = "residual_waste"
        self.assertRaises(ValueError, wd.validate_mapping, bad)
        bad = copy.deepcopy(cfg)
        bad["classes"][2]["item_id"] = "banana_peel"
        self.assertRaises(ValueError, wd.validate_mapping, bad)
        bad = copy.deepcopy(cfg)
        bad["drop_zones"]["food_waste"] = "DROP_COLOR_RED"
        self.assertRaises(ValueError, wd.validate_mapping, bad)
        bad = copy.deepcopy(cfg)
        bad["classes"].append({"id": 12, "item_id": "tap", "category": "food_waste", "crop": [0, 0, 1, 1]})
        self.assertRaises(ValueError, wd.validate_mapping, bad)

    def test_data_yaml_roundtrip(self):
        cfg = load_cfg()
        nc, names = wd.parse_data_yaml_names(wd.data_yaml_text(cfg))
        self.assertEqual(nc, 12)
        self.assertEqual(names, {c["id"]: c["item_id"] for c in cfg["classes"]})


class GeometryTest(unittest.TestCase):
    def test_bbox_follows_homography(self):
        src = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])
        dst = np.float32([[50, 60], [150, 60], [150, 160], [50, 160]])
        H = cv2.getPerspectiveTransform(src, dst)
        self.assertEqual(tuple(round(v, 3) for v in wd.bbox_from_points(wd.transform_points(H, src))),
                         (50.0, 60.0, 150.0, 160.0))

    def test_yolo_line_normalized(self):
        self.assertEqual(wd.yolo_line(3, (160, 320, 480, 640), 640, 640),
                         "3 0.500000 0.750000 0.500000 0.500000")
        cls, cx, cy, w, h = wd.parse_yolo_line("3 0.500000 0.750000 0.500000 0.500000")
        self.assertEqual((cls, cx, cy, w, h), (3, 0.5, 0.75, 0.5, 0.5))

    def test_invalid_labels_rejected(self):
        self.assertRaises(ValueError, wd.yolo_line, 12, (0, 0, 10, 10), 640, 640)
        self.assertRaises(ValueError, wd.yolo_line, 0, (-1, 0, 10, 10), 640, 640)
        self.assertRaises(ValueError, wd.yolo_line, 0, (10, 10, 10, 20), 640, 640)
        for bad in ["0 0.5 0.5 0.1", "12 0.5 0.5 0.1 0.1", "-1 0.5 0.5 0.1 0.1",
                    "1.5 0.5 0.5 0.1 0.1", "0 0.5 0.5 0 0.1", "0 0.95 0.5 0.2 0.1"]:
            self.assertRaises(ValueError, wd.parse_yolo_line, bad)

    def test_rendered_box_inside_frame(self):
        cfg = load_cfg()
        card = np.full((150, 150, 3), 255, np.uint8)
        for seed in range(30):
            img, box, _ = wd.render_sample(card, wd.SCENARIOS[seed % 4], seed, cfg["render"])
            self.assertEqual(img.shape, (640, 640, 3))
            wd.parse_yolo_line(wd.yolo_line(0, box, 640, 640))

    def test_render_deterministic(self):
        cfg = load_cfg()
        card = np.random.RandomState(0).randint(0, 255, (150, 150, 3)).astype(np.uint8)
        a = wd.render_sample(card, "shadow", 7, cfg["render"])
        b = wd.render_sample(card, "shadow", 7, cfg["render"])
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertEqual(a[1], b[1])


class SplitAndPlanTest(unittest.TestCase):
    def test_group_split_keeps_groups_whole(self):
        sessions = ["s%d" % (i // 5) for i in range(50)]
        m = wd.group_split(sessions, seed=1)
        self.assertEqual(set(m), set(sessions))
        self.assertEqual(sorted(m.values()).count("train"), 6)
        self.assertEqual(m, wd.group_split(sessions, seed=1))
        self.assertRaises(ValueError, wd.group_split, sessions, (0.5, 0.5, 0.5))

    def test_full_scenario_plan(self):
        plan = wd.scenario_plan(300, load_cfg()["render"]["scenario_ratio"])
        self.assertEqual([plan.count(s) for s in wd.SCENARIOS], [100, 100, 50, 50])
        self.assertEqual(len(wd.scenario_plan(12, {"normal": 2, "dim": 2, "bright": 1, "shadow": 1})), 12)

    def test_flatten_alpha_white(self):
        rgba = np.zeros((2, 2, 4), np.uint8)
        self.assertTrue((wd.flatten_alpha(rgba) == 255).all())


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = load_cfg()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _gen(self, name):
        out = os.path.join(self.tmp, name)
        wd.generate(self.cfg, fake_sheet(self.cfg), "0" * 64, out, 2, 5, "cfg", "test_session")
        return out

    def test_generate_validate_and_detect_tampering(self):
        out = self._gen("a")
        rep = wd.validate_dataset(out, self.cfg)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["images"], 24)
        # deterministic: same seed -> identical manifest
        out2 = self._gen("b")
        self.assertEqual(open(os.path.join(out, "manifest.csv")).read(),
                         open(os.path.join(out2, "manifest.csv")).read())
        # refuses to overwrite
        self.assertRaises(SystemExit, wd.generate, self.cfg, fake_sheet(self.cfg), "0" * 64,
                          out, 2, 5, "cfg", "test_session")
        lbl = os.path.join(out, "labels", "train")
        first = sorted(os.listdir(lbl))[0]
        with open(os.path.join(lbl, first), "w") as f:
            f.write("5 0.5 0.5 0.1 0.1\n")
        open(os.path.join(lbl, "orphan.txt"), "w").close()
        rep = wd.validate_dataset(out, self.cfg)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("class mismatch" in e for e in rep["errors"]))
        self.assertTrue(any("orphan" in e for e in rep["errors"]))
        self.assertEqual(len(wd.write_overlays(out2, self.cfg)), 12)


if __name__ == "__main__":
    unittest.main()
