"""Step 01B mock tests. Frames here are numpy test fixtures in a temp dir, never camera data."""
import csv
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import capture_dataset as cd  # noqa: E402
import real_dataset as rd  # noqa: E402
import waste_dataset as wd  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "waste_items.json")


def meta(**kw):
    m = {"scene_type": "waste", "label": "banana_peel", "block_id": "blk1", "lighting": "normal",
         "notes": "test lamp", "session_id": "s1", "camera_id": "testcam",
         "camera_pose_id": "pose1", "map_id": "map1", "operator": "tester"}
    m.update(kw)
    return m


def frame(seed, w=320, h=240):
    return np.random.RandomState(seed).randint(0, 255, (h, w, 3)).astype(np.uint8)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = wd.load_config(CONFIG)
        self.items = cd.waste_items(CONFIG)
        self.t0 = datetime(2026, 1, 1)
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def save(self, label_line=None, **kw):
        self.n += 1
        row = cd.save_frame(frame(self.n), meta(**kw), self.tmp, self.items,
                            now=self.t0 + timedelta(seconds=self.n))
        if label_line is not None:
            os.makedirs(os.path.join(self.tmp, "labels"), exist_ok=True)
            with open(rd.label_path(self.tmp, row["image_id"]), "w") as f:
                f.write(label_line)
        return row

    def set_qc(self, status):
        path = os.path.join(self.tmp, "manifest.csv")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["qc_status"] = status
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cd.CAPTURE_FIELDS)
            w.writeheader()
            w.writerows(rows)


class CaptureTest(Base):
    def test_save_raw_frame_and_manifest(self):
        f = frame(0)
        row = cd.save_frame(f, meta(), self.tmp, self.items, now=self.t0)
        self.assertEqual(row["relative_path"].split("/")[:2], ["waste", "banana_peel"])
        self.assertEqual(row["category_id"], "food_waste")
        self.assertEqual(row["source_kind"], "real_camera")
        self.assertEqual(row["qc_status"], "pending_review")
        self.assertEqual((row["width"], row["height"]), (320, 240))
        img = cv2.imread(os.path.join(self.tmp, row["relative_path"]))
        self.assertEqual(img.shape, f.shape)  # full frame, no resize
        self.assertEqual(rd.read_manifest(self.tmp)[0]["sha256"], row["sha256"])

    def test_never_overwrites(self):
        cd.save_frame(frame(0), meta(), self.tmp, self.items, now=self.t0)
        with self.assertRaises(ValueError):
            cd.save_frame(frame(1), meta(), self.tmp, self.items, now=self.t0)
        self.assertEqual(len(rd.read_manifest(self.tmp)), 1)

    def test_invalid_metadata_rejected(self):
        bad = [meta(label="banana"), meta(scene_type="color", label="merah"),
               meta(lighting="bright"), meta(notes="", lux=""), meta(block_id=""),
               meta(session_id="s 1"), meta(scene_type="empty", label="banana_peel"),
               meta(camera_pose_id="")]
        for m in bad:
            self.assertTrue(cd.check_meta(m, self.items), m)
            with self.assertRaises(ValueError):
                cd.save_frame(frame(0), m, self.tmp, self.items, now=self.t0)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "manifest.csv")))

    def test_color_goes_to_legacy_folder(self):
        row = cd.save_frame(frame(0), meta(scene_type="color", label="color_red", block_id=""),
                            self.tmp, self.items, now=self.t0)
        self.assertTrue(row["relative_path"].startswith("merah/"))
        self.assertEqual(row["category_id"], "color_red")


class LegacyStatusTest(Base):
    def test_register_legacy_idempotent_and_untouched(self):
        os.makedirs(os.path.join(self.tmp, "merah"))
        p = os.path.join(self.tmp, "merah", "merah_20261219_155313_060245.jpg")
        cv2.imwrite(p, frame(0))
        sha = wd.sha256_file(p)
        rows = rd.register_legacy(self.tmp)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["session_id"], "legacy_20261219")
        self.assertEqual(rows[0]["qc_status"], "pending_audit")
        self.assertEqual(rows[0]["lighting"], "unknown")
        self.assertEqual(rd.register_legacy(self.tmp), [])
        self.assertEqual(wd.sha256_file(p), sha)
        rep = rd.capture_status(self.tmp, self.cfg)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["color_per_label"]["color_red"], 1)
        self.assertEqual(rep["shortage_vs_target"]["color"]["color_red"], 99)

    def test_status_counts_and_errors(self):
        self.save()
        self.save(lighting="dim")
        r = self.save(label="plate", block_id="blk2")
        rep = rd.capture_status(self.tmp, self.cfg)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["waste_per_item_lighting"]["banana_peel"], {"normal": 1, "dim": 1})
        self.assertEqual(rep["shortage_vs_target"]["waste"]["plate"], {"normal": 24, "dim": 25})
        self.assertEqual(rep["shortage_vs_target"]["negative"], 100)
        os.makedirs(os.path.join(self.tmp, "empty"))
        cv2.imwrite(os.path.join(self.tmp, "empty", "stray.jpg"), frame(9))
        with open(os.path.join(self.tmp, r["relative_path"]), "ab") as f:
            f.write(b"x")
        rep = rd.capture_status(self.tmp, self.cfg)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("sha256 mismatch" in e for e in rep["errors"]))
        self.assertEqual(rep["unregistered_files"], ["empty/stray.jpg"])


class BuildTest(Base):
    def make(self):
        for s in range(5):
            for light in ("normal", "dim"):
                self.save("0 0.5 0.5 0.25 0.25\n", session_id="s%d" % s, lighting=light)
                self.save("7 0.25 0.25 0.2 0.3\n", label="plate", block_id="blk2",
                          session_id="s%d" % s, lighting=light)
            self.save("", scene_type="empty", label="", block_id="", session_id="s%d" % s)

    def test_letterbox_box_math(self):
        lb, s, px, py = rd.letterbox(frame(0, 320, 240), 640)
        self.assertEqual((s, px, py), (2.0, 0, 80))
        box = rd.letterbox_box((0, 0.5, 0.5, 0.25, 0.25), 320, 240, s, px, py)
        self.assertEqual(tuple(round(v, 6) for v in box), (240.0, 260.0, 400.0, 380.0))

    def test_build_split_by_session_and_validate(self):
        self.make()
        self.set_qc("approved")
        out = os.path.join(self.tmp, "out")
        rep, errors = rd.build(self.tmp, out, self.cfg, "x", "card_face", "tester", seed=1)
        self.assertEqual(errors, [])
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["images"], 25)
        sess = [set(v) for v in rep["splits"].values()]
        for i in range(len(sess)):
            for j in range(i + 1, len(sess)):
                self.assertFalse(sess[i] & sess[j])
        with open(os.path.join(out, "manifest.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        empty = [r for r in rows if r["object_count"] == "0"]
        self.assertEqual(len(empty), 5)
        r = [r for r in rows if r["item_id"] == "banana_peel"][0]
        with open(os.path.join(out, "labels", r["split"], r["image_id"] + ".txt")) as f:
            self.assertEqual(f.read().split(), ["0", "0.500000", "0.500000", "0.250000", "0.187500"])
        # rebuild into a non-empty dir is refused; frozen splits are reused
        self.assertIsNone(rd.build(self.tmp, out, self.cfg, "x", "card_face", "t")[0])
        out2 = os.path.join(self.tmp, "out2")
        rep2, _ = rd.build(self.tmp, out2, self.cfg, "x", "card_face", "t",
                           splits=dict((s, k) for k, v in rep["splits"].items() for s in v))
        self.assertEqual(rep2["splits"], rep["splits"])

    def test_build_fails_closed(self):
        self.save("0 0.5 0.5 0.25 0.25\n")
        out = os.path.join(self.tmp, "out")
        rep, errors = rd.build(self.tmp, out, self.cfg, "x", "card_face", "t")
        self.assertIsNone(rep)  # pending_review is not used
        self.save("5 0.5 0.5 0.25 0.25\n", session_id="s2")  # wrong class for banana_peel
        self.save(None, session_id="s3")                     # no label file
        self.save("0 0.9 0.5 0.4 0.25\n", session_id="s4")   # outside frame
        self.save("0 0.5 0.5 0.2 0.2\n", scene_type="empty", label="", block_id="", session_id="s5")
        self.set_qc("approved")
        rep, errors = rd.build(self.tmp, out, self.cfg, "x", "card_face", "t")
        self.assertIsNone(rep)
        self.assertEqual(len(errors), 4, errors)
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
