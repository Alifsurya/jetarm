"""Step 11 GUI: headless session logic + Tk smoke test. Stand-in frames and sim calibration only."""
import csv
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import sorting_gui as gui  # noqa: E402
from test_calibration import SIM  # noqa: E402
from test_fusion import PROFILE, ZONES  # noqa: E402
from test_waste_matcher import CARDS, CFG  # noqa: E402
from vision import calibration as cal  # noqa: E402
from vision.live import ImageCapture  # noqa: E402
from vision.waste_matcher import WasteMatcher  # noqa: E402

CAL = cal.fit_config(SIM)
MATCHER = WasteMatcher(CARDS, CFG["classes"])


def frames_dir(n=5):
    d = tempfile.mkdtemp()
    img = np.full((480, 640, 3), 170, np.uint8)
    cv2.rectangle(img, (290, 250), (335, 295), (0, 0, 255), -1)  # red block inside the sim area
    for i in range(n):
        cv2.imwrite(os.path.join(d, "f%02d.png" % i), img)
    return d


def session(d):
    paths = sorted(os.path.join(d, f) for f in os.listdir(d))
    return gui.SortingSession(ImageCapture(paths), "folder", PROFILE, MATCHER, ZONES, CAL, min_hits=2)


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.d = frames_dir()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_idle_until_start_then_simulated_sort_and_csv(self):
        s = session(self.d)
        self.assertIsNotNone(s.tick())
        self.assertEqual((s.cam_state, s.ctl.state, s.ctl.mode), ("OK", "IDLE", "dry_run"))
        from robot.mock_adapter import MockRobotAdapter
        self.assertIsInstance(s.ctl.adapter, MockRobotAdapter)  # GUI is mock-only
        self.assertFalse(s.ctl.adapter.verified)
        self.assertEqual(s.results(), [])  # opening the GUI never starts a cycle
        for z in s.ctl.occupancy:
            s.ctl.set_zone(z, "free")
        s.ctl.start()
        for _ in range(4):
            s.tick()
        self.assertGreater(s.fps, 0)
        obj = s.objects()[0]
        self.assertEqual(obj["class_id"], "color_red")
        self.assertEqual(len(obj["pose_m"]), 3)
        self.assertEqual(s.counters()["color_red"], {"simulated": 1, "verified": 0})
        self.assertEqual(sum(v["verified"] for v in s.counters().values()), 0)
        p = os.path.join(self.d, "out.csv")
        self.assertEqual(s.export_csv(p), 1)
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual((rows[0]["class_id"], rows[0]["zone_id"], rows[0]["simulation"], rows[0]["verified"]),
                         ("color_red", "DROP_COLOR_RED", "True", "False"))
        self.assertTrue(any(e["event"] == "result" for e in s.new_events()))
        self.assertEqual(s.new_events(), [])
        s.tick()  # source ended -> controller stopped, camera state shown
        self.assertEqual((s.cam_state, s.ctl.state), ("ENDED", "STOPPED"))
        s.close()

    def test_ppm(self):
        data = gui.ppm(np.zeros((960, 1280, 3), np.uint8))
        self.assertTrue(data.startswith(b"P6 640 480 255 "))
        self.assertEqual(len(data), len(b"P6 640 480 255 ") + 640 * 480 * 3)


class TkSmokeTest(unittest.TestCase):
    def test_app_controls(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as e:  # no display / no Tk on this host
            self.skipTest("Tk not available: %s" % e)
        d = frames_dir(3)
        try:
            root.withdraw()
            app = gui.App(root, session(d))
            app.loop()
            self.assertIn("controller: IDLE", app.status.get())
            app.zone_vars["DROP_COLOR_RED"].set(True)
            app.set_zone("DROP_COLOR_RED", app.zone_vars["DROP_COLOR_RED"])
            self.assertEqual(app.s.ctl.occupancy["DROP_COLOR_RED"], "free")
            app.start()
            app.loop()
            self.assertIn("controller: OBSERVE", app.status.get())
            app.stop()
            app.loop()
            self.assertIn("controller: STOPPED", app.status.get())
            app.reset()
            self.assertEqual(app.s.ctl.state, "IDLE")
            app.s.ctl.occupancy["DROP_COLOR_RED"] = "occupied"  # e.g. after a placement (audit B)
            app.loop()
            self.assertFalse(app.zone_vars["DROP_COLOR_RED"].get())  # indicator follows controller
            self.assertIn("occupied", app.zone_boxes["DROP_COLOR_RED"].cget("text"))
            self.assertIsNotNone(app.photo)
            self.assertIn("simulated", app.counts.get())
            app.s.tick = lambda: (_ for _ in ()).throw(ValueError("frame size mismatch"))
            app.loop()
            app.loop()
            self.assertEqual(app.log.get("1.0", "end").count("ERROR: frame size mismatch"), 1)
            self.assertEqual(app.s.ctl.state, "STOPPED")
        finally:
            app.s.close()
            root.destroy()
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
