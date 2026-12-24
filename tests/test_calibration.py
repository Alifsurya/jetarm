"""Step 07 math + gate tests. Synthetic camera/plane only (config/calibration_sim.json), not JetArm."""
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import calibrate_workspace  # noqa: E402
from vision import calibration as cal  # noqa: E402

SIM = cal.load_config(os.path.join(ROOT, "config", "calibration_sim.json"))
TEMPLATE = cal.load_config(os.path.join(ROOT, "config", "calibration_hardware.template.json"))
K = np.asarray(SIM["camera"]["K"])
D = np.asarray(SIM["camera"]["D"])
RVEC = np.asarray(SIM["sim_truth"]["rvec"])
TVEC = np.asarray(SIM["sim_truth"]["tvec"])


def project(xy):
    pts = np.array([[a, b, 0.0] for a, b in xy])
    return cv2.projectPoints(pts, RVEC, TVEC, K, D)[0].reshape(-1, 2)


def hw_fixture():
    """Synthetic config switched to hardware mode: exercises the gate logic only."""
    c = cal.fit_config(SIM)
    c["mode"] = "hardware"
    return c


class MathTest(unittest.TestCase):
    def test_homography_with_distortion(self):
        c = cal.fit_config(SIM)
        self.assertLess(c["residuals"]["validation"]["max_mm"], 0.5)
        rng = np.random.RandomState(0)
        xy = np.c_[rng.uniform(0.16, 0.34, 50), rng.uniform(-0.09, 0.09, 50)]
        px = project(xy)
        err = np.linalg.norm(cal.px_to_plane(c["homography"], px, c["camera"]) - xy, axis=1) * 1000
        self.assertLess(err.max(), 0.5)
        H_raw = cal.fit_homography(SIM["calibration_points"], None)  # ignoring distortion
        err_raw = np.linalg.norm(cal.px_to_plane(H_raw, px) - xy, axis=1) * 1000
        self.assertGreater(err_raw.max(), max(0.2, 10 * err.max()))  # undistortion matters

    def test_bad_point_sets(self):
        with self.assertRaises(ValueError):
            cal.fit_homography(SIM["calibration_points"][:3])
        line = [{"px": [10.0 * i, 5.0 * i], "xy_m": [0.1 * i, 0.05 * i]} for i in range(5)]
        with self.assertRaises(ValueError):
            cal.fit_homography(line)

    def test_intrinsics_from_synthetic_chessboard(self):
        cols, rows, sq = 7, 5, 0.03
        board = np.full(((rows + 3) * 40, (cols + 3) * 40), 255, np.uint8)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    board[(r + 1) * 40:(r + 2) * 40, (c + 1) * 40:(c + 2) * 40] = 0
        # board pixel -> board metres (origin at first inner corner)
        B = np.array([[sq / 40.0, 0, -2 * sq], [0, sq / 40.0, -2 * sq], [0, 0, 1]])
        Kt = np.array([[700.0, 0, 320], [0, 700.0, 240], [0, 0, 1]])
        imgs = []
        for rx, ry, tz in [(0.3, 0.0, 0.6), (-0.3, 0.2, 0.55), (0.1, -0.35, 0.7), (0.25, 0.3, 0.65)]:
            R = cv2.Rodrigues(np.array([rx, ry, 0.0]))[0]
            t = np.array([-0.1, -0.05, tz])
            Hm = Kt.dot(np.c_[R[:, :2], t]).dot(B)
            imgs.append(cv2.warpPerspective(board, Hm, (640, 480), borderValue=200))
        out = cal.calibrate_intrinsics(imgs, (cols, rows), sq)
        self.assertEqual(out["views"], 4)
        self.assertLess(out["rms_px"], 1.0)
        self.assertAlmostEqual(out["K"][0][0] / 700.0, 1.0, delta=0.05)
        with self.assertRaises(ValueError):
            cal.calibrate_intrinsics([np.zeros((480, 640), np.uint8)] * 3, (cols, rows), sq)


class GateTest(unittest.TestCase):
    def test_template_and_simulation_never_live(self):
        ok, probs = cal.validate(TEMPLATE)
        self.assertFalse(ok)
        self.assertIn("camera intrinsics K/D missing", probs)
        self.assertIn("tolerance_mm missing", probs)
        self.assertTrue(any("not measured/verified" in p for p in probs))
        ok, probs = cal.validate(cal.fit_config(SIM))
        self.assertFalse(ok)
        self.assertEqual(probs, ["mode=simulation: never live"])

    def test_hardware_gate(self):
        c = hw_fixture()
        self.assertEqual(cal.validate(c), (True, []))
        for mutate in (lambda c: c.update(tolerance_mm=None),
                       lambda c: c["drop_zones"][0].update(verified=False),
                       lambda c: c["drop_zones"].pop(),
                       lambda c: c["drop_zones"][1].update(pose_xyz_m=["a", 0, 0]),
                       lambda c: c["plane"].update(z_m=None),
                       lambda c: c["camera"].update(image_size=[1280, 720]),
                       lambda c: c.update(validation_points=c["validation_points"][:1]),
                       lambda c: c.update(homography=[[0, 0, 0], [0, 0, 0], [0, 0, 0]])):
            bad = copy.deepcopy(c)
            mutate(bad)
            self.assertFalse(cal.validate(bad)[0])
        bad = copy.deepcopy(c)
        bad["validation_points"][0]["xy_m"][0] += 0.01  # 10 mm off > 2 mm tolerance
        ok, probs = cal.validate(bad)
        self.assertFalse(ok)
        self.assertTrue(any("tolerance" in p for p in probs))

    def test_validation_points_independent(self):  # audit C
        c = hw_fixture()
        self.assertEqual(cal.validate(c), (True, []))  # independent points within tolerance
        bad = copy.deepcopy(c)
        bad["validation_points"] = copy.deepcopy(c["calibration_points"][:2])
        ok, probs = cal.validate(bad)
        self.assertFalse(ok)
        self.assertIn("validation point 0 reuses calibration point 0", probs)
        self.assertIn("validation point 1 reuses calibration point 1", probs)
        self.assertIn("need >= 2 independent validation points", probs)
        bad = copy.deepcopy(c)
        bad["validation_points"] = [c["validation_points"][0], copy.deepcopy(c["validation_points"][0])]
        ok, probs = cal.validate(bad)
        self.assertFalse(ok)
        self.assertIn("validation point 1 duplicates validation point 0", probs)
        bad = copy.deepcopy(c)
        bad["validation_points"][1]["xy_m"][1] += 0.01  # independent but 10 mm off
        self.assertTrue(any("tolerance" in p for p in cal.validate(bad)[1]))
        sim = cal.fit_config(SIM)
        sim["validation_points"] = copy.deepcopy(sim["calibration_points"][:2])
        self.assertFalse(cal.validate(sim)[0])  # simulation never live, independent or not
        self.assertFalse(cal.validate(cal.fit_config(SIM))[0])

    def test_zone_poses_distinct(self):  # audit D (no distance threshold: needs physical measurement)
        c = hw_fixture()
        z0, z1 = c["drop_zones"][0], c["drop_zones"][1]
        z1["pose_xyz_m"] = list(z0["pose_xyz_m"])
        self.assertNotEqual(z0["zone_id"], z1["zone_id"])
        ok, probs = cal.validate(c)
        self.assertFalse(ok)
        self.assertIn("zones %s and %s share pose_xyz_m %s" % (z0["zone_id"], z1["zone_id"], z0["pose_xyz_m"]),
                      probs)
        for mutate in (lambda c: c["drop_zones"][1].update(zone_id=c["drop_zones"][0]["zone_id"]),
                       lambda c: c["drop_zones"][1].update(class_id=c["drop_zones"][0]["class_id"])):
            bad = hw_fixture()
            mutate(bad)
            self.assertFalse(cal.validate(bad)[0])

    def test_runtime_mismatch_blocks(self):
        c = hw_fixture()
        meta = {"workspace_id": "sim_ws", "map_id": "sim_map", "camera_pose_id": "sim_pose"}
        self.assertTrue(cal.require_hardware(c, (480, 640, 3), meta))
        for shape, m in (((720, 1280, 3), meta), ((480, 640, 3), dict(meta, camera_pose_id="moved"))):
            with self.assertRaises(RuntimeError):
                cal.require_hardware(c, shape, m)
        with self.assertRaises(RuntimeError):
            cal.require_hardware(cal.fit_config(SIM), (480, 640, 3), meta)

    def test_to_target(self):
        c = hw_fixture()
        px = lambda x, y: project([(x, y)])[0].tolist()
        t = cal.to_target({"center_px": px(0.30, 0.05), "class_id": "food_waste", "track_id": 3}, c)
        self.assertTrue(t["valid"])
        self.assertEqual(t["drop_zone_id"], "DROP_WASTE_FOOD")
        self.assertAlmostEqual(t["pose_m"][0], 0.30, places=3)
        self.assertAlmostEqual(t["pose_m"][1], 0.05, places=3)
        cases = [((0.40, 0.0), "food_waste", "outside_recognition_area"),
                 ((0.345, 0.0), "food_waste", "outside_recognition_area"),  # inside, within margin
                 ((0.25, 0.0), "food_waste", "in_keepout"),
                 ((0.30, 0.05), "unknown", "no_drop_zone")]
        for (x, y), cls, reason in cases:
            t = cal.to_target({"center_px": px(x, y), "class_id": cls}, c)
            self.assertEqual((t["valid"], t["reject_reason"]), (False, reason))
        t = cal.to_target({"center_px": px(0.30, 0.05), "class_id": "food_waste"}, cal.fit_config(SIM))
        self.assertEqual((t["valid"], t["simulation"], t["reject_reason"]),
                         (False, True, "config_not_live_ready"))
        t = cal.to_target({"center_px": [1, 1], "class_id": "food_waste"}, TEMPLATE)
        self.assertEqual((t["pose_m"], t["reject_reason"]), (None, "not_calibrated"))


class ConfigIoTest(unittest.TestCase):
    def test_save_load_backup_and_cli(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "cal.json")
            c = dict(hw_fixture(), live_ready=True)
            self.assertIsNone(cal.save_config(p, c))
            self.assertFalse(cal.load_config(p)["live_ready"])  # never stored as true
            self.assertTrue(os.path.exists(cal.save_config(p, c)))  # second save -> backup
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(calibrate_workspace.main(["check", "--config", p]), 0)
            self.assertTrue(json.loads(out.getvalue())["live_ready"])
            sim = os.path.join(d, "sim.json")
            shutil.copy(os.path.join(ROOT, "config", "calibration_sim.json"), sim)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(calibrate_workspace.main(["check", "--config", sim]), 1)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
