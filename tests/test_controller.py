"""Step 08 controller + mock adapter. Synthetic detections on config/calibration_sim.json (SIM ONLY)."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from robot.mock_adapter import MockRobotAdapter  # noqa: E402
from sorting.controller import SortingController  # noqa: E402
from test_calibration import SIM, TEMPLATE, project  # noqa: E402
from vision import calibration as cal  # noqa: E402

CAL = cal.fit_config(SIM)
ZONE = {z["class_id"]: z["zone_id"] for z in CAL["drop_zones"]}


class Clock(object):
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def det(cls, xy, track, stable=True):
    return {"class_id": cls, "center_px": project([xy])[0].tolist(), "track_id": track, "stable": stable,
            "drop_zone": ZONE.get(cls), "detector": "test", "item_id": None}


def ctl(outcomes=None, delay=0.0, free=True, **kw):
    clock = Clock()
    a = MockRobotAdapter(outcomes, clock, delay)
    c = SortingController(a, CAL, clock=clock, **kw)
    if free:
        for z in c.occupancy:
            c.set_zone(z, "free")
    c.start()
    return c, a


class ControllerTest(unittest.TestCase):
    def test_happy_path_and_no_repick(self):
        c, a = ctl()
        r = c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual((r["adapter_status"], r["zone_id"], r["simulation"], r["verified"]),
                         ("ok", "DROP_COLOR_RED", True, False))
        self.assertEqual(a.calls[0]["place_pose_m"], [z for z in CAL["drop_zones"]
                                                      if z["class_id"] == "color_red"][0]["pose_xyz_m"])
        self.assertAlmostEqual(a.calls[0]["pick_pose_m"][0], 0.30, places=3)
        self.assertEqual(c.state, "OBSERVE")
        self.assertEqual(c.counts["simulated_ok"], 1)
        self.assertEqual(c.counts["verified_ok"], 0)  # simulation never counts as physical success
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1))  # same frame: stale
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 2))  # same object again
        self.assertEqual(len(a.calls), 1)

    def test_one_target_per_cycle_then_next(self):
        c, a = ctl()
        dets = [det("food_waste", (0.20, -0.05), 1), det("color_blue", (0.30, 0.05), 2)]
        c.step("OK", dets, 1)
        c.step("OK", dets, 2)
        self.assertEqual(sorted(p["class_id"] for p in a.calls), ["color_blue", "food_waste"])
        self.assertIsNone(c.step("OK", dets, 3))

    def test_rejections(self):
        c, a = ctl()
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1, stable=False)], 1))
        self.assertIsNone(c.step("OK", [dict(det("color_red", (0.30, 0.05), 1), drop_zone=None)], 2))
        c.step("OK", [det("color_red", (0.40, 0.0), 3)], 3)
        c.step("OK", [det("color_green", (0.25, 0.0), 4)], 4)
        reasons = [e["reason"] for e in c.events if e["event"] == "rejected"]
        self.assertEqual(reasons, ["outside_recognition_area", "in_keepout"])
        self.assertEqual(a.calls, [])
        self.assertEqual(c.state, "OBSERVE")

    def test_zone_unknown_then_free_and_occupied(self):
        c, a = ctl(free=False)
        d = det("residual_waste", (0.30, -0.05), 1)
        c.step("OK", [d], 1)
        self.assertEqual(c.events[-2]["reason"], "zone_unknown")
        c.step("OK", [d], 2)  # not re-evaluated while the zone is unchanged
        self.assertEqual(sum(e["event"] == "rejected" for e in c.events), 1)
        c.set_zone("DROP_WASTE_RESIDUAL", "occupied")
        c.step("OK", [d], 3)
        self.assertEqual([e for e in c.events if e["event"] == "rejected"][-1]["reason"], "zone_occupied")
        c.set_zone("DROP_WASTE_RESIDUAL", "free")
        c.step("OK", [d], 4)
        self.assertEqual(len(a.calls), 1)
        with self.assertRaises(ValueError):
            c.set_zone("DROP_NOPE", "free")

    def test_camera_fault_stop_reset(self):
        c, a = ctl()
        c.step("DISCONNECTED", [], 1)
        self.assertEqual((c.state, c.reason), ("FAULT", "camera_disconnected"))
        self.assertEqual(a.stops, 1)
        self.assertFalse(c.start())  # fault needs explicit reset
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 2))
        self.assertTrue(c.reset())
        self.assertTrue(c.start())
        c.step("STALE", [], 3)
        self.assertEqual(c.reason, "camera_stale")
        c.reset()
        c.start()
        c.stop()
        self.assertEqual(c.state, "STOPPED")
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 4))
        self.assertEqual(a.calls, [])
        c.start()
        c.step("ENDED", [], 5)
        self.assertEqual((c.state, c.reason), ("STOPPED", "source_ended"))

    def test_zone_confirmation_single_use(self):  # audit B
        c, a = ctl(free=False)
        c.set_zone("DROP_COLOR_RED", "free")
        c.set_zone("DROP_COLOR_BLUE", "free")
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual(c.occupancy["DROP_COLOR_RED"], "occupied")
        c.step("OK", [det("color_red", (0.22, -0.05), 2)], 2)  # second, distant red block
        self.assertEqual(len(a.calls), 1)
        self.assertEqual([e for e in c.events if e["event"] == "rejected"][-1]["reason"], "zone_occupied")
        c.step("OK", [det("color_blue", (0.25, 0.06), 3)], 3)  # another free zone still usable
        self.assertEqual(len(a.calls), 2)
        for op in (c.stop, c.start, c.stop, c.reset, c.start):  # never empties zones
            op()
        self.assertEqual(c.occupancy["DROP_COLOR_RED"], "occupied")
        c.set_zone("DROP_COLOR_RED", "free")  # operator re-confirms empty
        c.step("OK", [det("color_red", (0.22, -0.05), 2)], 4)
        self.assertEqual([p["zone_id"] for p in a.calls][-1], "DROP_COLOR_RED")
        self.assertEqual(len(a.calls), 3)
        # uncertain placement result -> zone unknown
        c, a = ctl(outcomes=["failed"])
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual(c.occupancy["DROP_COLOR_RED"], "unknown")

    def test_fault_latched_until_reset(self):  # audit A
        c, a = ctl()
        c.step("DISCONNECTED", [], 1)
        c.stop()
        self.assertEqual((c.state, c.reason, a.stops), ("FAULT", "camera_disconnected", 2))
        c.stop()  # repeated stop: still requests stop, still latched
        self.assertEqual((c.state, c.reason, a.stops), ("FAULT", "camera_disconnected", 3))
        self.assertFalse(c.start())
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 2))
        self.assertEqual(a.calls, [])
        self.assertTrue(c.reset())
        self.assertEqual(c.state, "IDLE")  # reset does not start
        self.assertIsNone(c.step("OK", [det("color_red", (0.30, 0.05), 1)], 3))
        self.assertTrue(c.start())
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 4)
        self.assertEqual(len(a.calls), 1)
        # adapter fault: same latch
        c, a = ctl(outcomes=["failed"])
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        c.stop()
        self.assertEqual((c.state, c.reason), ("FAULT", "adapter_failed"))
        self.assertFalse(c.start())
        self.assertIsNone(c.step("OK", [det("color_blue", (0.30, 0.05), 2)], 2))
        self.assertEqual(len(a.calls), 1)
        # normal stop/start without a fault
        c, a = ctl()
        c.stop()
        c.stop()
        self.assertEqual((c.state, c.reason), ("STOPPED", "operator_stop"))
        self.assertTrue(c.start())
        self.assertEqual(c.state, "OBSERVE")

    def test_timeout_and_failure_no_retry(self):
        c, a = ctl(delay=40.0, timeout_s=30.0)
        r = c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual((r["adapter_status"], r["error_stage"], c.state, c.reason),
                         ("timeout", "execute", "FAULT", "adapter_timeout"))
        c, a = ctl(outcomes=["failed"])
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual(c.reason, "adapter_failed")
        c.reset()
        c.start()
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 2)
        self.assertEqual(len(a.calls), 1)  # zone unknown after an uncertain placement
        c.set_zone("DROP_COLOR_RED", "free")  # operator re-checks the zone
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 2)
        self.assertEqual(len(a.calls), 2)  # only after explicit reset, never automatic
        c, a = ctl()
        a.pick_place = lambda plan: 1 / 0  # adapter exception -> fault, no retry
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual((c.state, c.reason), ("FAULT", "adapter_error"))

    def test_hung_adapter_timeout(self):  # audit E: call still blocked when the timeout expires
        a = MockRobotAdapter(hold=True)
        c = SortingController(a, CAL, timeout_s=0.2)
        for z in c.occupancy:
            c.set_zone(z, "free")
        c.start()
        try:
            r = c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
            self.assertEqual((r["adapter_status"], c.state, c.reason), ("timeout", "FAULT", "adapter_timeout"))
            self.assertGreaterEqual(a.stops, 1)
            stop_ev = [e for e in c.events if e["event"] == "stop_requested"][-1]
            self.assertEqual((stop_ev["simulation"], stop_ev["physical_stop_verified"]), (True, False))
            self.assertTrue(c.busy())  # old operation still running
            self.assertFalse(c.reset())
            self.assertFalse(c.start())
            self.assertIsNone(c.step("OK", [det("color_blue", (0.30, 0.05), 2)], 2))
            self.assertEqual(len(a.calls), 1)
        finally:
            a.release()
        c._pending[0].join(5.0)  # bounded wait: the test always ends
        self.assertFalse(c.busy())
        late = [e for e in c.events if e["event"] == "late_result"]
        self.assertEqual((len(late), late[0]["adapter_status"], late[0]["ignored"]), (1, "ok", True))
        self.assertEqual((c.counts["simulated_ok"], c.state, c.reason), (0, "FAULT", "adapter_timeout"))
        self.assertEqual(c.occupancy["DROP_COLOR_RED"], "unknown")
        self.assertEqual(len(a.calls), 1)  # no retry
        self.assertTrue(c.reset())

    def test_uncalibrated_config_blocks_plan(self):
        clock = Clock()
        c = SortingController(MockRobotAdapter(), TEMPLATE, clock=clock)
        c.start()
        c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
        self.assertEqual([e["reason"] for e in c.events if e["event"] == "rejected"], ["not_calibrated"])

    def test_live_refused(self):
        with self.assertRaises(RuntimeError):
            SortingController(MockRobotAdapter(), CAL, mode="live")

        class FakeVerified(MockRobotAdapter):
            verified, simulation = True, False
        meta = {"workspace_id": "sim_ws", "map_id": "sim_map", "camera_pose_id": "sim_pose"}
        with self.assertRaises(RuntimeError):  # simulation calibration can never go live
            SortingController(FakeVerified(), CAL, mode="live", runtime=((480, 640, 3), meta))
        with self.assertRaises(ValueError):
            SortingController(MockRobotAdapter(), CAL, mode="auto")
        with self.assertRaises(RuntimeError):  # dry-run must never drive a hardware adapter
            SortingController(FakeVerified(), CAL)

    def test_log_and_no_driver_imports(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "log.jsonl")
            c, _ = ctl(log_path=p)
            c.step("OK", [det("color_red", (0.30, 0.05), 1)], 1)
            c.close()
            with open(p, encoding="utf-8") as f:
                events = [json.loads(line) for line in f]
            res = [e for e in events if e["event"] == "result"]
            self.assertEqual(len(res), 1)
            self.assertTrue(res[0]["simulation"])
            self.assertIn("OBSERVE", [e.get("state") for e in events])
        finally:
            shutil.rmtree(d)
        for f in ("robot/mock_adapter.py", "sorting/controller.py", "sort_dry_run.py"):
            with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                src = fh.read()
            for mod in ("rospy", "serial", "Board", "hiwonder"):
                self.assertNotIn("import " + mod, src)


if __name__ == "__main__":
    unittest.main()
