"""SIM-01: model/config/objects without PyBullet; headless PyBullet scene when installed."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from simulation import model  # noqa: E402

try:
    import pybullet  # noqa: F401
    HAVE_PB = True
except ImportError:
    HAVE_PB = False


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.cfg = model.load_config()

    def test_urdf_joints_and_meshes(self):
        d = tempfile.mkdtemp()
        try:
            text = model.build_urdf(self.cfg["robot"], os.path.join(d, "meshes"))
            meshes = [m.get("filename") for m in ET.fromstring(text.split("\n", 1)[1]).iter("mesh")]
            self.assertGreater(len(meshes), 10)  # custom meshes, not only primitives
            self.assertTrue(all(os.path.isfile(os.path.join(d, m)) for m in meshes))
        finally:
            shutil.rmtree(d)
        root = ET.fromstring(text.split("\n", 1)[1])
        joints = {j.get("name"): j for j in root.findall("joint")}
        arm, grip = self.cfg["robot"]["arm_joints"], self.cfg["robot"]["gripper_joints"]
        self.assertEqual([joints[n].get("type") for n in arm], ["revolute"] * 5)
        self.assertEqual([joints[n].get("type") for n in grip], ["prismatic"] * 2)
        links = {l.get("name") for l in root.findall("link")}
        self.assertTrue({"base_link", "link1", "link5", "gripper_servo_link"} <= links)
        self.assertEqual(self.cfg["robot"]["status"], "APPROXIMATE_MODEL")
        for n in arm:
            lim = joints[n].find("limit")
            self.assertLess(float(lim.get("lower")), float(lim.get("upper")))

    def test_zones_and_objects_follow_contracts(self):
        zones = self.cfg["map"]["zones"]
        with open(os.path.join(ROOT, "config", "waste_items.json"), encoding="utf-8") as f:
            w = json.load(f)
        self.assertEqual({z["class_id"]: z["zone_id"] for z in zones}, w["drop_zones"])  # existing mapping
        specs, _ = model.object_specs(self.cfg)
        self.assertEqual(len(specs), 15)
        self.assertEqual([s["item_id"] for s in specs[3:]], [c["item_id"] for c in w["classes"]])
        self.assertEqual([s["class_id"] for s in specs[3:]], [c["category"] for c in w["classes"]])
        self.assertEqual([s["class_id"] for s in specs[:3]], ["color_red", "color_green", "color_blue"])
        ar = model.areas(self.cfg)
        rec, mk, mp = ar["RECOGNITION"], ar["CALIBRATION_MARKER"], model.map_rect(self.cfg)
        inside = lambda s, r, m=0: all(abs(s["xy"][k] - r["center"][k]) + m <= r["size"][k] / 2 for k in (0, 1))
        for i, s in enumerate(specs):
            h = s["size"] / 2
            if s["placement"] == "recognition_area":
                self.assertTrue(inside(s, rec, h))
            else:  # staging strip outside the map, never on a drop zone
                self.assertFalse(inside(s, mp))
            self.assertTrue(any(abs(s["xy"][k] - mk["center"][k]) >= h + mk["size"][k] / 2 for k in (0, 1)))  # off marker
            for o in specs[i + 1:]:  # no overlap
                self.assertTrue(any(abs(s["xy"][k] - o["xy"][k]) >= h + o["size"] / 2 for k in (0, 1)))
        self.assertGreaterEqual(sum(s["placement"] == "recognition_area" for s in specs), 10)

    def test_map_layout_from_official_image(self):
        z = {d["zone_id"]: d["center"] for d in model.zones(self.cfg)}
        self.assertEqual(model.px_to_xy(self.cfg, *self.cfg["map"]["robot_px"]), [0.0, 0.0])
        for k in ("DROP_COLOR_RED", "DROP_COLOR_GREEN", "DROP_COLOR_BLUE"):
            self.assertGreater(z[k][1], 0.1)  # colour zones on the robot's left (+Y), K3
        for k in ("DROP_WASTE_FOOD", "DROP_WASTE_RESIDUAL", "DROP_WASTE_HAZARDOUS", "DROP_WASTE_RECYCLABLE"):
            self.assertLess(z[k][1], -0.1)  # waste zones on the right
        self.assertGreater(z["DROP_COLOR_RED"][0], z["DROP_COLOR_GREEN"][0])  # red tile nearest the front
        self.assertGreater(model.areas(self.cfg)["RECOGNITION"]["center"][0], 0.1)  # in front of the base

    def test_triangulation_nonconvex(self):
        from simulation import meshes
        poly = meshes.gear(0.006, 0.008, 12)
        self.assertEqual(len(meshes.triangulate(poly)), len(poly) - 2)
        hook = [(-1, 0), (1, 0), (1, 2), (0.2, 3), (-1.2, 3), (-1.2, 2.6), (-1, 2.4)]
        self.assertEqual(len(meshes.triangulate(hook)), len(hook) - 2)
        self.assertIn("vn ", meshes.card_block(0.04).obj())

    def test_benchmark_frame_stats(self):
        from bench_sim import frame_stats
        s = frame_stats([100.0] * 199 + [500.0])
        self.assertEqual((s["p50_ms"], s["p95_ms"]), (100.0, 100.0))
        self.assertAlmostEqual(s["low1_fps"], 3.33)  # slowest 1% = 2 frames, mean 300 ms
        self.assertIsNone(frame_stats([])["p50_ms"])

    def test_display_mesh_is_closed_and_bevelled(self):  # GPU view model; its joints: test_view_mirrors_poses
        import numpy as np
        from simulation import display_model as D
        m = D.Mesh().prism(D.rect(0.02, 0.01), 0.004, holes=[D.circle(0.002)], bevel=0.0005)
        t = np.asarray(m.p).reshape(-1, 3, 3)
        g = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        self.assertLess(abs(g.sum(axis=0)).max(), 1e-9)  # closed surface
        self.assertTrue((np.einsum("ij,ij->i", g, np.asarray(m.n).reshape(-1, 3, 3).sum(axis=1)) > 0).all())
        volume = np.einsum("ij,ij->i", t[:, 0], g).sum() / 6
        self.assertAlmostEqual(volume / ((0.02 * 0.01 - 3.14159 * 0.002 ** 2) * 0.004), 1.0, delta=0.05)

    def test_camera_state_label(self):  # an old image is never shown as live
        from simulation.app import cam_text
        self.assertTrue(cam_text(0.4, False, 0.7).startswith("LIVE"))
        for age, moving in ((0.4, True), (8.0, False)):
            self.assertTrue(cam_text(age, moving, 0.7).startswith("FROZEN"))

    def test_view_frames_never_queue(self):
        import multiprocessing
        import numpy as np
        from simulation import view3d
        link = view3d.FrameLink(multiprocessing.get_context("spawn"))
        self.assertIsNone(link.take())
        for v in (1, 2):
            link.put(np.full((200, 320, 3), v, np.uint8))
        img = link.take()
        self.assertEqual((img.shape, img.min(), img.max()), ((200, 320, 3), 2, 2))  # newest only
        self.assertIsNone(link.take())

    def test_bad_config_rejected(self):
        d = tempfile.mkdtemp()
        try:
            bad = dict(self.cfg)
            bad["map"] = dict(self.cfg["map"], zones=self.cfg["map"]["zones"][:6])
            p = os.path.join(d, "c.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(bad, f)
            with self.assertRaises(ValueError):
                model.load_config(p)
        finally:
            shutil.rmtree(d)

    def test_main_program_never_imports_pybullet(self):
        code = ("import sys, main, sorting_gui, sort_dry_run, live_vision, sorting.controller, robot.mock_adapter; "
                "print('pybullet' in sys.modules or 'simulation' in sys.modules)")
        out = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT).decode().strip()
        self.assertEqual(out.splitlines()[-1], "False")
        for f in ("simulation/model.py", "simulation/world.py", "simulate_3d.py"):
            with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                src = fh.read()
            for mod in ("rospy", "serial", "robot.", "sorting."):
                self.assertNotIn("import " + mod, src)


@unittest.skipUnless(HAVE_PB, "pybullet not installed (laptop-only, requirements-sim.txt)")
class HeadlessSimTest(unittest.TestCase):
    def setUp(self):
        from simulation.world import JetArmSim
        self.d = tempfile.mkdtemp()
        cfg = model.load_config()
        self.sim = JetArmSim(cfg, gui=False, out_dir=self.d)

    def tearDown(self):
        self.sim.close()
        shutil.rmtree(self.d)

    def test_scene_loaded(self):
        s = self.sim
        self.assertEqual(s.model_status, "APPROXIMATE_MODEL")
        self.assertEqual((len(s.arm), len(s.grip), len(s.zones), len(s.objects)), (5, 2, 7, 15))
        self.assertIn("RECOGNITION", s.areas)
        self.assertIn("cards", s.assets)
        self.assertIn("map", s.assets)

    def test_joints_and_gripper_move(self):
        s = self.sim
        q = [0.3, 0.4, 0.5, -0.3, 0.6]
        s.set_arm(q)
        s.set_gripper(1.0)
        s.step(480)
        for a, b in zip(s.joints(s.arm), q):
            self.assertAlmostEqual(a, b, delta=0.05)
        opened = s.joints(s.grip)
        self.assertTrue(all(v > 0.008 for v in opened))
        s.set_gripper(0.0)
        s.step(480)
        self.assertTrue(all(v < 0.002 for v in s.joints(s.grip)))

    def test_demo_touches_nothing(self):  # SIM-01 demo only moves joints/gripper, no contact
        import pybullet as p
        import simulate_3d
        s, t = self.sim, 0.0
        while t < 8.0:
            q, g = simulate_3d.demo_targets(s.cfg, t)
            s.set_arm(q)
            s.set_gripper(g)
            s.step()
            t += 1.0 / 240
            self.assertEqual(p.getContactPoints(bodyA=s.robot, **s.k), ())

    def test_cameras(self):
        from simulation.world import VIEWS
        self.assertEqual(VIEWS, ("perspective", "front", "side", "top_down"))
        for name in VIEWS:
            img = self.sim.camera(name)
            self.assertEqual(img.shape, (480, 640, 3))
            self.assertGreater(img.std(), 5)  # not a blank frame

    def test_cli_headless(self):
        out = subprocess.check_output([sys.executable, "simulate_3d.py", "--headless", "--seconds", "0.5",
                                       "--snapshot", self.d], cwd=ROOT).decode()
        self.assertIn("objects: 15 (", out)
        self.assertIn("| zones: 7 |", out)
        for name in ("perspective", "front", "side", "top_down"):
            self.assertTrue(os.path.isfile(os.path.join(self.d, name + ".png")))


class VisionLogicTest(unittest.TestCase):  # SIM-03 parts without PyBullet
    def test_project_and_score(self):
        from simulation import camera_vision as cv
        eye = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]  # identity view/proj (column-major)
        px = cv.project(eye, eye, (640, 480), [[0, 0, 0.5], [1, 1, 0.5], [-1, -1, 0.5]])
        self.assertEqual(px.tolist(), [[320, 240], [640, 0], [0, 480]])
        truth = [{"name": "color_red", "class_id": "color_red", "item_id": None, "xy": [0.2, 0.0]},
                 {"name": "plate", "class_id": "recyclable_waste", "item_id": "plate", "xy": [0.2, 0.05]},
                 {"name": "ketchup", "class_id": "hazardous_waste", "item_id": "ketchup", "xy": [0.15, 0.0]},
                 {"name": "unknown_0", "class_id": None, "item_id": None, "xy": [0.25, 0.0]}]
        det = lambda c, i, xy, st=True: {"class_id": c, "item_id": i, "world_xy_m": xy, "stable": st}
        r = cv.score([det("color_red", None, [0.203, 0.0]), det("recyclable_waste", "umbrella", [0.2, 0.05]),
                      det("food_waste", "banana_peel", [0.25, 0.001]), det("hazardous_waste", "ketchup", [0.15, 0.0], False)],
                     truth, 15)
        self.assertEqual((r["correct"], r["wrong"], r["false_accept"], r["missed"]), (1, 1, 1, ["ketchup"]))
        self.assertEqual(r["err_mm"], [3.0, 0.0])  # unstable detection never counts

    def test_recognition_never_reads_ground_truth(self):
        with open(os.path.join(ROOT, "simulation", "camera_vision.py"), encoding="utf-8") as f:
            src = f.read()
        step = src[src.index("    def step(self, rgb):"):src.index("def draw(")]
        for banned in ("ground_truth", "objects", "body", "getBasePosition", "segmentation", "class_id\"] =",
                       "pybullet"):
            self.assertNotIn(banned, step)
        self.assertNotIn("import pybullet", src)
        with open(os.path.join(ROOT, "simulation", "world.py"), encoding="utf-8") as f:
            self.assertIn("flags=p.ER_NO_SEGMENTATION_MASK", f.read())
        cfg = model.load_config()
        self.assertEqual(cfg["vision"]["colors"], "config/colors_sim3d.json")  # hardware/demo profiles untouched
        with open(os.path.join(ROOT, cfg["vision"]["colors"]), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["meta"]["status"], "SIM_ONLY_VIRTUAL_CAMERA")
        self.assertEqual(set(cfg["cameras"]["jetarm"]["lighting"]) - {"_note"}, {"normal", "dim", "bright", "shadow"})


@unittest.skipUnless(HAVE_PB, "pybullet not installed (laptop-only, requirements-sim.txt)")
class VirtualCameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from simulation import camera_vision as cv
        from simulation.world import JetArmSim
        cls.cv, cls.d = cv, tempfile.mkdtemp()
        guarded = ("config/calibration_sim.json", "config/calibration_hardware.template.json", "config/colors.json",
                   "config/colors_public_v1.json")
        cls.before = {g: os.path.getmtime(os.path.join(ROOT, g)) for g in guarded}
        cls.sim = JetArmSim(model.load_config(), gui=False, out_dir=cls.d)
        cls.vis = cv.setup(cls.sim)
        cls.cards = not cls.sim.assets["cards"].startswith("pending")

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()
        shutil.rmtree(cls.d)

    def run_scene(self, names, extra=(), light="normal"):
        self.sim.place(names, extra)
        self.sim.step(120)
        self.vis.stab.reset()
        for _ in range(3):
            dets, rej, frame = self.vis.step(self.sim.jetarm_camera(light))
        return dets, rej, frame

    def test_frames_valid_per_lighting(self):
        self.sim.place(["color_red"])
        means = {}
        for light in self.cv.LIGHTINGS:
            img = self.sim.jetarm_camera(light)
            self.assertEqual((img.shape, img.dtype.name), ((480, 640, 3), "uint8"))
            self.assertGreater(img.std(), 5)
            means[light] = img.mean()
        self.assertLess(means["dim"], means["normal"])
        self.assertLess(means["normal"], means["bright"])
        roi = self.vis.ws["roi"]
        self.assertEqual(self.vis.ws["meta"]["status"], "SIM_ONLY")
        self.assertGreaterEqual(len(roi), 4)
        for c in self.vis.cal.values():  # homography from map points; independent validation points
            self.assertLess(c["residual_val"]["max_mm"], 1.0)

    def test_color_blocks_and_coordinates(self):
        got, truth = {}, {}
        for names in (["color_red", "color_green"], ["color_blue"]):  # side cells (near cell: see next test)
            dets, _, frame = self.run_scene(names)
            truth.update({t["name"]: t["xy"] for t in self.sim.ground_truth()})  # evaluation only
            got.update({d["class_id"]: d for d in dets if d["stable"]})
        self.assertEqual(set(got), {"color_red", "color_green", "color_blue"})
        for k, d in got.items():
            self.assertLess(1000 * max(abs(a - b) for a, b in zip(d["world_xy_m"], truth[k])), 10)
            self.assertEqual(d["reason"], "simulation_only")
            self.assertFalse(d["valid"])
        img = self.cv.draw(frame, dets, [], self.vis.ws, self.vis.fps, "normal")
        self.assertEqual(img.shape, frame.shape)

    def test_waste_cards(self):
        if not self.cards:
            self.skipTest("card sheet missing (vendor asset, local only)")
        dets, _, _ = self.run_scene(["ketchup", "plastic_bottle", "broken_bones"])
        got = {(d["item_id"], d["class_id"]) for d in dets if d["stable"]}
        self.assertEqual(got, {("ketchup", "food_waste"), ("plastic_bottle", "recyclable_waste"),
                               ("broken_bones", "food_waste")})

    def test_block_next_to_marker_rejected(self):  # fail-closed: touches the marker keep-out in the image
        dets, rej, _ = self.run_scene(["color_red", "color_green", "color_blue"])
        self.assertNotIn("color_blue", [d["class_id"] for d in dets])
        self.assertIn(("biru", "roi_edge"), [(r.get("label"), r["reason"]) for r in rej])

    def test_unknown_and_empty(self):
        dets, rej, _ = self.run_scene([], [tuple(b) for b in self.sim.cfg["vision"]["unknown_blocks"]])
        self.assertEqual(dets, [])
        self.assertIn("no_detection", [r["reason"] for r in rej])
        self.sim.place(["color_red"])
        self.sim.step(60)
        self.vis.stab.reset()
        dets, _, _ = self.vis.step(self.sim.jetarm_camera())
        self.assertFalse(any(d["stable"] for d in dets))  # one frame: not stable yet, never a target

    def test_guarded_configs_untouched(self):
        for g, t in self.before.items():
            self.assertEqual(os.path.getmtime(os.path.join(ROOT, g)), t)

    def test_camera_partial_render(self):  # only changed windows are drawn again: must equal a full render
        import numpy as np
        sim, names = self.sim, ["umbrella", "plate", "color_red"]
        sim.reset_pose(sim.cfg["cameras"]["jetarm"]["observe_pose_rad"], 0.0)
        sim.step(240)  # arm at rest and no frame of another test: tiny joint changes are ignored on purpose
        sim._cam = {}

        def same(light):
            got = sim.jetarm_camera(light)
            kept, sim._cam = sim._cam, {}
            full = sim.jetarm_camera(light).astype(int)
            sim._cam = kept
            return (np.abs(got - full).max(axis=2) > 1).sum()  # pixels; one or two may round differently at an edge
        for light in ("normal", "shadow"):
            sim.place(names)
            sim.jetarm_camera(light)
            sim.step(60)  # settle
            self.assertLessEqual(same(light), 5)
            sim.place(["marker", "color_blue"], extra=[(0.03, [0.85, 0.75, 0.1, 1])])  # moved, gone, new
            self.assertLessEqual(same(light), 5)
            b = sim.objects["marker"]["body"]
            pos, orn = pybullet.getBasePositionAndOrientation(b, **sim.k)
            pybullet.resetBasePositionAndOrientation(b, [pos[0] + 0.01, pos[1], pos[2]], [0, 0, 0.1, 0.995], **sim.k)
            self.assertLessEqual(same(light), 5)
        a = sim.jetarm_camera("normal")
        a[:] = 0  # the caller's copy
        self.assertTrue(sim.jetarm_camera("normal").any())
        sim.reset_pose(sim.cfg["cameras"]["jetarm"]["observe_pose_rad"], 0.6)  # robot moved: everything
        self.assertLessEqual(same("normal"), 5)
        sim.reset_pose(sim.cfg["cameras"]["jetarm"]["observe_pose_rad"], 0.0)

    def test_umbrella_print_is_not_a_red_block(self):  # a red patch on the card was picked as color_red
        if not self.cards:
            self.skipTest("card reference sheet missing")
        waste = self.vis.waste
        try:
            for names in (["umbrella", "broken_bones", "plate"], ["umbrella", "plate", "banana_peel"]):
                self.sim.place(names)
                self.sim.step(60)
                rgb = self.sim.jetarm_camera()
                self.vis.waste = waste  # cards that crowd out the umbrella in a single matcher pass
                self.assertEqual(sorted(d["class_id"] if "item_id" not in d else d["item_id"]
                                        for d in self.vis.step(rgb)[0]), sorted(names))
                self.vis.waste = None  # even with no card recognised at all the patch is too small for a block
                self.assertEqual(self.vis.step(rgb)[0], [])
        finally:
            self.vis.waste = waste
            self.vis.stab.reset()


class SortingSourceTest(unittest.TestCase):  # SIM-04 without PyBullet
    def test_no_hardware_and_no_ground_truth_in_planning(self):
        for f in ("simulation/sim_adapter.py", "simulation/sorting_sim.py", "simulation/app.py"):
            with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                src = fh.read()
            for mod in ("rospy", "serial", "robot."):
                self.assertNotIn("import " + mod, src)
        with open(os.path.join(ROOT, "simulation", "sorting_sim.py"), encoding="utf-8") as fh:
            src = fh.read()
        run = src[src.index("    def run("):src.index("    # ---")]
        for banned in ("ground_truth", "getBasePosition", ".objects"):
            self.assertNotIn(banned, run)  # targets come from vision only; GT only in _score/_summary
        with open(os.path.join(ROOT, "simulation", "sim_adapter.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn(".objects", src)
        self.assertNotIn("ground_truth", src)


@unittest.skipUnless(HAVE_PB, "pybullet not installed (laptop-only, requirements-sim.txt)")
class SortingSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from simulation import sorting_sim
        from simulation.world import JetArmSim
        cls.d = tempfile.mkdtemp()
        cls.sim = JetArmSim(model.load_config(), gui=False, out_dir=cls.d)
        cls.ss = sorting_sim.SortingSim(cls.sim)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()
        shutil.rmtree(cls.d)

    def test_e2e_mixed_scene(self):  # colour block + 2 cards of the same zone (food): zone full -> emptied
        r = self.ss.run(["banana_peel", "broken_bones", "color_red"], light="dim", positions_seed=13)
        self.assertEqual((r["final_state"], r["reason"]), ("STOPPED", "no_valid_objects_left"))
        self.assertEqual((r["sorted_ok"], r["correct_zone"], r["failed"], r["cleared_by_vision"]), (3, 3, 0, 3))
        self.assertGreaterEqual(r["rejected"].get("zone_occupied", 0), 1)
        self.assertEqual(sorted(s["true"] for s in r["results"]), ["banana_peel", "broken_bones", "color_red"])
        self.assertEqual((r["counts"]["simulated_ok"], r["counts"]["verified_ok"]), (3, 0))
        self.assertEqual(r["known_left"], [])

    def test_motion_is_eased(self):  # Step 04: no jump in speed, acceleration or gripper opening
        from simulation.sim_adapter import ease
        s = [ease(i / 100.0) for i in range(101)]
        self.assertEqual((s[0], s[100]), (0.0, 1.0))
        self.assertAlmostEqual(s[50], 0.5)
        v = [b - a for a, b in zip(s, s[1:])]
        self.assertGreaterEqual(min(v), 0)
        self.assertLess(max(v[0], v[-1], v[1] - v[0], v[-2] - v[-1]), 1e-4)
        a, sim, rows = self.ss.adapter, self.sim, []
        a.reset()
        sim.place(["color_red"])
        sim.step(60)
        xy = sim.objects["color_red"]["xy"]  # test fixture: plan a real grasp of the block
        a.on_step = lambda: rows.append((a.phase, sim.joints(sim.grip)[0]))
        res = a.pick_place({"class_id": "color_red", "zone_id": "DROP_COLOR_RED",
                            "pick_pose_m": [xy[0], xy[1], 0.035], "place_pose_m": [0.064, 0.228, 0.0]})
        a.on_step = None
        self.assertEqual(res["status"], "ok", res["detail"])
        speed = [abs(q[1] - p[1]) * 240 for p, q in zip(rows, rows[1:]) if p[0] == q[0] != "close"]
        self.assertLess(max(speed), 0.1)  # m/s; was 0.54: the fingers snapped open
        a.reset()

    def test_unknown_objects_left_untouched(self):
        r = self.ss.run([], [tuple(b) for b in self.sim.cfg["vision"]["unknown_blocks"]])
        self.assertEqual((r["sorted_ok"], r["unknown_left"], r["reason"]), (0, 2, "no_valid_objects_left"))

    def test_adapter_contract_and_live_refused(self):
        from sorting.controller import SortingController
        a = self.ss.adapter
        self.assertEqual((a.verified, a.simulation), (False, True))
        with self.assertRaises(RuntimeError):
            SortingController(a, self.ss.cal, mode="live", runtime=((480, 640, 3), {}))

    def test_unreachable_collision_and_outside_area(self):
        from vision.calibration import to_target
        from simulation import camera_vision as cv
        a, sim = self.ss.adapter, self.sim
        a.reset()
        q0 = sim.joints(sim.arm)
        plan = {"class_id": "color_red", "zone_id": "DROP_COLOR_RED", "pick_pose_m": [0.6, 0.0, 0.035],
                "place_pose_m": [0.064, 0.228, 0.0]}
        res = a.pick_place(plan)
        self.assertEqual(res["status"], "failed")
        self.assertIn("unreachable", res["detail"])
        self.assertEqual(sim.joints(sim.arm), q0)  # refused before any motion
        sim.place(["color_red"])
        sim.step(60)
        xy = sim.objects["color_red"]["xy"]  # test fixture: aim the fingers onto the block's top
        res = a.pick_place(dict(plan, pick_pose_m=[xy[0], xy[1] + 0.02, 0.035]))
        self.assertEqual(res["status"], "failed")
        self.assertIn("collision", res["detail"])
        a.reset()
        view, proj, size = sim.jetarm_view()
        px = cv.project(view, proj, size, [[0.3, 0.0, 0.035]])[0]  # in view, beyond the recognition area
        t = to_target({"class_id": "color_red", "center_px": [float(v) for v in px]}, self.ss.cal)
        self.assertEqual(t["reject_reason"], "outside_recognition_area")

    def test_grasp_failure_faults_without_retry(self):
        import pybullet as p
        from sorting.controller import SortingController
        ss, sim = self.ss, self.sim
        ss.adapter.reset()
        sim.place(["color_green"])
        sim.step(60)
        ss.vis.stab.reset()
        for _ in range(3):
            dets, _, _ = ss.vis.step(sim.jetarm_camera())
        self.assertTrue(any(d["stable"] for d in dets))
        p.resetBasePositionAndOrientation(sim.objects["color_green"]["body"], [-0.25, 0.3, 0.03], [0, 0, 0, 1],
                                          **sim.k)  # object knocked away after detection
        ctl = SortingController(ss.adapter, ss.cal, mode="dry_run", timeout_s=60)
        for z in ctl.occupancy:
            ctl.set_zone(z, "free")
        ctl.start()
        res = ctl.step("OK", dets, ss.vis.fid)
        self.assertEqual((res["adapter_status"], ctl.state, ctl.reason), ("failed", "FAULT", "adapter_failed"))
        self.assertIn("grasp failed", ss.adapter.last["detail"])
        self.assertIsNone(ctl.step("OK", dets, ss.vis.fid + 1))  # latched: no automatic retry
        self.assertEqual(len(ss.adapter.placed), 0)
        ss.adapter.reset()

    def test_home_after_stop_near_block(self):  # SIM-05B: Stop with the fingers around / holding a block
        sim, a = self.sim, self.ss.adapter
        for phase, steps in (("descend", int(self.ss.adapter.c["slow_s"] * 240 * 0.95)), ("close", 30), ("close", 100),
                             ("lift", 40), ("release", 5), ("release", 60), ("retreat", 20)):
            a.reset()
            sim.place(["color_red"])
            sim.step(60)
            xy = sim.objects["color_red"]["xy"]  # test fixture: plan a real grasp of the block
            n = [0]

            def hook():
                if a.phase == phase:
                    n[0] += 1
                    if n[0] >= steps:
                        a.halt.set()
            a.on_step = hook
            res = a.pick_place({"class_id": "color_red", "zone_id": "DROP_COLOR_RED",
                                "pick_pose_m": [xy[0], xy[1], 0.035], "place_pose_m": [0.064, 0.228, 0.0]})
            a.on_step = None
            self.assertEqual(res["status"], "failed")
            self.assertIn("stop requested during " + phase, res["detail"])
            self.assertEqual(n[0], steps)  # not one physics step after the stop, gripper motion included
            a.halt.clear()
            home = a.home()
            self.assertEqual(home["status"], "ok", home["detail"])
            self.assertLess(max(abs(u - v) for u, v in zip(sim.joints(sim.arm), a.observe[0])), 0.06)
            self.assertEqual(home["dropped"] is not None, phase == "lift" or (phase, steps) == ("close", 100))
            if phase != "lift":  # not carried along between the fingers (a dropped one goes to the bin on Reset)
                sim.step(60)
                self.assertLess(pybullet.getBasePositionAndOrientation(sim.objects["color_red"]["body"], **sim.k)[0][2], 0.02)
            self.assertEqual(a.placed, {"DROP_COLOR_RED": [sim.objects["color_red"]["body"]]}
                             if phase in ("release", "retreat") else {})  # Reset must empty that zone
        a.reset()


def _running(pid):
    if sys.platform != "win32":
        return os.path.isdir("/proc/%d" % pid)
    return str(pid) in subprocess.check_output(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], text=True)


def _wait(cond, timeout):
    import time
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


@unittest.skipUnless(HAVE_PB, "pybullet not installed (laptop-only, requirements-sim.txt)")
class SimGuiTest(unittest.TestCase):  # SIM-05: worker logic (thread mode), child process, Tk smoke
    @unittest.skipUnless(sys.platform == "win32", "Windows power throttling")
    def test_fast_timer_refuses_throttling(self):  # else Windows may cut the view to 23 FPS
        import ctypes
        from ctypes import wintypes
        from simulation import view3d
        view3d.fast_timer()
        k, state = ctypes.WinDLL("kernel32"), (wintypes.DWORD * 3)(1, 0, 0)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        if not k.GetProcessInformation(k.GetCurrentProcess(), 4, state, ctypes.sizeof(state)):
            self.skipTest("this Windows has no power throttling")
        self.assertEqual(list(state), [1, 5, 0])  # speed and timer: controlled by us, not throttled

    def test_no_process_left_when_gui_is_killed(self):
        code = ("import sys, time\nsys.path.insert(0, %r)\nfrom simulation import model\n"
                "from simulation.app import SimProcess\nif __name__ == '__main__':\n"
                "    w = SimProcess(model.load_config(), gpu=False).start()\n"
                "    while 'status' not in w.snapshot()[1]: time.sleep(0.1)\n"
                "    print('PID', w.proc.pid, flush=True)\n    time.sleep(60)\n" % ROOT)
        path = os.path.join(tempfile.mkdtemp(), "gui_stub.py")
        with open(path, "w") as f:
            f.write(code)
        gui = subprocess.Popen([sys.executable, path], stdout=subprocess.PIPE, text=True, cwd=ROOT)
        try:
            pid = next(int(line.split()[1]) for line in gui.stdout if line.startswith("PID"))
            self.assertTrue(_running(pid))
        finally:
            gui.kill()  # as the task manager does
        gui.stdout.close()
        gui.wait()
        self.assertTrue(_wait(lambda: not _running(pid), 10))

    def test_worker_controls(self):
        import time
        from simulation.app import SimWorker
        w = SimWorker(model.load_config(), out_dir=tempfile.mkdtemp()).start()
        st = lambda: w.snapshot()[1].get("status", {})
        try:
            self.assertTrue(w.ready.wait(120))
            self.assertIsNone(w.error)
            self.assertTrue(_wait(lambda: "cam" in w.snapshot()[1] and "view3d" in w.snapshot()[1], 30))
            w.send("speed", 4.0)
            w.send("start")
            self.assertTrue(_wait(lambda: st().get("controller", "").startswith("STOPPED"), 240))
            s, stats = st(), w.snapshot()[1]["stats"]
            res = [e for e in w.ctl.events if e["event"] == "result"]  # statistics = controller events
            self.assertEqual((s["ok"], s["failed"]), (3, 0))
            self.assertEqual(sum(v["ok"] for v in stats.values()), len(res))
            self.assertEqual((stats["color_red"]["ok"], stats["food_waste"]["ok"]), (1, 2))
            self.assertIn("no_valid_objects_left", s["controller"])
            self.assertGreater(s["duration_s"], 0)
            for n in ("banana_peel", "color_green"):  # banana_peel: back out of its zone (sorted in run 1)
                w.send("add", n)
            log = []
            self.assertTrue(_wait(lambda: log.extend(w.drain_log()) or sum("Add " in l and " at [" in l for l in log) == 2, 30))
            w.send("start")
            self.assertTrue(_wait(lambda: w.ss.adapter.current is not None, 60))
            time.sleep(0.5)
            w.stop()  # during motion
            self.assertTrue(_wait(lambda: st().get("controller", "").startswith("FAULT"), 10))
            q1 = w.sim.joints(w.sim.arm)
            time.sleep(1.5)
            q2 = w.sim.joints(w.sim.arm)
            self.assertLess(max(abs(a - b) for a, b in zip(q1, q2)), 0.02)  # no further motion
            self.assertIsNone(w.ss.adapter.current)
            w.send("start")
            time.sleep(1)
            self.assertTrue(st()["controller"].startswith("FAULT"))  # latched: Start refused
            w.send("reset")
            self.assertTrue(_wait(lambda: st().get("controller") == "IDLE", 30))
            self.assertEqual((st()["ok"], st()["failed"]), (0, 0))
            w.send("home")
            self.assertTrue(_wait(lambda: log.extend(w.drain_log()) or any("Home: sim: at observe" in l for l in log), 30),
                            "\n".join(log))
            self.assertTrue(any("stop requested during" in l for l in log))  # aborted cycle logged
        finally:
            w.close()

    def test_gripper_linkage(self):  # GPU view: links follow the fingers, no part cuts another or a held block
        import numpy as np
        import pybullet as p
        from simulation import display_model as D, view3d
        from simulation.world import JetArmSim
        cfg, d = model.load_config(), tempfile.mkdtemp()
        sim = JetArmSim(view3d.display_config(cfg, d)[0], out_dir=d)
        mesh = {"gripper_servo_link": D.gripper(), "r_finger": D.finger(-1), "l_finger": D.finger(1)}
        for names, s in zip(D.LINKAGE, (-1, 1)):
            mesh.update((n, D.link(s, n == names[0])) for n in names)
        index = {p.getJointInfo(sim.robot, j, **sim.k)[12].decode(): j for j in range(p.getNumJoints(sim.robot, **sim.k))}
        tris = {n: np.asarray(m.p).reshape(-1, 3, 3) for n, m in mesh.items()}
        solids = {}

        def solid(n, t):  # one PyBullet client per part, rays are moved into its frame
            path = os.path.join(d, "part.obj")
            with open(path, "w") as f:
                f.write("".join("v %.7f %.7f %.7f\n" % tuple(v) for v in t.reshape(-1, 3)))
                f.write("".join("f %d %d %d\n" % (i, i + 1, i + 2) for i in range(1, 3 * len(t), 3)))
            c = solids[n] = p.connect(p.DIRECT)
            p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=c)
            p.createMultiBody(0, p.createCollisionShape(p.GEOM_MESH, fileName=path, flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
                                                        physicsClientId=c), physicsClientId=c)

        def cuts(a, b, pose):  # edges of a through the surface of b
            (pa, ra), (pb, rb) = pose[a], pose[b]
            q = ((tris[a].dot(ra.T) + pa) - pb).dot(rb)
            s, e = q.reshape(-1, 3), q[:, [1, 2, 0]].reshape(-1, 3)
            lo, hi = tris[b].min(axis=(0, 1)), tris[b].max(axis=(0, 1))
            near = ((np.maximum(s, e) > lo) & (np.minimum(s, e) < hi)).all(axis=1)
            s, e, n = s[near].tolist(), e[near].tolist(), 0
            for i in range(0, len(s), 16000):
                n += sum(h[0] >= 0 for h in p.rayTestBatch(s[i:i + 16000], e[i:i + 16000], physicsClientId=solids[b]))
            return n
        try:
            for n, t in tris.items():
                solid(n, t)
            c, travel = cfg["sorting"], cfg["robot"]["gripper_open_m"][0]
            sizes = sorted(set(s["size"] for s in model.object_specs(cfg)[0]))
            mirror, arm = view3d.Mirror(sim), [0.0] * len(sim.arm)
            rest = [0.0] * (7 * len(sim.objects)) + [-1.0] * (view3d._EXTRA * view3d.MAX_EXTRA)
            for i in range(len(sim.objects)):
                rest[7 * i + 6] = 1.0
            for opening, size in [(travel * i / 10, None) for i in range(11)] + [(s / 2 - 0.003, s) for s in sizes]:
                mirror.apply(arm + [opening] * 2 + rest)
                pose = {}
                for n in mesh:
                    pos, orn = p.getLinkState(sim.robot, index[n], computeForwardKinematics=True, **sim.k)[4:6]
                    pose[n] = np.array(pos), np.reshape(p.getMatrixFromQuaternion(orn), (3, 3))
                for (gear, rod), finger, side in zip(D.LINKAGE, ("r_finger", "l_finger"), (-1, 1)):
                    for n, (y, z) in ((gear, D.GEAR), (rod, D.ROD)):  # pin seen from the finger: only up/down in its slot
                        pin = (pose[n][0] + pose[n][1].dot([0, 0, D.LINK]) - pose[finger][0]).dot(pose[finger][1])
                        self.assertAlmostEqual(side * pin[1], y - D.SWING - 0.006, delta=1e-4)
                        self.assertTrue(-0.0054 < pin[2] - (z + D.LINK - D.PALM_Z) < 1e-4, (opening, n))
                names = list(mesh)
                if size:  # block between the fingers, as deep as the simulator grasps it
                    depth = size - max(c["fingertip_z_m"], size - c["grasp_depth_m"])
                    b = D.Mesh().box((size - 1e-4, size - 1e-4, size), (0, 0, D.PALM_Z + 0.040 - depth + size / 2), bevel=0)
                    tris["block"], pose["block"] = np.asarray(b.p).reshape(-1, 3, 3), pose["gripper_servo_link"]
                    if "block" in solids:
                        p.disconnect(solids["block"])
                    solid("block", tris["block"])
                    names.append("block")
                bad = [(a, b, n) for a in names for b in names if a != b for n in [cuts(a, b, pose)] if n]
                self.assertEqual(bad, [], "opening %.1f mm" % (opening * 1000))
        finally:
            for k in solids.values():
                p.disconnect(k)
            sim.close()
            shutil.rmtree(d, ignore_errors=True)

    def test_view_mirrors_poses(self):  # physics scene -> shared memory -> displayed scene (no window)
        import multiprocessing
        import pybullet as p
        from simulation import view3d
        from simulation.world import JetArmSim
        cfg, d = model.load_config(), tempfile.mkdtemp()
        shown, files = view3d.display_config(cfg, d)
        made = os.path.getmtime(os.path.join(files, "stamp.txt"))
        view3d.display_config(cfg, d)
        self.assertEqual(os.path.getmtime(os.path.join(files, "stamp.txt")), made)  # built once, then reused
        a, b = JetArmSim(cfg, out_dir=d), JetArmSim(shown, out_dir=d)
        link, mirror = view3d.PoseLink(multiprocessing.get_context("spawn"), cfg), view3d.Mirror(b)

        def links(sim):
            r = range(p.getNumJoints(sim.robot, **sim.k))
            return {p.getJointInfo(sim.robot, j, **sim.k)[12]:
                    p.getLinkState(sim.robot, j, computeForwardKinematics=True, **sim.k)[4:6] for j in r}

        def close(u, v):
            self.assertLess(max(abs(x - y) for x, y in zip(u[0] + u[1], v[0] + v[1])), 1e-6)
        try:
            seq = 0
            for q, scene in (([0.3, -0.4, 0.5, 0.2, 0.1], (["color_red"], [(0.03, [0.6, 0.5, 0.4, 1])])),
                             ([-0.5, 0.2, 0.3, 0.4, -0.2], (["color_blue"], []))):  # the unknown block goes away
                a.reset_pose(q, 0.7)
                a.place(*scene)
                a.step(60)
                link.write(a)
                seq, v = link.read(seq)
                mirror.apply(v)
                la, lb = links(a), links(b)
                for name in la:
                    close(la[name], lb[name])
                for n, o in a.objects.items():
                    close(p.getBasePositionAndOrientation(o["body"], **a.k),
                          p.getBasePositionAndOrientation(b.objects[n]["body"], **b.k))
                self.assertEqual(len(mirror.extra), len(scene[1]))
                for x, y in zip(a._extra, mirror.extra.values()):
                    close(p.getBasePositionAndOrientation(x, **a.k), p.getBasePositionAndOrientation(y, **b.k))
                    size = p.getVisualShapeData(y, **b.k)[0][3]
                    self.assertAlmostEqual(size[0], scene[1][0][0], 5)
                link.write(a)
                self.assertIsNone(link.read(seq))  # unchanged pose: nothing to draw
        finally:
            a.close()
            b.close()
            shutil.rmtree(d, ignore_errors=True)

    def test_child_process_and_tk(self):
        from simulation import view3d
        from simulation.app import App, CPU_VIEW, GPU_VIEW, SimProcess
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as e:
            self.skipTest("Tk not available: %s" % e)
        w = SimProcess(model.load_config()).start()
        view = w.view.proc
        try:
            app = App(root, w)
            ok = _wait(lambda: (root.update(), w.snapshot()[1].get("status") is not None)[1], 120)
            self.assertTrue(ok)
            root.update()
            self.assertIn("SIMULATION", app.root.title())
            self.assertNotEqual(app.pill.cget("text").strip(), "STARTING")  # status arrived
            self.assertEqual(len(app.stat_rows), 7)
            shows = lambda name: _wait(lambda: (root.update(), name in app.render_lbl.cget("text"))[1], 60)
            if _wait(lambda: (root.update(), w.view is None or w.snapshot()[1].get("renderer") == GPU_VIEW)[1], 60) and w.view:
                self.assertTrue(shows(GPU_VIEW))
                for name in view3d.QUALITY:  # every preset draws a new image, on the GPU
                    old = w.snapshot()[1]["view3d"]
                    w.send("quality", name)
                    self.assertTrue(_wait(lambda: (root.update(), w.snapshot()[1]["view3d"] is not old)[1], 20), name)
                    self.assertEqual(w.snapshot()[1]["renderer"], GPU_VIEW)
                self.assertRegex(app.cam_lbl.cget("text"), "LIVE|FROZEN")
                view.terminate()  # crash of the view process -> TinyRenderer takes over
            self.assertTrue(shows(CPU_VIEW))
            self.assertIsNone(w.view)
            self.assertEqual(str(app.qbox.cget("state")), "disabled")
            self.assertTrue(w.proc.is_alive())
            app.close()
        finally:
            if w.proc.is_alive():
                w.close()
            import gc
            app = root = shows = None  # free Tk objects here (main thread): a GC in a later worker thread aborts Tcl
            gc.collect()
        self.assertFalse(w.proc.is_alive() or view.is_alive())

    def test_close_ends_the_view_process(self):
        from simulation.app import SimProcess
        w = SimProcess(model.load_config()).start()
        view = w.view.proc
        try:
            _wait(lambda: "view3d" in w.snapshot()[1], 120)
            time.sleep(2)  # unread snapshots fill the queue: closing must not wait for its timeout
        finally:
            t = time.monotonic()
            w.close()
        self.assertLess(time.monotonic() - t, 8)
        self.assertEqual(w.proc.exitcode, 0)  # ended by itself, not terminated
        self.assertFalse(w.proc.is_alive() or view.is_alive())


if __name__ == "__main__":
    unittest.main()
