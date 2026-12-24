"""SIM-04 automatic sorting in the simulator: virtual camera frame -> existing OpenCV pipeline
(SIM-03 VirtualVision) -> existing SortingController (dry_run) -> SimRobotAdapter (PyBullet).

Cycle per frame: scan (render) -> recognise (LAB / ORB+NCC) -> stability (3 frames) -> controller:
pixel -> world (to_target with the SIM_ONLY calibration), drop zone, zone occupancy, plan ->
adapter pick, carry, release, return -> result -> next scan, which also verifies by vision that the
picked position is empty (pick_cleared_by_vision; the drop zones are outside the camera view). The controller's rules apply
unchanged: one target per cycle, fresh frame after a cycle, no re-pick of a processed position,
no automatic retry, FAULT on any adapter failure (latched until an operator reset).

Sim operator (stands in for the person at the table): confirms the 7 zones empty at the start;
when no valid target is left but zones are occupied, empties the zones the adapter filled (it knows
what it released) and confirms them free; otherwise stops with no_valid_objects_left.
Ground truth (object class/pose) is read only in _score() for evaluation.
"""
import random
import time

from sorting.controller import SortingController
from simulation import camera_vision as cvn
from simulation import model


def controller_calibration(cfg, view, proj, size):
    """vision.calibration-format dict (mode simulation, never live) for SortingController/to_target."""
    sc, ar = cfg["sorting"], model.areas(cfg)
    fit = cvn.fit_plane(cfg, view, proj, size, sc["plane_z_m"])
    poly = lambda r: [c[:2] for c in cvn._corners(r, 0.0)]
    return {"mode": "simulation", "calibration_id": "sim3d_virtual_v1", "unit": "m", "frame_size": list(size),
            "robot_frame_id": "sim3d_base", "camera": None,
            "plane": {"z_m": sc["plane_z_m"], "description": "SIM_ONLY plane between block tops"},
            "homography": fit["H"].tolist(), "residuals": {"validation": fit["residual_val"]},
            "recognition_polygon_m": poly(ar["RECOGNITION"]), "boundary_margin_m": sc["boundary_margin_m"],
            "keepout_polygons_m": [poly(ar["CALIBRATION_MARKER"])],
            "drop_zones": [{"zone_id": z["zone_id"], "class_id": z["class_id"], "verified": False,
                            "pose_xyz_m": [z["center"][0], z["center"][1], 0.0]} for z in model.zones(cfg)],
            "live_ready": False}


class SortingSim(object):
    def __init__(self, sim, realtime=False, log_path=None, matcher=None):
        from simulation.sim_adapter import SimRobotAdapter  # PyBullet
        self.sim, self.log_path = sim, log_path
        self.adapter = SimRobotAdapter(sim, realtime=realtime)
        self.vis = cvn.setup(sim, matcher)
        view, proj, size = sim.jetarm_view()
        self.cal = controller_calibration(sim.cfg, view, proj, size)
        self.on_frame = None  # optional callback(frame, dets, rej, controller) for display

    def _empty_zones(self, ctl, extra=()):
        """Sim operator: move objects the adapter released into full zones (and extra bodies, e.g. one
        dropped by a stop) to the bin, confirm the zones free."""
        import pybullet as p
        bx, by = self.sim.cfg["sorting"]["bin_xy"]
        n = 0
        for zone, bodies in list(self.adapter.placed.items()) + [(None, list(extra))]:
            for b in bodies:
                p.resetBasePositionAndOrientation(b, [bx - 0.05 * (self._binned // 6), by - 0.15 + 0.05 * (self._binned % 6),
                                                      0.03], [0, 0, 0, 1], **self.sim.k)
                self._binned += 1
                n += 1
            if zone is not None:
                ctl.set_zone(zone, "free")
        self.adapter.placed = {}
        self.sim.step(60)
        return n

    def run(self, names, extra=(), light="normal", positions_seed=None):
        """Place a scene, sort until no valid target is left (or FAULT / frame limit)."""
        names = list(names)
        if positions_seed is not None:
            random.Random(positions_seed).shuffle(names)  # different grid cells per run
        self.adapter.reset()
        self.sim.place(names, extra)
        self.sim.step(120)
        ctl = self.begin()
        while ctl.state == "OBSERVE" and self.frames < self.sim.cfg["sorting"]["max_frames"]:
            self.tick(light)
        if ctl.state == "OBSERVE":
            ctl.stop("frame_limit")
        ctl.close()
        return self._summary(ctl, self.scored, self.frames, time.monotonic() - self.t0, names, light)

    def begin(self, ctl=None):
        """New (or given) controller, zones confirmed empty, started; counters for tick()."""
        self.vis.stab.reset()
        self._binned = 0
        if ctl is None:
            ctl = SortingController(self.adapter, self.cal, mode="dry_run",
                                    timeout_s=self.sim.cfg["sorting"]["timeout_s"], log_path=self.log_path)
            for z in ctl.occupancy:
                ctl.set_zone(z, "free")  # operator: zones checked empty before the run
        ctl.start()
        self.ctl, self.t0, self.frames, self.idle, self.scored, self.verify = ctl, time.monotonic(), 0, 0, [], None
        return ctl

    def tick(self, light="normal"):
        """One scan + controller step (a whole pick and place if a target is chosen).
        Returns (frame, dets, rej, result or None)."""
        ctl = self.ctl
        n_ev = len(ctl.events)
        dets, rej, frame = self.vis.step(self.sim.jetarm_camera(light))
        self.frames += 1
        if self.verify is not None:  # first scan after a pick: the picked position must be empty
            cls, c = self.verify
            self.verify = None
            self.scored[-1]["pick_cleared_by_vision"] = not any(
                d["class_id"] == cls and abs(d["center_px"][0] - c[0]) + abs(d["center_px"][1] - c[1]) < 20
                for d in dets)
        res = ctl.step("OK", dets, self.vis.fid)
        if self.on_frame:
            self.on_frame(frame, dets, rej, ctl)
        if res is not None:
            self.scored.append(self._score(res))
            self.verify = ctl.done[-1] if res["adapter_status"] == "ok" else None
            self.vis.stab.reset()
            self.idle = 0
        elif any(e["event"] == "rejected" for e in ctl.events[n_ev:]):
            self.idle = 0
        else:
            self.idle += 1
        if self.idle >= self.sim.cfg["sorting"]["idle_frames"] and ctl.state == "OBSERVE":
            if self.adapter.placed:
                self._empty_zones(ctl)
                self.idle = 0
            else:
                ctl.stop("no_valid_objects_left")
        return frame, dets, rej, res

    # ------------------------------------------------------------ evaluation only (ground truth)
    def _score(self, res):
        import pybullet as p
        body = (self.adapter.last or {}).get("body")
        truth = next((o for o in self.sim.objects.values() if o["body"] == body), None)
        landed = None
        if body is not None and res["adapter_status"] == "ok":
            x, y = p.getBasePositionAndOrientation(body, **self.sim.k)[0][:2]
            landed = next((z["zone_id"] for z in model.zones(self.sim.cfg)
                           if abs(x - z["center"][0]) <= z["size"][0] / 2 and abs(y - z["center"][1]) <= z["size"][1] / 2),
                          None)
        zone_of = {z["class_id"]: z["zone_id"] for z in model.zones(self.sim.cfg)}
        out = {"detected": res.get("item_id") or res["class_id"], "zone_id": res["zone_id"],
               "status": res["adapter_status"], "true": truth and truth["name"], "landed_zone": landed,
               "detail": (self.adapter.last or {}).get("detail")}
        out["correct"] = bool(truth and landed == zone_of.get(truth["class_id"]) == res["zone_id"])
        if truth and res["adapter_status"] == "ok":
            truth["placement"] = "sorted"  # no longer counted as left in the recognition area
        return out

    def _summary(self, ctl, scored, frames, dur, names, light):
        left = [t for t in self.sim.ground_truth()]
        rejected = {}
        for e in ctl.events:
            if e["event"] == "rejected":
                rejected[e["reason"]] = rejected.get(e["reason"], 0) + 1
        return {"light": light, "objects": names, "frames": frames, "duration_s": round(dur, 1),
                "final_state": ctl.state, "reason": ctl.reason, "counts": ctl.counts,
                "sorted_ok": sum(s["status"] == "ok" for s in scored),
                "correct_zone": sum(s["correct"] for s in scored),
                "failed": sum(s["status"] != "ok" for s in scored),
                "cleared_by_vision": sum(bool(s.get("pick_cleared_by_vision")) for s in scored), "rejected": rejected, "results": scored,
                "known_left": [t["name"] for t in left if t["class_id"] is not None],
                "unknown_left": sum(t["class_id"] is None for t in left)}


def evaluate(ss, lightings=cvn.LIGHTINGS):
    """Every SIM-03 scene under every lighting preset, positions shuffled per run (seeded)."""
    seed, runs = ss.sim.cfg["sorting"]["seed"], []
    for i, light in enumerate(lightings):
        for k, (names, extra) in enumerate(cvn.scenes(ss.sim)):
            runs.append(ss.run(names, extra, light, positions_seed=seed + 10 * i + k))
    tot = {key: sum(r[key] for r in runs) for key in ("sorted_ok", "correct_zone", "failed", "cleared_by_vision")}
    tot.update(objects=sum(len(r["objects"]) for r in runs), runs=len(runs),
               faults=sum(r["final_state"] == "FAULT" for r in runs),
               known_left=sum(len(r["known_left"]) for r in runs),
               unknown_left=sum(r["unknown_left"] for r in runs),
               duration_s=round(sum(r["duration_s"] for r in runs), 1))
    return {"simulation_only": True, "physical_evidence": False, "total": tot, "runs": runs}
