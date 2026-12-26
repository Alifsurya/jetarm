"""SIM-04 PyBullet simulation adapter: pick and place of the APPROXIMATE_MODEL in the simulator.

Same contract as robot/mock_adapter.py (used by sorting.controller):
  verified = False, simulation = True
  pick_place(plan) -> {"status": "ok"|"failed", "verified": False, "detail": str}
  stop()           -> stop request (software only; not an emergency stop)
No ROS, no serial, no servo: it only moves simulated joints. Motion: analytic IK from the URDF
geometry (yaw + 3 pitch joints, tool tilted as little as reachable), joint-space interpolation,
grasp = both fingers touching one body, then a fixed constraint (simulated gripper; friction grasp
is not tuned). The plan's pick pose comes from vision + sim calibration; the adapter never reads
object poses or classes for planning. It reads contacts (simulated gripper/collision sensing).
All motion parameters are SIM_ONLY (config "sorting").
"""
import math
import threading
import time

import pybullet as p


class _Abort(Exception):
    pass


def ease(u):
    """0..1 -> 0..1 with zero speed and zero acceleration at both ends (minimum jerk)."""
    return u * u * u * (10 - 15 * u + 6 * u * u)


class SimRobotAdapter(object):
    verified = False
    simulation = True

    def __init__(self, sim, realtime=False):
        """realtime: pace motion to the wall clock; speed: sim seconds per wall second (GUI slider);
        on_step: optional callback after every physics step (GUI 3D view, throttled by the caller)."""
        self.sim, self.k, self.realtime = sim, sim.k, realtime
        self.speed, self.on_step, self.current = 1.0, None, None
        self.c = sim.cfg["sorting"]
        self.stop_flag = threading.Event()  # controller stop(); cleared by the next pick_place
        self.halt = threading.Event()       # GUI Stop: kept until the operator clears it (Start/Reset/Home)
        self.placed = {}            # zone_id -> bodies this adapter released there (for the sim operator)
        self.held = self.cst = self.released = None
        self.free = set()           # bodies touched when Home starts: tolerated while backing away
        self.last = None            # summary of the last call (evaluation/log)
        self.phase = None
        r = sim.robot
        link = {p.getJointInfo(r, j, **self.k)[12].decode(): j for j in range(p.getNumJoints(r, **self.k))}
        self.fingers = [link["r_finger"], link["l_finger"]]
        self.glink = link["gripper_servo_link"]
        a = sim.cfg["robot"]["approx"]
        sim.reset_pose([0.0] * 5, 0.0)  # read the kinematic chain from the loaded URDF (zero pose)
        pos = lambda n: p.getLinkState(r, link[n], computeForwardKinematics=True, **self.k)[4]
        dist = lambda u, v: math.sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))
        j2, j3, j4 = pos("link2"), pos("link3"), pos("link4")
        fo = [(u + v) / 2 for u, v in zip(pos("r_finger"), pos("l_finger"))]
        self.z0, self.L1, self.L2 = j2[2], dist(j2, j3), dist(j3, j4)
        self.Ltip = dist(j4, fo) + a["gripper_len"] * 0.8  # joint4 -> fingertip, along the tool axis
        self.lim = a["joint_limits_rad"]
        self.travel = sim.cfg["robot"]["gripper_open_m"][0]
        self.finger_inner0 = 0.006 - 0.003  # finger origin offset minus half finger thickness (URDF)
        obs = sim.cfg["cameras"]["jetarm"]
        self.clear = 0.0  # opening that lets go of the last planned block
        self.observe = (obs["observe_pose_rad"], obs.get("observe_gripper", 0.0))
        sim.reset_pose(*self.observe)

    # ------------------------------------------------------------ kinematics
    def ik(self, xy, tip_z):
        """Joint angles putting the fingertip at (xy, tip_z), tool as vertical as reachable, or None."""
        yaw, r = math.atan2(xy[1], xy[0]), math.hypot(xy[0], xy[1])
        L1, L2 = self.L1, self.L2
        for deg in range(0, self.c["max_tilt_deg"] + 1, 2):
            phi = math.radians(deg)  # tilt from vertical, tool pointing down and away from the base
            a, b = r - self.Ltip * math.sin(phi), tip_z + self.Ltip * math.cos(phi) - self.z0
            D = math.hypot(a, b)
            if not abs(L1 - L2) + 1e-6 < D < L1 + L2 - 1e-6:
                continue
            alpha, beta = math.atan2(a, b), math.acos((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D))
            for t1 in (alpha - beta, alpha + beta):
                t2 = math.atan2(a - L1 * math.sin(t1), b - L1 * math.cos(t1))
                t4 = math.atan2(math.sin(math.pi - phi - t2), math.cos(math.pi - phi - t2))
                q = [yaw, t1, t2 - t1, t4, 0.0]
                if all(lo <= v <= hi for v, (lo, hi) in zip(q, self.lim)):
                    return q
        return None

    def opening(self, size, clear):
        """Gripper command (0..1) leaving clear (m) each side of a block of this size."""
        return min(1.0, (size / 2 + clear - self.finger_inner0) / self.travel)

    # ------------------------------------------------------------ contract
    def pick_place(self, plan):
        self.stop_flag.clear()
        self.current = plan
        try:
            return self._pick_place(plan)
        finally:
            self.current = None

    def home(self):
        """Release whatever is held (it drops), lift the gripper straight up to the approach height
        (a stop may leave the fingers around a block), then move to the observe pose, with collision
        checks. Contact with bodies already touched at the start is tolerated while backing away.
        Returns status, detail and the dropped body (held or touched by the robot, not yet in a zone; or None)."""
        self.stop_flag.clear()
        dropped = None
        if self.cst is not None:
            p.removeConstraint(self.cst, **self.k)
            dropped, self.held, self.cst = self.held, None, None
        self.free = {ct[2] for ct in p.getContactPoints(bodyA=self.sim.robot, **self.k)} - {self.sim.table}
        clamped = dropped is None and self.free and self._opened() < self.clear  # stopped while closing/releasing
        if dropped is not None:
            self.free.add(dropped)
        else:  # a block the robot touches is no longer where it was put: Reset clears it away like a dropped one
            dropped = next(iter(self.free - {b for bodies in self.placed.values() for b in bodies}), None)
        try:
            if clamped:
                self.phase = "release"  # let go first, do not carry the block along
                self._grip(self.clear, self.c["release_steps"])
            tool = [(u + v) / 2 for u, v in zip(*[p.getLinkState(self.sim.robot, f, computeForwardKinematics=True,
                                                                 **self.k)[4] for f in self.fingers])]
            o = self.sim.cfg["objects"]
            up = self.ik(tool[:2], max(o["color_block_size"], o["card_block_size"]) + self.c["approach_dz_m"])
            if up is not None and self.sim.joints(self.sim.arm) != self.observe[0]:
                self._move(up, self._opened(), self.c["slow_s"], "retreat")  # keep the opening
            self._move(self.observe[0], self.observe[1], self.c["move_s"], "release")
            return {"status": "ok", "detail": "sim: at observe pose", "dropped": dropped}
        except _Abort as e:
            return {"status": "failed", "detail": "sim: home %s" % e, "dropped": dropped}
        finally:
            self.phase, self.free = None, set()

    def _pick_place(self, plan):
        size = self.sim.cfg["objects"]["color_block_size" if plan["class_id"].startswith("color_")
                                       else "card_block_size"]  # class-level SIM_ONLY size, not the instance
        pick, place, c = plan["pick_pose_m"], plan["place_pose_m"], self.c
        tip = max(c["fingertip_z_m"], size - c["grasp_depth_m"])  # fingers cover the top grasp_depth_m
        top = size + c["approach_dz_m"]
        rel = tip + c["release_gap_m"]  # set the block down just above the zone, do not drop it
        way = {"above_pick": self.ik(pick[:2], top), "grasp": self.ik(pick[:2], tip),
               "above_place": self.ik(place[:2], top), "release": self.ik(place[:2], rel)}
        self.last = {"zone_id": plan["zone_id"], "body": None, "phase": None}
        bad = [k for k, q in way.items() if q is None]
        if bad:  # checked before any motion
            return self._result("failed", "unreachable: no IK for %s" % ",".join(bad))
        grip = self.opening(size, c["finger_clear_m"])
        drop = self.clear = self.opening(size, c["release_clear_m"])  # small: neighbouring zones are ~62 mm apart
        try:
            self._move(way["above_pick"], grip, c["move_s"], "approach")
            self._move(way["grasp"], grip, c["slow_s"], "descend")
            self._close()
            self._move(way["above_pick"], 0.0, c["slow_s"], "lift")
            self._move(way["above_place"], 0.0, c["move_s"], "transport")
            self._move(way["release"], 0.0, c["slow_s"], "lower")
            self.placed.setdefault(plan["zone_id"], []).append(self.held)  # also if stopped from here on: Reset clears it
            body = self._release(drop)
            self._move(way["above_place"], drop, c["slow_s"], "retreat")
            if p.getContactPoints(bodyA=self.sim.robot, bodyB=body, **self.k):
                raise _Abort("release failed: object still touches the gripper")
            self.released = None
            self._move(self.observe[0], self.observe[1], c["move_s"], "return")
        except _Abort as e:
            return self._result("failed", "%s during %s" % (e, self.phase))
        return self._result("ok", "simulated pick and place, released in %s" % plan["zone_id"])

    def stop(self):
        self.stop_flag.set()

    # ------------------------------------------------------------ helpers
    def _result(self, status, detail):
        self.last.update(status=status, detail=detail, phase=self.phase)
        return {"status": status, "verified": False, "detail": "sim: " + detail}

    def _tick(self):
        if self.stop_flag.is_set() or self.halt.is_set():  # every step of every motion, gripper and settling too
            raise _Abort("stop requested")
        self.sim.step()
        if self.on_step:
            self.on_step()
        if self.realtime:  # pace to wall clock, step by step: bursts of steps look like stutter
            self.t_sim = getattr(self, "t_sim", 0.0) + 1.0 / 240 / self.speed
            if not hasattr(self, "t_wall"):
                self.t_wall = time.time() - self.t_sim
            ahead = self.t_sim - (time.time() - self.t_wall)
            if ahead > 0.002:
                time.sleep(ahead)
            elif ahead < -0.5:
                self.t_wall = time.time() - self.t_sim  # behind (rendering): do not race to catch up

    def _move(self, q, grip, seconds, phase):
        self.phase = phase
        q0, n = self.sim.joints(self.sim.arm), max(1, int(seconds * 240))
        g0 = grip if self.held is not None else self._opened()  # holding: keep the full grip command
        for i in range(1, n + 1):
            s = ease(float(i) / n)
            self.sim.set_arm([a + (b - a) * s for a, b in zip(q0, q)])
            self.sim.set_gripper(g0 + (grip - g0) * s)
            self._tick()
            if i % 4 == 0:
                self._collisions()
        for _ in range(self.c["settle_steps"]):
            self._tick()
        self._collisions()
        err = max(abs(a - b) for a, b in zip(self.sim.joints(self.sim.arm), q))
        if err > self.c["joint_tol_rad"]:
            raise _Abort("joint error %.3f rad (blocked)" % err)

    def _opened(self):
        return self.sim.joints(self.sim.grip)[0] / self.travel

    def _grip(self, grip, steps):
        """Fingers only: eased to the new opening, then settle_steps at rest."""
        g0, n = self._opened(), max(1, steps - self.c["settle_steps"])
        for i in range(1, steps + 1):
            self.sim.set_gripper(g0 + (grip - g0) * ease(min(1.0, float(i) / n)))
            self._tick()
            self._collisions()

    def _collisions(self):
        """Any robot contact except base on table, the held body, fingers while closing; the held
        body touching anything but the robot (table allowed while lifting off)."""
        for ct in p.getContactPoints(bodyA=self.sim.robot, **self.k):
            body, link = ct[2], ct[3]
            if (link == -1 and body == self.sim.table) or body == self.held:
                continue
            if (body == self.released or body in self.free) and self.phase in ("release", "retreat"):
                continue  # fingers may still brush the block just set down while opening/lifting
            if self.phase == "close" and link in self.fingers + [self.glink] and body != self.sim.table:
                self.touched.add(body)  # checked after closing: only the grasped body may be touched
                continue
            raise _Abort("collision: robot link %d with body %d" % (link, body))
        if self.held is not None and self.phase not in ("lift", "lower", "release"):
            for ct in p.getContactPoints(bodyA=self.held, **self.k):
                if ct[2] != self.sim.robot:
                    raise _Abort("collision: held object with body %d" % ct[2])

    def _close(self):
        self.phase, self.touched = "close", set()
        self._grip(0.0, self.c["close_steps"])
        touch = [set(ct[2] for ct in p.getContactPoints(bodyA=self.sim.robot, linkIndexA=f, **self.k))
                 - {self.sim.table} for f in self.fingers]
        both = touch[0] & touch[1]
        if len(both) != 1:
            raise _Abort("grasp failed: %s between the fingers" % ("nothing" if not both else "several bodies"))
        self.held = both.pop()
        if self.touched - {self.held}:
            raise _Abort("collision: gripper touched bodies %s while closing" % sorted(self.touched - {self.held}))
        ls = p.getLinkState(self.sim.robot, self.glink, computeForwardKinematics=True, **self.k)
        bp, bo = p.getBasePositionAndOrientation(self.held, **self.k)  # sensed held body, not a target input
        ip, io = p.invertTransform(ls[4], ls[5])
        rp, ro = p.multiplyTransforms(ip, io, bp, bo)
        self.cst = p.createConstraint(self.sim.robot, self.glink, self.held, -1, p.JOINT_FIXED, [0, 0, 0], rp,
                                      [0, 0, 0], ro, **self.k)
        p.changeConstraint(self.cst, maxForce=self.c["hold_force_n"], **self.k)
        self.last["body"] = self.held

    def _release(self, grip):
        self.phase = "release"
        p.removeConstraint(self.cst, **self.k)
        body, self.held, self.cst = self.held, None, None
        self.released = body
        self._grip(grip, self.c["release_steps"])
        return body

    def reset(self):
        """Sim operator: drop a held object, clear memory, arm back to the observe pose."""
        if self.cst is not None:
            p.removeConstraint(self.cst, **self.k)
        self.held = self.cst = self.released = None
        self.placed, self.last = {}, None
        self.stop_flag.clear()
        self.sim.reset_pose(*self.observe)
