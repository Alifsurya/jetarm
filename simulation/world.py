"""SIM-01 PyBullet scene: table, textured official map (or plain fallback), 7 zones, objects, robot,
4 SIM_ONLY cameras; SIM-03 virtual wrist camera, lighting presets, object placement for vision tests. Simulation only: no ROS, no serial, no servo; robot/ and sorting/ untouched."""
import os

import pybullet as p

from simulation import meshes as M
from simulation import model

VIEWS = ("perspective", "front", "side", "top_down")
CAM_STILL_RAD, CAM_STILL_M, CAM_STILL_Q = 5e-4, 1e-4, 1e-3  # wrist camera: joints, block position, quaternion:
# smaller changes (< 0.5 px) are not drawn; resting blocks creep this much in ~8 s, the arm returns within ~3e-4 rad
CAM_STRIP_PX = 100000  # wrist camera: pixels drawn in one go (~50 ms; TinyRenderer holds the Python GIL)


class JetArmSim(object):
    def __init__(self, cfg, gui=False, out_dir=None):
        self.cfg, self.gui = cfg, gui
        self.out_dir = out_dir or model._abs(cfg["out_dir"])
        self.server = None
        if gui:  # GUI server + shared-memory client: the p.GUI client drops when called from the
            self.server = p.connect(p.GUI_SERVER)  # controller's adapter thread (seen 2026-12-24)
            self.cid = p.connect(p.SHARED_MEMORY)
        else:
            self.cid = p.connect(p.DIRECT)
        self.k = dict(physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, **self.k)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, **self.k)
        specs, wcfg = model.object_specs(cfg)
        self.assets = model.textures(cfg, specs, wcfg, self.out_dir)
        self.areas = model.areas(cfg)
        self.zones = {z["zone_id"]: z for z in model.zones(cfg)}
        self._table()
        self._map()
        urdf, self.model_status = model.robot_urdf_path(cfg, self.out_dir)
        self.robot = p.loadURDF(urdf, [0, 0, 0], useFixedBase=True, **self.k)
        names = {p.getJointInfo(self.robot, j, **self.k)[1].decode(): j for j in range(p.getNumJoints(self.robot, **self.k))}
        missing = [n for n in cfg["robot"]["arm_joints"] + cfg["robot"]["gripper_joints"] if n not in names]
        if missing:
            raise ValueError("URDF lacks joints %s" % missing)
        self.arm = [names[n] for n in cfg["robot"]["arm_joints"]]
        self.grip = [names[n] for n in cfg["robot"]["gripper_joints"]]
        self.objects, self._extra, self._cam = {}, [], {}  # _cam: last wrist-camera frame per lighting
        self.on_strip = None  # hook between two strips of a wrist-camera frame; may raise to give it up
        self._objects(specs)
        if gui:
            p.addUserDebugText("SIMULATION ONLY - %s, SIM_ONLY sizes" % self.model_status, [-0.25, 0.3, 0.42],
                               [0.8, 0, 0], 1.1, **self.k)

    # ------------------------------------------------------------ scene
    def _body(self, vis, pos, col=-1, mass=0):
        return p.createMultiBody(mass, col, vis, pos, **self.k)

    def _table(self):
        t = self.cfg["table"]["size"]
        half = [t[0] / 2, t[1] / 2, t[2] / 2]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, **self.k)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.62, 0.47, 0.33, 1], **self.k)
        self.table = self._body(vis, [self.cfg["table"]["center_x"], 0, -t[2] / 2], col)
        tex = self._wood_texture()
        if tex:  # visual only: same box, same mean colour as before (the wrist camera sees its edge)
            p.changeVisualShape(self.table, -1, rgbaColor=[1, 1, 1, 1], textureUniqueId=p.loadTexture(tex, **self.k),
                                **self.k)

    def _wood_texture(self, size=512, seed=7):
        """Deterministic procedural wood grain PNG (SIM_ONLY look, mean ~ the old plain colour)."""
        import numpy as np
        import cv2
        path = os.path.join(self.out_dir, "wood_table.png")
        if not os.path.isfile(path):
            rng = np.random.RandomState(seed)
            y = np.linspace(0, 1, size)[:, None]
            x = np.linspace(0, 1, size)[None, :]
            noise = cv2.GaussianBlur(rng.rand(size, size).astype(np.float32), (0, 0), 6)
            grain = np.sin((y * 38 + noise * 6 + 0.15 * np.sin(x * 9)) * np.pi)
            fine = cv2.GaussianBlur(rng.rand(size, size).astype(np.float32), (0, 0), 1.2)
            v = 0.85 + 0.07 * grain + 0.1 * (fine - 0.5)
            base = np.array([0.33, 0.47, 0.62], np.float32)  # BGR of the old plain table colour
            img = np.clip(v[..., None] * base[None, None, :] * 255 / 0.85, 0, 255).astype(np.uint8)
            if not os.path.isdir(self.out_dir):
                os.makedirs(self.out_dir)
            cv2.imwrite(path, img)
        return path

    def _plate(self, center, size, rgba, z):
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[size[0] / 2, size[1] / 2, 0.0005], rgbaColor=rgba, **self.k)
        return self._body(vis, [center[0], center[1], z])

    def _map(self):
        r = model.map_rect(self.cfg)
        tex = self.assets.get("map_texture")
        if tex:  # official map image as table-top texture
            obj = M.write(M.textured_quad(r["size"][1], r["size"][0]), os.path.join(self.out_dir, "meshes", "map.obj"))
            vis = p.createVisualShape(p.GEOM_MESH, fileName=obj, **self.k)
            self.map_body = self._body(vis, [r["center"][0], r["center"][1], 0.0006])
            p.changeVisualShape(self.map_body, -1, rgbaColor=[1, 1, 1, 1], textureUniqueId=p.loadTexture(tex, **self.k),
                                **self.k)
        else:  # fallback: plain plates from the measured layout
            self.map_body = self._plate(r["center"], r["size"], [0.97, 0.97, 0.97, 1], 0.0005)
            for a in self.areas.values():
                self._plate(a["center"], a["size"], [0.9, 0.9, 0.8, 1], 0.0012)
            for z in self.zones.values():
                self._plate(z["center"], z["size"], z["rgba"], 0.0012)
        if self.gui:
            for z in self.zones.values():
                p.addUserDebugText(z["zone_id"].replace("DROP_", ""), [z["center"][0], z["center"][1], 0.012],
                                   [0, 0, 0], 0.7, **self.k)

    def _objects(self, specs):
        for s in specs:
            half = [s["size"] / 2] * 3
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, **self.k)
            if s.get("texture"):
                obj = M.write(M.card_block(s["size"]), os.path.join(self.out_dir, "meshes", "card_%g.obj" % s["size"]))
                vis = p.createVisualShape(p.GEOM_MESH, fileName=obj, **self.k)
            else:
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=s["rgba"], **self.k)
            body = self._body(vis, [s["xy"][0], s["xy"][1], s["size"] / 2 + 0.001], col, 0.03)
            if s.get("texture"):
                p.changeVisualShape(body, -1, rgbaColor=[1, 1, 1, 1], textureUniqueId=p.loadTexture(s["texture"], **self.k),
                                    **self.k)
            self.objects[s["name"]] = dict(s, body=body)

    # ------------------------------------------------------------ control (simulation joints only)
    def set_arm(self, q):
        for j, v in zip(self.arm, q):
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, targetPosition=v, force=5, **self.k)

    def set_gripper(self, opening):
        """opening 0 (closed) .. 1 (open); one command drives both fingers (mirrored)."""
        opening = min(max(float(opening), 0.0), 1.0)
        for j, full in zip(self.grip, self.cfg["robot"]["gripper_open_m"]):
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, targetPosition=opening * full, force=5, **self.k)

    def reset_pose(self, q, opening=0.5):
        """Set joints instantly (for viewing/snapshots)."""
        for j, v in zip(self.arm, q):
            p.resetJointState(self.robot, j, v, **self.k)
        for j, full in zip(self.grip, self.cfg["robot"]["gripper_open_m"]):
            p.resetJointState(self.robot, j, opening * full, **self.k)
        self.set_arm(q)
        self.set_gripper(opening)

    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation(**self.k)

    def joints(self, idx):
        return [p.getJointState(self.robot, j, **self.k)[0] for j in idx]

    def _view(self, name):
        c = self.cfg["cameras"][name]
        return c, p.computeViewMatrix(c["eye"], c["target"], c.get("up", [0, 0, 1]))

    def camera(self, name, size=None):
        """RGB (h, w, 3) uint8 from a SIM_ONLY viewpoint in VIEWS (size overrides the config)."""
        import numpy as np
        c, view = self._view(name)
        w, h = size or c["size"]
        proj = p.computeProjectionMatrixFOV(c["fov"], float(w) / h, 0.01, 3.0)
        img = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER, lightDirection=[0.4, -0.3, 1.0],
                               shadow=1, **self.k)[2]
        return np.reshape(np.asarray(img, np.uint8), (h, w, 4))[:, :, :3]

    # ------------------------------------------------------------ SIM-05B presentation view (GUI only)
    def orbit_preset(self, name):
        """Named SIM_ONLY viewpoint -> orbit parameters (target, distance, yaw, pitch) in degrees."""
        import math
        c = self.cfg["cameras"][name]
        dx, dy, dz = [e - t for e, t in zip(c["eye"], c["target"])]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if abs(dx) + abs(dy) < 1e-6:  # straight down: image up = the preset's up vector
            dx, dy = -c.get("up", [1, 0, 0])[0], -c.get("up", [1, 0, 0])[1]
        yaw = math.degrees(math.atan2(dy, dx)) + 90
        pitch = max(-89.0, -math.degrees(math.asin(dz / dist)))
        return {"target": list(c["target"]), "dist": dist, "yaw": yaw, "pitch": pitch, "fov": c["fov"]}

    def render(self, orbit, size=(800, 500), zones=True, ss=1.0):
        """Presentation image (BGR) for the operator GUI: orbit camera, shadows, specular light,
        studio background, zone outlines + labels. Never used by detection: the OpenCV input is
        jetarm_camera(), whose renderer settings are unchanged."""
        import numpy as np
        import cv2
        from simulation.camera_vision import project, _corners
        w, h = size
        W, H = int(w * ss), int(h * ss)
        view = p.computeViewMatrixFromYawPitchRoll(orbit["target"], orbit["dist"], orbit["yaw"], orbit["pitch"], 0, 2)
        proj = p.computeProjectionMatrixFOV(orbit.get("fov", 45), float(w) / h, 0.01, 4.0)
        _, _, rgb, _, seg = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, shadow=1,
                                             lightDirection=[0.6, -0.8, 1.6], lightColor=[1, 0.98, 0.94],
                                             lightAmbientCoeff=0.5, lightDiffuseCoeff=0.62, lightSpecularCoeff=0.22,
                                             **self.k)
        img = np.reshape(np.asarray(rgb, np.uint8), (H, W, 4))[:, :, 2::-1].copy()  # RGB -> BGR
        bg = np.reshape(np.asarray(seg), (H, W)) < 0
        g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        grad = ((1 - g) * np.array([58, 50, 44], np.float32) + g * np.array([24, 21, 18], np.float32))
        img[bg] = np.broadcast_to(grad, (H, W, 3))[bg].astype(np.uint8)
        if ss != 1.0:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if zones:
            for z in self.zones.values():
                px = project(view, proj, (w, h), _corners(z, 0.002)).astype(np.int32)
                bgr = tuple(int(255 * c) for c in z["rgba"][2::-1])
                cv2.polylines(img, [px], True, bgr, 2, cv2.LINE_AA)
                c = px.mean(axis=0).astype(int)
                label = z["zone_id"].replace("DROP_", "").replace("WASTE_", "").replace("COLOR_", "")
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                x0, y0 = int(c[0] - tw / 2), int(c[1] + th / 2)
                box = img[max(y0 - th - 3, 0):y0 + 4, max(x0 - 4, 0):x0 + tw + 4]
                box[:] = (box * 0.35).astype(np.uint8)  # translucent dark label plate
                cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (240, 240, 240), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------ SIM-03 virtual JetArm camera
    def jetarm_view(self):
        """(view, proj, (w, h)) of the wrist camera: follows the camera link (SIM_ONLY offset and
        intrinsics), looks along the link +Z, image up = -X of the link."""
        import numpy as np
        c = self.cfg["cameras"]["jetarm"]
        link = [j for j in range(p.getNumJoints(self.robot, **self.k))
                if p.getJointInfo(self.robot, j, **self.k)[12].decode() == c["link"]][0]
        pos, orn = p.getLinkState(self.robot, link, computeForwardKinematics=True, **self.k)[4:6]
        R = np.reshape(p.getMatrixFromQuaternion(orn), (3, 3))
        eye = np.asarray(pos) + R.dot(c["offset_m"])
        w, h = c["size"]
        view = p.computeViewMatrix(eye.tolist(), (eye + R[:, 2]).tolist(), (-R[:, 0]).tolist())
        return view, p.computeProjectionMatrixFOV(c["fov"], float(w) / h, c["near"], c["far"]), (w, h)

    def jetarm_camera(self, lighting="normal"):
        """RGB frame of the virtual wrist camera under a SIM_ONLY lighting preset (renderer
        parameters, not lux). TinyRenderer needs ~0.6 s for all pixels, so only the windows around
        blocks that moved, came or went since the last frame are drawn again; the result is the full
        render (test_camera_partial_render). Moves far below a pixel do not count (CAM_STILL_*)."""
        import numpy as np
        import cv2
        c = self.cfg["cameras"]["jetarm"]
        light, ss = c["lighting"][lighting], c.get("supersample", 1)  # render ss x larger, area-average down
        joints = np.array(self.joints(self.arm + self.grip))
        poses = {b: np.array(sum(p.getBasePositionAndOrientation(b, **self.k), ()))
                 for b in [o["body"] for o in self.objects.values()] + self._extra}
        old = self._cam.get(lighting)
        if old and np.abs(joints - old["joints"]).max() > CAM_STILL_RAD:
            old = None
        view, proj, (w, h) = old["view"] if old else self.jetarm_view()
        W, H = w * ss, h * ss

        def draw(img, x, y, rw, rh):
            """Fill that window of img in strips of <= CAM_STRIP_PX, with the hook before each."""
            rows = rh if light.get("shadow", 0) else max(CAM_STRIP_PX // rw // ss * ss, ss)  # shadows: only right in one go
            for y0 in range(y, y + rh, rows):
                n = min(rows, y + rh - y0)
                if self.on_strip:
                    self.on_strip()
                img[y0:y0 + n, x:x + rw] = strip(x, y0, rw, n)

        def strip(x, y, rw, rh):
            """Pixels x..x+rw, y..y+rh of the full image: the same projection, cut to that window."""
            P = np.reshape(proj, (4, 4)).T.copy()
            P[0] = P[0] * W / rw + P[3] * (W - 2 * x - rw) / rw
            P[1] = P[1] * H / rh - P[3] * (H - 2 * y - rh) / rh
            img = p.getCameraImage(rw, rh, view, P.T.ravel().tolist(), renderer=p.ER_TINY_RENDERER,
                                   lightDirection=light["direction"], lightAmbientCoeff=light["ambient"],
                                   lightDiffuseCoeff=light["diffuse"], lightSpecularCoeff=light.get("specular", 0.05),
                                   shadow=light.get("shadow", 0), flags=p.ER_NO_SEGMENTATION_MASK, **self.k)[2]
            return np.reshape(np.asarray(img, np.uint8), (rh, rw, 4))[:, :, :3]

        def window(body):
            """(x, y, w, h) around the body in the image, None if outside, all of it if too close."""
            lo, hi = p.getAABB(body, **self.k)
            q = np.array([[a, b, d, 1.0] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])])
            q = q.dot(np.reshape(view, (4, 4))).dot(np.reshape(proj, (4, 4)))
            if q[:, 3].max() <= c["near"]:
                return None
            if q[:, 3].min() <= c["near"]:
                return 0, 0, W, H
            u, v = (q[:, 0] / q[:, 3] + 1) * W / 2, (1 - q[:, 1] / q[:, 3]) * H / 2
            x0, y0 = max(int(u.min()) - 4, 0) // ss * ss, max(int(v.min()) - 4, 0) // ss * ss
            x1, y1 = min(-(-(int(u.max()) + 4) // ss) * ss, W), min(-(-(int(v.max()) + 4) // ss) * ss, H)
            return (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None

        new = {b: old["seen"][b] for b in poses if old and b in old["seen"]
               and (np.abs(poses[b] - old["seen"][b][0]) <= [CAM_STILL_M] * 3 + [CAM_STILL_Q] * 4).all()}  # not moved
        moved = [b for b in poses if b not in new]
        new.update((b, (poses[b], window(b))) for b in moved)
        dirty = [r for r in [new[b][1] for b in moved] + ([old["seen"][b][1] for b in old["seen"] if b in moved or b not in poses]
                                                          if old else []) if r]
        if old and not dirty:
            old["seen"] = new
            return old["small"].copy()
        if not old or light.get("shadow", 0) or sum(r[2] * r[3] for r in dirty) > 0.7 * W * H:
            img, dirty = np.empty((H, W, 3), np.uint8), [(0, 0, W, H)]  # shadows reach outside a body's window
        else:
            img = old["img"]
        self._cam.pop(lighting, None)  # not usable if on_strip raises half-way
        for r in set(dirty):
            draw(img, *r)
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else img
        self._cam[lighting] = {"joints": old["joints"] if old else joints, "view": (view, proj, (w, h)), "seen": new,
                               "img": img, "small": small}
        return small.copy()

    def place(self, names, extra=()):
        """Put the named objects on a grid around the recognition-area centre (closest cells first,
        marker cell skipped), the rest on a staging strip off the map. extra: unknown test blocks
        [(size, rgba)] without a class. Raises if they do not fit."""
        import copy
        for b in self._extra:
            p.removeBody(b, **self.k)
        self._extra = []
        specs = [copy.deepcopy(self.objects[n]) for n in names]
        specs += [{"name": "unknown_%d" % i, "size": s, "rgba": c} for i, (s, c) in enumerate(extra)]
        cells = self.cells(max([s["size"] for s in specs] or [0]) + self.cfg["objects"]["gap"])
        if len(specs) > len(cells):
            raise ValueError("%d objects, only %d cells in the recognition area" % (len(specs), len(cells)))
        for s, xy in zip(specs, cells):
            s["xy"], s["placement"] = xy, "recognition_area"
        y0 = model.map_rect(self.cfg)["size"][1] / 2 + 0.06
        for i, o in enumerate(o for n, o in self.objects.items() if n not in names):
            o["xy"], o["placement"] = [-0.15 + 0.05 * (i % 8), y0 + 0.05 * (i // 8)], "staging_off_map"
        for s in specs:
            if s["name"] in self.objects:
                self.objects[s["name"]].update(xy=s["xy"], placement=s["placement"])
            else:  # plain block, no class: must not be accepted as a known object
                half = [s["size"] / 2] * 3
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=s["rgba"], **self.k)
                col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, **self.k)
                self._extra.append(self._body(vis, [s["xy"][0], s["xy"][1], s["size"] / 2 + 0.001], col, 0.03))
        for o in self.objects.values():
            p.resetBasePositionAndOrientation(o["body"], [o["xy"][0], o["xy"][1], o["size"] / 2 + 0.001], [0, 0, 0, 1],
                                              **self.k)
        return specs

    def cells(self, pitch):
        """Grid cells (xy) around the recognition-area centre, closest first, marker cell skipped."""
        rec, mk = self.areas["RECOGNITION"], self.areas["CALIBRATION_MARKER"]
        cells = []
        for i in range(-3, 4):
            for j in range(-3, 4):
                xy = [rec["center"][0] + i * pitch, rec["center"][1] + j * pitch]
                if (all(abs(xy[k] - rec["center"][k]) + pitch / 2 <= rec["size"][k] / 2 for k in (0, 1)) and
                        any(abs(xy[k] - mk["center"][k]) >= pitch / 2 + mk["size"][k] / 2 for k in (0, 1))):
                    cells.append((i * i + j * j, abs(i), [round(v, 4) for v in xy]))
        return [c[2] for c in sorted(cells)]

    def add_object(self, name=None, n_cells=3):
        """Operator adds an object (name from self.objects, None = unknown wooden block) to the first
        free cell the virtual camera sees whole. Returns the cell xy or None (area full / already in)."""
        o = self.cfg["objects"]
        pitch = max(o["color_block_size"], o["card_block_size"]) + o["gap"]
        bodies = [b["body"] for b in self.objects.values()] + self._extra
        used = [p.getBasePositionAndOrientation(b, **self.k)[0][:2] for b in bodies]
        rec = self.areas["RECOGNITION"]
        if name is not None:  # refuse if it physically lies in the recognition area already
            xy0 = p.getBasePositionAndOrientation(self.objects[name]["body"], **self.k)[0][:2]
            if all(abs(xy0[k] - rec["center"][k]) <= rec["size"][k] / 2 for k in (0, 1)):
                return None
        for xy in self.cells(pitch)[:n_cells]:
            if all(abs(xy[0] - u[0]) >= pitch / 2 or abs(xy[1] - u[1]) >= pitch / 2 for u in used):
                break
        else:
            return None
        if name is None:
            size = o["card_block_size"]
            half = [size / 2] * 3
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[c / 255.0 for c in o["wood_rgb"]] + [1],
                                      **self.k)
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, **self.k)
            self._extra.append(self._body(vis, [xy[0], xy[1], size / 2 + 0.001], col, 0.03))
        else:
            ob = self.objects[name]
            ob.update(xy=xy, placement="recognition_area")
            p.resetBasePositionAndOrientation(ob["body"], [xy[0], xy[1], ob["size"] / 2 + 0.001], [0, 0, 0, 1], **self.k)
            p.resetBaseVelocity(ob["body"], [0, 0, 0], [0, 0, 0], **self.k)
        return xy

    def ground_truth(self):
        """Evaluation only: name, class, item and xy of objects in the recognition area. Never an
        input to recognition."""
        out = []
        for o in self.objects.values():
            if o["placement"] == "recognition_area":
                pos = p.getBasePositionAndOrientation(o["body"], **self.k)[0]
                out.append({"name": o["name"], "class_id": o["class_id"], "item_id": o["item_id"],
                            "xy": [pos[0], pos[1]]})
        for i, b in enumerate(self._extra):
            pos = p.getBasePositionAndOrientation(b, **self.k)[0]
            out.append({"name": "unknown_%d" % i, "class_id": None, "item_id": None, "xy": [pos[0], pos[1]]})
        return out

    def show_view(self, name):
        """Move the GUI camera to a named viewpoint (keys 1-4 in simulate_3d.py)."""
        import math
        c = self.cfg["cameras"][name]
        dx, dy, dz = [e - t for e, t in zip(c["eye"], c["target"])]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        yaw = math.degrees(math.atan2(dy, dx)) - 90
        pitch = -math.degrees(math.asin(dz / dist)) if dist else -89
        p.resetDebugVisualizerCamera(dist, yaw, max(pitch, -89.9), c["target"], **self.k)

    def close(self):
        for c in (self.cid, self.server):
            if c is not None and p.isConnected(c):
                p.disconnect(c)
