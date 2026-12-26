"""GPU viewport of the operator GUI (laptop only, SIMULATION ONLY).

A separate process mirrors the poses of the physics process into its own PyBullet OpenGL client and
renders the 3D view there. It never steps physics and its images are never used for detection: the
wrist camera stays TinyRenderer in the physics process. Poses and images are "latest value" shared
memory, not queues, so nothing can pile up; a frame is rendered only when something changed and the
GUI has taken the previous one. If this process fails, the GUI goes back to TinyRenderer.
"""
import multiprocessing
import os
import queue
import sys
import time

import numpy as np

from simulation import display_model, model

STARTING, ACTIVE, OFF = 0, 1, 2  # ViewProcess.state; plain shared int: a crash cannot leave it locked
MAX_W, MAX_H = 1280, 800
MAX_EXTRA = 8  # unknown blocks (the area shows 3 at a time)
_EXTRA = 15    # id, size xyz, rgba, position, quaternion
LIGHT = [0.25, -0.8, 1.3]
PERSPECTIVE = {"target": (0.045, -0.005, 0.085), "dist": 0.793, "yaw": 48.3, "pitch": -20.3, "fov": 32}
# Graphics presets: image scale per axis while moving / when still (> 1 = anti-aliasing), shadows. This view
# only: the wrist camera is rendered elsewhere. Same meshes in all: triangles hardly cost time here.
QUALITY = {"Low": (0.75, 1, 0), "Balanced": (1, 2, 1), "High": (1.25, 2, 1)}
STILL_S = 0.3  # this long without a change = still
MOVING_M, STILL_M = 1e-4, 1e-3  # smaller changes (m, rad) since the last sent pose are not drawn: contact
# jitter and creep of a scene at rest, about a pixel at most
LOCK_S = 0.02  # never wait longer for a lock: its owner may have crashed


def fast_timer():
    """1 ms instead of ~15.6 ms sleep granularity on Windows, for this process. Windows 11 may ignore that and
    slow a process down when its window is not visible, and the view process's never is: opt out.
    Without this in the GUI and the view process the view runs at 23 FPS (three 15.6 ms ticks per picture)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        # ProcessPowerThrottling: version 1, control speed (1) + timer resolution (4), throttle neither.
        # Older Windows refuses the call: nothing changes there.
        state = (wintypes.DWORD * 3)(1, 1 | 4, 0)
        k.SetProcessInformation(k.GetCurrentProcess(), 4, state, ctypes.sizeof(state))


def view_command(orbit, size, cmd, arg, named):
    """Apply a 3D-view command -> (orbit, size), or None for any other command."""
    if cmd == "view":
        return named(arg), size
    if cmd == "orbit":  # (dyaw, dpitch) degrees from a mouse drag
        return dict(orbit, yaw=orbit["yaw"] + arg[0], pitch=min(max(orbit["pitch"] + arg[1], -89.0), -3.0)), size
    if cmd == "zoom":
        return dict(orbit, dist=min(max(orbit["dist"] * arg, 0.2), 2.0)), size
    if cmd == "size3d":
        return orbit, (min(max(int(arg[0]), 320), MAX_W), min(max(int(arg[1]), 200), MAX_H))
    return None


# ---------------------------------------------------------------- shared memory
class PoseLink(object):
    """Latest joint, object and unknown-block poses: physics process -> view process."""

    def __init__(self, ctx, cfg):
        joints = len(cfg["robot"]["arm_joints"]) + len(cfg["robot"]["gripper_joints"])
        self.fixed = joints + 7 * len(model.object_specs(cfg)[0])
        self.data = ctx.Array("d", 1 + self.fixed + _EXTRA * MAX_EXTRA)  # [0] = sequence number
        self.last, self.sent, self.shapes = None, 0.0, {}

    def write(self, sim):
        import pybullet as p
        v = list(sim.joints(sim.arm + sim.grip))
        for o in sim.objects.values():
            pos, orn = p.getBasePositionAndOrientation(o["body"], **sim.k)
            v += pos + orn
        for b in sim._extra[:MAX_EXTRA]:
            if b not in self.shapes:
                s = p.getVisualShapeData(b, **sim.k)[0]
                self.shapes[b] = tuple(s[3]) + tuple(s[7])
            pos, orn = p.getBasePositionAndOrientation(b, **sim.k)
            v += (b,) + self.shapes[b] + pos + orn
        v += [-1.0] * (len(self.data) - 1 - len(v))
        limit = MOVING_M if time.monotonic() - self.sent < STILL_S else STILL_M
        if self.last and max(abs(x - y) for x, y in zip(v, self.last)) < limit:
            return
        if not self.data.get_lock().acquire(True, LOCK_S):
            return
        try:
            a = np.frombuffer(self.data.get_obj())
            a[1:] = v
            a[0] += 1
            self.last, self.sent = v, time.monotonic()
        finally:
            self.data.get_lock().release()

    def read(self, seq):
        """(sequence number, pose vector) if newer than seq, else None."""
        if not self.data.get_lock().acquire(True, LOCK_S):
            return None
        try:
            a = np.frombuffer(self.data.get_obj())
            return None if a[0] == seq else (a[0], a[1:].tolist())
        finally:
            self.data.get_lock().release()


class FrameLink(object):
    """Latest rendered BGR image: view process -> GUI."""

    def __init__(self, ctx):
        self.info = ctx.Array("i", [0, 0, 0])  # new image waiting, width, height
        self.pixels = ctx.Array("B", MAX_W * MAX_H * 3, lock=False)

    def waiting(self):
        return bool(self.info.get_obj()[0])

    def put(self, img):
        if not self.info.get_lock().acquire(True, LOCK_S):
            return
        try:
            np.frombuffer(self.pixels, np.uint8)[:img.size] = img.ravel()
            self.info.get_obj()[:] = [1, img.shape[1], img.shape[0]]
        finally:
            self.info.get_lock().release()

    def take(self):
        if not self.waiting() or not self.info.get_lock().acquire(True, LOCK_S):
            return None
        try:
            _, w, h = self.info.get_obj()[:]
            self.info.get_obj()[0] = 0
            return np.frombuffer(self.pixels, np.uint8)[:w * h * 3].reshape(h, w, 3).copy()
        finally:
            self.info.get_lock().release()


# ---------------------------------------------------------------- view side
def preset(sim, name):
    """The configured viewpoint; "perspective" is a closer three-quarter view of the workcell."""
    return dict(PERSPECTIVE, target=list(PERSPECTIVE["target"])) if name == "perspective" else sim.orbit_preset(name)


def display_config(cfg, out_dir):
    """(config whose robot is the display model, directory of its files). An official/user URDF is
    shown as it is; then the directory is still used for the table and the blocks."""
    path, status = model.robot_urdf_path(cfg, out_dir)
    files = display_model.build(cfg, out_dir)
    if status != "OFFICIAL_OR_USER_URDF":
        path = os.path.join(files, "jetarm_display.urdf")
    return dict(cfg, robot=dict(cfg["robot"], urdf=os.path.abspath(path))), files


class Mirror(object):
    """Applies pose vectors to a JetArmSim that is only displayed; sends only what changed."""

    def __init__(self, sim):
        import pybullet as p
        self.sim, self.last, self.extra = sim, None, {}
        names = {p.getJointInfo(sim.robot, j, **sim.k)[12].decode(): j for j in range(p.getNumJoints(sim.robot, **sim.k))}
        self.linkage = {f: [names[n] for n in links if n in names]  # none in an official/user URDF
                        for f, links in zip(sim.grip, display_model.LINKAGE)}

    def apply(self, v):
        import pybullet as p
        sim, last = self.sim, self.last or [None] * len(v)
        joints = sim.arm + sim.grip
        for i, j in enumerate(joints):
            if v[i] != last[i]:
                p.resetJointState(sim.robot, j, v[i], **sim.k)
                for link in self.linkage.get(j, ()):
                    p.resetJointState(sim.robot, link, display_model.link_angle(v[i]), **sim.k)
        i = len(joints)
        for o in sim.objects.values():
            if v[i:i + 7] != last[i:i + 7]:
                p.resetBasePositionAndOrientation(o["body"], v[i:i + 3], v[i + 3:i + 7], **sim.k)
            i += 7
        if v[i:] != last[i:]:
            slots = [v[k:k + _EXTRA] for k in range(i, len(v), _EXTRA) if v[k] >= 0]
            for key in set(self.extra) - set(tuple(s[:8]) for s in slots):
                p.removeBody(self.extra.pop(key), **sim.k)
            for s in slots:
                key = tuple(s[:8])  # id, size, colour
                if key not in self.extra:
                    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[a / 2 for a in s[1:4]], rgbaColor=s[4:8], **sim.k)
                    self.extra[key] = p.createMultiBody(0, -1, vis, **sim.k)
                p.resetBasePositionAndOrientation(self.extra[key], s[8:11], s[11:15], **sim.k)
        self.last = v


def hide_window():
    """Hide this process's PyBullet window. Hidden still renders; a minimized one gives black images."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    u = ctypes.WinDLL("user32")
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    u.EnumWindows.argtypes = [proto, wintypes.LPARAM]
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]

    def each(hwnd, _):
        pid, title = wintypes.DWORD(), ctypes.create_unicode_buffer(200)
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        u.GetWindowTextW(hwnd, title, 200)
        if pid.value == os.getpid() and "Bullet" in title.value:
            u.ShowWindow(hwnd, 0)
        return True
    u.EnumWindows(proto(each), 0)


class GLView(object):
    def __init__(self, cfg, out_dir):
        import pybullet as p
        from simulation.world import JetArmSim
        try:  # the PyBullet window uses one fixed shared-memory key per computer
            other = p.connect(p.SHARED_MEMORY)
        except p.error:
            other = -1
        if other >= 0:
            p.disconnect(other)
            raise RuntimeError("another PyBullet window is open")
        cfg2, files = display_config(cfg, out_dir)
        self.sim = JetArmSim(cfg2, gui=True, out_dir=out_dir)
        hide_window()
        for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                     p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, p.COV_ENABLE_RENDERING):  # only off-screen images
            p.configureDebugVisualizer(flag, 0, **self.sim.k)
        p.configureDebugVisualizer(lightPosition=[1.2 * x for x in LIGHT], shadowMapResolution=4096, shadowMapWorldSize=2,
                                   shadowMapIntensity=0.55, **self.sim.k)
        self._materials(files, cfg2["robot"]["urdf"].startswith(os.path.abspath(files)))
        self.mirror, self.bg = Mirror(self.sim), {}
        self.quality("Balanced")

    def quality(self, name):
        import pybullet as p
        self.moving, self.still, self.shadow = QUALITY[name]
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, self.shadow, **self.sim.k)

    def _materials(self, files, own_robot):
        import pybullet as p
        sim, k = self.sim, self.sim.k
        texture = lambda path: p.loadTexture(path, **k)
        if own_robot:
            tex = texture(os.path.join(files, "palette.png"))
            for j in range(-1, p.getNumJoints(sim.robot, **k)):
                p.changeVisualShape(sim.robot, j, textureUniqueId=tex, rgbaColor=[1, 1, 1, 1], specularColor=[0.55, 0.57, 0.55], **k)
        p.changeVisualShape(sim.table, -1, textureUniqueId=texture(os.path.join(files, "table.png")), rgbaColor=[1, 1, 1, 1],
                            specularColor=[0.1] * 3, **k)
        p.changeVisualShape(sim.map_body, -1, specularColor=[0.06] * 3, **k)
        for o in sim.objects.values():  # bevelled blocks
            pose = p.getBasePositionAndOrientation(o["body"], **k)
            p.removeBody(o["body"], **k)
            vis = p.createVisualShape(p.GEOM_MESH, fileName=os.path.join(files, "block_%g.obj" % o["size"]), specularColor=[0.12] * 3,
                                      rgbaColor=[1, 1, 1, 1] if o.get("texture") else o["rgba"], **k)
            o["body"] = p.createMultiBody(0, -1, vis, pose[0], pose[1], **k)
            if o.get("texture"):
                p.changeVisualShape(o["body"], -1, textureUniqueId=texture(o["texture"]), rgbaColor=[1, 1, 1, 1], **k)

    def rest(self, on):
        """Still scene: let PyBullet's window thread wait for the display instead of spinning (~1 core)."""
        import pybullet as p
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, int(on), **self.sim.k)

    def render(self, orbit, size, ss=1):
        """BGR image drawn by the GPU at ss times the size (anti-aliasing), with background and zone labels."""
        import cv2
        import pybullet as p
        from simulation.camera_vision import project, _corners
        w, h = size
        gw, gh = int(w * ss), int(h * ss)
        view = p.computeViewMatrixFromYawPitchRoll(orbit["target"], orbit["dist"], orbit["yaw"], orbit["pitch"], 0, 2)
        proj = p.computeProjectionMatrixFOV(orbit.get("fov", 45), float(w) / h, 0.03, 4.0)
        _, _, rgb, depth, _ = p.getCameraImage(
            gw, gh, view, proj, shadow=self.shadow, renderer=p.ER_BULLET_HARDWARE_OPENGL, lightDirection=LIGHT, lightColor=[1, 0.985, 0.96],
            lightAmbientCoeff=0.44, lightDiffuseCoeff=0.72, lightSpecularCoeff=0.7, flags=p.ER_NO_SEGMENTATION_MASK, **self.sim.k)
        rgb = np.reshape(np.asarray(rgb, np.uint8), (gh, gw, 4))
        if not rgb[::40, ::40, :3].any():
            raise RuntimeError("OpenGL returned a black image")
        img = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
        if (gw, gh) not in self.bg:
            y, x = np.mgrid[0:gh, 0:gw].astype(np.float32)
            d = np.sqrt(((x / gw - 0.5) * 1.1) ** 2 + (y / gh - 0.42) ** 2)[..., None]
            g = np.array([74, 66, 60], np.float32) * (1 - d) + np.array([20, 18, 16], np.float32) * d
            g += np.random.RandomState(1).rand(gh, gw, 1) - 0.5  # no banding
            if len(self.bg) > 3:  # window resized
                self.bg.clear()
            self.bg[gw, gh] = np.clip(g, 0, 255).astype(np.uint8)
        depth = np.reshape(np.asarray(depth, np.float32), (gh, gw))
        img = cv2.copyTo(self.bg[gw, gh], (depth >= 0.999999).astype(np.uint8), img)  # far plane = nothing drawn
        if ss != 1:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if ss > 1 else cv2.INTER_LINEAR)
        clip = np.reshape(proj, (4, 4)).T.dot(np.reshape(view, (4, 4)).T)
        for z in self.sim.zones.values():
            c = project(view, proj, (w, h), _corners(z, 0.002)).mean(axis=0).astype(int)
            if not (0 <= c[0] < w and 0 <= c[1] < h):
                continue
            q = clip.dot([z["center"][0], z["center"][1], 0.002, 1])
            if depth[min(int(c[1] * ss), gh - 1), min(int(c[0] * ss), gw - 1)] < q[2] / q[3] / 2 + 0.5 - 0.0015:
                continue  # hidden behind the robot or an object
            label = z["zone_id"].replace("DROP_", "").replace("WASTE_", "").replace("COLOR_", "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
            x0, y0 = int(c[0] - tw / 2), int(c[1] + th / 2)
            box = img[max(y0 - th - 3, 0):max(y0 + 4, 0), max(x0 - 4, 0):max(x0 + tw + 4, 0)]
            box[:] = (box * 0.35).astype(np.uint8)
            cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (240, 240, 240), 1, cv2.LINE_AA)
        return img


def _run(cfg, out_dir, poses, frames, cmds, msgs, state):
    """Process entry. Ends when state is OFF or the GUI process is gone."""
    try:
        fast_timer()
        parent = multiprocessing.parent_process()
        gl = GLView(cfg, out_dir)
        named = lambda name: preset(gl.sim, name)
        orbit, size, seq, dirty = named("perspective"), (800, 500), 0, True
        still, t_change = False, time.monotonic()
        while state.value != OFF and parent.is_alive():
            if frames.waiting():
                time.sleep(0.001)
                continue
            while True:
                try:
                    cmd, arg = cmds.get_nowait()
                except queue.Empty:
                    break
                if cmd == "quality":
                    gl.quality(arg)
                else:
                    orbit, size = view_command(orbit, size, cmd, arg, named)
                dirty = True
            new = poses.read(seq)
            if new:
                seq, dirty = new[0], True
                gl.mirror.apply(new[1])
            if dirty and seq:  # seq 0: no pose from the physics process yet
                if still:
                    gl.rest(False)
                frames.put(gl.render(orbit, size, gl.moving))
                dirty, still, t_change = False, False, time.monotonic()
            elif seq and not still and time.monotonic() - t_change > STILL_S:
                frames.put(gl.render(orbit, size, gl.still))  # one sharper image, then nothing until a change
                still = True
                gl.rest(True)
            else:
                time.sleep(0.001)
                continue
            if state.value == STARTING:
                state.value = ACTIVE
    except Exception as e:
        msgs.put(repr(e))
    finally:
        state.value = OFF
        os._exit(0)  # PyBullet's window thread must not keep the process alive


class ViewProcess(object):
    """Owner side (GUI): start, commands, latest image, end."""

    def __init__(self, cfg, out_dir=None):
        ctx = multiprocessing.get_context("spawn")
        self.state = ctx.Value("i", STARTING, lock=False)
        self.poses, self.frames = PoseLink(ctx, cfg), FrameLink(ctx)
        self.cmds, self.msgs = ctx.Queue(), ctx.SimpleQueue()
        self.cmds.cancel_join_thread()
        out_dir = out_dir or os.path.join(model._abs(cfg["out_dir"]), "view3d")  # own files: no write race
        self.proc = ctx.Process(target=_run, name="view3d", args=(cfg, out_dir, self.poses, self.frames, self.cmds,
                                                                 self.msgs, self.state))
        self.proc.daemon = True

    def ended(self):
        """Reason if the process is gone (it is then marked OFF), else None."""
        if self.proc.is_alive():
            return None
        self.state.value = OFF
        return self.msgs.get() if not self.msgs.empty() else "exit code %s" % self.proc.exitcode

    def close(self, timeout=3.0):
        self.state.value = OFF
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout)
