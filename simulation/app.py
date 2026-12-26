"""SIM-05 operator GUI for the 3D simulator (laptop only; Tkinter, no Pillow).

  python simulate_3d.py --app

SIMULATION ONLY: PyBullet DIRECT client, SimRobotAdapter (verified False), existing SortingController
in dry_run, existing OpenCV pipeline. Never imports a hardware adapter; the physical GUI
(sorting_gui.py, Jetson/NoMachine) is separate and unchanged.

Processes: SimWorker owns PyBullet (scans, controller steps, the motion inside the controller's
adapter call, 3D renders from the adapter's step hook). The GUI runs it in a child process
(SimProcess): PyBullet holds the Python GIL while rendering (~0.6 s per camera frame), which froze
a Tk thread in the same process (measured 0.69 s loop gaps). The GUI only sends commands and shows
the latest snapshot. SimWorker can also run as a thread (tests).
The 3D view is drawn by a third process on the GPU (simulation/view3d.py); while that one is not
running (start-up, no OpenGL, crash), SimWorker draws it with TinyRenderer as before.
Stop sets the adapter halt flag immediately (motion stops within one physics step) and then stops
the controller; a stop during a cycle records it as failed and latches FAULT until Reset.
"""
import collections
import multiprocessing
import os
import queue
import threading
import time

import cv2

from sorting_gui import CLASSES, ppm  # reused from the physical GUI (Step 11), which stays unchanged
from simulation import camera_vision as cvn
from simulation import view3d

CAM_IDLE_S = 0.005  # pause between idle camera frames (rendering + recognition take ~0.08 s)
VIEW_CMDS = ("view", "orbit", "zoom", "size3d")
CPU_VIEW, GPU_VIEW = "TinyRenderer (CPU)", "OpenGL (GPU)"


def cam_text(age, moving, fps):
    """Camera panel state. The wrist camera is not read while the robot moves: its last image is not live."""
    if moving or age > 3.0:
        return "FROZEN  \u00b7  %d s old" % age
    return "LIVE  \u00b7  %s FPS  \u00b7  %.1f s old" % ("%.1f" % fps if fps else "-", age)


class _Stopped(Exception):
    """Stop pressed while the camera frame for the next target was being drawn."""


class SimWorker(object):
    """Simulator + vision + controller in one thread; thread-safe command/snapshot interface."""

    def __init__(self, cfg, out_dir=None, scene=0, cmds=None, halt=None, sink=None, poses=None, view=None):
        """cmds/halt/sink: multiprocessing queue, event and publish callback when run in SimProcess.
        poses/view: PoseLink and state of the GPU view process (None: always TinyRenderer)."""
        self.cfg, self.out_dir, self.scene, self.sink = cfg, out_dir, scene, sink
        self.poses, self.view = poses, view
        self.cmds, self.lock = cmds or queue.Queue(), threading.Lock()
        self.log = collections.deque(maxlen=1000)
        self.snap, self.seq = {}, 0
        self.light, self.speed, self.orbit, self.size3d = "normal", 1.0, None, (800, 500)
        self.pending, self._dirty = [], True  # commands deferred during motion; 3D view needs a render
        self.alive, self.ready, self.error = True, threading.Event(), None
        self.halt = halt or threading.Event()  # set by Stop from the GUI; checked every physics step
        self.duration, self.ev_seen, self.ev0 = 0.0, 0, 0
        self._last3d = self._view_t = 0.0  # last 3D render end; last 3D-view command
        self.ss = self.ctl = None
        self.thread = threading.Thread(target=self._main, name="sim_worker")
        self.thread.daemon = True

    # ------------------------------------------------------------ GUI thread API
    def start(self):
        self.thread.start()
        return self

    def send(self, cmd, arg=None):
        self.cmds.put((cmd, arg))

    def stop(self):
        """Immediate: halts motion now, then the controller stops in the worker thread."""
        self.halt.set()
        self.send("stop")

    def snapshot(self):
        with self.lock:
            return self.seq, dict(self.snap)

    def drain_log(self):
        out = []
        while self.log:
            out.append(self.log.popleft())
        return out

    def close(self, timeout=10.0):
        self.halt.set()
        self.alive = False
        self.thread.join(timeout)

    # ------------------------------------------------------------ worker thread
    def _gpu(self):
        return self.view is not None and self.view.value == view3d.ACTIVE

    def _send_pose(self):
        if self.view is not None and self.view.value != view3d.OFF:
            self.poses.write(self.sim)

    def _say(self, text):
        self.log.append("%s  %s" % (time.strftime("%H:%M:%S"), text))

    def _main(self):
        try:
            from sorting.controller import SortingController
            from simulation.sorting_sim import SortingSim
            from simulation.world import JetArmSim
            self.sim = JetArmSim(self.cfg, gui=False, out_dir=self.out_dir)
            self.ss = SortingSim(self.sim, realtime=True)
            ad = self.ss.adapter
            ad.speed, ad.on_step, ad.halt = self.speed, self._on_step, self.halt
            self.sim.on_strip = self._on_strip
            self.orbit = view3d.preset(self.sim, "perspective")
            names, extra = cvn.scenes(self.sim)[self.scene]
            self.sim.place(names, extra)
            self.sim.step(120)
            self.ctl = SortingController(ad, self.ss.cal, mode="dry_run",
                                         timeout_s=self.cfg["sorting"]["timeout_s"])
            for z in self.ctl.occupancy:
                self.ctl.set_zone(z, "free")  # sim operator: zones checked empty
            self.ev_seen = self.ev0 = len(self.ctl.events)
            self._say("SIMULATION ready: %s, %d objects in the recognition area (press Start)"
                      % (self.sim.model_status, len(names)))
            self.ready.set()
            last_cam = 0.0
            while self.alive:
                self._commands()
                if self.ctl.state == "OBSERVE":
                    t = time.monotonic()
                    try:
                        frame, dets, rej, res = self.ss.tick(self.light)
                    except _Stopped:
                        if self.cmds.empty() and not self.pending:
                            time.sleep(0.001)  # the stop command itself follows the halt flag
                        continue
                    self.duration += time.monotonic() - t
                    if res is not None:
                        self._publish()  # a cycle ended (or was stopped): state first, the large image after it
                    self._publish(cam=cvn.draw(frame, dets, rej, self.ss.vis.ws, self.ss.vis.fps, self.light), cam_t=t)
                    if self.ctl.state == "STOPPED" and self.ctl.reason == "no_valid_objects_left":
                        self._say("no valid objects left: add objects and press Start")
                elif time.monotonic() - last_cam > (CAM_IDLE_S if time.monotonic() - self._view_t > 0.5 else 0.5) and (
                        self._gpu() or time.monotonic() - self._view_t > 0.5):
                    # idle: live feed + vision, no controller step (slower during orbit/zoom, not at all with
                    # TinyRenderer: the ~0.65 s camera render would freeze the 3D view)
                    self.sim.step(24)
                    t = time.monotonic()
                    dets, rej, frame = self.ss.vis.step(self.sim.jetarm_camera(self.light))
                    self._publish(cam=cvn.draw(frame, dets, rej, self.ss.vis.ws, self.ss.vis.fps, self.light), cam_t=t)
                    last_cam = time.monotonic()
                else:
                    time.sleep(0.005)
        except Exception as e:  # shown in the GUI; the simulation stops
            self.error = repr(e)
            self._say("ERROR: %r" % (e,))
            self.ready.set()
            if self.ctl is not None:
                self._publish()
            elif self.sink:  # failed during start-up: no scene to render, send the log + error only
                self.sink(self.seq + 1, {}, self.log)
        finally:
            if self.ss is not None:
                self.sim.close()

    def _on_strip(self):
        time.sleep(0.0005)  # lets the queue's thread have the GIL
        if self.halt.is_set() and self.ctl is not None and self.ctl.state == "OBSERVE":
            raise _Stopped()

    def _view_cmd(self, cmd, arg):
        """3D-view/speed commands (safe during motion). Returns False for other commands."""
        if cmd == "speed":
            self.speed = self.ss.adapter.speed = float(arg)
        else:
            new = view3d.view_command(self.orbit, self.size3d, cmd, arg, lambda name: view3d.preset(self.sim, name))
            if new is None:
                return False
            self.orbit, self.size3d = new  # kept up to date in GPU mode too: ready for the fallback
            self._view_t = time.monotonic()  # idle camera waits while the operator moves the 3D view
        self._dirty = True
        return True

    def _commands(self):
        n = 0
        while True:
            if self.pending:
                cmd, arg = self.pending.pop(0)
            else:
                try:
                    cmd, arg = self.cmds.get_nowait()
                except queue.Empty:
                    break
            n += not (cmd in VIEW_CMDS and self._gpu())  # view process shows it: nothing to publish
            if self._view_cmd(cmd, arg):
                continue
            ctl, ad = self.ctl, self.ss.adapter
            if cmd == "quit":
                self.alive = False
            elif cmd == "stop":
                ctl.stop("operator_stop")
                self._say("Stop: %s%s" % (ctl.state, " (%s, Reset required)" % ctl.reason if ctl.state == "FAULT" else ""))
            elif cmd == "start":
                if ctl.state == "FAULT":
                    self._say("Start refused: FAULT %s, press Reset first" % ctl.reason)
                    continue
                if ctl.state not in ("IDLE", "STOPPED"):
                    self._say("Start ignored: already running (%s)" % ctl.state)
                    continue
                self.halt.clear()
                if ctl.state == "STOPPED":
                    ctl.reset()  # new run: processed-position memory cleared (area re-scanned)
                self.ss.begin(ctl)
                self._say("Start: automatic sorting (%s light)" % self.light)
            elif cmd == "reset":
                if not ctl.reset():
                    self._say("Reset refused in %s: press Stop first" % ctl.state)
                    continue
                self.halt.clear()
                self.duration, self.ev0 = 0.0, len(ctl.events)
                self._binned_home()
                self._say("Reset: controller IDLE, statistics cleared, zones emptied, arm home")
            elif cmd == "home":
                if ctl.state == "OBSERVE":
                    self._say("Home refused while sorting: press Stop first")
                    continue
                self.halt.clear()
                self._say("Home: %s" % ad.home()["detail"])
            elif cmd == "add":
                for bodies in ad.placed.values():  # an object taken back out of a zone
                    if arg is not None and self.sim.objects[arg]["body"] in bodies:
                        bodies.remove(self.sim.objects[arg]["body"])
                xy = self.sim.add_object(arg)
                self.sim.step(60)
                self._say("Add %s: %s" % (arg or "unknown block", "at %s" % xy if xy else
                                          "refused (already in the area, or the 3 visible cells are full)"))
            elif cmd == "light":
                self.light = arg
                self.ss.vis.stab.reset()
                self._say("Lighting: %s (virtual preset, not lux)" % arg)
        if n:
            self._publish()

    def _binned_home(self):
        """Reset as the sim operator: arm home, a dropped object and the zones' objects to the bin."""
        ad = self.ss.adapter
        self.ss._binned = getattr(self.ss, "_binned", 0)
        res = ad.home()
        dropped = [res["dropped"]] if res["dropped"] is not None else []
        for o in self.sim.objects.values():
            if o["body"] in dropped:
                o["placement"] = "bin"
        self.ss._empty_zones(self.ctl, dropped)  # sim operator: zones emptied and confirmed free
        for z in self.ctl.occupancy:
            self.ctl.set_zone(z, "free")
        self._say("Home: %s%s" % (res["detail"], ", dropped object moved to the bin" if res["dropped"] else ""))

    def _on_step(self):
        """Adapter hook (worker or the controller's adapter thread, never both at once: the worker
        waits in the controller step). Applies orbit/zoom/speed now, defers the other commands."""
        while True:
            try:
                cmd, arg = self.cmds.get_nowait()
            except queue.Empty:
                break
            if not self._view_cmd(cmd, arg):
                self.pending.append((cmd, arg))
        self._send_pose()
        if time.monotonic() - self._last3d > 0.1:
            self._publish()

    def _publish(self, cam=None, cam_t=None):
        now = time.monotonic()
        img3d = None
        ad, ctl = self.ss.adapter, self.ctl
        self._send_pose()
        live = self._dirty or ad.current is not None or ctl.state == "OBSERVE"
        if self._gpu():
            self._last3d, self._dirty = now, False  # only the status interval in _on_step
        elif (live and now - self._last3d > 0.1) or now - self._last3d > 2.0:  # presentation camera only
            img3d = self.sim.render(self.orbit, self.size3d)
            self._last3d, self._dirty = time.monotonic(), False  # after the render: physics gets >= 0.1 s
        cur = ad.current
        results = [e for e in ctl.events[self.ev0:] if e["event"] == "result"]
        stats = {k: {"ok": 0, "failed": 0} for k in CLASSES}
        for r in results:
            if r["class_id"] in stats:
                stats[r["class_id"]]["ok" if r["adapter_status"] == "ok" else "failed"] += 1
        for e in ctl.events[self.ev_seen:]:
            if e["event"] == "result":
                self._say("RESULT %s %s -> %s: %s%s" % (
                    e.get("item_id") or e["class_id"], e["class_id"], e["zone_id"], e["adapter_status"],
                    "" if e["adapter_status"] == "ok" else " (%s)" % (self.ss.adapter.last or {}).get("detail")))
            elif e["event"] == "rejected":
                self._say("rejected %s: %s" % (e.get("item_id") or e["class_id"], e["reason"]))
            elif e["event"] == "state" and e.get("reason"):
                self._say("controller %s (%s)" % (e["state"], e["reason"]))
            elif e["event"] == "stop_requested":
                self._say("stop requested (%s); software stop, not an emergency stop" % e["reason"])
        self.ev_seen = len(ctl.events)
        status = {
            "controller": ctl.state + (" (%s)" % ctl.reason if ctl.reason else ""),
            "robot": ("moving: %s" % ad.phase) if cur else ("halted" if self.halt.is_set() else "at observe pose / idle"),
            "object": (cur.get("item_id") or cur["class_id"]) if cur else "-",
            "target_zone": cur["zone_id"] if cur else "-",
            "pick_xy": ("%.3f, %.3f m" % tuple(cur["pick_pose_m"][:2])) if cur else "-",
            "ok": sum(r["adapter_status"] == "ok" for r in results),
            "failed": sum(r["adapter_status"] != "ok" for r in results),
            "rejected": sum(e["event"] == "rejected" for e in ctl.events[self.ev0:]),
            "duration_s": self.duration, "fps": self.ss.vis.fps, "light": self.light, "speed": self.speed,
            "motion_s": getattr(ad, "t_sim", 0.0),  # wall time the motion should have taken so far (bench_sim)
            "joints": [round(v, 2) for v in self.sim.joints(self.sim.arm)], "error": self.error}
        upd = dict(status=status, stats=stats)
        if cam is not None:
            upd.update(cam=cam, cam_t=cam_t)  # with its capture time (monotonic: the same clock in every process)
        if img3d is not None:
            upd["view3d"] = img3d
        with self.lock:
            self.seq += 1
            self.snap.update(upd)
        if self.sink:
            self.sink(self.seq, upd, self.log)


def _child(cfg, cmds, out_q, halt, poses, view):
    """SimProcess entry: SimWorker in this process; snapshots + log lines go to out_q."""
    view3d.fast_timer()  # finer motion pacing (wall clock only; physics steps are the same)
    parent = multiprocessing.parent_process()
    end = threading.Thread(target=lambda: (parent.join(), os._exit(1)))  # GUI killed or crashed: do not live on
    end.daemon = True
    end.start()
    pending = []

    def sink(seq, upd, log):
        while log:
            pending.append(log.popleft())
        try:
            out_q.put_nowait((seq, upd, list(pending)))
            del pending[:]
        except queue.Full:  # GUI behind: drop this frame, keep the log lines for the next one
            pass
    SimWorker(cfg, cmds=cmds, halt=halt, sink=sink, poses=poses, view=view)._main()


class SimProcess(object):
    """SimWorker in a child process with the SimWorker GUI interface (send/stop/snapshot/drain_log),
    plus the GPU view process (gpu=False: TinyRenderer only)."""

    def __init__(self, cfg, gpu=True):
        ctx = multiprocessing.get_context("spawn")
        self.cfg, self.snap, self.seq, self.log = cfg, {}, 0, []
        self.cmds, self.out_q, self.halt = ctx.Queue(), ctx.Queue(maxsize=3), ctx.Event()
        self.view = view3d.ViewProcess(cfg) if gpu else None
        self.proc = ctx.Process(target=_child, name="sim_worker", args=(
            cfg, self.cmds, self.out_q, self.halt, self.view and self.view.poses, self.view and self.view.state))
        self.proc.daemon = True

    def start(self):
        self.proc.start()
        if self.view:
            self.view.proc.start()
        return self

    def send(self, cmd, arg=None):
        if cmd != "quality":  # graphics preset: GPU view only
            self.cmds.put((cmd, arg))
        if self.view and cmd in VIEW_CMDS + ("quality",):
            self.view.cmds.put((cmd, arg))

    def stop(self):
        self.halt.set()  # seen by the adapter at its next physics step
        self.send("stop")

    def snapshot(self):
        while True:
            try:
                self.seq, upd, lines = self.out_q.get_nowait()
            except queue.Empty:
                break
            if "view3d" in upd:
                upd["renderer"] = CPU_VIEW
            self.snap.update(upd)
            self.log += lines
        if self.view:
            img, reason = self.view.frames.take(), self.view.ended()
            if img is not None:
                self.snap.update(view3d=img, renderer=GPU_VIEW)
            if reason:
                self.view = None  # SimWorker sees the state OFF and draws the view itself
                self.log.append("%s  3D view: %s not available (%s), using %s"
                                % (time.strftime("%H:%M:%S"), GPU_VIEW, reason, CPU_VIEW))
        if not self.proc.is_alive() and not getattr(self, "_ended", False):
            self._ended = True
            self.log.append("%s  ERROR: simulator process ended (see the terminal; start it from the repo folder: python simulate_3d.py --app)"
                            % time.strftime("%H:%M:%S"))
            if self.snap.get("status") is not None:
                self.snap["status"] = dict(self.snap["status"], error=self.snap["status"].get("error") or "simulator process ended")
        return self.seq, dict(self.snap)

    def drain_log(self):
        out, self.log = self.log, []
        return out

    def close(self, timeout=10.0):
        self.halt.set()
        self.send("quit")
        if self.view:
            self.view.close()
        end = time.monotonic() + timeout
        while self.proc.is_alive() and time.monotonic() < end:
            try:  # the child can only exit once its last snapshots are read
                self.out_q.get(timeout=0.05)
            except queue.Empty:
                pass
        if self.proc.is_alive():
            self.proc.terminate()


# SIM-05B dashboard palette (dark industrial, JetArm green accent)
BG, PANEL, PANEL2, BORDER = "#0f1216", "#171b21", "#1f242c", "#2a313b"
TEXT, MUTED, GREEN, GREEN_D, RED, AMBER = "#e6e9ee", "#8b95a5", "#5fd35a", "#3d9e3a", "#e5484d", "#f5a524"
STATE_COLOR = {"IDLE": MUTED, "STOPPED": AMBER, "FAULT": RED}
VIEW_LABELS = (("perspective", "Perspective"), ("top_down", "Top"), ("front", "Front"), ("side", "Side"))


class App(object):
    """Operator dashboard: 3D workcell (main panel), OpenCV camera, status, statistics, controls, log."""

    def __init__(self, root, worker, period_ms=16):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.root, self.w, self.period = tk, root, worker, period_ms
        self.font = lambda size=10, weight="normal": ("Segoe UI", size, weight)
        root.title("JetArm Sorting Simulator - SIMULATION ONLY")
        root.configure(bg=BG)
        root.minsize(1160, 680)
        st = ttk.Style(root)
        st.theme_use("clam")
        st.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2, foreground=TEXT, arrowcolor=TEXT,
                     bordercolor=BORDER, lightcolor=PANEL2, darkcolor=PANEL2, padding=4)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", TEXT)],
               selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", TEXT)])
        root.option_add("*TCombobox*Listbox.background", PANEL2)
        root.option_add("*TCombobox*Listbox.foreground", TEXT)
        root.option_add("*TCombobox*Listbox.selectBackground", GREEN_D)
        st.configure("Horizontal.TScale", background=PANEL, troughcolor=PANEL2, bordercolor=BORDER,
                     lightcolor=GREEN, darkcolor=GREEN_D)
        root.columnconfigure(0, weight=5)
        root.columnconfigure(1, weight=4, minsize=480)
        root.rowconfigure(1, weight=1)

        # header: product, SIMULATION identity, controller state
        hdr = tk.Frame(root, bg=PANEL, highlightthickness=0)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(hdr, text="JETARM", bg=PANEL, fg=GREEN, font=self.font(15, "bold")).pack(side="left", padx=(16, 4), pady=8)
        tk.Label(hdr, text="Sorting Simulator", bg=PANEL, fg=TEXT, font=self.font(13)).pack(side="left")
        tk.Label(hdr, text=" SIMULATION ", bg=AMBER, fg="#111", font=self.font(10, "bold")).pack(side="left", padx=(18, 8))
        self.pill = tk.Label(hdr, text="  STARTING  ", bg=PANEL2, fg=MUTED, font=self.font(10, "bold"))
        self.pill.pack(side="right", padx=16)
        self.count = {}
        for text, col in (("Rejected", AMBER), ("Failed", RED), ("Success", GREEN)):  # packed right to left
            self.count[text] = tk.Label(hdr, text="0", bg=PANEL, fg=col, font=self.font(15, "bold"))
            self.count[text].pack(side="right")
            tk.Label(hdr, text=text, bg=PANEL, fg=MUTED, font=self.font(9)).pack(side="right", padx=(18, 6))
        tk.Label(hdr, text="APPROXIMATE_MODEL  \u00b7  no hardware connected  \u00b7  results are not physical evidence",
                 bg=PANEL, fg=MUTED, font=self.font(9), anchor="w").pack(side="left", fill="x", expand=True)

        # main: 3D workcell
        c3d, body3d = self._card(root, "3D Workcell")
        c3d.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(10, 6))
        seg = tk.Frame(c3d.head, bg=PANEL)
        seg.pack(side="right")
        self.view_btn = {}
        for key, text in VIEW_LABELS:
            b = tk.Label(seg, text=text, bg=PANEL2, fg=MUTED, font=self.font(9), padx=10, pady=3, cursor="hand2")
            b.pack(side="left", padx=1)
            b.bind("<Button-1>", lambda e, k=key: self.set_view(k))
            self.view_btn[key] = b
        self.render_lbl = tk.Label(c3d.head, text="", bg=PANEL, fg=TEXT, font=self.font(9))
        self.render_lbl.pack(side="right", padx=10)
        tk.Label(c3d.head, text="drag: orbit  \u00b7  wheel: zoom", bg=PANEL, fg=MUTED, font=self.font(8),
                 anchor="w").pack(side="left", padx=10, fill="x", expand=True)
        self.img3d = tk.Label(body3d, bg="#121519", cursor="fleur")
        self.img3d.pack(fill="both", expand=True)
        self.img3d.bind("<ButtonPress-1>", self._drag_start)
        self.img3d.bind("<B1-Motion>", self._drag)
        self.img3d.bind("<MouseWheel>", lambda e: self._zoom(0.9 if e.delta > 0 else 1.1))
        self.img3d.bind("<Button-4>", lambda e: self._zoom(0.9))  # X11 wheel
        self.img3d.bind("<Button-5>", lambda e: self._zoom(1.1))
        self.img3d.bind("<Configure>", self._resized)

        # right column: camera, status, statistics
        right = tk.Frame(root, bg=BG)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(10, 6))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        ccam, bodycam = self._card(right, "OpenCV  \u00b7  Virtual Wrist Camera", "LAB  \u00b7  ORB + NCC")
        ccam.grid(row=0, column=0, sticky="nsew")
        self.cam_lbl = tk.Label(ccam.head, text="", bg=PANEL, fg=MUTED, font=self.font(9))
        self.cam_lbl.pack(side="right")
        self.imgcam = tk.Label(bodycam, bg="#121519")
        self.imgcam.pack(fill="both", expand=True)
        cst, bst = self._card(right, "Robot Status")
        cst.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        bst.columnconfigure(1, weight=1)
        bst.columnconfigure(3, weight=1)
        self.fields = {}
        for n, key in enumerate(("Controller", "Robot", "Object", "Destination", "Pick (vision)", "Sorting time",
                                 "Light / speed", "Joints")):  # two key/value pairs per row
            r, c = n // 2, (n % 2) * 2
            tk.Label(bst, text=key, bg=PANEL, fg=MUTED, font=self.font(9), anchor="w").grid(
                row=r, column=c, sticky="w", padx=(0 if c == 0 else 12, 8))
            self.fields[key] = tk.Label(bst, text="-", bg=PANEL, fg=TEXT, font=self.font(9), anchor="w")
            self.fields[key].grid(row=r, column=c + 1, sticky="w")

        # control bar
        bar = tk.Frame(root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 6))
        self.buttons = {}
        for text, icon, cmd, bg, fg in (("Start", "\u25b6", lambda: self.w.send("start"), GREEN, "#0b1a0b"),
                                        ("Stop", "\u25a0", self.w.stop, RED, "white"),
                                        ("Reset", "\u21ba", lambda: self.w.send("reset"), PANEL2, TEXT),
                                        ("Home", "\u2302", lambda: self.w.send("home"), PANEL2, TEXT)):
            self.buttons[text] = self._button(bar, "%s  %s" % (icon, text), cmd, bg, fg)
            self.buttons[text].pack(side="left", padx=(10 if text == "Start" else 4, 0), pady=8)
        tk.Frame(bar, bg=BORDER, width=1).pack(side="left", fill="y", padx=10, pady=8)
        tk.Label(bar, text="Object", bg=PANEL, fg=MUTED, font=self.font(9)).pack(side="left")
        self.obj = tk.StringVar(value="unknown block")
        self.objbox = ttk.Combobox(bar, textvariable=self.obj, values=self._object_names() + ["unknown block"],
                                   width=14, state="readonly", font=self.font(9))
        self.objbox.pack(side="left", padx=6)
        self.buttons["Add"] = self._button(bar, "+  Add", self.add, PANEL2, TEXT)
        self.buttons["Add"].pack(side="left")
        tk.Frame(bar, bg=BORDER, width=1).pack(side="left", fill="y", padx=10, pady=8)
        tk.Label(bar, text="Lighting", bg=PANEL, fg=MUTED, font=self.font(9)).pack(side="left")
        self.light = tk.StringVar(value="normal")
        lb = ttk.Combobox(bar, textvariable=self.light, values=list(cvn.LIGHTINGS), width=8, state="readonly",
                          font=self.font(9))
        lb.pack(side="left", padx=6)
        lb.bind("<<ComboboxSelected>>", lambda e: self.w.send("light", self.light.get()))
        tk.Label(bar, text="Speed", bg=PANEL, fg=MUTED, font=self.font(9)).pack(side="left", padx=(10, 0))
        self.speed = tk.DoubleVar(value=1.0)
        ttk.Scale(bar, from_=0.25, to=4.0, variable=self.speed, length=100, style="Horizontal.TScale",
                  command=lambda v: self.w.send("speed", round(float(v), 2))).pack(side="left", padx=6)
        self.speed_lbl = tk.Label(bar, text="1.00x", bg=PANEL, fg=TEXT, font=self.font(9, "bold"), width=5)
        self.speed_lbl.pack(side="left")
        tk.Label(bar, text="Graphics", bg=PANEL, fg=MUTED, font=self.font(9)).pack(side="left", padx=(10, 0))
        self.quality = tk.StringVar(value="Balanced")
        self.qbox = ttk.Combobox(bar, textvariable=self.quality, values=list(view3d.QUALITY), width=9, state="readonly",
                                 font=self.font(9))
        self.qbox.pack(side="left", padx=6)
        self.qbox.bind("<<ComboboxSelected>>", lambda e: self.w.send("quality", self.quality.get()))

        # bottom: activity log + per-class statistics (3 colours | 4 waste categories)
        bottom = tk.Frame(root, bg=BG)
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        bottom.columnconfigure(0, weight=1)
        clog, blog = self._card(bottom, "Activity Log")
        clog.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.log = tk.Text(blog, height=5, width=40, bg="#121519", fg="#c9d1d9", font=("Consolas", 9), relief="flat",
                           insertbackground=TEXT, highlightthickness=0, padx=8, pady=4)
        self.log.pack(fill="both", expand=True)
        for tag, col in (("ok", GREEN), ("bad", RED), ("warn", AMBER)):
            self.log.tag_configure(tag, foreground=col)
        cstat, bstat = self._card(bottom, "Sorted per Class", "ok / fail")
        cstat.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        zone_rgb = {z["class_id"]: z["rgba"] for z in self.w.cfg["map"]["zones"]}
        self.stat_rows = {}
        for n, k in enumerate(CLASSES):
            col = 0 if k.startswith("color_") else 4  # colours left, waste categories right
            r = n if col == 0 else n - 3
            rgb = zone_rgb.get(k, [0.5, 0.5, 0.5])
            tk.Label(bstat, bg="#%02x%02x%02x" % tuple(int(255 * c) for c in rgb[:3]), width=2,
                     font=self.font(6)).grid(row=r, column=col, padx=(0 if col == 0 else 18, 6), pady=1)
            tk.Label(bstat, text=k.replace("_", " "), bg=PANEL, fg=TEXT, font=self.font(9), anchor="w").grid(
                row=r, column=col + 1, sticky="w")
            ok = tk.Label(bstat, text="0", bg=PANEL, fg=GREEN, font=self.font(9, "bold"), width=3)
            bad = tk.Label(bstat, text="0", bg=PANEL, fg=MUTED, font=self.font(9, "bold"), width=3)
            ok.grid(row=r, column=col + 2)
            bad.grid(row=r, column=col + 3)
            self.stat_rows[k] = (ok, bad)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.photos, self.seq, self.drag, self.pending_orbit, self.pending_zoom = {}, -1, None, [0.0, 0.0], 1.0
        self._size_job, self.view, self._next = None, "perspective", 0.0
        self.shown, self.times3d = {}, collections.deque()  # image + panel size on screen; 3D display times
        self.cam_times = collections.deque(maxlen=4)  # capture times of the last camera images
        self.set_view("perspective", send=False)
        root.after(self.period, self.loop)

    # ------------------------------------------------------------ widgets
    def _card(self, parent, title, hint=None):
        tk = self.tk
        card = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.head = tk.Frame(card, bg=PANEL)
        card.head.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(card.head, text=title, bg=PANEL, fg=TEXT, font=self.font(10, "bold")).pack(side="left")
        if hint:
            tk.Label(card.head, text=hint, bg=PANEL, fg=MUTED, font=self.font(8)).pack(side="left", padx=10)
        body = tk.Frame(card, bg=PANEL)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        return card, body

    def _button(self, parent, text, cmd, bg, fg):
        return self.tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, activebackground=GREEN_D,
                              activeforeground="white", relief="flat", bd=0, padx=11, pady=5,
                              font=self.font(10, "bold"), cursor="hand2")

    def _object_names(self):
        import json
        from simulation import model
        with open(model._abs(self.w.cfg["waste_config"]), encoding="utf-8") as f:
            cards = [c["item_id"] for c in json.load(f)["classes"]]
        return [c["class_id"] for c in self.w.cfg["objects"]["colors"]] + cards

    # ------------------------------------------------------------ actions
    def add(self):
        name = self.obj.get()
        self.w.send("add", None if name == "unknown block" else name)

    def set_view(self, key, send=True):
        self.view = key
        for k, b in self.view_btn.items():
            b.configure(bg=GREEN_D if k == key else PANEL2, fg="white" if k == key else MUTED)
        if send:
            self.w.send("view", key)

    def _drag_start(self, e):
        self.drag = (e.x, e.y)

    def _drag(self, e):
        if self.drag:
            self.pending_orbit[0] -= (e.x - self.drag[0]) * 0.4
            self.pending_orbit[1] -= (e.y - self.drag[1]) * 0.3
            self.drag = (e.x, e.y)

    def _zoom(self, f):
        self.pending_zoom *= f

    def _resized(self, e):
        if self._size_job:
            self.root.after_cancel(self._size_job)
        self._size_job = self.root.after(300, lambda: self.w.send("size3d", (e.width - 4, e.height - 4)))

    def _show(self, label, key, img):
        """Fit the image into the panel (keeps aspect; follows window resizing). True if it is a new image."""
        panel, old = (label.winfo_width(), label.winfo_height()), self.shown.get(key, (None, None))
        if old[0] is img and old[1] == panel:
            return False
        self.shown[key] = (img, panel)
        h, w = img.shape[:2]
        s = min(max(label.winfo_width() - 4, 160) / float(w), max(label.winfo_height() - 4, 120) / float(h))
        if abs(s - 1) > 0.01:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        self.photos[key] = self.tk.PhotoImage(data=ppm(img, max_w=img.shape[1]), format="PPM")
        label.configure(image=self.photos[key])
        label.update_idletasks()  # draw it now: every counted frame has really been painted
        return old[0] is not img

    def loop(self):
        """GUI tick every period, or as soon as the view process has a new frame."""
        view = getattr(self.w, "view", None)
        ready = isinstance(view, view3d.ViewProcess) and view.frames.waiting()
        if not ready and time.perf_counter() < self._next:
            self.root.after(2, self.loop)
            return
        self._tick()
        self.root.after(1, self.loop)

    def _tick(self):
        t0 = time.perf_counter()
        if self.pending_orbit != [0.0, 0.0]:  # coalesced mouse input: one command per GUI tick
            self.w.send("orbit", tuple(self.pending_orbit))
            self.pending_orbit = [0.0, 0.0]
        if self.pending_zoom != 1.0:
            self.w.send("zoom", self.pending_zoom)
            self.pending_zoom = 1.0
        self._next = t0 + self.period / 1000.0
        seq, snap = self.w.snapshot()
        if seq != self.seq and "status" in snap:
            self.seq = seq  # before the images: painting those takes time, and Stop must show at once
            self._status(snap["status"])
            for k, v in snap["stats"].items():
                ok, bad = self.stat_rows[k]
                ok.configure(text=str(v["ok"]))
                bad.configure(text=str(v["failed"]), fg=RED if v["failed"] else MUTED)
        if "view3d" in snap and self._show(self.img3d, "3d", snap["view3d"]):
            self.times3d.append(time.perf_counter())
        if "cam" in snap:
            self._show(self.imgcam, "cam", snap["cam"])
            self._cam_state(snap["cam_t"], snap["status"]["robot"].startswith("moving"))
        if self.w.view is None and str(self.qbox.cget("state")) != "disabled":
            self.qbox.configure(state="disabled")  # TinyRenderer has no presets
        while self.times3d and t0 - self.times3d[0] > 1.0:
            self.times3d.popleft()
        if self.shown.get("3d"):  # images really shown in the last second; a still scene is not redrawn
            self.render_lbl.configure(text="%s  \u00b7  %s" % (
                snap.get("renderer", CPU_VIEW), "%d FPS" % len(self.times3d) if self.times3d else "still"))
        if getattr(self.w, "_ended", False) and not snap.get("status"):
            self.pill.configure(text="  SIMULATOR ERROR  ", bg=RED, fg="white")
        self.speed_lbl.configure(text="%.2fx" % self.speed.get())
        for line in self.w.drain_log():
            tag = ("bad" if any(t in line for t in ("failed", "FAULT", "ERROR", "refused")) else
                   "ok" if ": ok" in line or "ready" in line else "warn" if "rejected" in line or "Stop" in line else "")
            self.log.insert("end", line + "\n", tag)
            self.log.see("end")

    def _cam_state(self, t, moving):
        ts = self.cam_times
        if not ts or ts[-1] != t:
            if ts and t - ts[-1] > 3.0:  # a pause is not a frame interval
                ts.clear()
            ts.append(t)
        text = cam_text(time.monotonic() - t, moving, (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0)
        if text != self.cam_lbl.cget("text"):
            self.cam_lbl.configure(text=text, fg=GREEN if text.startswith("LIVE") else AMBER)

    def _status(self, s):
        state = s["controller"].split(" ")[0]
        self.pill.configure(text="  %s  " % state, bg=STATE_COLOR.get(state, GREEN),
                            fg="#111" if state in ("STOPPED",) or state not in STATE_COLOR else "white")
        f = self.fields
        f["Controller"].configure(text=s["controller"], fg=STATE_COLOR.get(state, GREEN) if state != "IDLE" else TEXT)
        f["Robot"].configure(text=s["robot"], fg=GREEN if s["robot"].startswith("moving") else TEXT)
        f["Object"].configure(text=s["object"])
        f["Destination"].configure(text=s["target_zone"])
        f["Pick (vision)"].configure(text=s["pick_xy"])
        f["Sorting time"].configure(text="%.1f s" % s["duration_s"])
        f["Light / speed"].configure(text="%s  \u00b7  %.2fx" % (s["light"], s["speed"]))
        f["Joints"].configure(text=" ".join("%+.2f" % v for v in s["joints"]))
        if s["error"]:
            f["Robot"].configure(text="ERROR %s" % s["error"], fg=RED)
        for key, n in (("Success", s["ok"]), ("Failed", s["failed"]), ("Rejected", s["rejected"])):
            self.count[key].configure(text=str(n))

    def close(self):
        self.w.close()
        self.root.destroy()


def main(cfg):
    import tkinter as tk
    view3d.fast_timer()
    worker = SimProcess(cfg).start()
    root = tk.Tk()
    root.geometry("%dx%d+0+0" % (min(1440, root.winfo_screenwidth()), min(900, root.winfo_screenheight() - 80)))  # laptop screens
    App(root, worker)
    root.mainloop()
    return 0
