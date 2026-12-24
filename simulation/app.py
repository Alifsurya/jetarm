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
Stop sets the adapter halt flag immediately (motion stops within one physics step) and then stops
the controller; a stop during a cycle records it as failed and latches FAULT until Reset.
"""
import collections
import multiprocessing
import queue
import threading
import time

import cv2

from sorting_gui import CLASSES, ppm  # reused from the physical GUI (Step 11), which stays unchanged
from simulation import camera_vision as cvn

VIEWS_3D = ("perspective", "top_down", "front", "side")


class SimWorker(object):
    """Simulator + vision + controller in one thread; thread-safe command/snapshot interface."""

    def __init__(self, cfg, out_dir=None, scene=0, cmds=None, halt=None, sink=None):
        """cmds/halt/sink: multiprocessing queue, event and publish callback when run in SimProcess."""
        self.cfg, self.out_dir, self.scene, self.sink = cfg, out_dir, scene, sink
        self.cmds, self.lock = cmds or queue.Queue(), threading.Lock()
        self.log = collections.deque(maxlen=1000)
        self.snap, self.seq = {}, 0
        self.light, self.view, self.speed = "normal", "perspective", 1.0
        self.alive, self.ready, self.error = True, threading.Event(), None
        self.halt = halt or threading.Event()  # set by Stop from the GUI; checked every physics step
        self.duration, self.ev_seen, self.ev0 = 0.0, 0, 0
        self._last3d = 0.0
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
                    frame, dets, rej, res = self.ss.tick(self.light)
                    self.duration += time.monotonic() - t
                    self._publish(cam=cvn.draw(frame, dets, rej, self.ss.vis.ws, self.ss.vis.fps, self.light))
                    if self.ctl.state == "STOPPED" and self.ctl.reason == "no_valid_objects_left":
                        self._say("no valid objects left: add objects and press Start")
                elif time.monotonic() - last_cam > 0.5:  # idle: live feed + vision, no controller step
                    self.sim.step(24)
                    dets, rej, frame = self.ss.vis.step(self.sim.jetarm_camera(self.light))
                    self._publish(cam=cvn.draw(frame, dets, rej, self.ss.vis.ws, self.ss.vis.fps, self.light))
                    last_cam = time.monotonic()
                else:
                    time.sleep(0.03)
        except Exception as e:  # shown in the GUI; the simulation stops
            self.error = repr(e)
            self._say("ERROR: %r" % (e,))
            self.ready.set()
            self._publish()
        finally:
            if self.ss is not None:
                self.sim.close()

    def _commands(self):
        n = 0
        while True:
            try:
                cmd, arg = self.cmds.get_nowait()
            except queue.Empty:
                break
            n += 1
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
            elif cmd == "view":
                self.view = arg
                self._last3d = 0.0
            elif cmd == "speed":
                self.speed = ad.speed = float(arg)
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
        """Adapter hook (worker or the controller's adapter thread, never both at once)."""
        if time.monotonic() - self._last3d > 0.12:
            self._publish()

    def _publish(self, cam=None):
        now = time.monotonic()
        img3d = None
        if now - self._last3d > 0.12:
            img3d = cv2.cvtColor(self.sim.camera(self.view, size=(480, 360)), cv2.COLOR_RGB2BGR)
            self._last3d = now
        ad, ctl = self.ss.adapter, self.ctl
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
            "joints": [round(v, 2) for v in self.sim.joints(self.sim.arm)], "error": self.error}
        upd = dict(status=status, stats=stats)
        if cam is not None:
            upd["cam"] = cam
        if img3d is not None:
            upd["view3d"] = img3d
        with self.lock:
            self.seq += 1
            self.snap.update(upd)
        if self.sink:
            self.sink(self.seq, upd, self.log)


def _child(cfg, cmds, out_q, halt):
    """SimProcess entry: SimWorker in this process; snapshots + log lines go to out_q."""
    pending = []

    def sink(seq, upd, log):
        while log:
            pending.append(log.popleft())
        try:
            out_q.put_nowait((seq, upd, list(pending)))
            del pending[:]
        except queue.Full:  # GUI behind: drop this frame, keep the log lines for the next one
            pass
    SimWorker(cfg, cmds=cmds, halt=halt, sink=sink)._main()


class SimProcess(object):
    """SimWorker in a child process with the SimWorker GUI interface (send/stop/snapshot/drain_log)."""

    def __init__(self, cfg):
        ctx = multiprocessing.get_context("spawn")
        self.cfg, self.snap, self.seq, self.log = cfg, {}, 0, []
        self.cmds, self.out_q, self.halt = ctx.Queue(), ctx.Queue(maxsize=3), ctx.Event()
        self.proc = ctx.Process(target=_child, args=(cfg, self.cmds, self.out_q, self.halt), name="sim_worker")
        self.proc.daemon = True

    def start(self):
        self.proc.start()
        return self

    def send(self, cmd, arg=None):
        self.cmds.put((cmd, arg))

    def stop(self):
        self.halt.set()  # seen by the adapter at its next physics step
        self.send("stop")

    def snapshot(self):
        while True:
            try:
                self.seq, upd, lines = self.out_q.get_nowait()
            except queue.Empty:
                break
            self.snap.update(upd)
            self.log += lines
        if not self.proc.is_alive() and self.snap.get("status") is not None:
            self.snap["status"] = dict(self.snap["status"], error=self.snap["status"].get("error") or "simulator process ended")
        return self.seq, dict(self.snap)

    def drain_log(self):
        out, self.log = self.log, []
        return out

    def close(self, timeout=10.0):
        self.halt.set()
        self.send("quit")
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()


class App(object):
    def __init__(self, root, worker, period_ms=100):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.root, self.w, self.period = tk, root, worker, period_ms
        root.title("JetArm 3D Simulator - SIMULATION ONLY")
        root.configure(bg="#1f2430")
        st = ttk.Style(root)
        st.theme_use("clam")
        st.configure(".", background="#1f2430", foreground="#e6e6e6", fieldbackground="#2b3140")
        st.configure("TLabelframe", background="#1f2430", bordercolor="#3a4152")
        st.configure("TLabelframe.Label", background="#1f2430", foreground="#9ecbff")
        st.configure("TButton", padding=(10, 4), background="#2f6fde", foreground="white")
        st.map("TButton", background=[("active", "#4a86f0")])
        st.configure("Stop.TButton", background="#d93a3a")
        st.map("Stop.TButton", background=[("active", "#f05252")])
        st.map("TCombobox", fieldbackground=[("readonly", "#2b3140")], foreground=[("readonly", "#e6e6e6")],
               selectbackground=[("readonly", "#2b3140")], selectforeground=[("readonly", "#e6e6e6")])
        st.configure("Treeview", background="#2b3140", fieldbackground="#2b3140", foreground="#e6e6e6", rowheight=20)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)
        tk.Label(root, text="SIMULATION MODE  -  PyBullet virtual JetArm, no hardware connection, results are not "
                            "physical evidence", bg="#ffb300", fg="black", font=("Segoe UI", 11, "bold"),
                 pady=4).grid(row=0, column=0, columnspan=2, sticky="ew")
        f3d = ttk.LabelFrame(root, text="3D view (APPROXIMATE_MODEL, official map layout)")
        fcam = ttk.LabelFrame(root, text="Virtual JetArm camera + OpenCV (LAB / ORB+NCC)")
        f3d.grid(row=1, column=0, sticky="nsew", padx=6, pady=4)
        fcam.grid(row=1, column=1, sticky="nsew", padx=6, pady=4)
        self.img3d, self.imgcam = tk.Label(f3d, bg="#11141b"), tk.Label(fcam, bg="#11141b")
        self.img3d.pack(fill="both", expand=True)
        self.imgcam.pack(fill="both", expand=True)
        self.view = tk.StringVar(value="perspective")
        vb = ttk.Frame(f3d)
        vb.pack(fill="x")
        for v in VIEWS_3D:
            ttk.Radiobutton(vb, text=v.replace("_", "-"), value=v, variable=self.view,
                            command=lambda: self.w.send("view", self.view.get())).pack(side="left", padx=4)
        bar = ttk.Frame(root)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6)
        self.buttons = {}
        for text, cmd, style in (("Start", lambda: self.w.send("start"), "TButton"), ("Stop", self.w.stop, "Stop.TButton"),
                                 ("Reset", lambda: self.w.send("reset"), "TButton"),
                                 ("Home", lambda: self.w.send("home"), "TButton")):
            b = ttk.Button(bar, text=text, command=cmd, style=style)
            b.pack(side="left", padx=3, pady=4)
            self.buttons[text] = b
        ttk.Label(bar, text="   Object:").pack(side="left")
        self.obj = tk.StringVar(value="unknown block")
        names = self._object_names()
        self.objbox = ttk.Combobox(bar, textvariable=self.obj, values=names + ["unknown block"], width=20,
                                   state="readonly")
        self.objbox.pack(side="left")
        ttk.Button(bar, text="Add", command=self.add).pack(side="left", padx=3)
        ttk.Label(bar, text="   Lighting:").pack(side="left")
        self.light = tk.StringVar(value="normal")
        lb = ttk.Combobox(bar, textvariable=self.light, values=list(cvn.LIGHTINGS), width=8, state="readonly")
        lb.pack(side="left")
        lb.bind("<<ComboboxSelected>>", lambda e: self.w.send("light", self.light.get()))
        ttk.Label(bar, text="   Speed:").pack(side="left")
        self.speed = tk.DoubleVar(value=1.0)
        ttk.Scale(bar, from_=0.25, to=4.0, variable=self.speed, length=140,
                  command=lambda v: self.w.send("speed", round(float(v), 2))).pack(side="left")
        self.speed_lbl = ttk.Label(bar, text="1.00x", width=6)
        self.speed_lbl.pack(side="left")
        low = ttk.Frame(root)
        low.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=6, pady=4)
        low.columnconfigure(2, weight=1)
        fs = ttk.LabelFrame(low, text="Status")
        fs.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.status = tk.StringVar()
        tk.Label(fs, textvariable=self.status, justify="left", anchor="nw", bg="#1f2430", fg="#e6e6e6",
                 font=("Consolas", 9), width=48).pack(fill="both", expand=True)
        fst = ttk.LabelFrame(low, text="Sorted per class (controller results)")
        fst.grid(row=0, column=1, sticky="nsew", padx=4)
        self.tree = ttk.Treeview(fst, columns=("ok", "failed"), height=7)
        self.tree.heading("#0", text="class")
        self.tree.heading("ok", text="ok")
        self.tree.heading("failed", text="failed")
        self.tree.column("#0", width=140)
        for c in ("ok", "failed"):
            self.tree.column(c, width=55, anchor="center")
        for k in CLASSES:
            self.tree.insert("", "end", iid=k, text=k, values=(0, 0))
        self.tree.pack(fill="both", expand=True)
        fl = ttk.LabelFrame(low, text="Activity log")
        fl.grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        self.log = tk.Text(fl, height=10, bg="#11141b", fg="#cfd8dc", font=("Consolas", 8), relief="flat")
        self.log.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.photos, self.seq = {}, -1
        root.after(self.period, self.loop)

    def _object_names(self):
        import json
        from simulation import model
        with open(model._abs(self.w.cfg["waste_config"]), encoding="utf-8") as f:
            cards = [c["item_id"] for c in json.load(f)["classes"]]
        return [c["class_id"] for c in self.w.cfg["objects"]["colors"]] + cards

    def add(self):
        name = self.obj.get()
        self.w.send("add", None if name == "unknown block" else name)

    def _show(self, label, key, img):
        """Fit the image into the panel (keeps aspect; follows window resizing)."""
        h, w = img.shape[:2]
        s = min(max(label.winfo_width() - 4, 160) / float(w), max(label.winfo_height() - 4, 120) / float(h))
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        self.photos[key] = self.tk.PhotoImage(data=ppm(img, max_w=img.shape[1]), format="PPM")
        label.configure(image=self.photos[key])

    def loop(self):
        seq, snap = self.w.snapshot()
        if seq != self.seq and snap:
            self.seq = seq
            if "view3d" in snap:
                self._show(self.img3d, "3d", snap["view3d"])
            if "cam" in snap:
                self._show(self.imgcam, "cam", snap["cam"])
            s = snap["status"]
            self.status.set("\n".join((
                "mode        SIMULATION (dry_run, sim adapter)",
                "controller  %s" % s["controller"], "robot       %s" % s["robot"],
                "object      %s" % s["object"], "destination %s" % s["target_zone"],
                "pick (vision) %s" % s["pick_xy"],
                "success %d   failed %d   rejected %d" % (s["ok"], s["failed"], s["rejected"]),
                "sorting time %.1f s   camera %.1f FPS" % (s["duration_s"], s["fps"]),
                "lighting %s   speed %.2fx" % (s["light"], s["speed"]), "joints %s" % s["joints"],
                ("ERROR %s" % s["error"]) if s["error"] else "")))
            for k, v in snap["stats"].items():
                self.tree.item(k, values=(v["ok"], v["failed"]))
        self.speed_lbl.configure(text="%.2fx" % self.speed.get())
        for line in self.w.drain_log():
            self.log.insert("end", line + "\n")
            self.log.see("end")
        self.root.after(self.period, self.loop)

    def close(self):
        self.w.close()
        self.root.destroy()


def main(cfg):
    import tkinter as tk
    worker = SimProcess(cfg).start()
    root = tk.Tk()
    root.geometry("1280x860")
    App(root, worker)
    root.mainloop()
    return 0
