"""Operator GUI (Step 11): Tkinter + OpenCV, dry-run only. For local use / NoMachine on Jetson.

  python sorting_gui.py [--source 0] [--calibration config/calibration_sim.json] [--workspace ws.json]

Opens in IDLE: nothing runs until Start. Uses the existing guarded SortingController with the
MockRobotAdapter; hardware mode is disabled until SDK, calibration and safety are verified
(Step 09/10). GUI Stop is a software stop, NOT an emergency stop. No Pillow needed (PPM -> Tk).
"""
import argparse
import csv
import sys
import time

import cv2

from live_vision import overlay
from robot.mock_adapter import MockRobotAdapter
from sorting.controller import SortingController
from vision.calibration import load_config, to_target
from vision.color_detector import load_profile
from vision.live import FrameSource, Stabilizer, open_capture, process
from vision.workspace import load_workspace, workspace_mask
from waste_recognition import build_matcher

CLASSES = ("color_red", "color_green", "color_blue", "food_waste", "residual_waste",
           "hazardous_waste", "recyclable_waste")
CSV_FIELDS = ("run_id", "trial_id", "frame_id", "class_id", "item_id", "zone_id", "pick_pose_m",
              "place_pose_m", "mode", "simulation", "adapter_status", "verified", "duration_s",
              "calibration_id", "error_stage")
HARDWARE_DISABLED = "HARDWARE DISABLED: SDK, calibration and safety not verified (Step 09/10)"


class SortingSession(object):
    """Camera + vision + controller loop without any GUI (testable headless)."""

    def __init__(self, cap, kind, profile, matcher, zones_map, calibration, ws=None, min_hits=3):
        self.src = FrameSource(cap, kind)
        self.profile, self.matcher, self.zones_map, self.ws = profile, matcher, zones_map, ws
        self.cal = calibration
        self.stab = Stabilizer(min_hits)
        self.ctl = SortingController(MockRobotAdapter(), calibration)  # dry-run only
        self.mask, self.cam_state, self.frame, self.dets = None, "INIT", None, []
        self.fps, self._last = 0.0, time.monotonic()
        self._seen = 0

    def tick(self):
        """Read one frame, detect, feed the controller. Returns the annotated frame or None."""
        state, frame, ts, fid = self.src.read()
        self.cam_state = state
        if state == "OK" and self.ws is not None and self.mask is None:
            self.mask = workspace_mask(self.ws, frame.shape)
        self.dets, _ = process(frame, state, ts, fid, self.profile, self.mask, self.stab,
                               self.matcher, self.zones_map)
        self.ctl.step(state, self.dets, fid)
        now = time.monotonic()
        inst = 1.0 / max(now - self._last, 1e-6)
        self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
        self._last = now
        if frame is None:
            return None
        self.frame = overlay(frame, self.dets, self.profile, self.ws, state, self.fps)
        return self.frame

    def objects(self):
        """Per detection: class, pixel center, plane pose (synthetic/unverified unless hardware)."""
        out = []
        for d in self.dets:
            t = to_target(d, self.cal)
            out.append({"class_id": d["class_id"], "item_id": d.get("item_id"), "stable": d["stable"],
                        "center_px": [int(v) for v in d["center_px"]], "pose_m": t["pose_m"],
                        "reject": t["reject_reason"]})
        return out

    def results(self):
        return [e for e in self.ctl.events if e["event"] == "result"]

    def counters(self):
        c = {k: {"simulated": 0, "verified": 0} for k in CLASSES}
        for r in self.results():
            if r["adapter_status"] == "ok" and r["class_id"] in c:
                c[r["class_id"]]["verified" if r["verified"] else "simulated"] += 1
        return c

    def new_events(self):
        ev = self.ctl.events[self._seen:]
        self._seen = len(self.ctl.events)
        return ev

    def export_csv(self, path):
        rows = self.results()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return len(rows)

    def close(self):
        self.src.release()
        self.ctl.close()


def ppm(img_bgr, max_w=640):
    """BGR frame -> PPM bytes for tk.PhotoImage (no Pillow)."""
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, int(h * max_w / float(w))), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]
    return b"P6 %d %d 255 " % (w, h) + cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).tobytes()


class App(object):
    def __init__(self, root, session, period_ms=30):
        import tkinter as tk
        from tkinter import filedialog, ttk
        self.tk, self.filedialog = tk, filedialog
        self.root, self.s, self.period = root, session, period_ms
        root.title("JetArm Object Sorting - DRY-RUN")
        left, right = ttk.Frame(root), ttk.Frame(root)
        left.grid(row=0, column=0, sticky="n", padx=4, pady=4)
        right.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        tk.Label(left, text="MODE: DRY-RUN (SIMULATION, mock adapter)", bg="#ffd54f",
                 font=("TkDefaultFont", 11, "bold")).pack(fill="x")
        tk.Label(left, text=HARDWARE_DISABLED, fg="#b00020").pack(fill="x")
        self.view = tk.Label(left)
        self.view.pack()
        bar = ttk.Frame(left)
        bar.pack(fill="x", pady=2)
        for text, cmd in (("Start", self.start), ("Stop", self.stop), ("Reset", self.reset),
                          ("Export CSV", self.export)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)
        ttk.Button(bar, text="Hardware", state="disabled").pack(side="left", padx=2)
        self.status = tk.StringVar()
        tk.Label(right, textvariable=self.status, justify="left", anchor="w",
                 font=("TkFixedFont", 9)).pack(fill="x")
        zf = ttk.LabelFrame(right, text="Drop zones (operator confirms empty)")
        zf.pack(fill="x", pady=2)
        self.zone_vars, self.zone_boxes = {}, {}
        for z in self.s.ctl.occupancy:
            v = tk.BooleanVar(value=False)
            b = ttk.Checkbutton(zf, text=z, variable=v, command=lambda z=z, v=v: self.set_zone(z, v))
            b.pack(anchor="w")
            self.zone_vars[z], self.zone_boxes[z] = v, b
        self.counts = tk.StringVar()
        tk.Label(right, textvariable=self.counts, justify="left", anchor="w",
                 font=("TkFixedFont", 9)).pack(fill="x")
        self.log = tk.Text(right, width=60, height=14, font=("TkFixedFont", 8))
        self.log.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.photo, self.last_error = None, None
        self.root.after(self.period, self.loop)

    def write(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_zone(self, zone, var):
        self.s.ctl.set_zone(zone, "free" if var.get() else "unknown")

    def start(self):
        if self.s.ctl.start() is not True:
            self.write("Start refused (state %s, reason %s): Reset first" % (self.s.ctl.state, self.s.ctl.reason))

    def stop(self):
        self.s.ctl.stop()

    def reset(self):
        self.s.ctl.reset()

    def export(self):
        path = self.filedialog.asksaveasfilename(defaultextension=".csv", initialfile="sort_results.csv")
        if path:
            self.write("exported %d results -> %s" % (self.s.export_csv(path), path))

    def loop(self):
        try:
            frame = self.s.tick()
        except Exception as e:  # show the error, keep the controller blocked
            self.s.ctl.stop("gui_error")
            if str(e) != self.last_error:  # do not flood the log with a repeating error
                self.write("ERROR: %s" % e)
                self.last_error = str(e)
            frame = None
        if frame is not None:
            self.photo = self.tk.PhotoImage(data=ppm(frame), format="PPM")
            self.view.configure(image=self.photo)
        c = self.s.ctl
        lines = ["camera: %s   fps: %.1f" % (self.s.cam_state, self.s.fps),
                 "controller: %s%s" % (c.state, "  (%s)" % c.reason if c.reason else ""),
                 "calibration: %s (%s)" % (c.cal.get("calibration_id"), c.cal.get("mode")),
                 "objects (center px -> plane m, synthetic unless hardware-calibrated):"]
        for o in self.s.objects():
            lines.append("  %-16s %s%s -> %s %s" % (o["class_id"], o["center_px"], "*" if o["stable"] else "",
                                                     o["pose_m"], o["reject"] or ""))
        self.status.set("\n".join(lines))
        for z, st in c.occupancy.items():  # checkbox = controller occupancy (placement consumes "free")
            if self.zone_vars[z].get() != (st == "free"):
                self.zone_vars[z].set(st == "free")
            self.zone_boxes[z].configure(text="%s [%s]" % (z, st))
        cnt = self.s.counters()
        self.counts.set("sorted         simulated  verified\n" + "\n".join(
            "%-16s %6d %9d" % (k, v["simulated"], v["verified"]) for k, v in cnt.items()))
        for e in self.s.new_events():
            if e["event"] != "state" or e.get("reason"):
                self.write(" ".join("%s=%s" % (k, e[k]) for k in ("event", "state", "reason", "class_id",
                                                                  "zone_id", "adapter_status") if e.get(k)))
        self.root.after(self.period, self.loop)

    def close(self):
        self.s.ctl.stop("gui_closed")
        self.s.close()
        self.root.destroy()


def build_session(args):
    profile = load_profile(args.colors)
    ws = load_workspace(args.workspace) if args.workspace else None
    matcher, wcfg = build_matcher(args.waste_config, args.sheet)
    cap, kind = open_capture(args.source)
    return SortingSession(cap, kind, profile, matcher, wcfg["drop_zones"], load_config(args.calibration), ws)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index, image, folder or video")
    ap.add_argument("--colors", default="config/colors.json")
    ap.add_argument("--workspace")
    ap.add_argument("--calibration", default="config/calibration_sim.json")
    ap.add_argument("--waste-config", default="config/waste_items.json")
    ap.add_argument("--sheet", help="Waste Card reference sheet (default from waste config)")
    args = ap.parse_args(argv)
    import tkinter as tk
    root = tk.Tk()
    App(root, build_session(args))
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
