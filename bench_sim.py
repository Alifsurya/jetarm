"""Reproducible benchmark of the 3D simulator (laptop only, SIMULATION ONLY, no window).

  python bench_sim.py --label before                  # idle, sort, orbit: 3 x (10 s warm-up + 60 s) each
  python bench_sim.py --label after --renderer gpu --scenario orbit --orbit-ms 16
  python bench_sim.py --compare output/bench/before_orbit.json output/bench/after_orbit.json

--renderer tiny: the GUI's SimWorker in this process, counting the images it publishes. --renderer gpu:
the GUI's real process set-up (SimProcess + OpenGL view), counting the images received here; use
--orbit-ms 16, a frame is only drawn after a change. Tk display cost is not included. Results: <out>/<label>_<scenario>.json (an existing file is never overwritten).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

SCENARIOS = ("idle", "sort", "orbit")
ORBIT_DEG_S = 30.0


def frame_stats(ms):
    """Frame intervals in ms -> percentiles and 1% low FPS (mean of the slowest 1%, at least one frame)."""
    if not len(ms):
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "low1_fps": None}
    ms = np.sort(np.asarray(ms, np.float64))
    p50, p95, p99 = (round(float(v), 1) for v in np.percentile(ms, (50, 95, 99)))
    slow = ms[-max(1, len(ms) // 100):]
    return {"p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "low1_fps": round(1000.0 / float(slow.mean()), 2)}


def hold(send, scenario, args, seconds, poll=None):
    """Wait; in the orbit scenario turn at constant angular speed, whatever the sleep granularity."""
    last = time.perf_counter()
    end = last + seconds
    while time.perf_counter() < end:
        time.sleep(0.001 if poll else args.orbit_ms / 1000.0 if scenario == "orbit" else 0.05)
        if poll:
            poll()
        now = time.perf_counter()
        if scenario == "orbit" and now - last >= args.orbit_ms / 1000.0:
            send("orbit", (ORBIT_DEG_S * (now - last), 0.0))
            last = now


def run_gpu(scenario, args):
    from simulation import model, view3d
    from simulation.app import GPU_VIEW, SimProcess
    view3d.fast_timer()
    frames, cams, seen, log = [], [], {}, []
    w = SimProcess(model.load_config())

    def poll():
        t, snap = time.perf_counter(), w.snapshot()[1]
        log.extend(w.drain_log())
        st = snap.get("status")
        if st and snap.get("view3d") is not seen.get("view3d"):
            frames.append((t, st["object"] if st["robot"].startswith("moving") else None, st["motion_s"]))
        if snap.get("cam") is not seen.get("cam"):
            cams.append(t)
        seen.update(snap)

    if args.scene or args.light != "normal" or args.speed != 1.0:
        raise ValueError("--renderer gpu measures scene 0, normal light, speed 1.0 only")
    w.start()
    w.send("size3d", args.size)
    try:
        t = time.perf_counter()
        while seen.get("renderer") != GPU_VIEW:
            poll()
            if time.perf_counter() - t > 180 or w.view is None or not w.proc.is_alive():
                raise RuntimeError("no GPU view: %s" % log[-3:])
            time.sleep(0.01)
        hold(w.send, scenario, args, args.warmup, poll)
        t0 = time.perf_counter()
        if scenario == "sort":
            w.send("start")
        hold(w.send, scenario, args, args.seconds, poll)
        t1 = time.perf_counter()
        status = seen["status"]
        if w.view is None or status["error"]:
            raise RuntimeError("fell back or failed during the run: %s" % log[-3:])
    finally:
        w.close(30)
    return summary(scenario, frames, cams, t0, t1, status, {})


def run_tiny(scenario, args):
    from simulation import model
    from simulation.app import SimWorker
    frames, cams, renders, cam_renders, steps = [], [], [], [], [0]

    def sink(seq, upd, log):  # called for every publish, like the GUI's child process
        t = time.perf_counter()
        if "view3d" in upd:
            st = upd["status"]
            frames.append((t, st["object"] if st["robot"].startswith("moving") else None, steps[0] / 240.0 / args.speed))
        if "cam" in upd:
            cams.append(t)

    def timed(fn, out):
        def call(*a, **k):
            t = time.perf_counter()
            res = fn(*a, **k)
            out.append((t, (time.perf_counter() - t) * 1000))
            return res
        return call

    w = SimWorker(model.load_config(), scene=args.scene, sink=sink)
    w.light, w.speed, w.size3d = args.light, args.speed, tuple(args.size)
    w.start()
    try:
        if not w.ready.wait(180) or w.error:
            raise RuntimeError("simulator did not start: %s" % w.error)
        sim, step = w.sim, w.sim.step

        def counted_step(n=1):
            steps[0] += n
            step(n)
        sim.step = counted_step
        sim.render, sim.jetarm_camera = timed(sim.render, renders), timed(sim.jetarm_camera, cam_renders)

        hold(w.send, scenario, args, args.warmup)
        t0, cpu0 = time.perf_counter(), time.process_time()
        if scenario == "sort":
            w.send("start")
        hold(w.send, scenario, args, args.seconds)
        t1, cpu1 = time.perf_counter(), time.process_time()
        status = w.snapshot()[1]["status"]
        scored = list(getattr(w.ss, "scored", []))
        if w.error:
            raise RuntimeError("simulator error: %s" % w.error)
    finally:
        w.close(30)
    if w.thread.is_alive():
        raise RuntimeError("simulator thread did not stop; the next run would be disturbed")

    mean_ms = lambda rows: round(float(np.mean([r[1] for r in rows if t0 <= r[0] <= t1] or [np.nan])), 1)
    extra = {"cpu_core_pct": round(100 * (cpu1 - cpu0) / (t1 - t0), 1)}
    for key, rows in (("render_ms", renders), ("cam_render_ms", cam_renders)):
        extra[key] = None if np.isnan(mean_ms(rows)) else mean_ms(rows)
    if scenario == "sort":
        extra["correct_zone"] = sum(s["correct"] for s in scored)
    return summary(scenario, frames, cams, t0, t1, status, extra)


def summary(scenario, frames, cams, t0, t1, status, extra):
    """frames: (time, object being moved or None, motion time in s that should have passed)."""
    dt = t1 - t0
    fr = [f for f in frames if t0 <= f[0] <= t1]
    pairs = list(zip(fr, fr[1:]))
    moving = [(a, b) for a, b in pairs if a[1] is not None and a[1] == b[1]]  # both images within one pick and place
    move_s = sum(b[0] - a[0] for a, b in moving)
    out = {"view_fps": round(len(fr) / dt, 2),
           "motion_fps": round(len(moving) / move_s, 2) if moving else None,
           "cam_fps": round(sum(t0 <= t <= t1 for t in cams) / dt, 2),
           "physics_ratio": round(sum(b[2] - a[2] for a, b in moving) / move_s, 3) if moving else None}
    # frame times: while sorting only the images in motion (scans and the idle time after it are not frame rate)
    out.update(frame_stats([(b[0] - a[0]) * 1000 for a, b in (moving if scenario == "sort" else pairs)]))
    if scenario == "sort":
        out.update(sorted_ok=status["ok"], failed=status["failed"],
                   controller=status["controller"])  # STOPPED (no_valid_objects_left) = finished in the window
    out.update(extra)
    return out


def environment():
    import cv2
    root = os.path.dirname(os.path.abspath(__file__))

    def git(*a):
        try:
            return subprocess.check_output(("git",) + a, cwd=root).decode().rstrip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "changed_files": (git("status", "--porcelain") or "").splitlines(),
            "host": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                     "os": platform.platform(), "cpu": platform.processor()}}


def compare(a, b):
    """Before/after table; refuses results of different workloads."""
    docs = []
    for path in (a, b):
        with open(path, encoding="utf-8") as f:
            docs.append(json.load(f))
    if docs[0]["workload"] != docs[1]["workload"]:
        print("not comparable, workloads differ:\n  %s\n  %s" % (docs[0]["workload"], docs[1]["workload"]))
        return 1
    if docs[0]["environment"]["host"] != docs[1]["environment"]["host"]:
        print("WARNING: different machine or package versions")
    print("renderer: %s -> %s" % tuple(d.get("renderer", "tiny") for d in docs))
    print("%-14s %10s %10s %9s" % (docs[0]["workload"]["scenario"], "before", "after", "change"))
    for key, x in docs[0]["mean"].items():
        y = docs[1]["mean"].get(key)
        pct = "%+.1f%%" % (100.0 * (y - x) / x) if x and y is not None else "-"
        print("%-14s %10s %10s %9s" % (key, x, y, pct))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--label", help="name of this measurement, e.g. before")
    ap.add_argument("--scenario", choices=SCENARIOS + ("all",), default="all")
    ap.add_argument("--renderer", choices=("tiny", "gpu"), default="tiny")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--light", default="normal")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--size", type=int, nargs=2, default=[800, 500], metavar=("W", "H"))
    ap.add_argument("--orbit-ms", type=float, default=100.0, help="interval of the orbit commands")
    ap.add_argument("--out", default=os.path.join("output", "bench"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.label or args.reps < 1:
        ap.error("--label and --reps >= 1 are required for a measurement")
    todo = [(s, os.path.join(args.out, "%s_%s.json" % (args.label, s)))
            for s in (SCENARIOS if args.scenario == "all" else (args.scenario,))]
    for _, path in todo:
        if os.path.exists(path):
            ap.error("%s exists; use another --label" % path)
    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    env = environment()
    for scenario, path in todo:
        workload = {k: getattr(args, k) for k in ("reps", "warmup", "seconds", "scene", "light", "speed", "size", "orbit_ms")}
        workload["scenario"] = scenario
        runs = []
        for i in range(args.reps):
            runs.append((run_gpu if args.renderer == "gpu" else run_tiny)(scenario, args))
            print("%s %d/%d %s" % (scenario, i + 1, args.reps, json.dumps(runs[-1])), flush=True)
        mean = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]
                if all(isinstance(r[k], (int, float)) for r in runs)}
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"simulation_only": True, "label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "renderer": args.renderer, "environment": env, "workload": workload, "mean": mean, "runs": runs}, f, indent=1)
        print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
