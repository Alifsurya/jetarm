"""SIM-01/03: 3D JetArm scene in PyBullet (laptop only; not part of the Jetson program).

  python -m pip install -r requirements-sim.txt
  python simulate_3d.py                        # GUI: joint + gripper demo; keys 1-4 = perspective/front/side/top
  python simulate_3d.py --headless --snapshot output/simulation/views   # 4 PNG views, no window
  python simulate_3d.py --vision               # SIM-03: virtual wrist camera -> OpenCV, live window
  python simulate_3d.py --headless --eval-vision --vision-out output/simulation/vision   # all objects x 4 lights
  python simulate_3d.py --app                  # SIM-05: operator GUI (3D view + camera + controls)
  python simulate_3d.py --sort                 # SIM-04: automatic sorting demo (PyBullet + OpenCV windows)
  python simulate_3d.py --headless --sort --report output/simulation/sort_report.json   # 6 scenes x 4 lights

APPROXIMATE_MODEL robot and SIM_ONLY sizes (see docs/simulation.md). No ROS, no servo, no hardware.
"""
import argparse
import math
import os
import sys
import time

from simulation import model


def demo_targets(cfg, t):
    """Joint demo: sweep around the demo pose; gripper opens/closes every 1.5 s."""
    pose, amp = cfg["robot"]["demo_pose_rad"], cfg["robot"]["demo_amplitude_rad"]
    lim = cfg["robot"]["approx"]["joint_limits_rad"]
    q = [min(max(v + a * math.sin(0.8 * t + i), lo), hi) for i, (v, a, (lo, hi)) in enumerate(zip(pose, amp, lim))]
    return q, 1.0 if int(t / 1.5) % 2 == 0 else 0.0


def snapshot(sim, folder):
    import cv2
    from simulation.world import VIEWS
    if not os.path.isdir(folder):
        os.makedirs(folder)
    sim.reset_pose(sim.cfg["robot"]["demo_pose_rad"], 0.6)
    for name in VIEWS:
        path = os.path.join(folder, name + ".png")
        cv2.imwrite(path, cv2.cvtColor(sim.camera(name), cv2.COLOR_RGB2BGR))
        print("saved", path)


def vision_demo(sim, args):
    """Live virtual camera + OpenCV results. Keys (OpenCV window): l lighting, n next scene, q quit."""
    import cv2
    from simulation import camera_vision as cvn
    vis = cvn.setup(sim)
    scenes, k, light, frames = cvn.scenes(sim), 0, 0, 0
    sim.place(*scenes[0])
    t_end = time.time() + (args.seconds or float("inf"))
    while time.time() < t_end:
        sim.step(8)  # arm holds the observe pose (motor targets from setup)
        dets, rej, frame = vis.step(sim.jetarm_camera(cvn.LIGHTINGS[light]))
        frames += 1
        img = cvn.draw(frame, dets, rej, vis.ws, vis.fps, cvn.LIGHTINGS[light])
        if args.vision_out:
            if not os.path.isdir(args.vision_out):
                os.makedirs(args.vision_out)
            cv2.imwrite(os.path.join(args.vision_out, "live.png"), img)
        key = -1
        if not args.headless:
            cv2.imshow("JetArm virtual camera - SIMULATION ONLY", img)
            key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("l"):
            light = (light + 1) % len(cvn.LIGHTINGS)
            vis.stab.reset()
        if key == ord("n"):
            k = (k + 1) % len(scenes)
            sim.place(*scenes[k])
            vis.stab.reset()
    print("vision frames: %d | last: %s | fps %.1f" % (
        frames, [(d.get("item_id") or d["class_id"], d["stable"], d["world_xy_m"]) for d in dets], vis.fps))
    if not args.headless:
        cv2.destroyAllWindows()


def sort_main(sim, args):
    """SIM-04: every scene under each preset; GUI shows the arm moving and the annotated camera."""
    import json
    import cv2
    from simulation import camera_vision as cvn
    from simulation import sorting_sim
    ss = sorting_sim.SortingSim(sim, realtime=not args.headless, log_path=args.sort_log)
    state = {"light": None}

    def show(frame, dets, rej, ctl):
        img = cvn.draw(frame, dets, rej, ss.vis.ws, ss.vis.fps, state["light"])
        c = ctl.counts
        text = "%s %s | ok %d rejected %d faults %d" % (ctl.state, ctl.reason or "", c["simulated_ok"], c["rejected"],
                                                         c["faults"])
        cv2.putText(img, text, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, text, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if args.vision_out:
            if not os.path.isdir(args.vision_out):
                os.makedirs(args.vision_out)
            cv2.imwrite(os.path.join(args.vision_out, "sort_live.png"), img)
        if not args.headless:
            cv2.imshow("JetArm virtual camera - SIMULATION ONLY (sorting)", img)
            cv2.waitKey(1)
    ss.on_frame = show
    lights = [l for l in args.lights.split(",") if l]
    orig = ss.run

    def run(names, extra=(), light="normal", positions_seed=None):
        state["light"] = light
        r = orig(names, extra, light, positions_seed)
        print("%-7s %-55s ok %d/%d correct %d failed %d | %s %s | %.1f s" % (
            light, ",".join(r["objects"]) + ("+%d unknown" % len(extra) if extra else ""), r["sorted_ok"],
            len(r["objects"]), r["correct_zone"], r["failed"], r["final_state"], r["reason"], r["duration_s"]))
        return r
    ss.run = run
    rep = sorting_sim.evaluate(ss, lights)
    print(json.dumps(rep["total"]))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("report", args.report)
    if not args.headless:
        cv2.destroyAllWindows()
    return 0


def vision_main(sim, args):
    import json
    from simulation import camera_vision as cvn
    if args.fit_colors:
        print("SIM_ONLY LAB profile:", cvn.fit_colors(sim, args.fit_colors)["colors"])
        return 0
    if args.vision:
        vision_demo(sim, args)
        return 0
    if args.sort:
        return sort_main(sim, args)
    vis = cvn.setup(sim)
    print("sim calibration residuals (mm):", {k: {"cal": c["residual_cal"], "val": c["residual_val"]}
                                             for k, c in vis.cal.items()})
    print(json.dumps({"simulation_only": True, "physical_evidence": False,
                      "lighting": cvn.evaluate(sim, vis, save=args.vision_out)}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=model.DEFAULT_CONFIG)
    ap.add_argument("--headless", action="store_true", help="PyBullet DIRECT (no window)")
    ap.add_argument("--seconds", type=float, default=0.0, help="demo length; 0 = until window closed (GUI) / 2 s headless")
    ap.add_argument("--snapshot", help="folder for perspective/front/side/top_down PNG (demo pose)")
    ap.add_argument("--vision", action="store_true", help="SIM-03 live virtual camera + OpenCV (keys l/n/q)")
    ap.add_argument("--eval-vision", action="store_true", help="SIM-03: every object under 4 lighting presets, JSON")
    ap.add_argument("--vision-out", help="folder for annotated virtual-camera frames")
    ap.add_argument("--app", action="store_true", help="SIM-05 operator GUI (3D view, camera, controls, stats)")
    ap.add_argument("--sort", action="store_true", help="SIM-04 automatic sorting: camera -> OpenCV -> controller -> sim adapter")
    ap.add_argument("--lights", default="normal,dim,bright,shadow", help="lighting presets for --sort")
    ap.add_argument("--report", help="JSON report path for --sort")
    ap.add_argument("--sort-log", help="controller JSONL event log for --sort")
    ap.add_argument("--fit-colors", help="write the SIM_ONLY LAB profile for the virtual camera to this path")
    args = ap.parse_args(argv)
    cfg = model.load_config(args.config)
    try:
        from simulation.world import VIEWS, JetArmSim  # lazy: PyBullet only for this entry point
    except ImportError as e:
        print("PyBullet not available (%s). Install laptop-only deps: python -m pip install -r requirements-sim.txt" % e)
        return 2
    import pybullet as p
    if args.app:
        from simulation.app import main as app_main
        return app_main(cfg)
    sim = JetArmSim(cfg, gui=not args.headless)
    placed = sum(o["placement"] == "recognition_area" for o in sim.objects.values())
    print("robot: %s (camera %s) | objects: %d (%d in recognition area) | zones: %d | assets: %s"
          % (sim.model_status, cfg["robot"].get("camera_variant"), len(sim.objects), placed, len(sim.zones),
             {k: v for k, v in sim.assets.items() if not k.endswith("_texture")}))
    if args.vision or args.eval_vision or args.fit_colors or args.sort:
        try:
            return vision_main(sim, args)
        finally:
            sim.close()
    seconds = args.seconds or (2.0 if args.headless else float("inf"))
    dt, t, last_cam, wall0 = 1.0 / 240, 0.0, -1.0, time.time()
    keys = {ord(str(i + 1)): v for i, v in enumerate(VIEWS)}
    try:
        if not args.headless:
            sim.show_view("perspective")
            print("keys: 1 perspective, 2 front, 3 side, 4 top-down (top-down camera also in the RGB preview panel)")
        while t < seconds and p.isConnected(sim.cid):
            q, g = demo_targets(cfg, t)
            sim.set_arm(q)
            sim.set_gripper(g)
            sim.step()
            if not args.headless:
                for k, state in p.getKeyboardEvents(**sim.k).items():
                    if k in keys and state & p.KEY_WAS_TRIGGERED:
                        sim.show_view(keys[k])
                if t - last_cam >= 1.0:  # top-down camera shown in the GUI's RGB preview panel
                    sim.camera("top_down")
                    last_cam = t
            t += dt
            if not args.headless:
                ahead = t - (time.time() - wall0)  # real-time pacing (Windows sleep granularity ~15 ms)
                if ahead > 0.02:
                    time.sleep(ahead)
        print("arm joints (rad): %s | gripper (m): %s" % ([round(v, 3) for v in sim.joints(sim.arm)],
                                                        [round(v, 4) for v in sim.joints(sim.grip)]))
        if args.snapshot and p.isConnected(sim.cid):
            snapshot(sim, args.snapshot)
    except p.error as e:  # window closed by the user
        print("simulation ended: %s" % e)
    finally:
        sim.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
