"""Step 07 calibration CLI: camera intrinsics, pixel -> robot plane homography, checks. No robot I/O.

  intrinsics --config C --images DIR --cols N --rows M --square-m S   (measured board, no defaults)
  fit        --config C            fit homography from calibration_points, store residuals (mm)
  check      --config C [--workspace ws.json]   -> live_ready + problems (exit 1 if not ready)
  map        --config C --px U V [--class-id X]  -> target (pose_m, reject_reason)

Hardware: copy config/calibration_hardware.template.json, fill ONLY measured values in the lab.
Simulation (config/calibration_sim.json) tests the math and can never pass the hardware gate.
"""
import argparse
import json
import os
import sys

import cv2

from vision.calibration import (calibrate_intrinsics, check_runtime, fit_config, load_config,
                                save_config, to_target, validate)
from vision.workspace import load_workspace

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    i = sub.add_parser("intrinsics")
    i.add_argument("--config", required=True)
    i.add_argument("--images", required=True)
    i.add_argument("--cols", type=int, required=True, help="inner corners per row")
    i.add_argument("--rows", type=int, required=True, help="inner corners per column")
    i.add_argument("--square-m", type=float, required=True, help="measured square size (m)")
    i.add_argument("--camera-calibration-id", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", required=True)
    c = sub.add_parser("check")
    c.add_argument("--config", required=True)
    c.add_argument("--workspace", help="workspace JSON whose meta/frame must match")
    m = sub.add_parser("map")
    m.add_argument("--config", required=True)
    m.add_argument("--px", type=float, nargs=2, required=True, metavar=("U", "V"))
    m.add_argument("--class-id")
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 2
    cfg = load_config(args.config)
    if args.cmd == "intrinsics":
        names = sorted(n for n in os.listdir(args.images) if n.lower().endswith(IMG_EXT))
        imgs = [im for im in (cv2.imread(os.path.join(args.images, n)) for n in names) if im is not None]
        cam = calibrate_intrinsics(imgs, (args.cols, args.rows), args.square_m)
        cam["board"] = {"inner_corners": [args.cols, args.rows], "square_m": args.square_m,
                        "images": args.images}
        cfg.update(camera=cam, camera_calibration_id=args.camera_calibration_id, homography=None,
                   residuals=None)  # new intrinsics invalidate the plane fit
        save_config(args.config, cfg)
        print(json.dumps({"rms_px": cam["rms_px"], "views": cam["views"]}))
        return 0
    if args.cmd == "fit":
        cfg = fit_config(cfg)
        save_config(args.config, cfg)
        print(json.dumps(cfg["residuals"]))
        return 0
    if args.cmd == "check":
        ok, probs = validate(cfg)
        if args.workspace:
            ws = load_workspace(args.workspace)
            w, h = ws["frame_size"]
            probs += check_runtime(cfg, (h, w), ws["meta"])
            ok = ok and not probs
        print(json.dumps({"mode": cfg.get("mode"), "live_ready": ok, "problems": probs}, indent=2))
        return 0 if ok else 1
    det = {"center_px": args.px, "class_id": args.class_id}
    print(json.dumps(to_target(det, cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
