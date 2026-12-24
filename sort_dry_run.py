"""Dry-run sorting loop (Step 08): frames -> vision (color + Waste Card) -> controller -> mock adapter.

  python sort_dry_run.py --source <video|folder|image|camera> [--calibration config/calibration_sim.json]
         [--free-zones all|DROP_A,DROP_B] [--log output/sort_dry_run.jsonl] [--max-frames N]

Always the mock adapter: no ROS, no servo, no physical motion. Results are simulated, never
counted as physical success. --free-zones is the operator's confirmation of empty drop zones.
"""
import argparse
import json
import sys

from robot.mock_adapter import MockRobotAdapter
from sorting.controller import SortingController
from vision.calibration import load_config
from vision.color_detector import load_profile
from vision.live import FrameSource, Stabilizer, open_capture, process
from vision.workspace import load_workspace, workspace_mask
from waste_recognition import build_matcher


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--colors", default="config/colors.json")
    ap.add_argument("--workspace")
    ap.add_argument("--calibration", default="config/calibration_sim.json")
    ap.add_argument("--waste-config", default="config/waste_items.json")
    ap.add_argument("--free-zones", default="", help="'all' or comma list of zone ids confirmed empty")
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--log")
    args = ap.parse_args(argv)

    profile = load_profile(args.colors)
    ws = load_workspace(args.workspace) if args.workspace else None
    matcher, wcfg = build_matcher(args.waste_config)
    ctl = SortingController(MockRobotAdapter(), load_config(args.calibration), log_path=args.log)
    zones = list(ctl.occupancy) if args.free_zones == "all" else [z for z in args.free_zones.split(",") if z]
    for z in zones:
        ctl.set_zone(z, "free")
    cap, kind = open_capture(args.source)
    src = FrameSource(cap, kind)
    stab, mask, frames = Stabilizer(args.min_hits), None, 0
    ctl.start()
    try:
        while ctl.state not in ("STOPPED", "FAULT") and (args.max_frames <= 0 or frames < args.max_frames):
            state, frame, ts, fid = src.read()
            if state == "OK" and ws is not None and mask is None:
                mask = workspace_mask(ws, frame.shape)
            dets, _ = process(frame, state, ts, fid, profile, mask, stab, matcher, wcfg["drop_zones"])
            ctl.step(state, dets, fid)
            frames += 1
    finally:
        src.release()
        ctl.close()
    results = [e for e in ctl.events if e["event"] == "result"]
    print(json.dumps({"mode": ctl.mode, "adapter": "mock", "calibration_mode": ctl.cal.get("mode"),
                      "frames": frames, "final_state": ctl.state, "reason": ctl.reason,
                      "counts": ctl.counts, "results": [(r["class_id"], r["zone_id"], r["adapter_status"])
                                                        for r in results],
                      "rejected": [(e["class_id"], e["reason"]) for e in ctl.events if e["event"] == "rejected"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
