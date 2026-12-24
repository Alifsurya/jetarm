"""Step 04 classical Waste Card recognition CLI (ORB + homography + rectified NCC).

  run   --source <image|folder> [--workspace ws.json] [--out dir]  -> JSON lines (+ overlays)
  eval  --dataset waste_dataset_synth_v1 [--split eval] [--loo] [--params '{"min_ncc":0.5}']
        [--every 10 --offset 5] [--exclude-item X] [--negatives dir ...] [--json report.json]
  tune  --dataset waste_dataset_synth_v1 --negatives dir  -> threshold/preprocess sweep on split=tune

Splits (manifest row index): tune = every 5th row (idx % 5 == 0), eval = the rest. Tune never
reads eval rows.

Synthetic evaluation is a pipeline sanity check only: same artwork as the templates, not
JetArm camera accuracy. Real-camera evaluation is PENDING_HARDWARE.
"""
import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

import waste_dataset as wd
from vision.waste_matcher import WasteMatcher
from vision.workspace import load_workspace, workspace_mask

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_matcher(config, sheet=None, exclude=(), params=None):
    cfg = wd.load_config(config)
    img, _ = wd.load_sheet(sheet or cfg["source"]["default_path"], cfg)
    cards = {k: v for k, v in wd.crop_cards(img, cfg).items() if k not in exclude}
    m = WasteMatcher(cards, cfg["classes"], **(params or {}))
    m.cards = cards
    return m, cfg


def list_images(src):
    if os.path.isdir(src):
        return sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMG_EXT))
    return [src]


def draw(img, dets, rejected):
    for d in rejected:
        if "quad_px" in d:
            cv2.polylines(img, [np.int32(d["quad_px"])], True, (0, 0, 255), 1)
    for d in dets:
        cv2.polylines(img, [np.int32(d["quad_px"])], True, (0, 255, 0), 2)
        cx, cy = (int(v) for v in d["center_px"])
        cv2.circle(img, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(img, "%s/%s %.2f" % (d["item_id"], d["class_id"], d["ncc"]),
                    (cx - 60, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return img


def cmd_run(args):
    m, _ = build_matcher(args.config, args.sheet)
    ws = load_workspace(args.workspace) if args.workspace else None
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for path in list_images(args.source):
        img = cv2.imread(path)
        if img is None:
            print(json.dumps({"source": path, "error": "unreadable"}))
            continue
        rej = []
        dets = m.detect(img, roi=workspace_mask(ws, img.shape) if ws else None, rejected=rej)
        print(json.dumps({"source": path, "detections": dets,
                          "rejected": [{k: r.get(k) for k in ("reason", "item_id", "inliers", "ncc")}
                                       for r in rej]}))
        if args.out:
            cv2.imwrite(os.path.join(args.out, os.path.basename(path)), draw(img, dets, rej))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_rows(dataset, split="all", every=1, offset=0, only_item=None):
    with open(os.path.join(dataset, "manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split != "all":
        rows = [r for i, r in enumerate(rows) if (i % 5 == 0) == (split == "tune")]
    return [r for r in rows[offset::every] if only_item in (None, r["item_id"])]


def loo_matchers(m, cards, cfg):
    """One matcher per item with that item's template removed (unknown-card test)."""
    return {c["item_id"]: WasteMatcher({k: v for k, v in cards.items() if k != c["item_id"]},
                                       cfg["classes"], **m.p) for c in cfg["classes"]}


def per_class(confusion, items):
    out = {}
    for it in items:
        tp = confusion.get((it, it), 0)
        pred = sum(v for (g, p), v in confusion.items() if p == it)
        gt = sum(v for (g, p), v in confusion.items() if g == it)
        out[it] = {"precision": round(tp / float(pred), 4) if pred else None,
                   "recall": round(tp / float(gt), 4) if gt else None, "n": gt}
    return out


def evaluate(m, cfg, dataset, every=10, offset=0, exclude=(), negatives=(), only_item=None, rows_out=None,
             split="all", loo=None):
    cat = {c["item_id"]: c["category"] for c in cfg["classes"]}
    rows = load_rows(dataset, split, every, offset, only_item)
    items = [c["item_id"] for c in cfg["classes"]]
    full_conf = collections.Counter()  # (gt, pred or "reject") over known images
    loo_fa = collections.Counter()
    out = collections.Counter()
    by_light = collections.defaultdict(collections.Counter)
    by_item = collections.defaultdict(collections.Counter)
    reasons, confusion = collections.Counter(), collections.Counter()
    ms, ious, cerr = [], [], []
    for r in rows:
        img = cv2.imread(os.path.join(dataset, r["relative_path"]))
        rej = []
        dets = m.detect(img, rejected=rej)
        ms.append((dets or rej)[0]["infer_ms"])
        unknown_gt = r["item_id"] in exclude
        if not unknown_gt:
            full_conf[(r["item_id"], dets[0]["item_id"] if dets else "reject")] += 1
        if loo is not None and loo[r["item_id"]].detect(img):
            loo_fa[r["item_id"]] += 1
        if not dets:
            res = "reject_ok" if unknown_gt else "reject"
            reasons[rej[0]["reason"]] += 1
        else:
            d = dets[0]
            confusion[(r["item_id"], d["item_id"])] += 1
            if unknown_gt:
                res = "false_accept"
            elif d["item_id"] == r["item_id"]:
                res = "correct"
                gt = [float(v) for v in r["bbox_xyxy_px"].split()]
                ious.append(iou(gt, d["bbox_xyxy_px"]))
                cerr.append(np.hypot(d["center_px"][0] - (gt[0] + gt[2]) / 2,
                                     d["center_px"][1] - (gt[1] + gt[3]) / 2))
            else:
                res = "wrong_category_ok" if cat[d["item_id"]] == r["category_id"] else "wrong"
        out[res] += 1
        if rows_out is not None:
            d = (dets or rej)[0]
            rows_out.append({"image_id": r["image_id"], "item_gt": r["item_id"], "lighting": r["lighting"],
                             "result": res, "pred_item": dets[0]["item_id"] if dets else "",
                             "reason": "" if dets else d.get("reason"), "ncc": d.get("ncc"),
                             "ncc_margin": d.get("ncc_margin"), "inliers": d.get("inliers"),
                             "infer_ms": d["infer_ms"]})
        by_light[r["lighting"]][res] += 1
        by_item[r["item_id"]][res] += 1
    neg = collections.Counter()
    for folder in negatives:
        for path in list_images(folder):
            img = cv2.imread(path)
            if img is None:
                continue
            dets = m.detect(img, rejected=[])
            neg["false_accept" if dets else "reject_ok"] += 1
    cat_conf = collections.Counter()
    for (g, p), v in full_conf.items():
        cat_conf[(cat[g], cat.get(p, "reject"))] += v
    known = sum(v for k, v in out.items() if k in ("correct", "wrong", "wrong_category_ok", "reject"))
    accepted = out["correct"] + out["wrong"] + out["wrong_category_ok"]
    return {
        "data_kind": "synthetic (same artwork as templates; NOT JetArm camera accuracy)",
        "dataset": dataset, "split": split, "every": every, "offset": offset, "excluded_items": list(exclude),
        "only_item": only_item,
        "params": m.p, "images": len(rows), "counts": dict(out),
        "item_accuracy_known": round(out["correct"] / float(known), 4) if known else None,
        "item_precision_accepted": round(out["correct"] / float(accepted), 4) if accepted else None,
        "category_accuracy_known": round((out["correct"] + out["wrong_category_ok"]) / float(known), 4)
        if known else None,
        "reject_reasons": dict(reasons),
        "by_lighting": {k: dict(v) for k, v in sorted(by_light.items())},
        "by_item": {k: dict(v) for k, v in sorted(by_item.items())},
        "confusion_errors": {"%s->%s" % k: v for k, v in confusion.items() if k[0] != k[1]},
        "per_item": per_class(full_conf, items),
        "per_category": per_class(cat_conf, sorted(set(cat.values()))),
        "confusion_category": {"%s->%s" % k: v for k, v in sorted(cat_conf.items())},
        "loo_unknown": None if loo is None else {"images": len(rows), "false_accepts": sum(loo_fa.values()),
                                                 "by_item": dict(loo_fa)},
        "bbox_iou_mean": round(float(np.mean(ious)), 3) if ious else None,
        "center_err_px_p95": round(float(np.percentile(cerr, 95)), 2) if cerr else None,
        "infer_ms_p50": round(float(np.percentile(ms, 50)), 1) if ms else None,
        "infer_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else None,
        "negatives": dict(neg),
    }


def cmd_eval(args):
    m, cfg = build_matcher(args.config, args.sheet, exclude=args.exclude_item,
                           params=json.loads(args.params) if args.params else None)
    rows = [] if args.csv else None
    loo = loo_matchers(m, m.cards, cfg) if args.loo else None
    rep = evaluate(m, cfg, args.dataset, args.every, args.offset, args.exclude_item, args.negatives,
                   args.only_item, rows, args.split, loo)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image_id"])
            w.writeheader()
            w.writerows(rows)
    rep["host_note"] = "laptop timing; Jetson Nano latency not measured"
    text = json.dumps(rep, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


# ---------------------------------------------------------------- tuning (split=tune only)
RAW = {"min_inliers": 8, "min_ncc": -1.0, "min_margin": -1.0, "max_cards": 12}
VARIANTS = [{"preprocess": "clahe"}, {"preprocess": "equalize"}, {"preprocess": "none"},
            {"preprocess": "clahe", "nfeatures": 800}]
GRID_INL = (8, 10, 12, 15, 20, 25)
GRID_NCC = tuple(round(0.30 + 0.05 * i, 2) for i in range(9))  # 0.30..0.70
GRID_MARGIN = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20)


def raw_candidates(m, img):
    """All candidates of one frame (permissive matcher), strongest first, + infer_ms."""
    rej = []
    dets = m.detect(img, rejected=rej)
    cs = sorted((c for c in dets + rej if c.get("inliers")), key=lambda c: -c["inliers"])
    return [{"item": c["item_id"], "inl": c["inliers"], "geo_ok": c.get("ncc") is not None,
             "ncc": c.get("ncc", -9.0), "margin": c.get("ncc_margin", -9.0),
             "agree": c.get("ncc_item") == c["item_id"]} for c in cs], (dets or rej)[0]["infer_ms"]


def passes(c, method, t_inl, t_ncc=None, t_margin=None):
    if not c["geo_ok"] or c["inl"] < t_inl:
        return False
    return method == "orb" or (c["ncc"] >= t_ncc and c["margin"] >= t_margin and c["agree"])


def score_config(raw, method, t):
    res = collections.Counter()
    for kind, gt, cands in raw:
        acc = [c for c in cands if passes(c, method, *t)]
        if kind == "known":
            res["reject" if not acc else ("correct" if acc[0]["item"] == gt else "wrong")] += 1
        else:
            res[kind + "_fa" if acc else kind + "_ok"] += 1
    return res


def sweep(raw, method):
    grid = ([(i,) for i in GRID_INL] if method == "orb" else
            [(i, n, g) for i in GRID_INL for n in GRID_NCC for g in GRID_MARGIN])
    scored = [(t, score_config(raw, method, t)) for t in grid]
    safe = [(t, r) for t, r in scored if r["wrong"] == 0 and r["unknown_fa"] == 0 and r["negative_fa"] == 0]
    if not safe:
        best = max(scored, key=lambda x: x[1]["correct"] - 10 * (x[1]["wrong"] + x[1]["unknown_fa"]
                                                                  + x[1]["negative_fa"]))
        return {"safe": False, "params": best[0], "counts": dict(best[1])}
    top = max(r["correct"] for _, r in safe)
    ties = [t for t, r in safe if r["correct"] == top]
    # centre of the best plateau (per-parameter median), not its edge
    med = [float(np.median([t[k] for t in ties])) for k in range(len(ties[0]))]
    span = [max(g) - min(g) or 1.0 for g in ([GRID_INL, GRID_NCC, GRID_MARGIN][:len(med)])]
    pick = min(ties, key=lambda t: sum(abs(t[k] - med[k]) / span[k] for k in range(len(t))))
    return {"safe": True, "params": pick, "counts": dict(dict(safe)[pick]), "plateau_size": len(ties)}


def cmd_tune(args):
    rows = load_rows(args.dataset, "tune", args.every)
    report = {"data_kind": "synthetic tune split (idx % 5 == 0); same artwork as templates",
              "images": len(rows), "variants": []}
    for v in VARIANTS:
        m, cfg = build_matcher(args.config, args.sheet, params=dict(RAW, **v))
        loo = loo_matchers(m, m.cards, cfg)
        raw, ms = [], []
        for r in rows:
            img = cv2.imread(os.path.join(args.dataset, r["relative_path"]))
            cands, t = raw_candidates(m, img)
            raw.append(("known", r["item_id"], cands))
            ms.append(t)
            raw.append(("unknown", r["item_id"], raw_candidates(loo[r["item_id"]], img)[0]))
        for folder in args.negatives:
            for path in list_images(folder):
                img = cv2.imread(path)
                if img is not None:
                    raw.append(("negative", None, raw_candidates(m, img)[0]))
        entry = {"variant": v, "infer_ms_p50": round(float(np.percentile(ms, 50)), 1),
                 "infer_ms_p95": round(float(np.percentile(ms, 95)), 1)}
        for method in ("orb", "orb_ncc"):
            entry[method] = sweep(raw, method)
        report["variants"].append(entry)
        print(json.dumps(entry))
    ok = [(e, e["orb_ncc"]) for e in report["variants"] if e["orb_ncc"]["safe"]]
    if ok:
        e, s = max(ok, key=lambda x: (x[1]["counts"]["correct"], -x[0]["infer_ms_p95"]))
        i, n, g = s["params"]
        report["recommended"] = dict(e["variant"], min_inliers=i, min_ncc=n, min_margin=g)
    print(json.dumps({"recommended": report.get("recommended")}))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(json.dumps(report, indent=2) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/waste_items.json")
    ap.add_argument("--sheet", help="reference sheet path (default from config)")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--source", required=True)
    r.add_argument("--workspace", help="workspace JSON (ROI + exclusions) from live_vision.py roi")
    r.add_argument("--out", help="folder for overlay images")
    e = sub.add_parser("eval")
    e.add_argument("--dataset", required=True)
    e.add_argument("--every", type=int, default=10)
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--exclude-item", action="append", default=[],
                   help="drop this template; its images must be rejected (unknown test)")
    e.add_argument("--negatives", action="append", default=[], help="folder of images without cards")
    e.add_argument("--only-item", help="evaluate only images of this item_id")
    e.add_argument("--csv", help="write per-image predictions here")
    e.add_argument("--json", help="write report here")
    e.add_argument("--split", choices=("all", "tune", "eval"), default="all")
    e.add_argument("--loo", action="store_true", help="also run each image without its own template")
    e.add_argument("--params", help="JSON matcher params, e.g. from tune 'recommended'")
    t = sub.add_parser("tune")
    t.add_argument("--dataset", required=True)
    t.add_argument("--every", type=int, default=1)
    t.add_argument("--negatives", action="append", default=[], help="folder of images without cards")
    t.add_argument("--json", help="write report here")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "tune":
        cmd_tune(args)
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
