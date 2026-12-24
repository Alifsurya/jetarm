"""Step 03 tests: synthetic map fixtures and mock camera (not camera data, not JetArm ROI)."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import live_vision  # noqa: E402
from main import load_colors  # noqa: E402
from vision.color_detector import DEFAULT_PARAMS  # noqa: E402
from vision.live import FrameSource, ImageCapture, Stabilizer, process  # noqa: E402
from vision.workspace import load_workspace, save_workspace, workspace_mask  # noqa: E402

PROFILE = {"colors": load_colors(), "params": dict(DEFAULT_PARAMS), "meta": {}}
# Synthetic layout for tests only: ROI in the middle, printed tiles left/right, marker in the ROI.
WS = {"meta": {"workspace_id": "test"}, "frame_size": [640, 480],
      "roi": [[200, 40], [440, 40], [440, 300], [200, 300]],
      "exclude": [{"name": "marker", "polygon": [[300, 140], [340, 140], [340, 180], [300, 180]]}]}


def map_frame(block=None):
    img = np.full((480, 640, 3), 225, np.uint8)
    for i, bgr in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):  # printed color tiles
        cv2.rectangle(img, (20, 40 + 120 * i), (120, 140 + 120 * i), bgr, -1)
        cv2.rectangle(img, (520, 40 + 120 * i), (620, 140 + 120 * i), bgr, -1)
    cv2.rectangle(img, (305, 145), (335, 175), (255, 0, 0), -1)  # colored print under the marker
    if block:
        x, y, bgr = block
        cv2.rectangle(img, (x, y), (x + 50, y + 50), bgr, -1)
    return img


class MockCap(object):
    def __init__(self, frames):
        self.frames = list(frames)

    def isOpened(self):
        return True

    def read(self):
        f = self.frames.pop(0) if self.frames else None
        return f is not None, f

    def release(self):
        pass


class Clock(object):
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_roundtrip_backup_and_invalid(self):
        path = os.path.join(self.tmp, "ws.json")
        self.assertIsNone(save_workspace(path, WS))
        self.assertTrue(os.path.isfile(save_workspace(path, WS)))
        self.assertEqual(load_workspace(path)["roi"], WS["roi"])
        for bad in (dict(WS, roi=[[0, 0], [10, 0]]), dict(WS, roi=[[0, 0], [700, 0], [0, 10]]),
                    dict(WS, roi=[[0, 0], [5, 5], [10, 10]]), dict(WS, frame_size=[0, 0])):
            with self.assertRaises(ValueError):
                save_workspace(os.path.join(self.tmp, "bad.json"), bad)
        with self.assertRaises(ValueError):
            workspace_mask(WS, (240, 320, 3))  # different resolution is refused, not rescaled

    def test_printed_map_and_marker_rejected(self):
        mask = workspace_mask(WS, (480, 640, 3))
        stab = Stabilizer()
        dets, _ = process(map_frame(), "OK", 0, 1, PROFILE, mask, stab)
        self.assertEqual(dets, [])  # empty map: printed tiles and marker print are not targets
        dets, _ = process(map_frame((360, 220, (0, 0, 255))), "OK", 0, 2, PROFILE, mask, stab)
        self.assertEqual([(d["label"], d["class_id"], d["valid"]) for d in dets],
                         [("merah", "color_red", False)])
        self.assertEqual(dets[0]["center_px"], (385, 245))
        dets, rej = process(map_frame((280, 120, (0, 255, 0))), "OK", 0, 3, PROFILE, mask, stab)
        self.assertEqual(dets, [])  # overlaps the marker keep-out
        self.assertIn(("hijau", "roi_edge"), [(r["label"], r["reason"]) for r in rej])
        # without the workspace the printed tiles would be detected
        dets, _ = process(map_frame(), "OK", 0, 4, PROFILE, None, Stabilizer())
        self.assertGreater(len(dets), 0)


class SourceTest(unittest.TestCase):
    def test_failures_stale_then_disconnected_sticky(self):
        f = np.zeros((10, 10, 3), np.uint8)
        src = FrameSource(MockCap([f, None, None, None]), "camera", fail_limit=3, clock=Clock())
        self.assertEqual(src.read()[0], "OK")
        self.assertEqual([src.read()[0] for _ in range(3)], ["STALE", "STALE", "DISCONNECTED"])
        src.cap.frames = [f]
        self.assertEqual(src.read()[0], "DISCONNECTED")  # no auto-reconnect

    def test_frozen_and_gap_are_stale(self):
        clock = Clock()
        a, b = np.zeros((24, 32, 3), np.uint8), np.full((24, 32, 3), 9, np.uint8)
        src = FrameSource(MockCap([a, a, a, b, a]), "camera", stale_s=1.0, clock=clock)
        states = []
        for t in (0.0, 0.5, 1.6, 1.7, 3.0):
            clock.t = t
            states.append(src.read()[0])
        self.assertEqual(states, ["OK", "OK", "STALE", "OK", "STALE"])

    def test_not_opened_folder_end_and_image_repeat(self):
        self.assertEqual(FrameSource(ImageCapture([]), "image").read()[0], "DISCONNECTED")
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "a.png")
            cv2.imwrite(p, np.zeros((10, 10, 3), np.uint8))
            folder = FrameSource(ImageCapture([p]), "folder")
            self.assertEqual([folder.read()[0] for _ in range(2)], ["OK", "ENDED"])
            image = FrameSource(ImageCapture([p], repeat=True), "image")
            self.assertEqual([image.read()[3] for _ in range(3)], [1, 2, 3])
        finally:
            shutil.rmtree(tmp)


class StabilityTest(unittest.TestCase):
    def det(self, x, label="merah"):
        return [{"label": label, "center_px": (x, 100)}]

    def test_stable_after_hits_and_reset(self):
        s = Stabilizer(min_hits=3, max_dist=20)
        self.assertEqual([s.update(self.det(x))[0]["stable"] for x in (100, 105, 110)],
                         [False, False, True])
        self.assertFalse(s.update(self.det(200))[0]["stable"])  # jump -> new track
        s.update([])                                            # one miss drops it
        self.assertFalse(s.update(self.det(200))[0]["stable"])
        self.assertFalse(s.update(self.det(200, "biru"))[0]["stable"])  # label change

    def test_non_ok_state_clears(self):
        s = Stabilizer(min_hits=1)
        frame = map_frame((360, 220, (0, 0, 255)))
        mask = workspace_mask(WS, frame.shape)
        self.assertTrue(process(frame, "OK", 0, 1, PROFILE, mask, s)[0][0]["stable"])
        self.assertEqual(process(None, "STALE", 0, 1, PROFILE, mask, s), ([], []))
        self.assertEqual(s.tracks, [])


class CliTest(unittest.TestCase):
    def test_headless_replay_folder(self):
        tmp = tempfile.mkdtemp()
        try:
            for i in range(4):
                cv2.imwrite(os.path.join(tmp, "f%d.png" % i), map_frame((360, 220 + i, (0, 0, 255))))
            ws = os.path.join(tmp, "ws.json")
            save_workspace(ws, WS)
            out = io.StringIO()
            with redirect_stdout(out):
                live_vision.main(["run", "--source", tmp, "--workspace", ws, "--no-display", "--color-only",
                                  "--log", os.path.join(tmp, "log.jsonl")])
            summary = json.loads(out.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["frames"], 4)
            self.assertEqual(summary["detections"], 4)
            self.assertEqual(summary["stable"], 2)  # frames 3 and 4 with min_hits=3
            self.assertEqual(summary["states"], {"OK": 4, "ENDED": 1})
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
