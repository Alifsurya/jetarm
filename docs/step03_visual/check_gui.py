"""Viewport FPS of the real simulator window while the robot sorts (Windows laptop, SIMULATION ONLY).

  python docs/step03_visual/check_gui.py        # env jetarm-sim, about 2 minutes, opens the app window

Counts an image only after Tk has painted it; identical images are not counted. Writes result.json and
screenshots to output/gui_check/ (overwritten each run, not in Git). Do not minimize the window.
"""
import ctypes
import json
import os
import sys
import time
from ctypes import wintypes

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
HERE = os.path.join(ROOT, "output", "gui_check")
sys.path.insert(0, ROOT)


def grab(root, name):
    """This window's own content through PrintWindow (never the rest of the screen)."""
    import cv2
    import numpy as np
    u, g = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    for f, res, args in ((u.GetAncestor, wintypes.HWND, [wintypes.HWND, wintypes.UINT]),
                         (u.GetDC, wintypes.HDC, [wintypes.HWND]), (u.ReleaseDC, ctypes.c_int, [wintypes.HWND, wintypes.HDC]),
                         (u.PrintWindow, wintypes.BOOL, [wintypes.HWND, wintypes.HDC, wintypes.UINT]),
                         (u.GetWindowRect, wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
                         (g.CreateCompatibleDC, wintypes.HDC, [wintypes.HDC]),
                         (g.CreateCompatibleBitmap, wintypes.HBITMAP, [wintypes.HDC, ctypes.c_int, ctypes.c_int]),
                         (g.SelectObject, wintypes.HGDIOBJ, [wintypes.HDC, wintypes.HGDIOBJ]),
                         (g.GetBitmapBits, wintypes.LONG, [wintypes.HBITMAP, wintypes.LONG, ctypes.c_void_p]),
                         (g.DeleteObject, wintypes.BOOL, [wintypes.HGDIOBJ]), (g.DeleteDC, wintypes.BOOL, [wintypes.HDC])):
        f.restype, f.argtypes = res, args
    h, r = u.GetAncestor(root.winfo_id(), 2), wintypes.RECT()
    u.GetWindowRect(h, ctypes.byref(r))
    w, ht = r.right - r.left, r.bottom - r.top
    dc = u.GetDC(h)
    mem = g.CreateCompatibleDC(dc)
    bmp = g.CreateCompatibleBitmap(dc, w, ht)
    old = g.SelectObject(mem, bmp)
    u.PrintWindow(h, mem, 2)
    buf = ctypes.create_string_buffer(w * ht * 4)
    g.GetBitmapBits(bmp, w * ht * 4, buf)
    g.SelectObject(mem, old)
    g.DeleteObject(bmp)
    g.DeleteDC(mem)
    u.ReleaseDC(h, dc)
    cv2.imwrite(os.path.join(HERE, name), np.frombuffer(buf, np.uint8).reshape(ht, w, 4)[:, :, :3])


class Usage(object):
    """CPU (% of one core) and RAM of our three processes; GPU 3D load of the view process."""

    def __init__(self, pids):
        k = self.k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        self.pids, self.h = pids, {n: k.OpenProcess(0x1000 | 0x10, False, p) for n, p in pids.items()}

    def times(self):
        out = {}
        for n, h in self.h.items():
            t = [wintypes.FILETIME() for _ in range(4)]
            self.k.GetProcessTimes(h, *[ctypes.byref(x) for x in t])
            out[n] = sum((x.dwHighDateTime << 32 | x.dwLowDateTime) / 1e7 for x in t[2:])
        return time.perf_counter(), out

    def since(self, a):
        b = self.times()
        return {n: round(100 * (b[1][n] - a[1][n]) / (b[0] - a[0])) for n in b[1]}

    def ram_mb(self):
        out = {}
        for n, h in self.h.items():
            buf = (ctypes.c_size_t * 10)()
            self.k.K32GetProcessMemoryInfo(h, buf, ctypes.sizeof(buf))
            out[n] = round(buf[2] / 1e6)  # working set
        return out

    def gpu(self):
        import subprocess
        return subprocess.Popen(["powershell", "-NoProfile", "-Command", "(Get-Counter '\\GPU Engine(pid_%d_*engtype_3D)\\Utilization Percentage' "
                                 "-SampleInterval 1 -MaxSamples 6).CounterSamples | Measure-Object CookedValue -Average -Maximum | "
                                 "ForEach-Object { '{0:N1} avg {1:N1} max' -f $_.Average, $_.Maximum }" % self.pids["view"]],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def main():
    import cv2
    import tkinter as tk
    from bench_sim import frame_stats
    from simulation import model, view3d
    from simulation.app import App, SimProcess
    os.makedirs(HERE, exist_ok=True)
    view3d.fast_timer()
    w = SimProcess(model.load_config()).start()
    procs, t_start = [w.proc, w.view.proc], time.perf_counter()
    root = tk.Tk()
    root.geometry("1440x900")
    app = App(root, w)
    shown, ticks, log, out = [], [], [], {}
    hz = ctypes.WinDLL("gdi32").GetDeviceCaps
    hz.argtypes = [wintypes.HDC, ctypes.c_int]
    ctypes.WinDLL("user32").GetDC.restype = wintypes.HDC
    out["monitor_hz"] = HZ = hz(ctypes.WinDLL("user32").GetDC(None), 116)
    use, prev = Usage({"gui": os.getpid(), "sim": w.proc.pid, "view": w.view.proc.pid}), {}
    show, loop, drain = app._show, app.loop, w.drain_log

    def shown_hook(label, key, img):
        new = show(label, key, img)
        if new and prev.get(key) is not None and prev[key].shape == img.shape and (prev[key] == img).all():
            out["identical_" + key] = out.get("identical_" + key, 0) + 1
            return new  # same picture again: not counted as a frame
        if new:
            prev[key] = img
            st = w.snap.get("status") or {}
            shown.append((time.perf_counter(), key, st.get("object") if st.get("robot", "").startswith("moving") else None, st.get("robot"),
                          img.shape[:2]))
        return new

    def drain_hook():
        lines = drain()
        log.extend(lines)
        return lines
    app._show, w.drain_log = shown_hook, drain_hook

    poses, seen = [], [0, time.perf_counter()]  # (last time the old pose was still current) for every new pose

    def watch():
        new, now = w.view.poses.read(seen[0]) if w.view else None, time.perf_counter()
        if new:
            seen[0] = new[0]
            poses.append(seen[1])
        seen[1] = now

    def run(seconds, orbit=False, until=None):
        end = last = time.perf_counter()
        t0, end = end, end + seconds
        while time.perf_counter() < end and not (until and until()):
            watch()
            root.update()
            now = time.perf_counter()
            ticks.append(now)
            if orbit and now - last > 0.01:
                app.pending_orbit[0] += 30 * (now - last)
                last = now
            time.sleep(0.001)
        return t0, time.perf_counter()

    def stats(span, key="3d", moving=False):
        x = [s for s in shown if s[1] == key and span[0] <= s[0] <= span[1]]
        iv = [(b[0] - a[0]) * 1000 for a, b in zip(x, x[1:]) if not moving or (a[2] and a[2] == b[2])]
        import bisect
        eff, slow = [], []  # interval counted from the moment something moved: a still robot is no slow frame
        for a, b in zip(x, x[1:]):
            if moving and a[2] and a[2] == b[2]:
                i = bisect.bisect_left(poses, a[0] - 0.022)
                first = max(a[0], poses[i]) if i < len(poses) else b[0]
                e = (b[0] - min(first, b[0])) * 1000
                if (b[0] - a[0]) > 0.045:
                    slow.append([round((b[0] - a[0]) * 1000), round(e), b[3], round(b[0] - span[0], 1),
                                 [round((q - a[0]) * 1000) for q in poses if a[0] - 0.06 < q < b[0]]])
                if e > 1:
                    eff.append(e)
        extra = {"while_moving": dict(frame_stats(eff), n=len(eff)), "slow_total_eff_phase_t": slow} if moving else {}
        good = [(a[0], b[0]) for a, b in zip(x, x[1:]) if not moving or (a[2] and a[2] == b[2])]
        slots = len(set(int(b * HZ) for _, b in good))  # at most one picture per monitor refresh
        gaps = [t for t in ticks if span[0] <= t <= span[1]]
        return dict(frame_stats(iv), **extra, fps_refresh_limited=round(1000 * slots / sum(iv), 1) if iv else None, fps=round(1000 * len(iv) / sum(iv), 1) if iv else None, n=len(iv),
                    image_hw=x[-1][4] if x else None,
                    tk_gap_max_ms=round(1000 * max(b - a for a, b in zip(gaps, gaps[1:])), 1))

    run(90, until=lambda: "OpenGL" in app.render_lbl.cget("text"))
    out["gpu_view_after_s"] = round(time.perf_counter() - t_start, 1)
    run(3)
    c = use.times()
    run(6)
    out["cpu_idle"] = use.since(c)
    out["idle_label"] = app.render_lbl.cget("text")
    cv2.imwrite(os.path.join(HERE, "after_view_perspective.png"), w.snap["view3d"])
    grab(root, "gui_idle.png")
    span = run(20, orbit=True)
    out["orbit"], out["orbit_cam_fps"], out["orbit_label"] = stats(span), stats(span, "cam")["fps"], app.render_lbl.cget("text")
    app.set_view("perspective")
    run(1)
    w.send("start")
    done = lambda: (w.snap.get("status") or {}).get("controller", "").startswith(("STOPPED", "FAULT"))
    c, gpu = use.times(), use.gpu()
    a = run(12)
    out["sort_label"] = app.render_lbl.cget("text")
    b = run(80, until=done)
    out["cpu_sort"], out["ram_mb"], out["gpu3d_sort"] = use.since(c), use.ram_mb(), gpu.communicate()[0].strip()
    out["sort_motion"], out["cam_sort"] = stats((a[0], b[1]), moving=True), stats((a[0], b[1]), "cam")["fps"]
    st = w.snap["status"]
    out["result"] = {k: st[k] for k in ("controller", "ok", "failed", "rejected", "error")}
    for v in ("front", "side", "top_down"):
        app.set_view(v)
        run(1.5)
        cv2.imwrite(os.path.join(HERE, "after_view_%s.png" % v), w.snap["view3d"])
    w.send("reset")
    run(4)
    w.send("start")
    run(5)
    grab(root, "gui_sort.png")  # after the measurement: taking it blocks the window for ~0.1 s
    w.stop()
    run(2)
    w.send("reset")
    run(4)
    w.send("add", None)
    run(3)
    app.set_view("perspective")
    run(1.5)
    cv2.imwrite(os.path.join(HERE, "after_view_unknown.png"), w.snap["view3d"])
    grab(root, "gui_end.png")
    out["renderer_end"] = w.snap["renderer"]
    t = time.perf_counter()
    app.close()
    out["close_s"] = round(time.perf_counter() - t, 1)
    out["alive_after_close"] = [p.is_alive() for p in procs]
    out["log"] = log
    with open(os.path.join(HERE, "result.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
