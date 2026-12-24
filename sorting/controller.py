"""Guarded sorting controller (Step 08). Default dry-run with the mock adapter; no actuator access.

States: IDLE -> (start) OBSERVE -> VALIDATE -> PLAN -> EXECUTE -> VERIFY -> RECORD -> OBSERVE
        STOPPED (stop; blocks new cycles)  FAULT (camera/adapter/timeout; needs reset)
One active cycle; no automatic retries; after a cycle a fresh frame is required and objects at an
already processed position are ignored until reset (a failed/simulated pick is never retried).
Live mode needs a verified adapter + a hardware calibration that passes require_hardware();
no such adapter exists yet, so live is refused.
"""
import json
import threading
import time
import uuid

from vision.calibration import require_hardware, to_target
from vision.live import select_target

OCCUPANCY = ("free", "occupied", "unknown")


class SortingController(object):
    def __init__(self, adapter, calibration, mode="dry_run", timeout_s=30.0, repick_px=20.0,
                 log_path=None, clock=time.monotonic, runtime=None):
        """runtime: (frame_shape, workspace_meta) of the camera setup, required for live."""
        if mode not in ("dry_run", "live"):
            raise ValueError("mode must be dry_run or live")
        if mode == "dry_run" and not getattr(adapter, "simulation", False):
            raise RuntimeError("dry_run refused: only a simulation adapter may be used (no hardware)")
        if mode == "live":
            if not getattr(adapter, "verified", False) or getattr(adapter, "simulation", True):
                raise RuntimeError("live refused: adapter is not a verified hardware adapter")
            if runtime is None:
                raise RuntimeError("live refused: runtime frame/workspace needed for calibration check")
            require_hardware(calibration, *runtime)
        self.adapter, self.cal, self.mode = adapter, calibration, mode
        self.timeout_s, self.repick_px, self.clock = timeout_s, repick_px, clock
        self.state, self.reason = "IDLE", None
        self.run_id = uuid.uuid4().hex[:8]
        self.trial = 0
        self.done = []          # (class_id, center_px) of processed objects
        self.skipped = []       # (class_id, center_px, reason) of rejected objects
        self.min_frame = -1     # frames <= this are stale after a cycle
        self.prev_track = None
        self.occupancy = {z["zone_id"]: "unknown" for z in calibration.get("drop_zones") or []}
        self.counts = {"simulated_ok": 0, "verified_ok": 0, "rejected": 0, "faults": 0}
        self.events = []
        self._pending = None    # (thread, box, trial_id) of a timed-out adapter call still running
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None

    # ------------------------------------------------------------ operator commands
    def start(self):
        if self.state not in ("IDLE", "STOPPED") or self.busy():
            return self._event("start_refused", state=self.state, reason=self.reason, busy=self.busy())
        self._set("OBSERVE")
        return True

    def stop(self, reason="operator_stop"):
        """Request adapter stop. A FAULT stays latched (with its reason) until reset()."""
        self._request_stop(reason)
        if self.state != "FAULT":
            self._set("STOPPED", reason)

    def reset(self):
        """Explicit recovery: clears fault and processed-object memory; back to IDLE.
        Refused while a timed-out adapter call is still running."""
        if self.state not in ("FAULT", "STOPPED") or self.busy():
            return False
        self.done, self.skipped, self.prev_track = [], [], None
        self._set("IDLE")
        return True

    def set_zone(self, zone_id, status):
        """Operator-confirmed occupancy; unknown/occupied zones block a cycle."""
        if zone_id not in self.occupancy or status not in OCCUPANCY:
            raise ValueError("bad zone/status %s %s" % (zone_id, status))
        self.occupancy[zone_id] = status
        self.skipped = [s for s in self.skipped if not s[2].startswith("zone_")]  # re-evaluate them
        self._event("zone", zone_id=zone_id, status=status)

    # ------------------------------------------------------------ cycle
    def step(self, frame_state, dets, frame_id):
        """Feed one vision result (from vision.live.process). Returns the SortResult or None."""
        if self.state != "OBSERVE":
            return None
        if frame_state != "OK":
            if frame_state == "ENDED":
                self.stop("source_ended")
            else:
                self._fault("camera_%s" % frame_state.lower())
            return None
        if frame_id <= self.min_frame:
            return None  # wait for a frame taken after the last cycle
        fresh = [d for d in dets if not self._processed(d)]
        det = select_target(fresh, self.prev_track)
        if det is None:
            return None
        self.prev_track = det["track_id"]
        self._set("VALIDATE")
        target = to_target(det, self.cal)
        reason = target["reject_reason"]
        if reason == "config_not_live_ready" and self.mode == "dry_run" and target["pose_m"]:
            reason = None  # dry-run may plan on a simulation/unverified config; never sent to hardware
        zone = next((z for z in self.cal.get("drop_zones") or [] if z["zone_id"] == target["drop_zone_id"]), None)
        if reason is None and (zone is None or zone.get("pose_xyz_m") is None):
            reason = "zone_pose_unknown"
        if reason is None and self.occupancy.get(zone["zone_id"]) != "free":
            reason = "zone_%s" % self.occupancy.get(zone["zone_id"], "unknown")
        if reason:
            self.counts["rejected"] += 1
            self.skipped.append((det["class_id"], det["center_px"], reason))  # until reset/zone change
            self._event("rejected", class_id=det["class_id"], item_id=det.get("item_id"),
                        center_px=det["center_px"], reason=reason)
            self._set("OBSERVE")
            return None
        self._set("PLAN")
        plan = {"class_id": det["class_id"], "item_id": det.get("item_id"), "zone_id": zone["zone_id"],
                "pick_pose_m": target["pose_m"], "place_pose_m": zone["pose_xyz_m"],
                "calibration_id": self.cal.get("calibration_id"), "simulation": target["simulation"]}
        return self._execute(det, plan, frame_id)

    def _execute(self, det, plan, frame_id):
        self.trial += 1
        self._set("EXECUTE")
        t0 = self.clock()
        res = self._call_adapter(plan)
        dur = self.clock() - t0
        status = res.get("status")
        if dur > self.timeout_s:
            status = "timeout"
        self._set("VERIFY")
        verified = bool(res.get("verified")) and not self.adapter.simulation
        result = {"run_id": self.run_id, "trial_id": self.trial, "frame_id": frame_id,
                  "detection_track": det["track_id"], "detector": det.get("detector"),
                  "item_id": det.get("item_id"), "class_id": det["class_id"], "zone_id": plan["zone_id"],
                  "pick_pose_m": plan["pick_pose_m"], "place_pose_m": plan["place_pose_m"],
                  "mode": self.mode, "simulation": self.adapter.simulation or plan["simulation"],
                  "adapter_status": status, "verified": verified, "duration_s": round(dur, 3),
                  "calibration_id": plan["calibration_id"], "error_stage": None}
        self.done.append((det["class_id"], det["center_px"]))
        self.min_frame = frame_id
        # an empty-zone confirmation covers one placement; an uncertain result leaves it unknown
        self._zone_after(plan["zone_id"], "occupied" if status == "ok" else "unknown")
        self._set("RECORD")
        if status != "ok":
            result["error_stage"] = "execute"
            self._event("result", **result)
            self._fault("adapter_%s" % status)  # no automatic retry
            return result
        self.counts["verified_ok" if verified else "simulated_ok"] += 1
        self._event("result", **result)
        self._set("OBSERVE")
        return result

    # ------------------------------------------------------------ helpers
    def _processed(self, d):
        return any(c == d["class_id"] and ((p[0] - d["center_px"][0]) ** 2 +
                                           (p[1] - d["center_px"][1]) ** 2) ** 0.5 <= self.repick_px
                   for c, p in self.done + [s[:2] for s in self.skipped])

    def _call_adapter(self, plan):
        """pick_place() in a worker thread, waited for at most timeout_s. If it is still running,
        the cycle is a timeout and the call stays pending: busy() blocks start/reset until it ends."""
        box = {}

        def run():
            try:
                box["res"] = self.adapter.pick_place(plan)
            except Exception as e:  # adapter error -> fault, never a retry
                box["res"] = {"status": "error", "verified": False, "detail": repr(e)}
        t = threading.Thread(target=run, name="adapter_pick_place")
        t.daemon = True
        t.start()
        t.join(self.timeout_s)
        if t.is_alive():
            self._pending = (t, box, self.trial)
            return {"status": "timeout", "verified": False, "detail": "adapter call still running"}
        return box["res"]

    def busy(self):
        """True while a timed-out adapter call has not returned; its late result is only logged."""
        if self._pending is None:
            return False
        t, box, trial = self._pending
        if t.is_alive():
            return True
        res = box.get("res") or {}
        self._pending = None
        self._event("late_result", trial_id=trial, adapter_status=res.get("status"),
                    detail=res.get("detail"), ignored=True)  # no count, fault kept, no retry
        return False

    def _request_stop(self, reason):
        self.adapter.stop()
        # evidence of a stop *request* only; a physical stop needs a verified driver + device test
        self._event("stop_requested", reason=reason, state=self.state, fault=self.reason,
                    simulation=bool(getattr(self.adapter, "simulation", False)), physical_stop_verified=False)

    def _zone_after(self, zone_id, status):
        self.occupancy[zone_id] = status
        self._event("zone", zone_id=zone_id, status=status, source="controller")

    def _fault(self, reason):
        self.counts["faults"] += 1
        self._set("FAULT", reason)
        self._request_stop(reason)

    def _set(self, state, reason=None):
        self.state, self.reason = state, reason
        self._event("state", state=state, reason=reason)

    def _event(self, kind, **kw):
        e = dict(kw, event=kind, t=round(self.clock(), 3), run_id=self.run_id)
        self.events.append(e)
        if self._log:
            self._log.write(json.dumps(e) + "\n")
            self._log.flush()
        return False

    def close(self):
        if self._log:
            self._log.close()
