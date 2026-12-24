"""Mock robot adapter (Step 08): simulation only, no ROS/driver/serial imports, never moves anything.

Adapter contract used by sorting.controller (a future verified ROS adapter must match it):
  verified        bool: True only for an adapter checked against the real SDK/driver (mock: False)
  simulation      bool
  pick_place(plan) -> {"status": "ok"|"failed"|"timeout", "verified": bool, "detail": str}
  stop()          request stop; returns nothing (a software stop is NOT an emergency stop)
The controller runs pick_place() in a worker thread and stops waiting after its timeout; a real
adapter must still enforce its own driver-level stop/timeout (not verifiable with this mock).
"""
import threading


class MockRobotAdapter(object):
    verified = False
    simulation = True

    def __init__(self, outcomes=None, clock=None, delay_s=0.0, hold=False):
        """outcomes: list of statuses consumed per call (default all "ok"); a fake clock with
        .advance(s) can be given to simulate execution time (timeouts). hold=True blocks every
        pick_place() until release() (a hung driver call, deterministic for tests)."""
        self.outcomes = list(outcomes or [])
        self.clock, self.delay_s = clock, delay_s
        self.calls, self.stops = [], 0
        self.gate = threading.Event()
        if not hold:
            self.gate.set()

    def release(self):
        self.gate.set()

    def pick_place(self, plan):
        self.calls.append(plan)
        self.gate.wait()
        if self.clock is not None and self.delay_s:
            self.clock.advance(self.delay_s)
        status = self.outcomes.pop(0) if self.outcomes else "ok"
        return {"status": status, "verified": False, "detail": "mock: no physical motion"}

    def stop(self):
        self.stops += 1
