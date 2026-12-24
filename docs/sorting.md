# Guarded dry-run sorting (Step 08)

`sorting/controller.py` + `robot/mock_adapter.py` + `sort_dry_run.py`. Default and only working
mode: **dry-run with the mock adapter**. No ROS, servo, serial or physical motion.

## Flow
IDLE -(start)-> OBSERVE -> VALIDATE -> PLAN -> EXECUTE -> VERIFY -> RECORD -> OBSERVE.
STOPPED (operator stop / source ended) blocks new cycles; FAULT (camera stale/disconnected, adapter
failed/timeout) stops the adapter and needs an explicit `reset()` before `start()`.

Per OBSERVE frame: ignore frames not newer than the last cycle; drop detections already processed
or rejected at the same position (same class within `repick_px`); `select_target` (Step 06) picks
one stable target; `to_target` (Step 07) converts it; then checks: drop zone pose known, zone
occupancy confirmed `free` by the operator (`unknown`/`occupied` block). One plan per cycle,
no automatic retry. Results (SortResult fields: run_id, trial_id, class/item, zone, poses,
adapter_status, verified, simulation, duration, calibration_id, error_stage) go to the JSONL log.
Simulated success is counted as `simulated_ok`, never as `verified_ok`.

## Live
`SortingController(mode="live")` is refused unless the adapter is a verified hardware adapter
(`verified=True`, `simulation=False`) and the calibration passes `require_hardware()` for the
running frame/workspace. No such adapter exists (Step 09 BLOCKED). A simulation calibration can
never pass. Dry-run on `config/calibration_sim.json` plans synthetic coordinates only; they are
not JetArm coordinates. Timeouts are detected after the adapter returns; a real adapter must
enforce its own timeout/stop (software Stop is not an emergency stop).

## Command
```
python sort_dry_run.py --source <video|folder|camera> --free-zones all --log output/sort_dry_run.jsonl
```

## Operator GUI (Step 11)
`python sorting_gui.py --source 0 [--workspace config/workspace_<id>.json]` (Tkinter + OpenCV; no
Pillow: frames go to Tk as PPM). Opens IDLE; nothing runs until Start. Shows camera state + FPS,
controller state/reason, calibration id/mode, per-object class, pixel center and plane pose
(synthetic unless a validated hardware calibration), counters per 7 classes split into
`simulated` and `verified` (mock is always 0 verified), activity/error log, zone checkboxes
(operator confirms empty zones), Start/Stop/Reset, Export CSV (SortResult fields). Banner:
DRY-RUN (SIMULATION); the Hardware button is disabled until Step 09/10 are verified. Stop is a
software stop, not an emergency stop; NoMachine is access only, not a safety mechanism.
`SortingSession` holds the loop without Tk (tested headless). Jetson: check `python3 -c "import
tkinter"` first; installing python3-tk needs owner approval.
