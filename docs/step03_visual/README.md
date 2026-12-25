# Step 03 visual upgrade: evidence (2026-12-25)

SIMULATION ONLY: laptop numbers, no evidence for the real JetArm or the Jetson. Code: commit `0b75534`.

## Result
Real app window, 834x521, AMD Radeon integrated GPU, 60 Hz monitor; mean of 3 runs (`gui_run1.json` to `gui_run3.json`).
"Before" is one run of the first OpenGL version, before frame pacing and the detailed model; its raw
data was not kept.

| Metric | Before | After | Target | Met in runs 1-3 |
|---|---|---|---|---|
| FPS while sorting | 30.9 | 43.1 | >= 30 | yes |
| 1% low while the robot moves | not measured | 30.6 | >= 24 | yes |
| 1% low, pauses included | 27.0 | 10.0 | >= 24 | no, see note |
| FPS while orbiting | 31.2 | 45.9 | >= 30 | yes |
| 1% low while orbiting | 22.1 | 28.8 | >= 24 | yes |
| **Virtual camera (OpenCV input)** | ~0.7 | **~0.7, 0.4 while sorting** | 10-15 | **no** |

**Not reproduced in a later run.** About 10-15 minutes after these runs, `gui_run4.json` (same simulator
code) gave 23.1 FPS while sorting, 1% low 17.9 while moving, and 21.8 / 19.2 FPS while orbiting: below
the targets. Every GPU frame took about twice as long (orbit p50 46 ms instead of 21 ms); CPU load,
camera speed and sorting (3/3) were normal. Cause unknown, not investigated yet. The table therefore
shows what this laptop reached in three runs, not a guaranteed frame rate.

Note: a still robot is not redrawn. It rests 0.1-0.25 s when closing or releasing the gripper; the raw
number counts such a pause as one slow frame. In each one the new image followed about 30 ms after the
robot moved again (`slow_total_eff_phase_t`: interval ms, ms since movement, phase, time s, pose times ms).

Original TinyRenderer view (`bench_sim.py`, no window, 800x500): 4.07 FPS while sorting
(`tinyrenderer_sort.json`), 3.85 FPS while orbiting (`tinyrenderer_orbit.json`).

Render cost, prototype replaying one pick and place (`render_cost_*.json`, `ssN` = supersampling):
9,528 -> 73,068 robot triangles, 17.7 -> 19.2 ms per frame at 1x; 34.0 ms at 1.5x; 47.8 ms at 2x.

## Pending optimization: camera FPS
Status **PENDING_OPTIMIZATION**. The virtual wrist camera is rendered on the CPU (TinyRenderer), about
0.64 s per frame. The OpenCV pipeline is unchanged. A faster renderer changes the images OpenCV gets, so
it needs the owner's approval and a new accuracy evaluation (`simulate_3d.py --headless --eval-vision`).

## Repeat
From the repo folder, env jetarm-sim; close other programs and use the same power mode:

    python docs/step03_visual/check_gui.py
    python bench_sim.py --label <new name> --scenario sort
    python bench_sim.py --label <new name> --scenario orbit --orbit-ms 16

The prototype's render-cost script is not kept: the model is now `simulation/display_model.py`.

## Screenshots (local only)
Not in Git: they show Hiwonder's map and card artwork, whose redistribution is not cleared.
- `before_after_observe.png`, `before_after_grasp.png`: four cameras, same pose and objects. Prototype
  renders; "After" uses the 2x anti-aliasing of a still scene.
- `gui_sorting.png`, `view_perspective.png`: the final app.
