# Visual and performance upgrade: final validation (2026-12-26)

SIMULATION ONLY, APPROXIMATE_MODEL: laptop numbers, no evidence for the real JetArm or the Jetson (PENDING_HARDWARE).
AMD Radeon integrated GPU, 60 Hz monitor, 3D view 834x521. Code: commits `f49c4b8` (gripper) and `aedff00`
(presets, GUI, launcher).

## Before / after
| Metric | Before (TinyRenderer) | After (Balanced, mean of 3) | Target | Met |
|---|---|---|---|---|
| FPS while sorting | 4.07 (no window, 800x500) | 47.9 (45.8 / 46.6 / 51.3) | >= 30 | yes |
| FPS while sorting, ideal | - | 47.9 | 60 | no (Low: yes) |
| 1% low while the robot moves | - | 29.0 (31.9 / 32.5 / **22.5**) | >= 24 | 2 of 3 runs |
| 1% low, pauses included | - | 16.9 | >= 24 | no: a robot at rest is not redrawn |
| Camera (OpenCV input), observing | ~0.7 | **0.8** | 10-15 | **no** |
| Change of view, click to picture | not measured | p95 43 ms (n = 40) | p95 <= 100 ms | yes |
| Stop, click to FAULT on screen | not measured | median 81, **p95 182 ms** (n = 17) | p95 <= 100 ms | **no** |
| Stability | - | 32.8 min, no crash | >= 30 min | yes |
| Sorting | 64/64 | 64/64, 0 faults | not lower | yes |
| OpenCV evaluation (normal/dim/bright/shadow) | 14/15/15/16 of 16 | same, 0 wrong, 0 false accepts | not lower | yes |
| Regression tests | 119-120 | 122/122 | all | yes |

Stop: the time is until the state is shown. The halt flag is checked in every physics step, but the time until the
arm stands still was not measured separately.

## Presets (3 interleaved runs each)
| Preset | FPS sorting | 1% low moving | FPS orbiting |
|---|---|---|---|
| Low | 72.8 (74.4 / 72.8 / 71.3) | 27.4 (32.5 / 20.6 / 29.0) | 75.8 |
| Balanced | 47.9 (45.8 / 46.6 / 51.3) | 29.0 (31.9 / 32.5 / 22.5) | 48.8 |
| High | 36.2 (34.5 / 37.2 / 36.8) | 28.3 (26.6 / 29.2 / 29.1) | 36.1 |

Runs 1-2 (Low, Balanced) and High 1 were made before the laptop slept for three hours, the others after it.
Low is above the monitor's 60 Hz: not every picture can be seen.

## Gripper, before / after in one session (alternating runs)
FPS while sorting: before 44.2 / 45.9 / 44.4, after 45.1 / 44.8 / 45.2 (mean 44.8 -> 45.0). Robot triangles
73,068 -> 72,576. No cut between gripper parts or into a held block at 11 openings (`test_gripper_linkage`).

## Stability
53 cycles over all presets, lightings, views and 0.5-4x speed, with orbit and zoom: 108 of 108 objects sorted in 36
cycles; the 17 failed ones are the 17 cycles stopped on purpose. All 7 classes. RAM of the three processes 733 MB
after 3 min, 758 MB at the end (+3 %, 751-765 MB in the last 15 min). GUI loop gap p95 29 ms, max 287 ms.

## Open
- **Camera 10-15 FPS not met.** TinyRenderer needs ~0.6 s per image. A faster renderer changes the OpenCV input:
  owner approval and a new accuracy evaluation needed.
- **Stop feedback p95 182 ms.**
- **23 FPS mode** (3 of 16 runs up to Step 04-1): 0 of 24 later runs, but 12 of those were still without the fix. Hidden
  processes are now exempt from Windows throttling, which can slow frames in this way. Likely cause, not proven.
- Gripper: the vendor's geared levers are outside, here inside, with slots (see `docs/simulation.md`).
- The PRD's lighter mesh for Low was left out: triangles hardly cost time here, pixels do.

## Repeat
    python -m unittest discover -s tests
    python simulate_3d.py --headless --sort
    python simulate_3d.py --headless --eval-vision
    python docs/step03_visual/check_gui.py     # Balanced; choose another preset in the window at once

Raw data: `*_run*.json`, `stability.json`. `stability_script.txt` is the script used (paths of this laptop).
