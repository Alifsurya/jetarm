# Bug fixing and release validation (2026-12-26)

SIMULATION ONLY, APPROXIMATE_MODEL: one laptop (AMD Radeon integrated GPU, 60 Hz). **Jetson Nano and the physical
JetArm: PENDING_HARDWARE**, nothing here is evidence for them. "Before" is commit `574103b`, measured with the same
scripts on the same laptop and day.

## Before / after
| Metric | Before | After | Target | Met |
|---|---|---|---|---|
| Recognition per image, 3,600 synthetic, median | 117 ms | 63 ms | near 57 ms | yes (10 % above) |
| Same images: correct / wrong / rejected | 3,572 / 0 / 28 | 3,599 / 0 / 1 | not lower | yes |
| Same images without their own template: false accepts | 0 | 0 | no increase | yes |
| 72 photos without cards: false accepts | 0 | 0 | no increase | yes |
| 240 reference scenes: objects recognised / wrong | 708 of 720 / 0 | 720 of 720 / 0 | - | yes |
| Same scenes: `storage_battery` missed | 12 | 0 | 0 | yes |
| 240 further scenes, not used to choose anything | not run | 720 of 720 / 0 | - | yes |
| Camera at rest, normal / dim / bright / shadow | 0.8 / 0.9 / 0.8 / 0.8 FPS | 10.7 / 11.7 / 10.7 / 10.3 | 10-15 if possible | yes |
| Camera at rest on battery | not run | **9.5** / 11.1 / 10.1 / **9.5** | 10-15 if possible | 2 of 4 |
| FPS while sorting, Balanced (3 runs) | 45.3 (1 run) | 45.5 / 44.6 / 44.5 | >= 30 | yes |
| FPS while sorting, Low / High | - | 66.4 / 33.4 | >= 30 | yes |
| Stop, click to state on screen, AC power: median / p95 / max | 60 / 1,368 / 1,436 ms | 69 / 89 / **137** ms | <= 100 ms | p95 yes, 48 of 50 |
| Same on battery | 74 / 1,584 / 1,674 ms | 71 / 95 / **111** ms | <= 100 ms | p95 yes, 49 of 50 |
| FPS while sorting on battery | not run | 33.7 | >= 30 | yes |
| Processes left after the GUI is killed | 1 | 0 | 0 | yes |
| Sorting, all objects | 64/64 | 64/64, 0 faults | 64/64 | yes |
| `--eval-vision`, 4 lights | 16/16 each | 16/16 each, 0 wrong | not lower | yes |
| Unit tests | 123/123 | 126/126 | all | yes |

Stop: 50 presses (before: 30), 10 phases, the first of them while the camera looks for the next object. Earlier reports
left that phase out, where it took up to 1.7 s; the robot is at rest then.

## Causes and fixes
- **Recognition time and `storage_battery`:** RANSAC ran on many wrong matches. Now only matches agreeing on the card's
  rotation and centre reach it, in 4 threads, for all 12 templates; a looser second search needs 15 inliers instead
  of 10. A version without the centre check accepted one unknown card (`marker` without its template) and was rejected.
- **Camera:** pixels around unchanged blocks are reused, the rest is drawn by the same renderer. The picture equals a
  full render except for <= 5 pixels differing by more than 1 (`test_camera_partial_render`).
- **Stop:** the camera picture is drawn in strips and given up when Stop is pressed; the state is shown first.
- **23 FPS mode:** Windows ignored the 1 ms timer for the GUI and view processes. Forcing that reproduces 23.0 FPS.
  `fast_timer()` opts out; a test guards it.
- **Process left behind:** the simulator process ends when the GUI process is gone.

## Stability
32.3 min, 80 cycles over all presets, lights, views and 0.5-4x speed: 162 of 162 objects sorted in 54 cycles, 26
cycles stopped on purpose (Stop max 94 ms), no crash, no process left. GUI memory 70-75 MB from minute 2 to 30, no
growth. Longest GUI pause 453 ms. After this run one line changed: the idle camera slows to 2 FPS while the 3D view
is being turned. FPS, camera and unit tests were repeated after it, the 32 minutes were not.

## Known limitations
- Single Stop presses can exceed 100 ms (3 of 100; max 137 ms). It is a software stop, not an emergency stop.
- `shadow` preset: a changed picture cannot be split, so Stop at that moment may take ~0.7 s to show.
- Camera FPS counts pictures at rest, most of them reusing unchanged pixels. A full picture still takes ~0.65 s. While
  the arm moves the camera is not read; while the 3D view is turned it runs at 1-2 FPS.
- 60 FPS is reached with Low only. 1% low while moving: Balanced 29, Low 26, High 23 FPS (earlier target 24).
- One of 3,600 synthetic images is still rejected (`storage_battery`, dim). They use the same artwork as the
  templates: not JetArm camera accuracy.
- LAB `min_area` 4000 px^2 is in `config/colors_sim3d.json` (SIM_ONLY) only. Physical profiles keep their own value;
  do not copy it without calibration.
- Not measured: Jetson Nano speed, OpenCV 3.2, a real camera, physical motion and stop.

## Repeat
    python -m unittest discover -s tests
    python simulate_3d.py --headless --sort
    python simulate_3d.py --headless --eval-vision
    python docs/step03_visual/check_gui.py
    python waste_recognition.py eval --dataset waste_dataset_synth_v1 --every 1 --loo

Raw data: the JSON files here.
