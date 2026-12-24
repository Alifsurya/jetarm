# Graph Report - jetarm  (2026-12-24)

## Corpus Check
- Corpus is ~2,248 words - fits in a single context window. You may not need a graph.

## Summary
- 105 nodes · 246 edges · 13 communities (7 shown, 6 thin omitted)
- Extraction: 72% EXTRACTED · 27% INFERRED · 1% AMBIGUOUS · INFERRED: 66 edges (avg confidence: 0.92)
- Token cost: 104,638 input · 0 output

## Community Hubs (Navigation)
- Image Detection Challenges
- Blue Cube & Hand Images
- Blue Cube Labels
- Project Scope & Roadmap
- Color Detector Tests
- Dataset Capture Script
- Dataset Provenance & License
- Red Cube Labels
- Green Cube Labels
- Color Detector Module
- Main Entry Point
- Synthetic Test Fixtures

## God Nodes (most connected - your core abstractions)
1. `YOLO Polygon Segmentation Labels (normalized, not bounding boxes)` - 19 edges
2. `detect_color_blocks()` - 11 edges
3. `Class 0: blue cube` - 11 edges
4. `Class 1: green cube` - 10 edges
5. `Class 2: red cube` - 10 edges
6. `Blue cube` - 9 edges
7. `Dark background` - 9 edges
8. `main()` - 8 edges
9. `Red cube` - 8 edges
10. `Green cube` - 8 edges

## Surprising Connections (you probably didn't know these)
- `Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels)` --references--> `JetArm Object Sorting - Tahap 1`  [INFERRED]
  dataset_color_block/README.txt → README.md
- `Class 0: blue cube` --conceptually_related_to--> `Color Block Recognition (red/green/blue, OpenCV)`  [INFERRED]
  dataset_color_block/README.txt → README.md
- `Class 1: green cube` --conceptually_related_to--> `Color Block Recognition (red/green/blue, OpenCV)`  [INFERRED]
  dataset_color_block/README.txt → README.md
- `Class 2: red cube` --conceptually_related_to--> `Color Block Recognition (red/green/blue, OpenCV)`  [INFERRED]
  dataset_color_block/README.txt → README.md
- `Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels)` --conceptually_related_to--> `Color Block Recognition (red/green/blue, OpenCV)`  [INFERRED]
  dataset_color_block/README.txt → README.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **RGB cube class taxonomy (0=blue,1=green,2=red)** — dataset_color_block_readme_class_bluecube, dataset_color_block_readme_class_green_cube, dataset_color_block_readme_class_red_cube, dataset_color_block_readme_dataset_color_block [EXTRACTED 1.00]
- **Label files containing all three cube colors** — dataset_color_block_labels_block_01_labels, dataset_color_block_labels_block_02_labels, dataset_color_block_labels_block_10_labels, dataset_color_block_readme_class_bluecube, dataset_color_block_readme_class_green_cube, dataset_color_block_readme_class_red_cube [INFERRED 0.85]

## Communities (13 total, 6 thin omitted)

### Community 0 - "Image Detection Challenges"
Cohesion: 0.19
Nodes (21): Distractor colored blocks (non-RGB), Green cube, Blur / out-of-focus, Many instances of one color, Occlusion, Red cube, Robot gripper in frame, Shadow (+13 more)

### Community 1 - "Blue Cube & Hand Images"
Cohesion: 0.28
Nodes (13): Blue cube, Dark background, Glare / specular highlight, Cube held in hand (skin-tone context), Touching same-color cubes (instance separation), block_09 image: 1 blue block held in open palm, dark background, block_12 image: 1 blue cube held between fingers, dark background, block_13 image: 1 blue cube resting on fingers, dark background (+5 more)

### Community 2 - "Blue Cube Labels"
Cohesion: 0.36
Nodes (10): block_02 labels: 3 objects (blue=1, green=1, red=1), block_07 labels: 10 objects (blue=10, green=0, red=0), block_09 labels: 1 objects (blue=1, green=0, red=0), block_10 labels: 3 objects (blue=1, green=1, red=1), block_12 labels: 1 objects (blue=1, green=0, red=0), block_13 labels: 1 objects (blue=1, green=0, red=0), block_14 labels: 1 objects (blue=1, green=0, red=0), block_15 labels: 2 objects (blue=2, green=0, red=0) (+2 more)

### Community 3 - "Project Scope & Roadmap"
Cohesion: 0.24
Nodes (7): Color Block Recognition (red/green/blue, OpenCV), Future Stages (camera acquisition, Waste Card recognition, camera calibration, simulation controller, ROS1/SDK adapter, pick and place), JetArm Object Sorting - Tahap 1, Pixel Center (u,v), not yet robot coordinates, ROS1 / JetArm SDK Adapter, Synthetic Demo Image (three boxes) -> output/hasil_deteksi.png, Waste Card Recognition (template/feature matching)

### Community 6 - "Dataset Provenance & License"
Cohesion: 0.33
Nodes (5): CC BY 4.0 License, rulezcasa/color-sorting-bot (downloaded copy), Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels), Red, Green, Blue Cube Detection (Roboflow, jakub-lof), source_mapping.csv (original filenames)

### Community 7 - "Red Cube Labels"
Cohesion: 0.33
Nodes (6): block_01 labels: 8 objects (blue=2, green=2, red=4), block_03 labels: 1 objects (blue=0, green=0, red=1), block_05 labels: 1 objects (blue=0, green=0, red=1), block_16 labels: 4 objects (blue=0, green=0, red=4), block_17 labels: 4 objects (blue=0, green=0, red=4), Class 2: red cube

### Community 8 - "Green Cube Labels"
Cohesion: 0.33
Nodes (6): block_04 labels: 6 objects (blue=0, green=2, red=4), block_08 labels: 10 objects (blue=0, green=10, red=0), block_11 labels: 1 objects (blue=0, green=1, red=0), block_18 labels: 4 objects (blue=0, green=4, red=0), block_19 labels: 4 objects (blue=0, green=4, red=0), Class 1: green cube

## Ambiguous Edges - Review These
- `Similar-colored background (greenish wall)` → `block_04 image: 4 red, 2 green cubes scattered on white surface, blurry`  [AMBIGUOUS]
  dataset_color_block/images/block_04.jpg · relation: conceptually_related_to
- `block_05 image: single red rectangular block on white, stock-photo style` → `Stock-photo watermark`  [AMBIGUOUS]
  dataset_color_block/images/block_05.jpg · relation: conceptually_related_to

## Knowledge Gaps
- **10 isolated node(s):** `Synthetic Demo Image (three boxes) -> output/hasil_deteksi.png`, `Pixel Center (u,v), not yet robot coordinates`, `Waste Card Recognition (template/feature matching)`, `ROS1 / JetArm SDK Adapter`, `CC BY 4.0 License` (+5 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 23 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels)` connect `Dataset Provenance & License` to `Blue Cube Labels`, `Project Scope & Roadmap`, `Red Cube Labels`, `Green Cube Labels`?**
  _High betweenness centrality (0.221) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels)` (e.g. with `block_01 labels: 8 objects (blue=2, green=2, red=4)` and `block_02 labels: 3 objects (blue=1, green=1, red=1)`) actually correct?**
  _`Dataset Color Block - JetArm (18 JPG 640x640 + YOLO polygon labels)` has 20 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Synthetic Demo Image (three boxes) -> output/hasil_deteksi.png`, `Pixel Center (u,v), not yet robot coordinates`, `Waste Card Recognition (template/feature matching)` to the rest of the system?**
  _10 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Why does `JetArm Object Sorting - Tahap 1` connect `Project Scope & Roadmap` to `Dataset Provenance & License`?**
  _High betweenness centrality (0.080) - this node is a cross-community bridge._
- **Are the 18 inferred relationships involving `YOLO Polygon Segmentation Labels (normalized, not bounding boxes)` (e.g. with `block_01 labels: 8 objects (blue=2, green=2, red=4)` and `block_02 labels: 3 objects (blue=1, green=1, red=1)`) actually correct?**
  _`YOLO Polygon Segmentation Labels (normalized, not bounding boxes)` has 18 INFERRED edges - model-reasoned connections that need verification._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Similar-colored background (greenish wall)` and `block_04 image: 4 red, 2 green cubes scattered on white surface, blurry`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `block_05 image: single red rectangular block on white, stock-photo style` and `Stock-photo watermark`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._