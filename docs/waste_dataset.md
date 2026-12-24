# Waste Card synthetic dataset (Step 01A)

Synthetic, single-target images of the 12 official Hiwonder Waste Cards with automatic YOLOv5 labels. **Training/sanity data only**: all images come from one vendor sheet, so they are not independent and never count as real camera, validation or test data.

## Source
- `config/waste_items.json`: single source of truth (YOLO id 0–11 → item_id → category → drop zone, crop boxes, render settings).
- Sheet: `vendor_reference/waste_cards_sheet.webp`, downloaded once with the owner's permission from the PRD §5.1 URL. The sha256 is stored in the config, and the generator refuses another file.
- License: vendor asset, redistribution rights not confirmed. `vendor_reference/` and all `waste_dataset*/` outputs are gitignored; do not publish them.
- The sheet is RGBA and the card text lives in alpha. It is flattened over white; reading it as plain BGR turns the text black.
- Crops: cells between the black grid lines (measured, not guessed). Each is resized to 150×150 so the 144/152 px cell difference cannot act as a class cue. `crop_status` = `APPROVED` by the owner on 2026-12-24 after reviewing the contact sheet and pilot.

## Rendering (bbox_semantics = card_face)
- 640×640 output. Background is a **near-neutral stand-in (`synthetic_nonmap`)**, not the real map; replace it with a real empty-map frame once available.
- Card side 110–200 px, any rotation, perspective jitter ≤6 %, fully inside the frame (6 px margin); soft contact shadow.
- Lighting scenarios (augmentation labels, **not lux**): normal / dim / bright / shadow at ratio 2:2:1:1 (full run: 100/100/50/50 per item). Gain, gamma, contrast, light noise, optional 3×3 blur; shadow = soft band crossing near the card.
- Bbox = min/max of the card corners after the same homography as the image. Labels outside the frame are rejected, never clamped.
- **Not modelled:** block geometry (block size not measured). A `block_extent` dataset needs real block measurements or photos and must be a separate version.

## Commands (laptop: `python`; Jetson: `python3`)
```
python waste_dataset.py contact                                    # crop contact sheet
python waste_dataset.py generate --pilot --per-item 12 --out waste_dataset_pilot
python waste_dataset.py validate --dataset waste_dataset_pilot --overlays
python -m unittest tests.test_waste_dataset -v
```
Full generation (`--per-item 300`, no `--pilot`) is refused until the owner sets `crop_status` to `APPROVED`. The generator never overwrites a non-empty output and never trains.

## Output layout
`images/train/*.jpg`, `labels/train/*.txt` (`class cx cy w h`, normalized), `data.yaml` (nc 12, names from config; val/test reserved for real data), `manifest.csv` (provenance per image), `generation.json` (seed, hashes, plan, rejected samples), `integrity_report.json`, and `previews/` (contact sheet + per-item overlays drawn from the label files).

## Validator checks
Readable 640×640 images, sha256 match, exact and near-duplicate detection (256-bit dHash ≤8 bits, within the same item), unique stems, one label per object, valid YOLO geometry, class ↔ manifest item match, data.yaml ↔ config, orphan labels, single bbox semantics, no session shared across splits.

## Known limitations for review
- The printed name text (Chinese + English) is part of the official card and is kept. Compare it with the physical cards; if they differ, the text could become a false cue.
- Stand-in background, synthetic lighting, no camera noise model, no block sides or occlusion. Real data (Step 01B) is required for any accuracy claim.
