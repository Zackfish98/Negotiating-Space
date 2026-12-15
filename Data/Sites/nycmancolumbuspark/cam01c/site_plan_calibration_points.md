# Columbus Park, cam01c: control points for calibrating a site plan

**Site:** `nycmancolumbuspark` · **Camera position:** `cam01c` (GoPro HERO5 Black, 2.7K Wide, filmed 2026-12-02)
**Source:** `Data/Sites/nycmancolumbuspark/cam01c/calibration_master.json` (calibration v2, 2026-12-09, **provisional**), `homography/field_measurements.yaml`, `obstructions_px.json`
**Prepared:** 2026-12-14

Use this sheet to scale, rotate and move a site plan drawn somewhere else (CAD, Rhino, Illustrator) so that it lines up with the behavioral maps from the Negotiating-Space pipeline. Every behavioral map (tracks, heat/hex maps, route map, height map, study area) uses the coordinate frame below. If the drawing matches these points, it overlays the maps.

---

## 1. The coordinate frame

| Property | Value |
|---|---|
| Units | metres (feet given for convenience; 1 m = 3.28084 ft) |
| Origin (0, 0) | **Point A**: the left front foot of bench-left1, where it meets the paving |
| +x axis | from A toward **B** (the right front foot of the same bench) |
| +y axis | 90° counter-clockwise from +x, so it points roughly **away from the camera** (deeper into the park) |
| Handedness | right-handed, z up. In a normal plan view (looking down), x runs right and y runs up the page, **with no mirroring** |
| Georeferencing | **none yet.** The frame is local and does not point north. To get a true bearing you need a surveyed or GIS point. |

All points are **ground-contact points** (where a bench foot or a trunk meets the paving), not seat or canopy edges. Trace the plan to the same thing: bench feet and footprints, not seat outlines; tree trunks at the base, not canopies.

---

## 2. Main control points: bench feet (use these to align)

These are the 9 bench-foot points that were picked in the frame and tied together with tape measurements. They are the best points for aligning a drawing.

| Pt | Feature | x (m) | y (m) | x (ft) | y (ft) | Confidence |
|---|---|---:|---:|---:|---:|---|
| **A** | bench-left1, left front foot | 0.00 | 0.00 | 0.00 | 0.00 | High (fixed by tape) |
| **B** | bench-left1, right front foot | 1.63 | 0.00 | 5.35 | 0.00 | High (fixed by tape) |
| **C** | bench-right1 (table set), front bench, left foot | 6.78 | -0.74 | 22.23 | -2.41 | Good |
| **D** | bench-right1 (table set), front bench, right foot | 8.48 | -0.67 | 27.83 | -2.19 | Good |
| **E** | bench-right1 (table set), back bench, left foot | 6.69 | 1.65 | 21.94 | 5.43 | Good |
| **F** | bench-right2, left front foot | 7.27 | 6.19 | 23.85 | 20.30 | Fair (far, about 14 m from camera) |
| **G** | bench-right2, right front foot | 8.87 | 5.96 | 29.09 | 19.55 | Fair (far, about 15 m from camera) |
| **H** | bench-left2, right foot | 0.53 | 7.90 | 1.74 | 25.93 | High (fixed by tape) |
| **I** | bench-left2, left foot | 0.72 | 9.70 | 2.35 | 31.84 | High (fixed by tape) |

"Left" and "right" are as seen from the camera. "Front" means the side nearest the camera.

### Bench summary (from the points above)

| Bench | Feet | Centre of feet (x, y m) | Direction of the foot line | Fitted foot spacing | Tape foot spacing |
|---|---|---|---|---:|---:|
| bench-left1 | A → B | (0.82, 0.00) | 0.0° (lies along +x) | 1.63 m | 1.75 m |
| bench-right1, front bench (table set) | C → D | (7.63, -0.70) | +2.3° | 1.71 m | 1.75 m |
| bench-right1, back bench (across the table) | E (one foot only) | (6.69, 1.65) | — | — | C→E is 2.39 m |
| bench-right2 | F → G | (8.07, 6.07) | -8.2° | 1.61 m | 1.75 m |
| bench-left2 | I → H | (0.62, 8.80) | -95.9° (lies roughly along y, at right angles to bench-left1) | 1.81 m | 1.75 m |

Angles are counter-clockwise from +x. bench-left1, bench-right1 and bench-right2 face roughly the same way. bench-left2 sits at right angles to them, beside the table near the central tree.

### Tape measurements taken on site (2026-11-25), not taken from the calibration

These come straight from the field tape. Use them to check the site plan on its own before aligning it.

| From → To | Tape distance |
|---|---:|
| A → B, C → D, F → G, H → I (one bench's feet) | 1.75 m each |
| B → C | 5.12 m |
| B → E | 5.27 m |
| B → F | 8.39 m |
| A → H / A → I | 7.94 m / 9.69 m (\*) |
| B → H / B → I | 8.04 m / 9.74 m (\*) |

(\*) Not taped. Carried over from the cam01a calibration. Accurate to about 10–20 cm.

---

## 3. Trees and other fixed objects

### 3a. Traced obstructions (from `obstructions_px.json`, projected to the ground)

These were traced in the raw frame as objects that hide people. Each base was projected through the same lens and homography the pipeline uses for detections.

| ID | What it is | Visible base, near side (x, y m) | Best estimate of centre (x, y m) | Notes |
|---|---|---|---|---|
| obstruction 2 | **Central plane tree** (large trunk in the round cobble tree pit, between bench-left1 and bench-left2's table) | left edge (0.96, 5.64), right edge (1.91, 5.41) | **(1.4, 5.8)** | Base is about 0.9–1 m wide including root flare. The centre sits about 0.3–0.4 m behind the visible front face. ±0.3 m. |
| obstruction 1 | Freestanding sign board on the paving (left of centre, beside the players' tables) | (-3.26, 12.17) to (-2.58, 12.53) | **(-3.0, 12.4)** | Thin object about 12 m from the camera. ±0.5 m. Not a tree. |

### 3b. A second tree, picked by Claude from the reference frame (not in the repo files)

The right-hand plane tree is not traced as an obstruction, so I picked its base and pit edge by eye on the undistorted reference frame (`homography/reference_frame.png`). At this distance, 5 px up or down in the image moves a point about 0.2 m along y, so treat these as **checks, not control points**.

| Feature | Undistorted pixel | x (m) | y (m) | Confidence |
|---|---|---:|---:|---|
| Right plane tree, trunk base, left edge | (2010, 400) | 7.71 | 4.06 | Fair |
| Right plane tree, trunk base, right edge | (2105, 400) | 8.52 | 3.64 | Fair |
| **Right plane tree, estimated trunk centre** | — | **8.2** | **4.1** | ±0.4 m |
| Right tree pit, front edge of cobble ring | (2060, 452) | 6.40 | 2.50 | Low |
| Right tree pit, left edge | (1930, 415) | 6.51 | 3.95 | Low |
| Right tree pit, right edge | (2190, 415) | 8.62 | 2.87 | Low |
| Central tree pit, front edge of cobble ring | (1300, 540) | -0.18 | 3.20 | Low |
| Central tree pit, left edge | (1155, 465) | -0.61 | 5.53 | Low |
| Central tree pit, right edge | (1560, 480) | 2.20 | 3.65 | Low |

Pit edges are lower confidence because the ring is low and partly hidden by people and benches. Use the trunk centres rather than the pits.

**Not usable from this frame:** the tree at the back left (its base is hidden behind the chess players), the tree at the far right edge (its base is off-frame or hidden), and the benches and tables along the left edge (their feet were never picked).

---

## 4. Camera

| | x (m) | y (m) | z (m) |
|---|---:|---:|---:|
| GoPro cam01c (fitted) | -2.67 | -3.63 | 2.51 (height, not measured; ±0.35 m) |

The camera looks about 30° down and slightly to the right (+x) of +y. Rachel's ESP32 (cam02c) is fitted in the same frame at (-2.51, -3.57), 1.78 m high, just below the GoPro.

---

## 5. How to align the site plan

1. **Check the drawing against the tape first.** The bench feet should be 1.75 m apart, and B→C should be 5.12 m, B→E 5.27 m and B→F 8.39 m. If the drawing doesn't match the tape, fix the drawing before aligning it.
2. **Use a similarity transform**: move, rotate and scale evenly, **with no shear and no mirroring**. Don't use a free affine or a rubber-sheet fit. It would bend the drawing to fit calibration error.
3. **Fit on several points, not two.** A least-squares fit on **A, B, C, D, E, H, I** is the most robust. Add F and G with less weight, or leave them out to use as checks. A, B, H and I are fixed by the tape alone, so they are the anchor. A, I and D give the widest triangle if you can only use three.
   - In Rhino: `Orient3Pt` (or `Orient` with scale) using A, I and D, then check the rest.
   - In QGIS: Georeferencer with a *Helmert* (similarity) transform, using the table in §2 as the target coordinates.
4. **Check the leftovers** on the points you didn't fit (F, G, the tree centres). Expect:
   - **about 10 cm** typical (the calibration's held-out RMS is 9.8 cm),
   - **up to 20–35 cm** at the far end of the study area (y > 10 m). Under ±1 cm tape noise and ±2 px picking noise, the ground moves a median 0.20 m and up to 0.34 m.
   - The calibration makes A→B 12 cm short and F→G 14 cm short compared with the tape. So if the drawing has true 1.75 m benches, those two will differ from the map by about that much. That gap is calibration error, not a drawing error.
5. **Don't use J–O to align.** They are corners of 12 cm hexagonal pavers. They scaled the calibration, but you can't tell one paver from another on a plan:

| Pt | Feature | x (m) | y (m) |
|---|---|---:|---:|
| J / K | hex paver corners, 12 cm apart | -0.62 / -0.53 | -2.36 / -2.28 |
| L / M | hex paver corners, 12 cm apart | 3.71 / 3.81 | -2.06 / -2.11 |
| N / O | hex paver corners, 12 cm apart | 0.04 / 0.04 | -1.16 / -1.28 |

---

## 6. Caveats

- **The calibration is provisional.** The lens profile is published data from another HERO5 Black, and the camera height was fitted, not measured. If the calibration is rebuilt (a checkerboard lens calibration, or a measured height), these coordinates will move a little and this sheet needs regenerating from the new `calibration_master.json`.
- **cam01c only.** cam01a and cam01b were filmed from roughly the same spot but were calibrated separately, so their frames are not guaranteed identical to this one.
- **Visual check:** `cam01c/homography/plan.png` shows A–O and the study area in this frame. `checks/people_plan_*.png` shows tracks in the same frame.

---

## Appendix: CSV for import

```csv
id,feature,x_m,y_m,x_ft,y_ft,confidence
A,bench-left1 left front foot,0.000,0.000,0.000,0.000,high
B,bench-left1 right front foot,1.632,0.000,5.354,0.000,high
C,bench-right1 front bench left foot,6.776,-0.735,22.230,-2.412,good
D,bench-right1 front bench right foot,8.484,-0.666,27.835,-2.185,good
E,bench-right1 back bench left foot,6.686,1.654,21.936,5.428,good
F,bench-right2 left front foot,7.269,6.188,23.849,20.303,fair
G,bench-right2 right front foot,8.866,5.958,29.089,19.547,fair
H,bench-left2 right foot,0.529,7.903,1.736,25.930,high
I,bench-left2 left foot,0.716,9.704,2.348,31.839,high
T1,central plane tree trunk centre (est.),1.4,5.8,4.6,19.0,check
T2,right plane tree trunk centre (est.),8.2,4.1,26.9,13.5,check
S1,sign board base (est.),-3.0,12.4,-9.8,40.7,check
CAM,GoPro cam01c ground position (fitted),-2.665,-3.633,-8.745,-11.920,info
```
