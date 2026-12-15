# Ground underlay report, 2026-12-14

Notebook `01_ground_underlay.ipynb` (question: behavioral map cam01a vs cam01c). Site `nycmancolumbuspark`. Numbers only: every image (backgrounds, mask checks, underlays) is in the git-ignored `local/`.

## Backgrounds

**cam01a** (2026-11-23): 198 frames used of 198 sampled every 15 s (0 skipped for special_note spans, 0 with no boxes within 0.5 s, 0 unreadable). Person-free samples per pixel: median 191. Fallback (< 15): 0.63% of in-frame pixels, 0.00% of the ground it keeps on the plan.

| clip_id | sampled | used | skipped_special_note | skipped_no_boxes_within | skipped_unreadable |
|---|---|---|---|---|---|
| nycmancolumbuspark_20261123_cam01a_02aa | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261123_cam01a_02ab | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261123_cam01a_02ac | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261123_cam01a_02ad | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261123_cam01a_02ae | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261123_cam01a_02af | 23 | 23 | 0 | 0 | 0 |

**cam01c** (2026-12-02): 253 frames used of 253 sampled every 15 s (0 skipped for special_note spans, 0 with no boxes within 0.5 s, 0 unreadable). Person-free samples per pixel: median 224. Fallback (< 15): 7.69% of in-frame pixels, 0.00% of the ground it keeps on the plan.

| clip_id | sampled | used | skipped_special_note | skipped_no_boxes_within | skipped_unreadable |
|---|---|---|---|---|---|
| nycmancolumbuspark_20261202_cam01c_01aa | 34 | 34 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ab | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ac | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ad | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ae | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01af | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ag | 35 | 35 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_01ah | 5 | 5 | 0 | 0 | 0 |
| nycmancolumbuspark_20261202_cam01c_02aa | 4 | 4 | 0 | 0 | 0 |

## Ground mask

Model `nvidia/segformer-b2-finetuned-ade-512-512`, ground classes {3: 'floor', 6: 'road', 9: 'grass', 11: 'sidewalk', 13: 'earth', 29: 'field', 46: 'sand', 52: 'path', 54: 'runway', 91: 'dirt track', 94: 'land'}; open/close 5 px, erosion 6 px, obstruction polygons subtracted, fallback pixels (dilated 25 px) dropped.

**cam01a**: kept 68.3% of the in-frame image. Largest predicted classes:

| class_id | class | share | kept_as_ground |
|---|---|---|---|
| 11 | sidewalk | 65.4% | True |
| 4 | tree | 13.1% | False |
| 69 | bench | 6.5% | False |
| 1 | building | 3.7% | False |
| 3 | floor | 3.0% | True |
| 17 | plant | 2.2% | False |
| 9 | grass | 1.8% | True |
| 20 | car | 1.8% | False |
| 13 | earth | 0.9% | True |
| 0 | wall | 0.5% | False |
| 6 | road | 0.4% | True |
| 43 | signboard | 0.3% | False |

**cam01c**: kept 69.1% of the in-frame image. Largest predicted classes:

| class_id | class | share | kept_as_ground |
|---|---|---|---|
| 11 | sidewalk | 61.9% | True |
| 13 | earth | 16.2% | True |
| 4 | tree | 8.2% | False |
| 17 | plant | 2.3% | False |
| 1 | building | 2.2% | False |
| 19 | chair | 1.9% | False |
| 12 | person | 1.9% | False |
| 20 | car | 1.4% | False |
| 0 | wall | 0.8% | False |
| 6 | road | 0.6% | True |
| 115 | bag | 0.5% | False |
| 90 | airplane | 0.5% | False |

## Warp check

- cam01a: 17 picked points warped as dots; vs H(pixel) max 1.0 cm; vs surveyed position median 0.8 cm, max 1.7 cm.
- cam01c: 14 picked points warped as dots; vs H(pixel) max 1.3 cm; vs surveyed position median 0.3 cm, max 1.3 cm.

## Ground per image pixel (sharpness)

Side of the ground patch one undistorted image pixel covers (√ of m² per pixel, from H's Jacobian), median over the kept ground in each 1 m distance band from the camera. It ignores the fisheye stretch (undistorted pixels near the frame edge are interpolated, so the true detail there is lower).

- cam01a: > 1 cm from 8 m, > 2 cm from 13 m, <= 5 cm everywhere (kept to 20 m). Straight ahead, one pixel covers (along the line of sight × across): 4 m 0.7×0.4 cm, 6 m 1.2×0.5 cm, 8 m 2.0×0.7 cm, 10 m 3.0×0.8 cm, 12 m 4.2×0.9 cm, 15 m 6.3×1.2 cm, 20 m 10.8×1.5 cm.
- cam01c: > 1 cm from 8 m, > 2 cm from 13 m, <= 5 cm everywhere (kept to 20 m). Straight ahead, one pixel covers (along the line of sight × across): 4 m 0.8×0.4 cm, 6 m 1.5×0.6 cm, 8 m 2.4×0.7 cm, 10 m 3.6×0.9 cm, 12 m 5.0×1.1 cm, 15 m 7.4×1.3 cm, 20 m 12.6×1.7 cm.

The along-sight length is what limits reading: ground detail streaks radially once it passes ~5 cm.

## Coverage (m²)

| combine | region | region_m2 | from_cam01c_m2 | from_cam01a_m2 | neither_m2 | share_cam01c | share_cam01a | share_neither | fallback_share_of_underlay |
|---|---|---|---|---|---|---|---|---|---|
| primary_fill | both views <= MAX_RANGE_M | 399.9 | 170.0 | 82.2 | 147.8 | 0.425 | 0.205 | 0.37 | 0.0 |
| primary_fill | both study areas | 378.0 | 152.3 | 73.9 | 151.8 | 0.403 | 0.195 | 0.402 | 0.0 |
| sharpest | both views <= MAX_RANGE_M | 399.9 | 86.8 | 165.3 | 147.8 | 0.217 | 0.413 | 0.37 | 0.0 |
| sharpest | both study areas | 378.0 | 69.2 | 157.0 | 151.8 | 0.183 | 0.415 | 0.402 | 0.0 |

Underlay saved for 02: `primary_fill`, 0.02 m/px, feather 0.3 m.
