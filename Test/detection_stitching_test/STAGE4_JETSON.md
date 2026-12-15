# Stage 4: does the winner run on a Jetson Orin Nano? (not built; what to measure)

Stage 1 gives each config a rough **device class** (light / medium / heavy) from this Mac. This stage measures it on
the board. Nothing here is code yet: it is the benchmark plan, to run once stages 1–3 have picked the 2–3 finalists.

## The board and the target

- **Jetson Orin Nano 8 GB** (the 4 GB version only if the 8 GB one passes easily). JetPack 6.x, power mode **MAXN
  (Super)** and **15 W**, both reported; fan on; `jetson_clocks` on for the runs.
- **Target: 5–10 processed frames per second** for the whole per-frame chain (decode → detect → cascade → colour). The
  tracker and stitching run on the CPU at a fraction of that cost and are measured separately.
- Footage as it is now: 2704×1520 GoPro HEVC/H.264, plus a 1920×1080 clip (what a fixed camera on the board would most
  likely record).

## What to benchmark, per finalist

| step | what | why |
|---|---|---|
| decode | NVDEC through GStreamer / `nvv4l2decoder`, frames to GPU memory | on the Mac, decoding 2.7K costs as much as a light model |
| pose model | each finalist's model × input size, **TensorRT FP16** and **INT8** | the main cost |
| tiling | the tiles of one frame as **one batch** (engine built with that batch size) | tiles in a loop are much slower than a batch |
| seg / head voters | full frame vs **on crops only** (the cascade): crops padded to a fixed size (e.g. 320 or 640) and batched, with a max of N crops per frame | crops vary in number; fixed shapes keep TensorRT fast |
| colour | `hue_features` (or the stage 2 winner) on the CPU, per detection | numpy on the Arm cores: measure with 20–40 people in frame |
| whole chain | frames per second at steady state, GPU / CPU load, power (`tegrastats`), temperature after 30 min | thermal throttling shows only after minutes |

Report **median and 95th percentile ms per frame**, and frames per second at the busiest minute (most people in frame:
cascade cost grows with crowding).

## TensorRT: FP16 and INT8

- Export: `yolo export model=<pose>.pt format=engine half=True imgsz=<h>,<w> batch=<n> device=0` on the board itself
  (engines are tied to the device and TensorRT version).
- **INT8** needs a calibration set: 300–500 frames from both camera positions, all hours, busy and quiet
  (`int8=True data=<yaml>`). Re-score the stage 1 GT frames with the INT8 engine: **accept INT8 only if recall at IoU 0.5
  drops ≤ 1 point** (far, small people suffer first; check the far band and the < 80 px row).
- **Keypoints:** check that torso / leg keypoint usability (KP_MIN 0.5) holds in FP16 / INT8, because stage 2's colour depends on it.
- Rectangular input (e.g. 1920×1088 or 2720×1536) instead of square letterboxing: fewer pixels for the same scale.

## Input sizes to try

- The stage 1 winner's size, and one step down (e.g. native → 1920; 1920 → 1280).
- **Split by distance** (from the capture-settings test): the far band (the top ~35% of the frame, where the chess
  tables are) at native, the rest at 1280. That is two engines, or a crop plus a downscaled frame, batched.
- Tiles: 2×2 / 3×2 of the native frame, batched, vs the single native frame.

## The cascade on the board

1. Pose on the whole frame at the light / medium size (TensorRT FP16).
2. Boxes with `T_LOW ≤ conf < T_HIGH` → crops (padded, at least 256 px) → **seg or head engine on a fixed-size batch**
   of up to N crops (pad the batch). Measure N = 4, 8, 16 and what share of frames overflows N at the busiest minute.
3. Head-aware NMS and the gate: CPU, negligible.
4. Possible people (heads without a pose box): only counted, never tracked, so they cost nothing on the board.

Measure the cascade's **average and worst-case** cost: it is cheap on a quiet frame and expensive in a crowd, which is
exactly when it matters.

## Licences to settle before any deployment

- Ultralytics YOLOv8 / YOLO11 code and weights: **AGPL-3.0** (or an Ultralytics Enterprise licence).
- The head detector, if a finalist uses it (Idiap HeadTracking): **CC BY-NC 4.0, non-commercial only**, trained on
  datasets incl. CrowdHuman (research terms).

## Pass / fail

A finalist passes when the whole chain holds **≥ 5 fps at the busiest minute** in 15 W mode for 30 minutes, with recall
within 1 point of its Mac score. If none passes: the far-band split, fewer tiles, or cascades on fewer frames (every
other frame, relying on the tracker in between) are the next things to try, in that order.
