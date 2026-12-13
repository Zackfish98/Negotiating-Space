"""Shoulder-height yardstick per camera position (imported, never run; built by Naming_Behaviors/7.0_assemble_day_and_references.py).

How tall upright people's shoulders are at each spot of the ground, so a person whose hip
angle can't be read (knees hidden) can be compared with them: shoulder_height_ratio_local =
the person's shoulder height / the typical upright shoulder height at that spot.

Yardstick from upright people for now (hip angle >= bg.UPRIGHT_HIP_DEG, an ankle visible:
walkers and standers both count). Later to be weighted by Standing confidence once Standing
is calibrated (Zach, 2026-12-11). Built once per camera position and applied to all rules
evenly, like the homography.

    from height_map import HeightMap
    hm = HeightMap.load(cfg)                     # None if 7.0 hasn't been run
    ref_m, radius_m, n_tracks, source = hm.lookup(x, y)
    ratio = hm.frame_ratios(frames)              # per frame: shoulder_h / reference at its position

Lookup: tracks whose upright frames fall in cells within the radius each give one value (their
median shoulder height there), and the reference is the median over tracks, so one person who
stands in a cell for minutes counts once. The radius widens from START_RADIUS_M by
RADIUS_STEP_M until at least MIN_TRACKS distinct tracks, up to MAX_RADIUS_M; beyond that the
camera-wide median (source "camera_wide").
"""
import json
import math
from pathlib import Path

import numpy as np


def map_path(cfg):
    return cfg["calib_dir"] / "height_map" / f"{cfg['camera']}_height_map.json"


class HeightMap:
    def __init__(self, d):
        self.d = d
        s = d["settings"]
        self.cell = float(s["CELL_M"])
        self.min_tracks = int(s["MIN_TRACKS"])
        self.r0, self.dr, self.rmax = float(s["START_RADIUS_M"]), float(s["RADIUS_STEP_M"]), float(s["MAX_RADIUS_M"])
        self.camera_wide = float(d["camera_wide_median_m"])
        cells = d["cells"]
        self.cx = np.array([c["x"] for c in cells], float)
        self.cy = np.array([c["y"] for c in cells], float)
        # per cell: arrays of (track index, that track's median shoulder height in the cell)
        self.ct = [np.array([e[0] for e in c["tracks"]], int) for c in cells]
        self.ch = [np.array([e[1] for e in c["tracks"]], float) for c in cells]
        self._cache = {}

    @classmethod
    def load(cls, cfg):
        p = map_path(cfg)
        return cls(json.load(open(p))) if p.exists() else None

    def lookup(self, x, y):
        """(reference_m, radius_used_m, n_tracks, source) at ground point (x, y)."""
        if x is None or y is None or math.isnan(x) or math.isnan(y):
            return math.nan, math.nan, 0, "no_position"
        key = (round(x / self.cell), round(y / self.cell))  # same answer within a cell
        if key in self._cache:
            return self._cache[key]
        qx, qy = key[0] * self.cell, key[1] * self.cell
        d = np.hypot(self.cx - qx, self.cy - qy)
        r = self.r0
        out = None
        while r <= self.rmax + 1e-9:
            idx = np.flatnonzero(d <= r)
            if len(idx):
                t = np.concatenate([self.ct[i] for i in idx])
                h = np.concatenate([self.ch[i] for i in idx])
                tracks = np.unique(t)
                if len(tracks) >= self.min_tracks:
                    per_track = [np.median(h[t == k]) for k in tracks]
                    out = (float(np.median(per_track)), r, int(len(tracks)), "local")
                    break
            r += self.dr
        if out is None:
            out = (self.camera_wide, math.nan, 0, "camera_wide")
        self._cache[key] = out
        return out

    def frame_ratios(self, frames):
        """shoulder_h / local reference, per frame (NaN without shoulder_h or position)."""
        ref = np.array([self.lookup(x, y)[0] for x, y in zip(frames["position_x"], frames["position_y"])], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return frames["shoulder_h"].to_numpy(float) / ref
