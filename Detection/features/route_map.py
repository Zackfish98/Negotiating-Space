"""Traveler route map per camera position (imported, never run; built by
Naming_Behaviors/7.2_build_route_map.py). Read by the registry's route_similarity.

Representation: a gridded direction field. For every ground cell (CELL_M), a histogram of the
directions traveler paths take through it (N_DIRS bins, metres of path per bin), spread over
neighbouring cells (SPREAD_M), plus how many distinct traveler tracks pass the cell.

Why a field and not corridors: it gives a degree, not yes/no ("no one is ever going to go along
the same route"); walking beside a route or across it scores partly; it scores any slice of a
track step by step (an approach or an after-segment), where corridors need whole-trajectory
clustering that breaks on partial tracks; and it handles branching and two-way paths.

Similarity of a path (or a slice of one):
    for each step of the path (resampled every STEP_M along the smoothed positions):
        match = the cell's traveler flow within ±ANGLE_FULL_DEG of the step's direction (fading to 0
                at ANGLE_ZERO_DEG) / the same measured in the cell's strongest direction, so either way
                along a two-way path scores near 1 and crossing it scores low
        established = min(1, the cell's distinct traveler tracks / MIN_TRACKS)
        step score = match × established
    route_similarity = mean step score weighted by step length; NaN under MIN_PATH_M of path.
    Frames in a stop are left out first (standing jitter would add short steps in random directions).

    from route_map import RouteMap
    rm = RouteMap.load(cfg)                 # None if 7.2 hasn't been run
    s = rm.similarity(frames)               # frames: one track's rows (or a slice), with sx / sy
"""
import json
import math

import numpy as np


def map_path(cfg):
    return cfg["calib_dir"] / "route_map" / f"{cfg['camera']}_route_map.json"


def resample(xy, step):
    """Points every `step` m along a polyline (NaN rows dropped). Returns (points, headings rad)."""
    xy = np.asarray(xy, float)
    xy = xy[~np.isnan(xy).any(1)]
    if len(xy) < 2:
        return np.empty((0, 2)), np.empty(0)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < step:
        return np.empty((0, 2)), np.empty(0)
    s = np.arange(0, cum[-1], step)
    pts = np.column_stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])])
    d = np.diff(pts, axis=0)
    return pts[:-1] + d / 2, np.arctan2(d[:, 1], d[:, 0])


class RouteMap:
    def __init__(self, d):
        self.d = d
        s = d["settings"]
        self.cell, self.n_dirs = float(s["CELL_M"]), int(s["N_DIRS"])
        self.step, self.min_tracks, self.min_path = float(s["STEP_M"]), int(s["MIN_TRACKS"]), float(s["MIN_PATH_M"])
        self.a_full, self.a_zero = math.radians(s["ANGLE_FULL_DEG"]), math.radians(s["ANGLE_ZERO_DEG"])
        self.x0, self.y0 = float(d["origin"][0]), float(d["origin"][1])
        self.H = np.array(d["flow"], float)  # (ny, nx, n_dirs) metres of traveler path per direction
        self.N = np.array(d["n_tracks_per_cell"], float)  # (ny, nx) distinct traveler tracks within SPREAD_M
        self.centers = (np.arange(self.n_dirs) + 0.5) * 2 * math.pi / self.n_dirs - math.pi
        dc = np.abs((self.centers[:, None] - self.centers[None, :] + math.pi) % (2 * math.pi) - math.pi)
        cone = np.clip((self.a_zero - dc) / (self.a_zero - self.a_full), 0, 1)  # (dir, bin) weights
        self.peak = (self.H @ cone.T).max(axis=2)  # (ny, nx) flow in the cell's strongest direction

    @classmethod
    def load(cls, cfg):
        p = map_path(cfg)
        return cls(json.load(open(p))) if p.exists() else None

    def _cell(self, pts):
        ix = np.floor((pts[:, 0] - self.x0) / self.cell).astype(int)
        iy = np.floor((pts[:, 1] - self.y0) / self.cell).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.H.shape[1]) & (iy < self.H.shape[0])
        return ix, iy, ok

    def step_scores(self, pts, headings):
        ix, iy, ok = self._cell(pts)
        out = np.zeros(len(pts))
        for k in np.flatnonzero(ok):
            h, peak = self.H[iy[k], ix[k]], self.peak[iy[k], ix[k]]
            if peak <= 0:
                continue
            delta = np.abs((self.centers - headings[k] + math.pi) % (2 * math.pi) - math.pi)
            w = np.clip((self.a_zero - delta) / (self.a_zero - self.a_full), 0, 1)
            out[k] = min(1.0, (h * w).sum() / peak) * min(1.0, self.N[iy[k], ix[k]] / self.min_tracks)
        return out

    def similarity(self, frames):
        """route_similarity of a track or any slice of one (rows sorted by time)."""
        cols = ("sx", "sy") if "sx" in frames else ("position_x", "position_y")
        if "in_stop" in frames:  # standing jitter would add short steps in random directions
            frames = frames[~frames["in_stop"].astype(bool)]
        pts, hd = resample(frames[list(cols)].to_numpy(float), self.step)
        if len(pts) * self.step < self.min_path:
            return math.nan
        return float(self.step_scores(pts, hd).mean())  # equal step lengths = length-weighted
