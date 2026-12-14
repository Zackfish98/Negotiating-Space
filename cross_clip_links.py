"""Cross-clip ID links: join one person's tracks across consecutive short clips by position and clothing colour.

HOW TO USE: set the paths in SETTINGS below, then press Run (play button). No Terminal input.
For cameras that record short clips with gaps (cam02c: ~11 s every 32 s), where 4.0 tracks people
only inside a clip, so the same person gets a new person_id in every clip.

METHOD (per pair of consecutive clips N, N+1)
  1. People at the END of clip N (last WINDOW_S) and the START of clip N+1 (first WINDOW_S):
     median ground position (uncertainty_m <= MAX_UNCERTAINTY_M), at least MIN_ROWS rows.
  2. Clothing colour: for up to 3 frames per person, crop the torso below the shoulders
     (keypoints 5 and 6) from the video and take an HSV histogram (12 x 6 x 6 bins).
     Colour distance = Bhattacharyya distance between the two people's mean histograms (0 same, 1 different).
  3. Candidate pairs: within MAX_DIST_M. One-to-one matching (Hungarian) on
     cost = distance (m) + 2 x colour distance (0.6 when a colour is missing).
  4. Label each matched pair:
       likely    colour distance <= LIKELY_COLOUR           -> linked
       possible  colour distance <= POSSIBLE_COLOUR, or no colour but <= 0.3 m and both slow -> not linked
       no        otherwise                                   -> not linked
     Thresholds from cam02c 2026-12-02: the same track 8 s apart had colour distance <= 0.37 in 75% of
     cases; different people at the same moment had >= 0.43 in 90% of cases.
  5. Chain likely links N -> N+1 -> ... into linked_id (the first person_id of the chain).
  When unsure, don't join: only "likely" links are used.

READS   FRAMES_CSV   handoff frame table (export_gathering_handoff.py): person_id, clip_id, frame, t_s,
                     position_x/y, uncertainty_m, speed, kp5/kp6 _x/_y/_c (true view, not mirrored)
        VIDEO_DIR    the clips as clip<NNN>.mp4 (the clip number is read from clip_id)
        EPISODES     optional: 7.1 v4 episodes (start_s, edge_before_s) to recover each clip's real start
                     when the frame table has no clock_s
WRITES  OUT_DIR/<TAG>_cross_clip_links.csv         every matched pair with distance, colour distance, label
        OUT_DIR/<TAG>_frames_linked.csv.gz         the frame table + clock_s (real, if found) + linked_id
        OUT_DIR/<TAG>_check_likely.png, _check_possible.png
                                                    torso crops side by side, to check by eye.
                                                    THESE SHOW PEOPLE: keep them off the repo.
"""
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ===================== SETTINGS: edit, then press Run =====================
FRAMES_CSV = "nycmancolumbuspark_20261202_cam02c_frames.csv.gz"
VIDEO_DIR = "1202_esp"            # folder with clip153.mp4 ... clip292.mp4
EPISODES = ["nycmancolumbuspark_20261202_cam02c_sitting_v4_episodes.csv",
            "nycmancolumbuspark_20261202_cam02c_standing_v4_episodes.csv"]  # [] if the frames have clock_s
OUT_DIR = "cross_clip_links"
TAG = "cam02c_20261202"
MIRRORED = True                   # the recorded video is mirrored; keypoints are in the true view
WINDOW_S = 2.0                    # seconds at the end / start of each clip to compare
MIN_ROWS = 3                      # a person needs this many rows in the window
MAX_UNCERTAINTY_M = 1.0           # ground positions used for distance
MAX_DIST_M = 1.0                  # candidate pairs: same place within this (m)
KP_MIN_CONF = 0.3                 # shoulder keypoints at least this confident
LIKELY_COLOUR = 0.35              # colour distance for a link
POSSIBLE_COLOUR = 0.50            # flagged but not linked
SLOW_SPEED_MS = 0.3
# ===========================================================================


def clip_number(clip_id):
    return int(re.search(r"(\d+)$", str(clip_id)).group(1))


def add_clock(fr):
    """clock_s (seconds since midnight): from the frame table, else from episodes, else blank."""
    if "clock_s" in fr and fr["clock_s"].notna().any():
        return fr, "frame table"
    if EPISODES:
        e = pd.concat([pd.read_csv(p) for p in EPISODES], ignore_index=True)
        e["cnum"] = e["clip_id"].map(clip_number)
        start = (e["start_s"] - e["edge_before_s"]).groupby(e["cnum"]).median()
        fr["clock_s"] = fr["cnum"].map(start) + fr["t_s"]
        return fr, f"episodes ({start.size} clips)"
    return fr, "none (clock_s left blank)"


def torso_hist(img, row, width):
    xs = [row.kp5_x, row.kp6_x]
    if MIRRORED:
        xs = [width - 1 - x for x in xs]
    ys = [row.kp5_y, row.kp6_y]
    sw = abs(xs[0] - xs[1])
    if sw < 8:
        return None, None
    x0, x1 = int(max(0, min(xs) - .1 * sw)), int(min(width - 1, max(xs) + .1 * sw))
    y0 = int(np.mean(ys))
    y1 = int(min(img.shape[0] - 1, y0 + 1.3 * sw))
    crop = img[y0:y1, x0:x1]
    if crop.size < 150:
        return None, None
    h = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h, 1, 0, cv2.NORM_L1)
    return h, cv2.resize(crop, (48, 64))


def clip_features(fr, c):
    """{'start'|'end': DataFrame per person: px, py, slow, hist, thumb}. Decodes the clip once."""
    x = fr[fr["cnum"] == c]
    sides = {"start": x[x["t_s"] <= x["t_s"].min() + WINDOW_S], "end": x[x["t_s"] >= x["t_s"].max() - WINDOW_S]}
    need = {}
    for s, r in sides.items():
        r = r[(r["kp5_c"] > KP_MIN_CONF) & (r["kp6_c"] > KP_MIN_CONF)]
        for p, g in r.groupby("person_id"):
            for q in g.iloc[np.linspace(0, len(g) - 1, min(3, len(g))).astype(int)].itertuples():
                need.setdefault(int(q.frame), []).append((s, p, q))
    found = {}
    path = Path(VIDEO_DIR) / f"clip{c}.mp4"
    if path.exists() and need:
        cap = cv2.VideoCapture(str(path))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        i = 0
        while i < max(need):
            if not cap.grab():
                break
            i += 1  # frame numbers in the table start at 1
            if i not in need:
                continue
            _, img = cap.retrieve()
            for s, p, q in need[i]:
                h, thumb = torso_hist(img, q, width)
                if h is not None:
                    e = found.setdefault((s, p), [[], thumb])
                    e[0].append(h)
    out = {}
    for s, r in sides.items():
        r = r[r["position_x"].notna() & (r["uncertainty_m"] <= MAX_UNCERTAINTY_M)]
        g = r.groupby("person_id").agg(px=("position_x", "median"), py=("position_y", "median"),
                                       slow=("speed", lambda v: (v.fillna(0) < SLOW_SPEED_MS).mean()), n=("frame", "size"))
        g = g[g["n"] >= MIN_ROWS].copy()
        g["hist"] = [np.mean(found[(s, p)][0], 0).astype("float32") if (s, p) in found else None for p in g.index]
        g["thumb"] = [found[(s, p)][1] if (s, p) in found else None for p in g.index]
        out[s] = g
    return out


def label(r):
    if pd.notna(r["colour_d"]):
        return "likely" if r["colour_d"] <= LIKELY_COLOUR else ("possible" if r["colour_d"] <= POSSIBLE_COLOUR else "no")
    return "possible" if (r["dist_m"] <= 0.3 and r["slow_a"] > .5 and r["slow_b"] > .5) else "no"


def match(F, clips):
    rows = []
    for a, b in zip(clips[:-1], clips[1:]):
        A, B = F[a]["end"], F[b]["start"]
        if not len(A) or not len(B):
            continue
        D = np.hypot(A["px"].values[:, None] - B["px"].values[None], A["py"].values[:, None] - B["py"].values[None])
        C = np.full(D.shape, np.nan)
        for i, ha in enumerate(A["hist"]):
            for j, hb in enumerate(B["hist"]):
                if D[i, j] <= MAX_DIST_M and ha is not None and hb is not None:
                    C[i, j] = cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)
        cost = np.where(D <= MAX_DIST_M, D + 2 * np.nan_to_num(C, nan=0.6), 99)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 99:
                rows.append({"clip_a": a, "clip_b": b, "person_a": A.index[i], "person_b": B.index[j],
                             "dist_m": round(float(D[i, j]), 3), "colour_d": round(float(C[i, j]), 3) if pd.notna(C[i, j]) else np.nan,
                             "slow_a": round(float(A["slow"].iloc[i]), 2), "slow_b": round(float(B["slow"].iloc[j]), 2),
                             "thumbs": (A["thumb"].iloc[i], B["thumb"].iloc[j])})
    L = pd.DataFrame(rows)
    L["link"] = L.apply(label, axis=1)
    return L


def chain(L, people):
    nxt = dict(zip(L.loc[L["link"] == "likely", "person_a"], L.loc[L["link"] == "likely", "person_b"]))
    has_prev = set(nxt.values())
    lid = {}
    for p in people:
        if p in has_prev:
            continue
        q = p
        lid[q] = p
        while q in nxt:
            q = nxt[q]
            lid[q] = p
    return lid


def sheet(L, kind, path, n=40):
    sub = L[(L["link"] == kind) & L["thumbs"].map(lambda t: t[0] is not None and t[1] is not None)]
    sub = sub.sample(min(n, len(sub)), random_state=1)
    cols, tiles = 8, []
    for r in sub.itertuples():
        t = np.full((84, 104, 3), 255, np.uint8)
        t[:64, 2:50], t[:64, 54:102] = r.thumbs
        cv2.putText(t, f"{r.colour_d:.2f} {r.dist_m:.2f}m", (2, 80), cv2.FONT_HERSHEY_SIMPLEX, .33, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = max(1, int(np.ceil(len(tiles) / cols)))
    S = np.full((rows * 88 + 24, cols * 108, 3), 255, np.uint8)
    cv2.putText(S, f"{kind}: left = end of clip, right = start of next (colour distance, metres)", (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
    for k, t in enumerate(tiles):
        S[24 + (k // cols) * 88:24 + (k // cols) * 88 + 84, (k % cols) * 108:(k % cols) * 108 + 104] = t
    cv2.imwrite(str(path), S)


def main():
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    fr = pd.read_csv(FRAMES_CSV)
    fr["cnum"] = fr["clip_id"].map(clip_number)
    fr, clock_source = add_clock(fr)
    clips = sorted(fr["cnum"].unique())
    missing = [int(c) for c in clips if not (Path(VIDEO_DIR) / f"clip{c}.mp4").exists()]
    F = {c: clip_features(fr, c) for c in clips}
    L = match(F, clips)
    lid = chain(L, fr["person_id"].unique())
    fr["linked_id"] = fr["person_id"].map(lid)
    L.drop(columns="thumbs").to_csv(out / f"{TAG}_cross_clip_links.csv", index=False)
    fr.drop(columns="cnum").to_csv(out / f"{TAG}_frames_linked.csv.gz", index=False)
    sheet(L, "likely", out / f"{TAG}_check_likely.png")
    sheet(L, "possible", out / f"{TAG}_check_possible.png", n=24)
    per = fr.groupby("linked_id")["cnum"].nunique()
    print(f"clock_s from: {clock_source}")
    print(f"clips: {len(clips)}; without video (position only): {missing if missing else 'none'}")
    print(f"pairs: {L['link'].value_counts().to_dict()}")
    print(f"people: {fr['person_id'].nunique()} person_ids -> {per.size} linked_ids; "
          f"in 2+ clips: {(per >= 2).sum()}; longest: {per.max()} clips")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
