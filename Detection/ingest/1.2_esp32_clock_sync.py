"""1.2 ESP32 clock sync: give each ESP32 clip a start time, from a few anchors found by eye plus a
matching search against a GoPro filmed at the same time.

Why: the ESP32 has no clock (file dates are copy times). It recorded short clips (about 10 s each,
numbered in order) with unknown pauses between them.

What you do (anchors): find a few moments that are clearly the same in both cameras (someone
walking past the bench, a dog, a bag put down, the heat packs being handed out) and write them in
<CAMERA>/clock_sync/anchors.csv:
    esp32_clip, esp32_second, gopro_clip, gopro_second, note
    158,        4.0,          01aa,       131.5,        man in red jacket passes bench corner B
  esp32_clip   = the ESP32 file number (clip158.mp4 -> 158); esp32_second = seconds into that file
  gopro_clip   = the GoPro chapter (01aa ... 02aa) or a full clip_id; gopro_second = seconds into that file
Three to five anchors spread over the afternoon is enough (first clip, last clip, a few between).
Two anchors in ONE ESP32 clip (start and end of a walk) also measure how fast its video runs.

What this does:
  1. Each clip's first guess comes from the anchors: clips between two anchors share the time
     between them in proportion to their lengths, with equal pauses.
  2. Around that guess (+- WINDOW_S) it searches for the time where people WALKING in the ESP32
     clip line up with people walking in the GoPro, at the same place and in the same direction
     (8.0 movement.csv.gz, same ground frame). People standing still are left out: they look the
     same at every moment. (Tested on GoPro windows: within +-60 s of a guess, 40 of 40 found to the
     second; with no guess over the whole afternoon, 16 of 20. The ESP32 clips with no anchors: not found.)
  3. Clips stay in order: each starts after the previous one ends.
  4. status: anchor (fixed by you), interpolated (between two anchors), extrapolated (before the first
     or after the last anchor: add an anchor there to pin it), matched (only with MATCH = True).
     gopro_recording = False where the GoPro wasn't recording (its 14:35-14:57 gap): no check possible.
WRITES  <CAMERA>/clock_sync/clock_sync.csv, clock_sync_report.txt, check_sheet.csv (where to look in
        both videos to confirm), and start_time / end_time in the manifest for this camera.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam02c"  # the ESP32 position
REFERENCE = "cam01c"  # the GoPro filmed at the same time (its 8.0 movement table is the clock)
DATE = "2026-12-02"
VIDEO_SPEED = None  # real seconds per ESP32 video second; None = from anchors if two share a clip, else 1.0
SPACING = "cycle"  # "cycle": clips start at a fixed interval between anchors (2026-12-02: one every 32.2 s, from
#                    Zach's 3 anchors; clip173's match fits it within 2 s); "duration": equal pauses after each clip
MATCH = False  # True: also search +- WINDOW_S for walkers lining up with the GoPro. Off: on the ESP32 it did not find
#                the 3 known anchor times (z 0-3 at the truth; 6-26 walking points per clip in the shared ground)
WINDOW_S = 60  # search +- this around each clip's guess from the anchors
NO_ANCHOR_SEARCH = ("13:20:00", "15:10:00")  # without anchors: search the whole afternoon (weak: see report)
CELL_M = 0.5  # grid cell
BLUR_M = 0.75  # the two cameras' ground positions differ by about 0.2-0.5 m
MOVING_MS = (0.4, 3.0)  # walking speeds used (m/s)
TRUSTED = ("ankle", "proportion", "box")  # ESP32 position sources used
PEAK_SEP_S = 10  # the runner-up peak must be at least this far from the best
Z_OK, MARGIN_OK = 7.0, 1.5  # on GoPro test windows: 80% of true times pass, 7% of wrong windows do
N_CHECK = 12  # clips on the check sheet (spread over the afternoon, plus a sample of interpolated ones)
# ===========================================================================


def clock_s(s):
    h, m, x = str(s).split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


def clock(t):
    t = int(round(float(t)))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"  # manifest times are whole seconds (day_assembly)


def main():
    import cv2
    from shapely.geometry import Point, shape

    site = ROOT / "Data" / "Sites" / SITE
    out_dir = site / CAMERA / "clock_sync"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- ground both cameras see, on a grid ----
    poly = lambda c: shape(json.load(open(site / c / "study_area_ground.geojson"))["features"][0]["geometry"])
    both = poly(CAMERA).intersection(poly(REFERENCE))
    x0, y0, x1, y1 = both.bounds
    nx, ny = int(np.ceil((x1 - x0) / CELL_M)), int(np.ceil((y1 - y0) / CELL_M))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + .5) * CELL_M, y0 + (np.arange(ny) + .5) * CELL_M, indexing="ij")
    inside = np.array([both.contains(Point(a, b)) for a, b in zip(gx.ravel(), gy.ravel())]).reshape(nx, ny)

    def walking(x, y, vx, vy):
        sp = np.hypot(vx, vy)
        i, j = np.floor((x - x0) / CELL_M).astype(int), np.floor((y - y0) / CELL_M).astype(int)
        ok = (sp > MOVING_MS[0]) & (sp < MOVING_MS[1]) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        ok[ok] &= inside[i[ok], j[ok]]
        sp = np.where(sp > 0, sp, 1)
        return ok, i, j, vx / sp, vy / sp

    # ---- GoPro: direction field of walking people per second ----
    cov = pd.read_csv(site / "reports" / "tables" / "coverage.csv")
    cov = cov[(cov.camera == REFERENCE) & (cov.date == DATE) & cov.processed.astype(bool)]
    man = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", dtype=str, keep_default_na=False)
    use0 = man.set_index("clip_id")["usable_start_s"].replace("", "0").astype(float)
    cov = cov.assign(clip_start_s=cov.start_s - cov.clip_id.map(use0).fillna(0))  # clock at the file's 0 s
    M = pd.read_csv(site / "reports" / "tables" / "movement.csv.gz")
    M = M[(M.camera == REFERENCE) & (M.date == DATE) & M.x.notna()].sort_values(["person_id", "t_s"])
    g = M.groupby("person_id")
    dt = g.t_s.diff()
    vx, vy = (g.x.diff() / dt).fillna(0).to_numpy(), (g.y.diff() / dt).fillna(0).to_numpy()
    T0 = int(clock_s(NO_ANCHOR_SEARCH[0])) - 600
    nT = int(clock_s(NO_ANCHOR_SEARCH[1])) - T0 + 600
    t = np.floor(M.t_s.to_numpy()).astype(int) - T0
    ok, i, j, ux, uy = walking(M.x.to_numpy(), M.y.to_numpy(), vx, vy)
    ok &= (t >= 0) & (t < nT)
    Gx = np.zeros((nT, nx, ny), np.float32)
    Gy = np.zeros_like(Gx)
    np.add.at(Gx, (t[ok], i[ok], j[ok]), ux[ok])
    np.add.at(Gy, (t[ok], i[ok], j[ok]), uy[ok])
    sig = BLUR_M / CELL_M * 2
    for k in np.unique(t[ok]):
        Gx[k] = cv2.GaussianBlur(Gx[k], (0, 0), sig)
        Gy[k] = cv2.GaussianBlur(Gy[k], (0, 0), sig)
    Gx -= Gx.mean(0)  # remove the usual direction of each path: only this moment's walkers count
    Gy -= Gy.mean(0)
    covered = np.zeros(nT, bool)
    for r in cov.itertuples():
        covered[max(0, int(r.start_s) - T0):max(0, int(np.ceil(r.end_s)) - T0)] = True

    # ---- ESP32 clips ----
    rows = man[(man.camera_position_id == CAMERA) & (man.date == DATE)].copy()
    rows["n"] = rows.clip_id.str.rsplit("_", n=1).str[1].astype(int)
    rows = rows.sort_values("n").reset_index(drop=True)
    n = len(rows)
    dur = rows.duration_s.astype(float).to_numpy()

    # anchors
    apath = out_dir / "anchors.csv"
    A = pd.read_csv(apath) if apath.exists() else pd.DataFrame(columns=["esp32_clip", "esp32_second", "gopro_clip", "gopro_second", "note"])
    if len(A):
        def gopro_clock(c, s):
            c = str(c)
            r = cov[(cov.clip_id == c) | cov.clip_id.str.endswith("_" + c)]
            if not len(r):
                raise SystemExit(f"anchors.csv: GoPro clip {c} is not a processed {REFERENCE} clip on {DATE}")
            return float(r.clip_start_s.iloc[0]) + float(s)
        A["clock_s"] = [gopro_clock(c, s) for c, s in zip(A.gopro_clip, A.gopro_second)]
        A["k"] = A.esp32_clip.astype(int).map({v: k for k, v in enumerate(rows.n)})
        if A.k.isna().any():
            raise SystemExit(f"anchors.csv: ESP32 clips not in the manifest: {A.esp32_clip[A.k.isna()].tolist()}")
        A["k"] = A.k.astype(int)
    speed = VIDEO_SPEED
    if speed is None:
        sp = []
        for _, a in (A.groupby("k") if len(A) else []):
            if len(a) >= 2 and np.ptp(a.esp32_second) > 2:
                sp.append(np.ptp(a.clock_s) / np.ptp(a.esp32_second))
        speed = float(np.median(sp)) if sp else 1.0
    real = dur * speed

    # first guess per clip
    guess = np.full(n, np.nan)
    fixed = np.zeros(n, bool)
    if len(A):
        st = A.assign(start=A.clock_s - A.esp32_second * speed).groupby("k").start.median()
        for k, s in st.items():
            guess[k], fixed[k] = s, True
        ks = np.array(sorted(st.index))
        cum = np.r_[0, np.cumsum(real)]
        gaps, cycles = [], []
        for a, b in zip(ks[:-1], ks[1:]):
            cyc = (guess[b] - guess[a]) / (b - a)  # start to start
            gap = (guess[b] - guess[a] - (cum[b] - cum[a])) / (b - a)  # end to start
            cycles.append(cyc), gaps.append(gap)
            for k in range(a + 1, b):
                guess[k] = guess[a] + (cyc * (k - a) if SPACING == "cycle" else (cum[k] - cum[a]) + gap * (k - a))
        cyc_edge = float(np.median(cycles)) if cycles else float(np.median(real)) + 1.0
        gap_edge = float(np.median(gaps)) if gaps else 1.0
        for k in range(ks[0] - 1, -1, -1):
            guess[k] = guess[k + 1] - (cyc_edge if SPACING == "cycle" else real[k] + gap_edge)
        for k in range(ks[-1] + 1, n):
            guess[k] = guess[k - 1] + (cyc_edge if SPACING == "cycle" else real[k - 1] + gap_edge)
        win = np.where(fixed, 1, WINDOW_S if MATCH else 0)
    else:
        guess[:] = (clock_s(NO_ANCHOR_SEARCH[0]) + clock_s(NO_ANCHOR_SEARCH[1])) / 2
        win = np.full(n, (clock_s(NO_ANCHOR_SEARCH[1]) - clock_s(NO_ANCHOR_SEARCH[0])) / 2)

    feat = site / CAMERA / "features"
    info = []
    for k, r in rows.iterrows():
        f = feat / f"{r.clip_id}_features_frames.csv"
        score = np.zeros(nT, np.float32)
        nw = 0
        if f.exists():
            F = pd.read_csv(f, usecols=["track_id", "t_s", "position_x", "position_y", "position_source"])
            F = F[F.position_source.isin(TRUSTED) & F.position_x.notna()]
            F = F.assign(s=np.floor(F.t_s * speed).astype(int))
            P = F.groupby(["track_id", "s"], as_index=False)[["position_x", "position_y"]].mean().sort_values(["track_id", "s"])
            gp = P.groupby("track_id")
            d = gp.s.diff()
            ok, i, j, ux, uy = walking(P.position_x.to_numpy(), P.position_y.to_numpy(),
                                       (gp.position_x.diff() / d).fillna(0).to_numpy(), (gp.position_y.diff() / d).fillna(0).to_numpy())
            nw = int(ok.sum())
            for s, a, b, u, v in zip(P.s.to_numpy()[ok], i[ok], j[ok], ux[ok], uy[ok]):
                score[: nT - s] += Gx[s:, a, b] * u + Gy[s:, a, b] * v
        lo, hi = int(max(0, guess[k] - win[k] - T0)), int(min(nT, guess[k] + win[k] - T0 + 1))
        m = np.zeros(nT, bool)
        m[lo:hi] = True
        m &= covered
        if not MATCH:
            m[:] = False
        z = np.full(nT, -np.inf)
        if m.sum() > 5 and score[m].std() > 0:
            z[m] = (score[m] - score[m].mean()) / score[m].std()
        b = int(np.argmax(z)) if np.isfinite(z).any() else int(np.clip(guess[k] - T0, 0, nT - 1))
        far = m & (np.abs(np.arange(nT) - b) >= PEAK_SEP_S)
        runner = float(z[far].max()) if far.any() else -np.inf
        info.append(dict(clip_id=r.clip_id, clip=r.n, duration_s=dur[k], walking_points=nw, guess_s=guess[k],
                         searched=bool(m.any()), peak_s=T0 + b, peak_z=float(z[b]) if np.isfinite(z[b]) else np.nan,
                         margin=float(z[b] - runner) if np.isfinite(z[b]) and np.isfinite(runner) else np.nan))
    out = pd.DataFrame(info)
    clear = (out.peak_z >= Z_OK) & (out.margin >= MARGIN_OK)

    # ---- in order: clear peaks where they exist, the guess elsewhere ----
    target = np.where(fixed, guess, np.where(clear, out.peak_s, guess))
    start = target.copy()
    for k in range(1, n):  # no clip starts before the previous one ends
        start[k] = max(start[k], start[k - 1] + real[k - 1])
    out["start_s"] = start
    if len(A):
        k_lo, k_hi = min(fixed.nonzero()[0]), max(fixed.nonzero()[0])
        between = (np.arange(n) > k_lo) & (np.arange(n) < k_hi)
    else:
        between = np.zeros(n, bool)
    ref = np.array([covered[int(np.clip(s0 - T0, 0, nT - 1))] for s0 in start])
    out["status"] = np.where(fixed, "anchor", np.where(clear & MATCH, "matched",
                             np.where(between, "interpolated", "extrapolated")))
    out["gopro_recording"] = ref
    if not len(A):
        out["status"] = "unsynced"
    out["shifted_for_order_s"] = start - target
    out["start_clock"] = out.start_s.map(clock)
    out["end_clock"] = (out.start_s + real).map(clock)
    out["pause_before_s"] = out.start_s - (out.start_s.shift() + pd.Series(real).shift())
    out["video_speed"] = speed
    out.to_csv(out_dir / "clock_sync.csv", index=False)

    # ---- check sheet ----
    def gopro_at(t):
        g = cov[(cov.start_s <= t) & (cov.end_s > t)]
        if not len(g):
            return "", ""
        return g.clip_id.iloc[0].rsplit("_", 1)[1], round(t - float(g.clip_start_s.iloc[0]), 1)
    interp = np.where(out.status == "interpolated")[0]
    pick = set(np.linspace(0, n - 1, N_CHECK).round().astype(int))
    sheet = []
    for k in sorted(pick):
        r = out.iloc[k]
        mid = r.duration_s / 2
        gc, gs = gopro_at(r.start_s + mid * speed)
        sheet.append(dict(esp32_clip=f"clip{r['clip']}.mp4", esp32_second=round(mid, 1), gopro_clip=gc, gopro_second=gs,
                          clock=clock(r.start_s + mid * speed), status=r.status, same_people_same_places="", notes=""))
    pd.DataFrame(sheet).to_csv(out_dir / "check_sheet.csv", index=False)

    # ---- manifest (only with anchors) ----
    if len(A):
        man = man.set_index("clip_id")
        for r in out.itertuples():
            man.loc[r.clip_id, "start_time"] = r.start_clock
            man.loc[r.clip_id, "end_time"] = r.end_clock
            man.loc[r.clip_id, "notes"] = (man.loc[r.clip_id, "notes"].split(" | clock")[0]
                                           + f" | clock: 1.2 sync to {REFERENCE}, {r.status}")
        man.reset_index().to_csv(ROOT / "Data" / "footage_manifest.csv", index=False)

    c = out.status.value_counts().to_dict()
    L = [f"1.2 ESP32 clock sync: {SITE} {CAMERA} to {REFERENCE}, {DATE}",
         f"Anchors: {len(A)} in {len(set(A.k)) if len(A) else 0} clips; video speed {speed:.3f} real s per video s"
         + (" (assumed)" if VIDEO_SPEED is None and speed == 1.0 else ""),
         f"Spacing: {SPACING}" + (f" (one clip every {cyc_edge:.2f} s outside the anchors)" if len(A) and SPACING == "cycle" else "")
         + (f"; search +-{WINDOW_S} s for walkers lining up with {REFERENCE}" if MATCH else "; no matching search (MATCH = False)"),
         f"Clips while {REFERENCE} was not recording: {int((~out.gopro_recording).sum())}",
         f"Clips: {n}; " + ", ".join(f"{k} {v}" for k, v in c.items()),
         f"First clip {out.start_clock.iloc[0]}, last ends {out.end_clock.iloc[-1]}; pause between clips median "
         f"{out.pause_before_s.median():.1f} s",
         "" if len(A) else "NO ANCHORS: the manifest was not changed. Searching the whole afternoon for a 10 s clip "
         "does not find the ESP32 clips (2026-12-14: best times scattered, not in clip order). Add anchors.csv.",
         "Confirm check_sheet.csv by eye, then run 7.0."]
    (out_dir / "clock_sync_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
