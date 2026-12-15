"""Stage 3 of the detection + stitching test: the ESP32 linking check (step 3 c/d) and the overnight morning report.

Answer key (no hand labels): cam01c filmed the same benches without a break. A cam02c piece end is given the cam01c
person (8.0 movement table, from the pre-stage-3 backup) within KEY_M of its ground position at that clock second.
A link joining two ends with the same cam01c person is right, different people wrong, no cam01c person unverifiable.
cam01c's own ID switches make it a strong but imperfect key.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
SITE = "nycmancolumbuspark"
BACKUP = ROOT / "_backup_2026-12-14_pre_stage3" / "Data" / "Sites" / SITE
KEY_M = 1.0
STILL_MS = 0.3
EDGE_S = 2.0
PASS_WRONG_PER_100 = 5.0
PASS_STILL_RECALL = 0.60
VARIANTS = {  # 7.0 settings per variant, tried in this order; the first that passes is used on cam02c
    "i": {"LINK_MODE": "gapped", "LINK_SIGNATURE": "R"},
    "ii": {"LINK_MODE": "gapped", "LINK_SIGNATURE": "R",
           "R_LIMITS": {"mask": 0.31, "shoulder": 0.365, "mask_long": 0.31, "shoulder_long": 0.365}},
    "iii": {"LINK_MODE": "gapped", "LINK_SIGNATURE": "R", "LINK_STILL_ONLY": True},
    "iv": {},  # today's behaviour: no linking across pauses
}
VARIANT_TEXT = {"i": "mask/R, limits 0.34 (shoulder 0.40), 0.31 for gaps >= 10 s",
                "ii": "stricter limit 0.31 at all gaps (shoulder 0.365)",
                "iii": "variant i, still people only (speed < 0.3 m/s at both ends)",
                "iv": "no linking across pauses (today's behaviour)"}


def load_70(settings=None):
    spec = importlib.util.spec_from_file_location("s70", ROOT / "Naming_Behaviors" / "7.0_assemble_day_and_references.py")
    m = importlib.util.module_from_spec(spec)
    old = sys.argv
    sys.argv = ["7.0"]
    spec.loader.exec_module(m)
    sys.argv = old
    for k, v in (settings or {}).items():
        setattr(m, k, v)
    return m


class Key:
    """cam01c person at a ground position and clock second (8.0 movement table)."""

    def __init__(self, movement_csv=None, camera="cam01c"):
        m = pd.read_csv(movement_csv or BACKUP / "reports" / "tables" / "movement.csv.gz")
        m = m[(m.camera == camera) & m.x.notna()]
        self.by_t = {int(t): (g.x.to_numpy(float), g.y.to_numpy(float), g.person_id.to_numpy())
                     for t, g in m.groupby(m.t_s.round().astype(int))}

    def __call__(self, clock_s, p):
        if p is None or not np.all(np.isfinite(p)):
            return None
        best = (KEY_M + 1e-9, None)
        for t in (int(round(clock_s)), int(round(clock_s)) - 1, int(round(clock_s)) + 1):
            if t not in self.by_t:
                continue
            x, y, pid = self.by_t[t]
            d = np.hypot(x - p[0], y - p[1])
            j = int(np.argmin(d)) if len(d) else -1
            if j >= 0 and d[j] < best[0]:
                best = (d[j], pid[j])
            if best[1] is not None:
                break
        return best[1]


def end_point(r, which):
    p = r.get("pT1" if which == "last" else "pT0")
    if p is None or not np.all(np.isfinite(p)):
        p = r.get("p1" if which == "last" else "p0")
    return None if p is None else np.asarray(p, float)


def esp32_check(clips, cam="cam02c", key=None, log=print):
    """Step 3 c/d on the given cam02c clips (already through 4.0 with ENDS_FILE and 5.0). Returns (table, chosen
    variant, per-boundary details)."""
    from project_config import load_config

    cfg = load_config(SITE, cam)
    key = key or Key()
    m = load_70({"LINK_MODE": "gapped", "LINK_SIGNATURE": "R"})
    s40 = m.settings_40()
    clocks = m.da.clip_clock(cfg)
    clips = sorted([c for c in clips if c in clocks and (cfg["detections_dir"] / f"{c}_tracks.csv").exists()],
                   key=lambda c: clocks[c][2])
    P = {c: m.clip_pieces(cfg, c) for c in clips}
    # the answer key at every piece end
    K = {}
    for c in clips:
        for r in P[c][0]:
            tid = int(r["track_id"])
            K[(c, tid, "last")] = key(clocks[c][2] + r["t1"], end_point(r, "last"))
            K[(c, tid, "first")] = key(clocks[c][2] + r["t0"], end_point(r, "first"))
    pairs = []
    for a, b in zip(clips[:-1], clips[1:]):
        br, gap = m.pair_gap(clocks, a, b)
        if br:
            pairs.append((a, b, gap))
    # linkable people per boundary (same cam01c person at A's end and B's start, within the edge windows)
    linkable = []
    for a, b, gap in pairs:
        ta = P[a][1]
        A = [r for r in P[a][0] if r["t1"] >= ta - EDGE_S]
        B = [r for r in P[b][0] if r["t0"] <= EDGE_S]
        seen = set()
        for ra in A:
            ka = K[(a, int(ra["track_id"]), "last")]
            if ka is None:
                continue
            for rb in B:
                if K[(b, int(rb["track_id"]), "first")] == ka and ka not in seen:
                    seen.add(ka)
                    va, vb = ra.get("end_speed", np.nan), rb.get("start_speed", np.nan)
                    v = [x for x in (va, vb) if np.isfinite(x)]
                    linkable.append({"a": a, "b": b, "gap_s": gap, "pid": ka,
                                     "still": None if not v else bool(max(v) < STILL_MS)})
    LK = pd.DataFrame(linkable)
    rows, details = [], []
    n_pieces = sum(len(P[c][0]) for c in clips)
    key_people = len({v for v in K.values() if v is not None})
    for name, st in VARIANTS.items():
        m2 = load_70({"LINK_MODE": "gapped", "LINK_SIGNATURE": "R", "LINK_STILL_ONLY": False,
                      "LINK_ACROSS_GAPS": True, **st}) if st else None
        links = []
        if m2 is not None:
            for a, b, gap in pairs:
                fps = float(P[a][2]["process_fps"].iloc[0])
                L = m2.link_pair(P[a], P[b], fps, gap, s40)
                for r in L.itertuples():
                    ka, kb = K.get((a, int(r.track_a), "last")), K.get((b, int(r.track_b), "first"))
                    ra = next(x for x in P[a][0] if int(x["track_id"]) == int(r.track_a))
                    rb = next(x for x in P[b][0] if int(x["track_id"]) == int(r.track_b))
                    v = [x for x in (ra.get("end_speed", np.nan), rb.get("start_speed", np.nan)) if np.isfinite(x)]
                    links.append({"variant": name, "a": a, "b": b, "track_a": int(r.track_a), "track_b": int(r.track_b),
                                  "gap_s": gap, "colour": r.hue_distance, "signature": getattr(r, "signature", ""),
                                  "dist_m": r.dist_m, "verdict": "unverifiable" if ka is None or kb is None else
                                  ("right" if ka == kb else "wrong"), "pid": ka,
                                  "still": None if not v else bool(max(v) < STILL_MS)})
        LN = pd.DataFrame(links)
        details.append(LN)
        right = set(zip(LN.loc[LN.verdict == "right", "a"], LN.loc[LN.verdict == "right", "pid"])) if len(LN) else set()
        row = {"variant": name, "what": VARIANT_TEXT[name]}
        for grp, sel in (("all", None), ("still", True), ("moving", False)):
            lk = LK if sel is None or not len(LK) else LK[LK.still.map(lambda x: x is not None and bool(x) == sel)]
            ln = LN if sel is None or not len(LN) else LN[LN.still.map(lambda x: x is not None and bool(x) == sel)]
            r_ = int(sum((a_, p_) in right for a_, p_ in zip(lk.a, lk.pid))) if len(lk) else 0
            row.update({f"linkable_{grp}": len(lk), f"right_{grp}": r_, f"missed_{grp}": len(lk) - r_,
                        f"wrong_{grp}": int((ln.verdict == "wrong").sum()) if len(ln) else 0,
                        f"recall_{grp}": r_ / len(lk) if len(lk) else np.nan})
        row["links"] = len(LN)
        row["right_links"] = int((LN.verdict == "right").sum()) if len(LN) else 0
        row["wrong_links"] = int((LN.verdict == "wrong").sum()) if len(LN) else 0
        row["unverifiable"] = int((LN.verdict == "unverifiable").sum()) if len(LN) else 0
        row["wrong_per_100_right"] = 100 * row["wrong_links"] / row["right_links"] if row["right_links"] else (0.0 if not row["wrong_links"] else np.inf)
        row["pieces"] = n_pieces
        # people after chaining the links (each chain of pieces = one person)
        parent = {}
        for x in LN.itertuples() if len(LN) else []:
            parent[(x.b, x.track_b)] = (x.a, x.track_a)

        def root(z):
            while z in parent:
                z = parent[z]
            return z
        row["ids_after_linking"] = len({root((c, int(r["track_id"]))) for c in clips for r in P[c][0]})
        row["cam01c_people_at_these_ends"] = key_people
        row["passes"] = bool(name == "iv" or (row["wrong_per_100_right"] <= PASS_WRONG_PER_100
                                              and (row["recall_still"] if np.isfinite(row["recall_still"]) else 0) >= PASS_STILL_RECALL))
        rows.append(row)
    T = pd.DataFrame(rows)
    chosen = next(r["variant"] for r in rows if r["passes"])
    log(f"step 3: {len(clips)} clips, {len(pairs)} boundaries bridged, {len(LK)} linkable people; chosen variant {chosen}")
    return T, chosen, pd.concat([d for d in details if len(d)], ignore_index=True) if any(len(d) for d in details) else pd.DataFrame()


def md(df, nd=3):
    if df is None or not len(df):
        return "(none)"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].round(nd)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |"
                        for r in d.itertuples(index=False)])


def write_check(T, chosen, details, clips, out_md, log=print):
    cols = ["variant", "what", "links", "right_links", "wrong_links", "unverifiable", "wrong_per_100_right",
            "linkable_all", "right_all", "missed_all", "recall_all", "linkable_still", "right_still", "missed_still",
            "recall_still", "wrong_still", "linkable_moving", "right_moving", "missed_moving", "recall_moving",
            "wrong_moving", "pieces", "ids_after_linking", "cam01c_people_at_these_ends", "passes"]
    lines = [f"# Stage 3: ESP32 (cam02c) linking check", "",
             f"Clips {clips[0][-3:]}-{clips[-1][-3:]} ({len(clips)} clips; between Zach's clock anchors). 4.0 with C2 "
             "(yolov8m-pose, conf 0.15, native) + ends file, 5.0, then 7.0's linker per variant.", "",
             f"Answer key: the cam01c person (8.0 movement table, backup of 2026-12-14) within {KEY_M:g} m of the piece's "
             "end position at that clock second (+-1 s). Same person = right, different = wrong, none = unverifiable. "
             "Linkable = consecutive-clip pieces (last / first 2 s) with the same cam01c person: missed when not linked. "
             f"Still = speed < {STILL_MS} m/s at both ends (unknown speed: in 'all' only). cam01c's own ID switches make "
             "this a strong but imperfect key; cam02c's clock is synced to cam01c (extrapolated outside the anchors).", "",
             f"Pass = wrong <= {PASS_WRONG_PER_100:g} per 100 right AND still-person recall >= {PASS_STILL_RECALL}. "
             "Tried in order i, ii, iii, iv; the first that passes is used.", "",
             md(T[[c for c in cols if c in T]]), "", f"**Chosen: variant {chosen}** ({VARIANT_TEXT[chosen]}).", ""]
    if len(details):
        lines += ["## Links by gap and signature (variant i)", "",
                  md(details[details.variant == "i"].groupby(["signature", "verdict"]).size().unstack(fill_value=0).reset_index())]
    tmp = Path(str(out_md) + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out_md)
    log(f"wrote {out_md}")


# ---------------------------------------------------------------- morning report pieces
def sitting_compare(instances_csv, cams=("cam01c", "cam02c"), near_m=1.0, t0=None, t1=None):
    """cam02c sitting instances vs cam01c sitting instances at the same bench (within near_m) and overlapping time:
    duration per matched pair. Returns (pairs DataFrame, summary dict)."""
    I = pd.read_csv(instances_csv)
    I = I[(I.behavior == "sitting") & (I.instance_type == "episode") if "instance_type" in I else (I.behavior == "sitting")]
    a, b = I[I.camera == cams[0]].copy(), I[I.camera == cams[1]].copy()
    if t0 is not None:
        b = b[(b.start_s >= t0) & (b.end_s <= t1)]
    rows = []
    for r in b.itertuples():
        c = a[(a.start_s < r.end_s) & (a.end_s > r.start_s)]
        if not len(c) or not np.isfinite(r.x):
            continue
        d = np.hypot(c.x - r.x, c.y - r.y)
        if d.min() > near_m:
            continue
        j = c.iloc[int(np.argmin(d.to_numpy()))]
        rows.append({"cam02c_person": r.person_id, "cam02c_s": r.duration_s, "cam01c_person": j.person_id,
                     "cam01c_s": j.duration_s, "dist_m": float(d.min())})
    D = pd.DataFrame(rows)
    s = {"cam02c sitting instances": len(b), "matched to a cam01c sitter": len(D),
         "median cam02c duration (s)": float(D.cam02c_s.median()) if len(D) else np.nan,
         "median cam01c duration (s)": float(D.cam01c_s.median()) if len(D) else np.nan,
         "median ratio cam02c / cam01c": float((D.cam02c_s / D.cam01c_s).median()) if len(D) else np.nan}
    return D, s


def people_compare(day_csv_before, day_csv_after):
    """People in a day table before / after (counted, and all)."""
    out = {}
    for tag, p in (("before", day_csv_before), ("after", day_csv_after)):
        if not Path(p).exists():
            out[tag] = {"people": np.nan, "counted": np.nan, "pieces": np.nan}
            continue
        d = pd.read_csv(p)
        per = d.drop_duplicates("person_id")
        out[tag] = {"people": int(per.person_id.nunique()), "counted": int(per.counted.sum()), "pieces": len(d)}
    return out


def rows_unchanged(before_csv, after_csv, cams=("cam01a", "cam01b"), col="camera"):
    """Are the rows of these cameras identical in two versions of an 8.0 table? Returns {camera: (n before, n after,
    identical)}."""
    a, b = pd.read_csv(before_csv, low_memory=False), pd.read_csv(after_csv, low_memory=False)
    if col not in a:
        col = "camera_position_id" if "camera_position_id" in a else col
    if col not in a and "person_id" in a:  # e.g. paths: the camera is part of the person_id
        col = "_camera"
        for d in (a, b):
            d[col] = d["person_id"].astype(str).str.extract(r"_(cam\w+?)_p", expand=False)
    out = {}
    for c in cams:
        x = a[a[col] == c].reset_index(drop=True)
        y = b[b[col] == c].reset_index(drop=True)
        same = len(x) == len(y) and list(x.columns) == list(y.columns) and \
            x.sort_values(list(x.columns)).reset_index(drop=True).equals(y.sort_values(list(y.columns)).reset_index(drop=True))
        out[c] = (len(x), len(y), bool(same))
    return out
